# Load the same rank-64 query and value projections as the timing experiment.
using Jjama3
include(joinpath(pkgdir(Jjama3), "docs", "metal-spike", "models.jl"))
const ST = Jjama3.SafeTensors
const revision = "a09a35458c702b33eeacc393d103063234e8bc28"
const folder = abspath(ARGS[1])
const out = mkpath(abspath(ARGS[2]))
const records = JSON3.read(read(joinpath(@__DIR__, "examples.json"), String))
const stop_id = last(first(records).targets)
const gib = 1024^3  # Bytes per GiB.

# Verify that the pinned checkpoint and the patched Metal backend are available.
@assert strip(read(joinpath(folder,"revision.txt"),String)) == revision
@assert Metal.functional() && Base.get_extension(Jjama3, :MetalExt) !== nothing
Metal.allowscalar(false)
println("Jjama3 ", pkgdir(Jjama3), "  Metal ", pkgversion(Metal), "  ", Metal.device().name)
flush(stdout)

function minibatch(rows)

    # Right padding cannot affect earlier positions under causal attention.
    width = maximum(length(r.ids)+length(r.targets)-1 for r in rows)
    inputs = fill(stop_id, width, length(rows))
    targets = similar(inputs)
    fill!(targets, stop_id)
    mask = zeros(Float32, 1, width, length(rows))
    active = 0

    # Position each answer after its own unpadded prompt.
    for (j, r) in enumerate(rows)

        # Align the input and target columns before masking the prompt.
        seq = vcat(Int.(r.ids), Int.(r.targets))
        n = length(seq) - 1  # The final token is a target only.
        inputs[1:n,j] .= seq[1:end-1]
        targets[1:n,j] .= seq[2:end]  # Each input predicts the token one position ahead.
        mask[1, length(r.ids):n, j] .= 1f0  # Score the answer and its end marker.
        active += n
    end

    # Require one label and one end token per ticket before moving the batch to Metal.
    @assert sum(mask) == 2 * length(rows)
    return (; x=MtlArray(inputs), y=MtlArray(targets), mask=MtlArray(mask), active)
end

# Partition the balanced groups into batches of three, excluding the controls from the loss.
function batches(group)

    # Reject any batch that omits one of the three routing labels.
    rows = filter(r -> r.split_name == group, collect(records))
    @assert all(length(unique(r.answer for r in block)) == 3 for block in Iterators.partition(rows,3))
    return [minibatch(block) for block in Iterators.partition(rows,3)]
end

# All examples contribute two targets, so the mean across equal batches is token-weighted.
objective(m, b) = forward_loss(m, b.x, b.y; loss_mask=b.mask)
score(m, data) = mean(Float64(objective(m,b)) for b in data)

function adapters(model)

    # Assign stable names so reloading never depends on dictionary iteration order.
    tensors = Dict{String,AbstractMatrix{Float32}}()

    # Collect both LoRA matrices from each query and value projection.
    for (i, layer) in enumerate(model.layers), which in (:wq,:wv), part in (:proj1,:proj2)

        # The names use Julia's one-based layer numbers and native Dense matrix shapes.
        projection = getproperty(layer.attention, which)
        tensors["layers.$i.$which.$part.weight"] = getproperty(projection,part).weight
    end

    # Require an exact match between named adapters and optimizer parameters.
    params = Flux.trainables(model)
    @assert length(tensors) == length(params) == 112
    @assert all(p -> any(a -> a === p, values(tensors)), params)
    return tensors
end

function baseweights(m)

    # Include all learned arrays, including the biases on Qwen's query, key and value layers.
    weights = Dict{String,AbstractArray{Float32}}("embedding"=>m.tok_embeddings.weight,
        "norm"=>m.norm.weight, "head"=>m.output.weight)

    # Include the attention, feed-forward and normalization weights from every layer.
    for (i,layer) in enumerate(m.layers)

        # Select the primary dense layers inside both LoRA wrappers.
        a, ff = layer.attention, layer.feed_forward

        # The primary weights belong to the pretrained model.
        for (key, dense) in pairs((q=a.wq.primary, k=a.wk, v=a.wv.primary, o=a.wo,
                                    gate=ff.w1, down=ff.w2, up=ff.w3))

            # Register the weight matrix under its layer and projection names.
            weights["$i.$key.weight"] = dense.weight

            # Bias-free dense layers use a Boolean marker instead of an array.
            if dense.bias isa AbstractArray
                weights["$i.$key.bias"] = dense.bias
            end
        end

        # Include the two normalization vectors outside the projection layers.
        weights["$i.attention_norm"] = layer.attention_norm.weight
        weights["$i.ffn_norm"] = layer.ffn_norm.weight
    end
    return weights
end

function verify_base(gpu, cpu)

    # Compare all weights bitwise, one tensor at a time, against the original checkpoint.
    actual, expected = baseweights(gpu), baseweights(cpu)
    @assert keys(actual) == keys(expected)
    count = sum(length, values(actual))
    index = JSON3.read(read(joinpath(folder,"model.safetensors.index.json"), String))
    @assert length(actual) == length(index.weight_map)
    @assert 2 * count == index.metadata.total_size  # The original weights use BF16.

    # Match the device weights to the independent CPU reference.

    # Audit every base tensor, including those outside the optimizer.
    for (key, matrix) in actual

        # Compare Float32 bit patterns, including signed zero, after copying back to the CPU.
        @assert matrix isa MtlArray
        @assert reinterpret(UInt32, Array(matrix)) == reinterpret(UInt32, expected[key]) key
    end

    # Also check the normalization constants and rotary position tables.
    @assert all(a.eps === b.eps for (a,b) in zip(norms(gpu), norms(cpu)))
    @assert Array(gpu.rope.sin) == cpu.rope.sin && Array(gpu.rope.cos) == cpu.rope.cos
    println("Unchanged base tensors ", length(actual), "  values ", count)
    flush(stdout)
    return length(actual)
end

# Check each fixed normalization constant independently of the tensor audit.
norms(m) = [m.norm; [b.attention_norm for b in m.layers]; [b.ffn_norm for b in m.layers]]

function responses(model, stage)

    # Generate freely with greedy decoding. No label list is imposed on the vocabulary.
    outputs = Vector{Int}[]

    # Feed each prompt to the model without any answer tokens.
    for r in records

        # Reuse Jjama3's key/value cache within one response and reset it for the next.
        prompt = Int.(collect(r.ids))
        full = Jjama3.generate(model, prompt; device=MtlArray, max_new_tokens=8,
            sampler=logits -> argmax(Array(logits)), end_token=stop_id)
        push!(outputs, full[length(prompt)+1:end])  # Drop the prompt from the returned sequence.
    end

    # Save the raw generated tokens for the independent reload check.
    Jjama3.clear_cache!(model)
    write(joinpath(out, stage * ".json"), JSON3.write(outputs))

    # Count the correct responses separately for each split.
    for group in ("train","test","control")

        # Require both the exact answer and the correct end of turn.
        indices = findall(r -> r.split_name == group, records)
        hits = count(i -> outputs[i] == records[i].targets, indices)
        println(stage, " ", group, " ", hits, "/", length(indices))
    end
    flush(stdout)
    return outputs
end
