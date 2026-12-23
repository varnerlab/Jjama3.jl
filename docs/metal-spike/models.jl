# Use the same Float32 weights and adapter initialization for both devices.
using Jjama3, JSON3        # Transformer and checkpoint configuration
using Flux, Metal          # Gradients, parameter traversal and device arrays
using Random, LinearAlgebra  # Reproducible initialization and error norms
using Serialization, Statistics  # Saved gradient trees and timing summaries

function checkpoint(folder)

    # Load all shards in file order and add rank-64 adapters to query and value projections.
    Random.seed!(1234)
    config = JSON3.read(read(joinpath(folder, "config.json"), String))
    weights = filter(p -> endswith(p, ".safetensors"), readdir(folder; join=true))
    m = load_llama3_from_safetensors(weights, config; T=Float32, add_lora_to=[:Q,:V], lora_dim=64)
    @assert length(Flux.trainables(m)) == 4 * length(m.layers)  # Two matrices per adapter.
    return m
end

function on_metal(m)

    # Reject silent CPU fallback, including a partial transfer of the trainable weights.
    other = Flux.gpu(m)
    @assert other.tok_embeddings.weight isa MtlArray{Float32}
    @assert all(x -> x isa MtlArray{Float32}, Flux.trainables(other))
    return other
end

function compare!(errors, reference, actual, path)

    # Match every derivative by position and name, including fields outside the optimizer.
    if reference isa Union{NamedTuple, Tuple}
        @assert keys(reference) == keys(actual)

        # Traverse matching fields in layer order, including nontrainable leaves.
        for key in keys(reference)

            compare!(errors, reference[key], actual[key], "$path.$key")
        end
    elseif isnothing(reference)
        @assert isnothing(actual)
    else

        # Compare one tensor at a time and require exact agreement for zero gradients.
        a = reference
        b = actual isa AbstractArray ? Array(actual) : actual
        @assert size(a) == size(b) && eltype(a) == eltype(b)
        scale = norm(a)
        delta = norm(a - b)

        # A zero reference admits only exact agreement because relative error is undefined.
        if iszero(scale)
            errors[path] = iszero(delta) ? 0.0 : Inf
        else
            errors[path] = delta / scale
        end
    end
end

function check_model(folder, output)

    # Save the complete CPU result for the fixed prompt before any optimizer update.
    m = checkpoint(folder)
    tokens = parse.(Int, split(read(joinpath(folder, "input.txt"), String)))
    x, y = tokens[1:end-1,:], tokens[2:end,:]  # Shift labels by one token.
    loss = forward_loss(m, x, y)
    println(basename(folder), " CPU loss = ", loss, " tokens = ", length(tokens))
    flush(stdout)
    grad = only(Flux.gradient(model -> forward_loss(model, x, y), m))
    serialize(output * ".jls", (; tokens, loss, grad))
    println("Saved reference to ", output, ".jls")
    flush(stdout)

    # Preserve Int token indices and evaluate the same model on the GPU.
    gpu = on_metal(m)
    gx, gy = MtlArray(x), MtlArray(y)
    gpu_loss = forward_loss(gpu, gx, gy)
    println("Metal loss = ", gpu_loss)
    flush(stdout)
    gpu_grad = only(Flux.gradient(model -> forward_loss(model, gx, gy), gpu))
    Metal.synchronize()
    errors = Dict{String,Float64}()
    compare!(errors, grad, gpu_grad, "model")

    # Report every error and check that all query and value adapter matrices were covered.
    entries = sort!(collect(errors); by=last, rev=true)

    # Match only the two trainable factors of each query and value projection.
    adapters = filter(p -> occursin(r"\.w[qv]\.proj[12]\.weight$", first(p)), entries)
    @assert length(adapters) == length(Flux.trainables(m))
    write(output * ".tsv", join(("$key\t$value\n" for (key,value) in entries)))
    println("Gradient leaves = ", length(entries), " adapters = ", length(adapters))
    println("Largest error = ", first(entries), " largest adapter error = ", first(adapters))
    println("Failures = ", count(p -> !(last(p) <= 1e-3), entries))
    flush(stdout)
    @assert isapprox(loss, gpu_loss; rtol=1f-3)
    @assert all(p -> last(p) <= 1e-3, entries)
end

# Run one model per process when a small memory footprint is important.
if abspath(PROGRAM_FILE) == @__FILE__
    Metal.versioninfo()
    @assert Metal.functional()
    Metal.allowscalar(false)
    check_model(ARGS[1], ARGS[2])
end
