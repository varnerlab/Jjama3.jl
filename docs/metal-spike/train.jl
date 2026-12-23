# Run both 20-step trajectories from the same SmolLM2 checkpoint and adapter weights.
include("models.jl")

function trajectory(m, x, y, device)

    # Use the README optimizer and keep evidence of the initial base and adapter weights.
    state = Flux.setup(Flux.AdamW(0.001f0), m)
    base = copy(Array(m.layers[1].attention.wq.primary.weight))
    initial = [copy(Array(p)) for p in Flux.trainables(m)]
    losses = Float32[]

    # Apply the same sequence of updates on each device.
    for step in 1:20

        # Each loss precedes its update. Record the post-update loss after the loop.
        loss, grad = Flux.withgradient(net -> forward_loss(net, x, y), m)
        @assert isfinite(loss)
        push!(losses, loss)
        Flux.update!(state, m, only(grad))
        println(device, " step ", step-1, " loss ", loss)  # Count completed updates.
        flush(stdout)
    end

    # Verify learning in both factors and check a representative frozen projection.
    push!(losses, forward_loss(m, x, y))
    @assert Array(m.layers[1].attention.wq.primary.weight) == base
    @assert all(Array(p) != before for (p,before) in zip(Flux.trainables(m), initial))
    println(device, " step 20 loss ", last(losses))
    @assert last(losses) < first(losses)
    return losses
end

function train(folder, output)

    # Transfer a separate model before either optimizer changes the original weights.
    @assert Metal.functional()
    Metal.allowscalar(false)
    m = checkpoint(folder)
    gpu = on_metal(deepcopy(m))
    tokens = parse.(Int, split(read(joinpath(folder, "input.txt"), String)))
    x, y = tokens[1:end-1,:], tokens[2:end,:]  # Predict the next token.
    cpu_loss = trajectory(m, x, y, "CPU")
    gpu_loss = trajectory(gpu, MtlArray(x), MtlArray(y), "Metal")

    # Retain both paths for review, including nonmonotone steps.
    open(output, "w") do io
        println(io, "updates\tcpu\tmetal")

        # Pair the two device measurements by completed update count.
        for i in eachindex(cpu_loss)

            # Entry one records the loss before the first update.
            println(io, i-1, '\t', cpu_loss[i], '\t', gpu_loss[i])
        end
    end
    println("Maximum absolute loss difference = ", maximum(abs.(cpu_loss .- gpu_loss)))
end

# Accept paths to the downloaded model directory and the output table.
train(ARGS[1], ARGS[2])
