# Measure loss and loss with a full reverse pass on identical 32-token inputs.
include("models.jl")

function measure(f, sync)

    # Warm up compilation and wait for the queue at both boundaries of each sample.
    f()
    sync()
    times = Float64[]

    # Collect three synchronized times after the warm-up.
    for _ in 1:3

        # Release the previous gradient tree before measuring the next evaluation.
        GC.gc()
        sync()
        elapsed = @elapsed begin
            f()
            sync()
        end
        push!(times, elapsed)
    end
    return times
end

function timings(folder, input_file, path)

    # Use the same valid Qwen token IDs for both checkpoints at both batch sizes.
    @assert Metal.functional()
    Metal.allowscalar(false)
    println("Julia threads = ", Threads.nthreads(), " BLAS threads = ", BLAS.get_num_threads())
    m = checkpoint(folder)
    gpu = on_metal(m)
    ids = parse.(Int, split(read(input_file, String)))
    tokens = repeat(ids, cld(33, length(ids)))[1:33]  # One extra token supplies the final target.

    # Pair each model with its transfer and synchronization functions.
    devices = (("CPU", m, identity, () -> nothing), ("Metal", gpu, MtlArray, Metal.synchronize))
    open(path, "w") do io
        println(io, "device\tbatch\tpass\tmedian_s\trun1_s\trun2_s\trun3_s")

        # Repeat the same token sequence in each batch column.
        for batch in (1, 8), (label, model, move, sync) in devices

            # Move data outside the timed interval. Both measurements include cross-entropy.
            x = move(repeat(tokens[1:end-1], 1, batch))
            y = move(repeat(tokens[2:end], 1, batch))
            forward = net -> forward_loss(net, x, y)
            @assert isfinite(forward(model))

            # Measure loss alone and then loss with the complete gradient tree.
            passes = (("forward", () -> forward(model)),
                      ("forward_backward", () -> Flux.gradient(forward, model)))
            for (pass, f) in passes

                # Report seconds per batch with the individual observations for context.
                times = measure(f, sync)
                row = join((label, batch, pass, median(times), times...), '\t')
                println(io, row)
                println(row)
                flush(io)
                flush(stdout)
            end
        end
    end
end

# Time a single checkpoint so its weights can be released after the process exits.
timings(ARGS[1], ARGS[2], ARGS[3])
