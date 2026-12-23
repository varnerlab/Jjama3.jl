# Run 20 updates on the M3 Ultra and write a named, adapter-only checkpoint.
include("task.jl")

function update_batch!(model, state, batch)

    # Synchronize on both sides so wall time includes dispatch, differentiation and the update.
    Metal.synchronize()
    t0 = time_ns()
    value, gradient = Flux.withgradient(net -> objective(net, batch), model)
    isfinite(value) || error("Nonfinite training loss")
    Flux.update!(state, model, only(gradient))
    Metal.synchronize()
    return value, (time_ns() - t0) / 1e9  # Nanoseconds to seconds.
end

function profile_updates(model, data)

    # Use balanced batches in fixed order, cycling through the 15 tickets four times.
    state = Flux.setup(Flux.AdamW(2f-4), model)
    times = Float64[]
    active = Int[]
    padded = Int[]
    device = Metal.device()
    running = Threads.Atomic{Bool}(true)
    start_bytes = Int(device.currentAllocatedSize)

    # Poll the device allocation counter separately from Julia's process high-water mark.
    sampler = Threads.@spawn begin

        # Include the starting allocation even if the first update finishes quickly.
        high = start_bytes
        samples = 0

        # Sample allocation throughout the update loop.
        while running[]

            # The observed maximum is a lower bound if the sampling thread is delayed.
            high = max(high, Int(device.currentAllocatedSize))
            samples += 1
            sleep(0.02)  # Request a 20 ms gap between samples.
        end
        (high, samples)
    end

    # Stop the sampler even if a gradient or file operation fails.
    try

        # Log losses before each update and differentiate only the masked answer positions.
        open(joinpath(out,"steps.tsv"),"w") do io

            # Record one row per synchronized optimizer step.
            println(io,"update\tbatch\tloss_before\tseconds\tactive_inputs\tpadded_inputs\tmetal_bytes\trss_peak_bytes")

            # Revisit each batch once per pass through the data.
            for step in 1:20

                # The first loss in each five-step cycle uses the same three tickets.
                index = mod1(step, length(data))  # Cycle through one-based batch indices.
                b = data[index]
                loss, seconds = update_batch!(model, state, b)
                push!(times, seconds)
                push!(active, b.active)
                push!(padded, length(b.x))

                # Flush each row so a partial run can be diagnosed.
                counters = (device.currentAllocatedSize, Sys.maxrss())
                row = join((step, index, loss, seconds, b.active, length(b.x), counters...), '\t')
                println(io, row)
                println(row)
                flush(io)
                flush(stdout)
            end
        end
    finally

        # Tell the sampler to return the highest observed allocation.
        running[] = false
    end

    # Report the first step separately because it includes compilation.
    peak, samples = fetch(sampler)
    measured = 2:20
    seconds = sum(times[measured])
    targets = 6 * length(measured)  # Two supervised tokens per ticket, three tickets per step.

    # Use the same elapsed time for all three throughput measures.
    return (;
        updates=length(times), first_s=first(times), all_update_s=sum(times),
        measured_s=seconds, median_s=median(times[measured]), mean_s=seconds / length(measured),
        tokens_s=sum(active[measured]) / seconds,
        padded_tokens_s=sum(padded[measured]) / seconds,
        targets_s=targets / seconds, start_bytes, peak_metal_bytes=peak,
        samples, process_peak_bytes=Sys.maxrss(),
    )
end

function run()

    # Retain the original CPU arrays as a reference, including weights outside Flux.trainables.
    @assert Threads.nthreads() >= 2
    @assert !isfile(joinpath(out,"adapters.safetensors"))
    host = checkpoint(folder)
    model = on_metal(host)
    initial = Dict(key => copy(Array(value)) for (key,value) in adapters(model))
    train = batches("train")
    initial_loss = score(model, train)
    println("Initial training loss ", initial_loss, "  adapter matrices ", length(initial))
    flush(stdout)

    # Release temporary scoring arrays before profiling updates.
    GC.gc()
    stats = profile_updates(model, train)
    write(joinpath(out,"performance.json"), JSON3.write(stats))
    println(stats)
    flush(stdout)

    # Preserve only adapter parameters, checking every matrix for finite values and a change.
    trained = Dict{String,Matrix{Float32}}(k => Array(v) for (k,v) in adapters(model))
    @assert keys(trained) == keys(initial)
    @assert all(t -> all(isfinite,t), values(trained))
    changed = count(k -> trained[k] != initial[k], keys(trained))

    # Write a named SafeTensors checkpoint and read each saved matrix back.
    metadata = Dict("base"=>"Qwen/Qwen2.5-7B-Instruct", "revision"=>revision, "rank"=>"64",
        "updates"=>"20", "projection"=>"query,value", "layout"=>"Jjama3 Dense weights, layers numbered from 1")
    dest = joinpath(out,"adapters.safetensors")
    ST.serialize(dest * ".part", trained, metadata; mmap=false)
    mv(dest * ".part",dest)
    saved = ST.load_safetensors(dest)
    @assert keys(trained) == keys(saved) && all(k -> trained[k] == saved[k],keys(trained))
    println(changed, " matrices changed. Checkpoint verified, ", filesize(dest), " bytes")
    flush(stdout)

    # Evaluate once at the end with the held-out labels excluded from training.
    final = (; train=score(model,train), test=score(model,batches("test")))
    println("After 20 updates ", final)
    flush(stdout)
    write(joinpath(out,"final.json"), JSON3.write(final))

    # Audit the original weights and save the greedy responses for replay.
    base_count = verify_base(model,host)
    audit = (; changed, trained_parameters=sum(length,values(trained)), base_count,
        initial_loss, final_loss=final.train, adapter_bytes=filesize(dest))
    write(joinpath(out,"audit.json"),JSON3.write(audit))
    responses(model,"after")
    @assert changed == length(trained)
end

# The baseline and reload evaluations run in separate processes.
run()
