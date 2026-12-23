# Rebuild the model from the original shards in a fresh Julia process.
include("task.jl")

function replay()

    # Match the saved projection names against a new instance of the base model.
    host = checkpoint(folder)
    saved = ST.load_safetensors(joinpath(out,"adapters.safetensors"))
    target = adapters(host)
    @assert keys(target) == keys(saved)

    # Restore the adapter values on the CPU before transferring the model to Metal.
    for (name, value) in saved

        # Validate the named destination before overwriting the original random adapter.
        @assert size(target[name]) == size(value) && eltype(value) === Float32
        copyto!(target[name], value)
    end

    # Confirm that all saved values reached the Metal model exactly.
    m = on_metal(host)
    for (key, matrix) in adapters(m)

        # Make sure each restored matrix is a device array and retains its bit pattern.
        @assert matrix isa MtlArray
        @assert reinterpret(UInt32, Array(matrix)) == reinterpret(UInt32, saved[key])
    end
    println("Restored ", length(saved), " named tensors")
    flush(stdout)

    # Repeat the two losses and the unforced greedy continuations from the saved weights.
    expected = JSON3.read(read(joinpath(out,"final.json"),String))
    restored = (; train=score(m,batches("train")), test=score(m,batches("test")))
    original = JSON3.read(read(joinpath(out,"after.json"),String), Vector{Vector{Int}})
    rerun = responses(m,"reloaded")
    count_same = count(i -> original[i] == rerun[i], eachindex(original))
    report = (; restored..., identical_responses=count_same, arrays=length(saved))
    write(joinpath(out,"reload.json"),JSON3.write(report))
    println(report)

    # Allow floating-point rounding in the losses and require identical token IDs.
    @assert isapprox(expected.train, restored.train; rtol=1e-5)
    @assert isapprox(expected.test, restored.test; rtol=1e-5)
    @assert original == rerun
end

# No optimizer state is needed for an inference checkpoint.
replay()
