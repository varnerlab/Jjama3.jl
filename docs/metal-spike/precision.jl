# Compare full-precision Metal multiplication algorithms against one saved CPU run.
include("models.jl")
using Base.ScopedValues  # Limit the matrix algorithm override to one evaluation

function check_precision(folder, input, output, algorithms)

    # Recreate the same weights and use the saved one-based token IDs and CPU gradients.
    @assert Metal.functional()
    @assert Metal.matmul_precision[] == :default
    Metal.allowscalar(false)
    ref = deserialize(input)
    m = on_metal(checkpoint(folder))
    x = MtlArray(ref.tokens[1:end-1,:])
    y = MtlArray(ref.tokens[2:end,:])  # The target is one token ahead.

    # Compare each requested algorithm against the same CPU derivative tree.
    for alg in algorithms

        # Scope the algorithm to one evaluation, leaving the global defaults alone.
        with(Metal.matmul_alg => alg) do
            value, grads = Flux.withgradient(net -> forward_loss(net, x, y), m)
            Metal.synchronize()

            # Sort the errors so the first entry identifies the worst derivative.
            errors = Dict{String,Float64}()
            compare!(errors, ref.grad, only(grads), "model")
            entries = sort!(collect(errors); by=last, rev=true)
            write("$output-$alg.tsv", join(("$key\t$err\n" for (key,err) in entries)))
            println(alg, " loss ", value, " worst ", first(entries),
                    " failures ", count(v -> !(v <= 1e-3), values(errors)))
            flush(stdout)
        end
    end
end

# Only deserialize a reference generated locally with models.jl.
check_precision(ARGS[1], ARGS[2], ARGS[3], Symbol.(ARGS[4:end]))
