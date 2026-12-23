# Evaluate the Julia encoder on exactly the strings used by the reference wrapper.
include("samples.jl")
include("encode.jl")

# Compare one tokenizer at a time in corpus order.
for name in token_models

    # Save full ID sequences for every mismatch, including a missing or extra special token.
    folder = joinpath(ARGS[1], name)
    candidate = encoder(folder)
    reference = JSON3.read(read(joinpath(folder,"reference.json"), String), Vector{Vector{Int}})
    actual = candidate.(samples)
    @assert length(reference) == length(actual) == 1000

    # Keep both complete sequences so a mismatch can be reproduced from its input.
    failures = [(; text=samples[i], expected=reference[i], actual=actual[i])
                for i in eachindex(samples) if reference[i] != actual[i]]
    write(joinpath(folder,"mismatches.json"), JSON3.write(failures))
    println(name, " mismatches = ", length(failures), " of ", length(samples))
    isempty(failures) || println(first(failures))
end
