# Use the Python-backed wrapper only to collect the reference token IDs.
using JSON3  # Preserve the full sequence of IDs for each reference input
import HuggingFaceTokenizers as HF
include("samples.jl")

# Collect one reference file for each tokenizer in the comparison.
for name in token_models

    # Preserve default special-token handling and zero-based IDs for comparison.
    folder = joinpath(ARGS[1], name)
    tokenizer = HF.from_file(HF.Tokenizer, joinpath(folder, "tokenizer.json"))
    reference = [HF.encode(tokenizer, text).ids for text in samples]
    write(joinpath(folder, "reference.json"), JSON3.write(reference))
    println(name, " reference strings = ", length(reference))
end
