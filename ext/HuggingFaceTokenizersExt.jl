module HuggingFaceTokenizersExt

# Qualify both APIs because each package defines encode and decode.
import Jjama3
import HuggingFaceTokenizers

function Jjama3.encode(tokenizer::HuggingFaceTokenizers.Tokenizer, text; kwargs...)

    # Offset the complete ID vector, including any special tokens the tokenizer added.
    result = HuggingFaceTokenizers.encode(tokenizer, text; kwargs...)
    return result.ids .+ 1  # Flux embeddings start at one.
end

function Jjama3.decode(tokenizer::HuggingFaceTokenizers.Tokenizer, ids; kwargs...)

    # Undo the vocabulary offset exactly once before the tokenizer reconstructs the text.
    return HuggingFaceTokenizers.decode(tokenizer, ids .- 1; kwargs...)  # Zero-based IDs.
end

end
