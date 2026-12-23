# Convert the Jjama3 one-based IDs back to Qwen text using its byte-level vocabulary.
using JSON3  # Qwen vocabulary, target IDs and saved responses
const spec = JSON3.read(read(joinpath(ARGS[1],"tokenizer.json"),String))

# Shift ordinary and special token IDs by one to match Jjama3 indexing.
const vocab = Dict(Int(v)+1 => String(k) for (k,v) in pairs(spec.model.vocab))
const specials = Dict(Int(t.id)+1 => String(t.content) for t in spec.added_tokens)
const end_id = only(k for (k,v) in specials if v == "<|im_end|>")
const examples = JSON3.read(read(joinpath(@__DIR__,"examples.json"), String))

function original_byte(c)

    # GPT-2 maps nonprinting bytes to higher Unicode code points in the vocabulary.
    n = Int(c)
    if 256 <= n <= 288
        return UInt8(n - 256)  # Bytes 0 through 32, including space.
    elseif 289 <= n <= 322
        return UInt8(n - 162)  # Bytes 127 through 160.
    elseif n == 323
        return UInt8(173)      # Soft hyphen.
    end
    return UInt8(n)  # Other bytes keep their original value.
end

function decode(ids)

    # Reverse GPT-2's three byte remappings, then decode the complete UTF-8 byte stream.
    bytes = UInt8[]

    # Decode through the first end-of-turn marker.
    for id in ids

        # Drop the end marker from the displayed text.
        id == end_id && break

        # Retain any other special token as written in the vocabulary.
        if haskey(specials,id)
            append!(bytes,codeunits(specials[id]))
            continue
        end

        # Convert each ordinary token to bytes before joining tokens into a string.
        for c in vocab[id]
            push!(bytes, original_byte(c))
        end
    end
    return String(bytes)
end

# Confirm the byte mapping against all of the answer strings used in scoring.
@assert all(decode(r.targets)==r.answer for r in examples)

# Decode the requested stages from the recorded model outputs.
for stage in ARGS[3:end]

    # Save text and strict token-level matches. A missing stop counts as incorrect.
    ids = JSON3.read(read(joinpath(ARGS[2],stage*".json"),String),Vector{Vector{Int}})
    @assert length(ids)==length(examples)
    answers = map(examples, ids) do example, sequence

        # Keep the stop check separate from an exact match of the complete sequence.
        stop = !isempty(sequence) && last(sequence) == end_id
        return (; split=example.split_name, ticket=example.ticket, expected=example.answer,
                reply=decode(sequence), stop, correct=example.targets == sequence)
    end
    write(joinpath(ARGS[2],stage*"-text.json"), JSON3.write(answers))

    # Display the decoded text and exact-match result for every prompt.
    println(stage)
    for (i,r) in enumerate(answers)

        # Use escaped strings so capitalization, newlines and extra spaces remain visible.
        println(i," ",r.split," ",r.expected," ",repr(r.reply)," ",r.stop," ",r.correct)
    end
end
