# Construct a byte-level BPE encoder for the three tokenizer files in this experiment.
using JSON3, Unicode  # Tokenizer configuration and Unicode normalization
import BytePairEncoding as BPE

function encoder(folder)

    # Both space-delimited merges and explicitly paired merges occur in these files.
    spec = JSON3.read(read(joinpath(folder, "tokenizer.json"), String))
    model = spec.model
    ranks = Dict{NTuple{2,BPE.Merge},Int}()

    # Store the rank of each pair in the order specified by the model.
    for (i, pair) in enumerate(model.merges)

        # Llama stores each pair as a two-element JSON array.
        parts = pair isa AbstractString ? pair : (pair[1], pair[2])
        ranks[BPE.parse_merge(parts)] = i
    end
    bpe = BPE.BPE(ranks)
    vocab = Dict(String(k) => Int(v) for (k,v) in pairs(model.vocab))
    extra = Dict(token.content => Int(token.id) for token in spec.added_tokens)

    # Match longer control tokens first and quote any regex metacharacters.
    ordered = sort!(collect(keys(extra)); by=length, rev=true)
    literals = ["\\Q" * token * "\\E" for token in ordered]
    specials = Regex(join(literals, "|"))

    # SmolLM2 separates digits before applying the GPT-2 byte-level pattern.
    first_stage = first(spec.pre_tokenizer.pretokenizers)
    boundary = if first_stage.type == "Digits"

        # Match contractions, letters, individual numbers, punctuation and whitespace.
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
    else
        Regex(first_stage.pattern.Regex)
    end
    @assert spec.normalizer === nothing || spec.normalizer.type == "NFC"

    # Read the beginning-of-text ID from the single-sequence template when present.
    prefix = Int[]
    post = spec.post_processor
    if post !== nothing && post.type == "Sequence"
        template = only(filter(p -> p.type == "TemplateProcessing", post.processors))
        push!(prefix, extra[first(template.single).SpecialToken.id])
    end
    codemap = BPE.gpt2_codemap()

    function append_text!(ids, text)

        # Normalize ordinary text and respect pretokenizer boundaries during merges.
        normalized = spec.normalizer === nothing ? String(text) : Unicode.normalize(text, :NFC)

        # A merge may combine bytes only within one pretokenized piece.
        for piece in eachmatch(boundary, normalized)

            bytes = codemap(String(piece.match))  # Map raw bytes to vocabulary characters.

            # Llama may accept a whole vocabulary item before consulting its merge ranks.
            if get(model, :ignore_merges, false) && haskey(vocab, bytes)
                push!(ids, vocab[bytes])
            else
                append!(ids, (vocab[t] for t in bpe(bytes)))
            end
        end
    end

    function encode(text)

        # Keep explicit special tokens atomic and insert the configured start token once.
        ids = copy(prefix)
        start = firstindex(text)

        # Encode interleaved ordinary and special text without splitting a control token.
        for token in eachmatch(specials, text)

            # The offset is a UTF-8 byte position. End the preceding text on a character boundary.
            append_text!(ids, SubString(text, start, prevind(text, token.offset)))
            push!(ids, extra[token.match])
            start = token.offset + ncodeunits(token.match)
        end
        append_text!(ids, SubString(text, start))
        return ids
    end
    return encode
end

# Build fixed inputs using only Julia. Jjama3 counts vocabulary entries from one.
if abspath(PROGRAM_FILE) == @__FILE__
    question = "What language is the best for deep learning?"
    answer = "Ugh, bruh, what a stupid question.<|im_end|>"
    system = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    prompt = "<|im_start|>system\n$system<|im_end|>\n<|im_start|>user\n$question<|im_end|>\n<|im_start|>assistant\n"

    # Build one fixed token sequence per checkpoint.
    for name in ("SmolLM2-360M-Instruct", "Qwen2.5-0.5B-Instruct")

        # Use the README's training text for SmolLM2 and a plain question for Qwen.
        folder = joinpath(ARGS[1], name)
        text = startswith(name, "Smol") ? prompt * answer : question
        ids = encoder(folder)(text) .+ 1  # Shift the tokenizer IDs to Julia indices.
        println(name, " ", ids)
        write(joinpath(folder, "input.txt"), join(ids, " ") * "\n")
    end
end
