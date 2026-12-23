"""
    encode(chars::Vector{Char}, text::String)
    encode(tokenizer, text; kwargs...)

Return one-based token IDs for `text`. With a character vocabulary, each
character maps to its first position in `chars`. An unknown character
produces `nothing`. Check that all characters are present before passing
the result to a model.

Import HuggingFaceTokenizers to enable the second form for its `Tokenizer`.
The extension forwards keywords such as `add_special_tokens=false` to
the tokenizer and adds one to each returned ID. Use [`decode`](@ref)
to convert Jjama3 IDs back to text.

```jldoctest
julia> encode(collect("abc"), "cab") == [3, 1, 2]
true
```
"""
encode(chars::Vector{Char}, text::String) = [findfirst(==(c), chars) for c in text]

"""
    decode(chars::Vector{Char}, ids::Vector{Int}; skip_special_tokens=false)
    decode(tokenizer, ids; kwargs...)

Convert one-based token IDs to a string. With a character vocabulary each ID
indexes `chars` directly, so an out-of-range ID raises a `BoundsError`.
There are no special characters to skip in this form.

For a HuggingFaceTokenizers `Tokenizer`, import HuggingFaceTokenizers first.
The extension subtracts one from each ID and forwards keywords to the
tokenizer. Pass `skip_special_tokens=false` to keep chat delimiters.
See also [`encode`](@ref).

```jldoctest
julia> decode(collect("abc"), [3, 1, 2])
"cab"
```
"""
function decode(chars::Vector{Char}, ids::Vector{Int}; skip_special_tokens=false)

    # A character vocabulary has no separate control-token table.
    return String([chars[i] for i in ids])
end

"""
    pad_and_batch(seqs, pad_token)

Stack a nonempty collection of token vectors as columns, in input order.
Right-pad shorter sequences with `pad_token` to the longest sequence
length. The result has shape `(longest_length, number_of_sequences)`.
The original vectors are unchanged.

Choose a valid vocabulary ID for padding. This function supplies no loss
mask. To exclude padded targets, pass weights to [`forward_loss`](@ref).

```jldoctest
julia> pad_and_batch([[2, 3], [4]], 1) == [2 4; 3 1]
true
```
"""
function pad_and_batch(seqs, pad_token)

    # Append padding only after the last real token of each sequence.
    max_len = maximum(length.(seqs))
    padded = [vcat(s, fill(pad_token, max_len - length(s))) for s in seqs]
    return cat(padded...; dims=2)
end

"""
    llama3_instruct_prompt(tokenizer, system_prompt, user_prompt)

Encode one Llama 3 instruction turn as a vector of one-based IDs. Supply
a tokenizer that recognizes the Llama header and end-of-turn tokens and
two strings containing the system instructions and the user message.
The template inserts both messages verbatim and ends with the assistant
header, ready for [`generate`](@ref).

For example, `llama3_instruct_prompt(tkn, "Answer briefly.", "What is ice?")`
uses a custom instruction. The tokenizer controls beginning-of-text handling.
Use [`llama3_assistant_prompt`](@ref) for the built-in instruction.
"""
function llama3_instruct_prompt(tokenizer, system_prompt, user_prompt)

    # Preserve the exact line breaks between Llama headers and message text.
    text = """<|start_header_id|>system<|end_header_id|>
$system_prompt
<|eot_id|><|start_header_id|>user<|end_header_id|>

$(user_prompt)<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
    return encode(tokenizer, text)
end

"""
    llama3_assistant_prompt(tokenizer, prompt)

Return the one-based IDs for one Llama 3 user message with the system
instruction “You are a helpful assistant” and an open assistant header.
Use a tokenizer with Llama 3 special tokens and a string `prompt`.
For example, `llama3_assistant_prompt(tkn, "What is ice?")` prepares
input for [`generate`](@ref). Use [`llama3_instruct_prompt`](@ref)
to change the system message.
"""
function llama3_assistant_prompt(tokenizer, prompt)

    # The surrounding newlines are part of the original template.
    return llama3_instruct_prompt(tokenizer, "\nYou are a helpful assistant\n", prompt)
end

"""
    smollm2_instruct_prompt(tokenizer, system_prompt, user_prompt)

Return one-based IDs for a SmolLM2 chat turn. Use a tokenizer that recognizes
`<|im_start|>` and `<|im_end|>`. The two message strings are inserted
verbatim. The system and user messages each end with a turn marker, and
the assistant header ends with a newline ready for generation.

For example, `smollm2_instruct_prompt(tkn, "Answer briefly.", "What is ice?")`
sets a custom instruction. For generation, use the last ID from
`encode(tkn, "<|im_end|>")` as the stop token.
"""
function smollm2_instruct_prompt(tokenizer, system_prompt, user_prompt)

    # Leave the assistant message open so the first prediction starts its content.
    text = "<|im_start|>system\n$system_prompt<|im_end|>\n" *
           "<|im_start|>user\n$user_prompt<|im_end|>\n" *
           "<|im_start|>assistant\n"
    return encode(tokenizer, text)
end

"""
    smollm2_assistant_prompt(tokenizer, prompt)

Encode a user message string with SmolLM2's default system instruction,
“You are a helpful AI assistant named SmolLM, trained by Hugging Face”.
The tokenizer must recognize SmolLM2's chat delimiters. The returned
one-based ID vector ends at the start of the assistant response.

Pass `smollm2_assistant_prompt(tkn, "What is ice?")` to [`generate`](@ref)
or use [`smollm2_instruct_prompt`](@ref) to supply your own instruction.
"""
function smollm2_assistant_prompt(tokenizer, prompt)

    # Use the same role delimiters as a turn with a custom instruction.
    system = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    return smollm2_instruct_prompt(tokenizer, system, prompt)
end

"""
    structured_choice(choices::Vector{String}, vocab::Vector{String}, end_token::Int;
                      sampler=argmax_sampler, device=identity)

Build a stateful sampler for one call to [`generate`](@ref). Supply allowed
answers as strings, `vocab[i]` as the decoded text of one-based token `i`,
and the same stop ID used for generation. Each choice must be expressible
as a concatenation of vocabulary entries.

Each call masks incompatible logits with `-Inf` and passes the resulting
vector to `sampler`. The default selects a maximum. The chosen text is
removed from all matching choices. The sampler returns `end_token` when no
text remains. If one answer is a prefix of another, the longer answer can
still continue. Empty vocabulary entries are ignored. The sampler does not
backtrack and raises `ArgumentError` if no token can extend a remaining answer.

The mask is applied in place after `device` converts the logits. With
`identity` this changes the supplied vector. For GPU generation, use
`device=Flux.cpu` here and `device=Flux.gpu` in `generate`. Construct a
fresh sampler for each answer.

```jldoctest
julia> pick = structured_choice(["cat", "car"], ["ca", "t", "r", "<end>"], 4);

julia> [pick(Float32[0, 2, 1, 3]) for _ in 1:3]
3-element Vector{Int64}:
 1
 2
 4
```
"""
function structured_choice(choices::Vector{String}, vocab::Vector{String}, end_token::Int;
                           sampler=argmax_sampler, device=identity)

    # Each generation needs its own set of unfinished answer suffixes.
    remaining = copy(choices)

    # Accept only tokens that can extend at least one remaining answer.
    function choice_sampler(logits)

        # Once all matching suffixes are empty, emit the caller's stop token.
        if all(isempty, remaining)
            return end_token
        end

        # Compare decoded text on the CPU and exclude tokens that make no progress.
        scores = device(logits)
        allowed = falses(length(vocab))
        for (i, piece) in enumerate(vocab)
            allowed[i] = !isempty(piece) && any(s -> startswith(s, piece), remaining)
        end

        # Fail before sampling if every vocabulary entry would be masked out.
        any(allowed) || throw(ArgumentError("No vocabulary token matches the remaining choices."))
        scores[.!allowed] .= -Inf

        # chopprefix removes the selected text at a valid UTF-8 character boundary.
        token = sampler(scores)
        piece = vocab[token]
        remaining = [String(chopprefix(s, piece)) for s in remaining if startswith(s, piece)]
        return token
    end
    return choice_sampler
end
