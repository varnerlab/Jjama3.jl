# Attach help to the original LogitSamplers functions so imports keep the same identity.
@doc """
    argmax_sampler(logits; device=identity)
    argmax_sampler(; device=identity)

Select a one-based index with the highest score in a floating-point vocabulary
vector. Tied maxima can be sampled at random. The keyword-only form returns
a function suitable for [`generate`](@ref), which uses this sampler by default.

`device` transforms the logits before sampling. For example, use `Flux.cpu`
to sample a GPU model's output on the CPU. This function comes from LogitSamplers.

```jldoctest
julia> argmax_sampler(Float32[0, 4, 1])
2
```
""" argmax_sampler

@doc """
    top_pk_sampler(logits; p=0.5f0, k=5, device=identity)
    top_pk_sampler(; p=0.5f0, k=5, device=identity)

Sample a one-based token ID from a floating-point logit vector. LogitSamplers
orders tokens by decreasing probability and keeps the shortest prefix reaching
cumulative probability `p`, subject to the top-`k` cutoff. Ties at the cutoff
are included. Sampling uses the relative probabilities of the remaining tokens.

Choose `0 < p ≤ 1`. Use `k` between one and the vocabulary size or `nothing`
to disable the rank cutoff. Set `p=1` to use only the rank cutoff.
`device` converts the logits before filtering. Omit `logits` to build a
sampler for [`generate`](@ref).

```jldoctest
julia> sample_token = top_pk_sampler(; p=1f0, k=1);

julia> sample_token(Float32[0, 4, 1])
2
```
""" top_pk_sampler

@doc """
    min_p_sampler(logits; pbase=0.5f0, device=identity)
    min_p_sampler(; pbase=0.5f0, device=identity)

Draw a one-based token ID after discarding probabilities below `pbase` times
the largest token probability. For example, if the maximum probability is
0.6 and `pbase=0.5`, tokens with probability at least 0.3 remain eligible.
LogitSamplers samples among them in proportion to their probabilities.

Use a floating-point logit vector and a fraction `0 ≤ pbase ≤ 1`. The
`device` function converts the logits before filtering. Omit `logits` to
build a sampler for [`generate`](@ref).

```jldoctest
julia> min_p_sampler(Float32[0, 4, 1]; pbase=1f0)
2
```
""" min_p_sampler

@doc """
    top_nσ_sampler(logits; temperature=1f0, n=1f0, device=identity)
    top_nσ_sampler(; temperature=1f0, n=1f0, device=identity)

Draw a one-based token ID from logits within `n` sample standard deviations
of the maximum. Supply at least two finite floating-point scores, a
nonnegative `n` and a positive `temperature`. LogitSamplers divides scores
by the temperature before filtering. A higher temperature makes sampling
more uniform among the same eligible tokens.

`device` converts the logits before scaling. Omit `logits` to return a
sampler for [`generate`](@ref).

```jldoctest
julia> top_nσ_sampler(Float32[0, 4, 1]; n=0f0)
2
```
""" top_nσ_sampler

"""
    generate(model::Transformer, initial_tokens; max_new_tokens=100,
             sampler=argmax_sampler, tokenizer_for_printing=nothing,
             end_token=128010, clear_cache=true, pos_offset=0,
             device=identity, sdpa_func=Jjama3.sdpa)

Generate one sequence from a nonempty CPU vector of one-based `Int` token IDs.
Return the prompt supplied to this call followed by up to `max_new_tokens`
new IDs, including `end_token` if sampled. The input vector is unchanged.
Choose the stop ID for your tokenizer. If the ID is outside the vocabulary,
generation continues until the token budget runs out.

- `sampler` receives the last position's logit vector and returns one ID.
  The default chooses a maximum. Pass a configured sampler such as
  `top_pk_sampler(; p=0.9f0, k=5)` to sample from several candidates.
- `tokenizer_for_printing` prints each new token as it is sampled, including
  special tokens. Leave it at `nothing` for silent generation.
- `device` moves each input matrix to the model's device. For a GPU model
  use `Flux.gpu` or a matching array constructor. `sdpa_func` selects the
  attention implementation.
- `clear_cache=true` resets the position and reserves storage for this call.
  Use `false` to continue an existing cached prefix. Only pass new input IDs.
  The accepted `pos_offset` keyword is unused.

The cache includes only tokens already evaluated by the model. The last
sampled token has not been evaluated yet. To continue, supply it as the
first new input. A zero budget caches the entire prompt without sampling.
Keep the total processed length within the model's rotary table.

```jldoctest
julia> model = Transformer(8, 8, 1, 2, 1, 16, 24);

julia> generate(model, [2, 3]; sampler=logits -> 7, end_token=7)
3-element Vector{Int64}:
 2
 3
 7
```
"""
function generate(
    model::Transformer{T}, initial_tokens::AbstractArray{<:Integer};
    max_new_tokens=100, sampler::Function=argmax_sampler,
    tokenizer_for_printing=nothing, end_token=128010,
    clear_cache=true, pos_offset=0, device=identity, sdpa_func=sdpa,
) where T

    # Size the returned sequence independently of any prefix already in the cache.
    tokens = vcat(initial_tokens, similar(initial_tokens, max_new_tokens))

    # Choose whether to reuse a previously evaluated prefix.
    if clear_cache

        # Start a new sequence at rotary position zero.
        clear_cache!(model)
        config_cache!(model, length(tokens))
    else

        # Retain previously evaluated tokens when extending the same sequence.
        extend_cache!(model, length(tokens))
    end

    # Process the prompt in one batch, even when the caller only wants to fill the cache.
    inputs = device(reshape(initial_tokens, :, 1))
    logits = model(inputs; sdpa_func)

    # Output indices start after this prompt, independent of the model's absolute position.
    for i in (length(initial_tokens) + 1):length(tokens)

        # The last query in the only batch item predicts the next token.
        tokens[i] = sampler(logits[:, end, 1])

        # Decode only the new token for streaming output.
        if tokenizer_for_printing !== nothing
            print(decode(tokenizer_for_printing, [tokens[i]]; skip_special_tokens=false))
        end

        # Include the stop token without evaluating it as a new input.
        if tokens[i] == end_token
            return tokens[1:i]
        end

        # Only the token just sampled is missing from the key/value caches.
        if i < length(tokens)
            inputs = device(reshape([tokens[i]], :, 1))
            logits = model(inputs; sdpa_func)
        end
    end
    return tokens
end
