function create_mask(h::AbstractArray{T}; precached_size=0) where T<:AbstractFloat

    # The mask depends on positions and array type, never on activation values.
    return ChainRulesCore.ignore_derivatives() do

        # Rows index keys. A row below the diagonal is in the query's future.
        seqlen = size(h, 2)
        mask = fill!(similar(h, seqlen, seqlen), T(-Inf))
        mask = tril(mask, -1)  # Keep the negative infinities strictly below the diagonal.

        # Every new query may attend to every cached position.
        if precached_size > 0
            prefix = fill!(similar(h, precached_size, seqlen), zero(T))
            mask = vcat(prefix, mask)
        end
        return mask
    end
end

# Use the sum of the target weights as the denominator, excluding zero-weight positions.
masked_agg(ce, mask) = sum(ce .* mask) / sum(mask)

function eager_update!(state, model, update!)

    # Apply the layer's gradient immediately so the caller need not retain it.
    function update_hook(dmodel)
        update!(state, model, dmodel)
        return nothing
    end
    return Flux.Zygote.hook(update_hook, model)
end

# The default checkpoint function simply evaluates the supplied callable.
wrap(model, xs...) = model(xs...)

function (model::Transformer)(tokens::AbstractArray{Int}, opt_state;
                              clear_cache=false, checkpoint_func=wrap, sdpa_func=sdpa)

    # Reset generation state outside the derivative calculation for independent batches.
    if clear_cache
        ChainRulesCore.ignore_derivatives() do
            clear_cache!(model)
        end
    end

    # Position one in the table represents the first token after a reset.
    n_tokens = size(tokens, 1)
    h = model.tok_embeddings(tokens)  # Features × positions × batch.
    rope = model.rope[(model.pos + 1):(model.pos + n_tokens)]

    # A single new token can see every key, so a 1 × 1 zero mask broadcasts.
    prefix = n_tokens == 1 ? 0 : model.pos
    mask = create_mask(h; precached_size=prefix)

    # All layers use the same positions. An optimizer state requests updates on the reverse pass.
    for (i, layer) in enumerate(model.layers)

        # Attach the update to this layer before handing it to the checkpoint function.
        if opt_state !== nothing
            layer = eager_update!(opt_state.layers[i], layer, Flux.Optimisers.update!)
        end
        h = checkpoint_func(wrap, layer, h, model.pos, rope, mask, sdpa_func)
    end

    # Compute one vocabulary score vector per token before advancing the shared position.
    logits = model.output(model.norm(h))
    model.pos += n_tokens
    return logits
end

# Ordinary calls leave the optimizer update to the training loop.
function (model::Transformer)(tokens::AbstractArray{Int};
                              clear_cache=false, checkpoint_func=wrap, sdpa_func=sdpa)
    return model(tokens, nothing; clear_cache, checkpoint_func, sdpa_func)
end

"""
    loss(logits, targets::AbstractArray; loss_mask=nothing)

Return mean cross-entropy in natural log units from raw vocabulary scores.
For logits shaped `(vocab_size, positions, batch)`, provide integer targets
shaped `(positions, batch)` with IDs in `1:vocab_size`. Each target is the
correct class for the score vector at the same position.

By default every target contributes equally. To weight targets, pass
`loss_mask` with shape `(1, positions, batch)` and positive total weight.
The result is the weighted sum of token losses divided by the sum of the
weights. Use zero weight for padding or prompt tokens. Even masked targets
must be valid IDs because they are encoded before weighting.

```jldoctest
julia> scores = zeros(Float32, 4, 2, 1); targets = reshape([2, 3], 2, 1);

julia> loss(scores, targets; loss_mask=reshape([0f0, 1f0], 1, 2, 1)) ≈ log(4f0)
true
```
"""
function loss(logits, targets::AbstractArray; loss_mask=nothing)

    # Align one-hot labels with the vocabulary axis of the raw scores.
    labels = Flux.onehotbatch(targets, 1:size(logits, 1))

    # Use Flux’s ordinary mean when all targets count equally.
    if loss_mask === nothing
        return Flux.logitcrossentropy(logits, labels)
    end

    # Apply target weights after reducing the vocabulary axis.
    return Flux.logitcrossentropy(logits, labels; agg=ce -> masked_agg(ce, loss_mask))
end

"""
    forward_inference(model, args...)

Call `model(args...)` and return its result. This compatibility entry point
forwards positional arguments only. For a [`Transformer`](@ref), supply
an `Int` matrix of one-based token IDs shaped `(positions, batch)`. The
result contains raw logits shaped `(vocab_size, positions, batch)`.

The call advances `model.pos` and writes to any configured caches. Call
`model(tokens; clear_cache=true)` directly for an independent sequence.
Use [`generate`](@ref) to sample new tokens.

```jldoctest
julia> model = Transformer(20, 8, 1, 2, 1, 16, 24);

julia> size(forward_inference(model, reshape([1, 3], 2, 1)))
(20, 2, 1)
```
"""
forward_inference(model, args...) = model(args...)

"""
    forward_loss(model::Transformer, inputs, targets; clear_cache=true, loss_mask=nothing)

Run the model and return the scalar [`loss`](@ref) for a batch. Use equally
sized `Int` matrices with positions in rows and examples in columns. For
next-token training, shift the targets one position ahead of the inputs.
The function does no shifting or padding. Keep the model and arrays on
the same device.

By default the call clears cached keys and values and starts at position
zero. It leaves `model.pos` equal to the input length. Use `clear_cache=false`
only when continuing a prefix with enough cache capacity. To score only
selected targets, give `loss_mask` shape `(1, positions, batch)` with
positive total weight. These weights affect only the loss.

```jldoctest
julia> model = Transformer(20, 8, 1, 2, 1, 16, 24);

julia> ids = [1 2; 3 4; 5 6];

julia> isfinite(forward_loss(model, ids[1:end-1, :], ids[2:end, :]))
true
```
"""
function forward_loss(model::Transformer, inputs::AbstractArray, targets::AbstractArray;
                      clear_cache=true, loss_mask=nothing)

    # Keep model state management separate from the target weighting rule.
    logits = model(inputs; clear_cache)
    return loss(logits, targets; loss_mask)
end
