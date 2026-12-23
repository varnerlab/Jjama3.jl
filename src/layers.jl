# A projection can be a dense layer or a dense layer with a low-rank update.
const AnyDense = Union{Dense, LoRADense}

"""
    FeedForward(dim::Int, ff_hidden_dim::Int)
    FeedForward(w1, w2, w3)

Build the gated feed-forward part of a transformer block. The first constructor
creates three bias-free dense layers. The second accepts three projections of
the same concrete type in gate, output and input order.

For input `x` with `dim` features on the first axis, `ff(x)` multiplies
`swish(w1(x))` and `w3(x)` elementwise in the `ff_hidden_dim` space. The
projection `w2` restores the original feature count. Each position and batch
item is processed independently.

```jldoctest
julia> ff = FeedForward(8, 24);

julia> size(ff(ones(Float32, 8, 5, 2)))
(8, 5, 2)
```
"""
struct FeedForward{W<:AnyDense}
    w1::W
    w2::W
    w3::W
end

Flux.@layer FeedForward

function FeedForward(dim::Int, ff_hidden_dim::Int)

    # Initialize the gate and input projections independently.
    gate = Dense(dim => ff_hidden_dim; bias=false)
    output = Dense(ff_hidden_dim => dim; bias=false)
    input = Dense(dim => ff_hidden_dim; bias=false)
    return FeedForward(gate, output, input)
end

function (ff::FeedForward)(x)

    # The gate weights each hidden feature before projection back to model width.
    gate = Flux.swish(ff.w1(x))
    return ff.w2(gate .* ff.w3(x))
end

"""
    RMSNorm(dim::Int; eps=1f-5)
    RMSNorm(weight, eps)

Normalize each feature vector by its root mean square and apply one learned
scale per feature. For each position and batch item, `layer(x)` divides
by `sqrt(m + eps)`, where `m` is the mean of the squared features. The result has the same shape as `x`.

Use a positive floating-point `eps` to keep the denominator nonzero. The
first form initializes `dim` scales to one in the type of `eps`. The second
uses the given vector and requires its element type to match `eps`.

```jldoctest
julia> RMSNorm(3)(zeros(Float32, 3)) == zeros(Float32, 3)
true
```
"""
struct RMSNorm{T<:AbstractFloat,W<:AbstractVector{T}}
    weight::W
    eps::T
end

Flux.@layer RMSNorm

# Start with unit gain on each feature.
RMSNorm(dim::Int; eps::T=1f-5) where T = RMSNorm(ones(T, dim), eps)

function (norm::RMSNorm)(x)

    # Reduce only the feature axis so tokens never share a normalization factor.
    rms = sqrt.(sum(abs2, x; dims=1) / size(x, 1) .+ norm.eps)
    return x .* (norm.weight ./ rms)
end

"""
    RoPE(dim::Int, end_pos::Int; theta=10000f0, use_scaled=true,
         scale_factor=8, start_pos=0)
    RoPE(cos, sin)

Precompute rotary position embeddings for one attention head of even width
`dim`. Positions start at `start_pos` and stop just before `end_pos`.
The floating-point base `theta` sets the frequencies. With `use_scaled=true`,
long wavelengths use frequencies divided by `scale_factor`, with a smooth
transition between wavelengths of 2,048 and 8,192 positions.

The second form accepts matching cosine and sine tables of shape
`(dim ÷ 2, positions, 1, 1)`. Use a one-based range such as `rope[1:3]`
to select the first three positions. Call the resulting object on queries
or keys shaped `(dim, positions, heads, batch)`. It pairs corresponding
features in the first and second halves, as in Hugging Face checkpoints.
The result has the input shape. See also [`unrope`](@ref).

```jldoctest
julia> rope = RoPE(8, 12; use_scaled=false);

julia> size(rope[1:3](ones(Float32, 8, 3, 2, 1)))
(8, 3, 2, 1)
```
"""
struct RoPE{A<:AbstractArray}
    cos::A
    sin::A
end

# Share the same fixed angles across heads and batch items.
Flux.@layer RoPE trainable=()
Base.getindex(rope::RoPE, i) = RoPE(rope.cos[:, i, :, :], rope.sin[:, i, :, :])

function apply_scaling!(freqs::AbstractVector; scale_factor=8)

    # The Llama scaling rule measures cycles in the original 8,192-token context.
    context_length = 8192
    low_cycles, high_cycles = 1, 4
    long_wave = context_length / low_cycles
    short_wave = context_length / high_cycles

    # Leave the shortest wavelengths unchanged to preserve local position differences.
    for (i, freq) in enumerate(freqs)

        # Convert the angular frequency to positions per cycle.
        wavelength = 2π / freq
        if wavelength > long_wave

            # Stretch the longest wavelengths by the full scale factor.
            freqs[i] = freq / scale_factor
        elseif wavelength > short_wave

            # Interpolate by the number of cycles that fit in the original context.
            cycles = context_length / wavelength
            blend = (cycles - low_cycles) / (high_cycles - low_cycles)
            freqs[i] = (1 - blend) * freq / scale_factor + blend * freq
        end
    end
    return freqs
end

function RoPE(dim::Int, end_pos::Int; theta::T=10000f0, use_scaled=true,
              scale_factor=8, start_pos=0) where T

    # Each pair of features shares one frequency.
    half = dim ÷ 2
    exponents = T.(0:2:dim-1)[1:half] ./ dim  # Even indices count from zero.
    freqs = 1f0 ./ (theta .^ exponents)

    # Apply the long-context correction only when the caller requests it.
    if use_scaled
        apply_scaling!(freqs; scale_factor)
    end

    # cis returns cosine and sine together for each position and frequency.
    rotations = cis.(T.(start_pos:end_pos-1) * freqs')
    shape = (half, end_pos - start_pos, 1, 1)  # Broadcast over heads and batch.
    cosines = reshape(permutedims(real(rotations), (2, 1)), shape)
    sines = reshape(permutedims(imag(rotations), (2, 1)), shape)
    return RoPE(cosines, sines)
end

function (rope::RoPE)(x)

    # Hugging Face pairs feature i with feature i + half in each head.
    half = size(x, 1) ÷ 2
    x1 = x[1:half, :, :, :]
    x2 = x[half+1:end, :, :, :]
    return vcat(
        x1 .* rope.cos .- x2 .* rope.sin,
        x2 .* rope.cos .+ x1 .* rope.sin,
    )
end

"""
    unrope(rope, x)

Undo a rotary embedding on a query or key array shaped
`(head_dim, positions, heads, batch)`. Pass the same [`RoPE`](@ref)
tables and position range used to rotate `x`. The inverse applies the
negative angles and returns a new array, subject to floating-point rounding.

```jldoctest
julia> rope = RoPE(4, 3); x = ones(Float32, 4, 3, 1, 1);

julia> unrope(rope, rope(x)) ≈ x
true
```
"""
function unrope(rope, x)

    # Negating the angle changes the sign of both sine terms.
    half = size(x, 1) ÷ 2
    x1 = x[1:half, :, :, :]
    x2 = x[half+1:end, :, :, :]
    return vcat(
        x1 .* rope.cos .+ x2 .* rope.sin,
        x2 .* rope.cos .- x1 .* rope.sin,
    )
end

"""
    Attention(dim::Int, n_heads::Int, n_kv_heads=n_heads; qkv_bias=false)
    attn(x, start_pos, rope=nothing, mask=false, sdpa_func=Jjama3.sdpa)

Build self-attention with `n_heads` query heads and `n_kv_heads` key/value
heads. Choose `dim` divisible by `n_heads` and `n_heads` divisible by
`n_kv_heads`. Set `qkv_bias=true` for biased query, key and value projections.
By default Flux optimizes only the query and value branches.

Pass `x` with shape `(dim, new_positions, batch)`. The returned array has
the same shape. With a configured [`KVCache`](@ref), `start_pos` counts
the previously stored positions. New keys and values are written after them.
Supply a [`RoPE`](@ref) slice for the new positions or `nothing` to skip rotation.

The default attention function requires an additive array mask even though
the positional placeholder defaults to `false`. Use the same element type as
`x`, with rows for keys and columns for queries. Zero allows attention and
`-Inf` excludes a key. A custom `sdpa_func` receives the projected queries,
keys, values, mask and head width.

```jldoctest
julia> attn = Attention(8, 2, 1); x = ones(Float32, 8, 3, 1);

julia> size(attn(x, 0, RoPE(4, 3), Jjama3.create_mask(x)))
(8, 3, 1)
```
"""
mutable struct Attention
    wq::AnyDense
    wk::AnyDense
    wv::AnyDense
    wo::AnyDense
    dim::Int
    n_heads::Int
    n_kv_heads::Int
    head_dim::Int
    cache::KVCache
end

Flux.@layer Attention trainable=(wq, wv)

function Attention(dim::Int, n_heads::Int, n_kv_heads=n_heads; qkv_bias=false)

    # Each key/value head serves a group of query heads.
    head_dim = dim ÷ n_heads
    query_width = n_heads * head_dim
    kv_width = n_kv_heads * head_dim
    return Attention(
        Dense(dim => query_width; bias=qkv_bias),
        Dense(dim => kv_width; bias=qkv_bias),
        Dense(dim => kv_width; bias=qkv_bias),
        Dense(query_width => dim; bias=false),
        dim, n_heads, n_kv_heads, head_dim,
        KVCache(Float32; n_kv_heads, head_dim),
    )
end

# Repeat positions before the reshape so consecutive query heads share one KV head.
repeat_kv(x::AbstractArray, n_rep::Int) = isone(n_rep) ? x : repeat(x, 1, n_rep, 1, 1)

function (attn::Attention)(x::AbstractArray{T}, start_pos::Integer, rope=nothing,
                           mask=false, sdpa_func=sdpa) where T

    # Split the projected feature axis into head width and head index.
    _, seqlen, batch = size(x)
    width = attn.head_dim
    q = reshape(attn.wq(x), width, attn.n_heads, seqlen, batch)
    k = reshape(attn.wk(x), width, attn.n_kv_heads, seqlen, batch)
    v = reshape(attn.wv(x), width, attn.n_kv_heads, seqlen, batch)

    # Rotary tables and caches both use position as the second axis.
    q = permutedims(q, (1, 3, 2, 4))
    k = permutedims(k, (1, 3, 2, 4))
    v = permutedims(v, (1, 3, 2, 4))

    # Rotate queries and keys at matching positions. Values stay in their original basis.
    if rope isa RoPE
        q, k = rope(q), rope(k)
    end

    # Cache each key and value once, before sharing them across query heads.
    k, v = update!(attn.cache, start_pos, k, v)
    copies = attn.n_heads ÷ attn.n_kv_heads
    k = repeat_kv(k, copies)
    v = repeat_kv(v, copies)

    # Each head in each batch item contributes one independent matrix product.
    groups = attn.n_heads * batch
    queries = reshape(q, width, :, groups)
    keys = reshape(k, width, :, groups)
    values = reshape(v, width, :, groups)
    output = sdpa_func(queries, keys, values, mask, width)

    # Reassemble the heads into one feature vector per query position.
    heads = reshape(output, width, seqlen, attn.n_heads, batch)
    features = permutedims(heads, (1, 3, 2, 4))
    return attn.wo(reshape(features, attn.n_heads * width, seqlen, batch))
end

"""
    TransformerBlock(dim::Int, n_heads::Int, n_kv_heads::Int=n_heads,
                     ff_hidden_dim=4 * dim; norm_eps=1f-5, qkv_bias=false)
    block(x, start_pos, rope, mask, sdpa_func)

Combine [`Attention`](@ref) and [`FeedForward`](@ref) with a residual
connection around each. Each branch first applies [`RMSNorm`](@ref) with
stabilizer `norm_eps`. The feed-forward branch has `ff_hidden_dim` hidden
features. Head counts and `qkv_bias` follow the attention constructor.

Input and output have shape `(dim, positions, batch)`. The block forwards
the cached position count, rotary tables, additive mask and attention
function to its attention layer. Only that branch is trainable by default.

```jldoctest
julia> block = TransformerBlock(8, 2); x = ones(Float32, 8, 3, 1);

julia> size(block(x, 0, RoPE(4, 3), Jjama3.create_mask(x), Jjama3.sdpa))
(8, 3, 1)
```
"""
struct TransformerBlock{A<:Attention,F<:FeedForward,AN<:RMSNorm,FN<:RMSNorm}
    attention::A
    feed_forward::F
    attention_norm::AN
    ffn_norm::FN
end

Flux.@layer TransformerBlock trainable=(attention,)

function TransformerBlock(dim::Int, n_heads::Int, n_kv_heads::Int=n_heads,
                          ff_hidden_dim=4 * dim; norm_eps=1f-5, qkv_bias=false)

    # Give each residual branch its own learned normalization weights.
    return TransformerBlock(
        Attention(dim, n_heads, n_kv_heads; qkv_bias),
        FeedForward(dim, ff_hidden_dim),
        RMSNorm(dim; eps=norm_eps),
        RMSNorm(dim; eps=norm_eps),
    )
end

function (block::TransformerBlock)(x, start_pos, rope, mask, sdpa)

    # The second residual includes the result of attention at this position.
    h = x + block.attention(block.attention_norm(x), start_pos, rope, mask, sdpa)
    return h + block.feed_forward(block.ffn_norm(h))
end

"""
    Transformer(vocab_size, dim, n_layers, n_heads, n_kv_heads, max_seq_len,
                ff_hidden_dim; norm_eps=1f-5, qkv_bias=false,
                rope_theta=500000f0, use_scaled_rope=false, scale_factor=8)
    model(tokens; clear_cache=false, checkpoint_func=Jjama3.wrap, sdpa_func=Jjama3.sdpa)

Initialize a decoder with `n_layers` blocks of type [`TransformerBlock`](@ref).
Use integer dimensions. Each token has `dim` features and each feed-forward
branch expands to `ff_hidden_dim` features. Choose an even head width
`dim ÷ n_heads` with no remainder and a key/value head count that divides
`n_heads`. By default Flux trains the query and value projections.

`norm_eps` sets the normalization stabilizer. `qkv_bias` enables biases
in the query, key and value projections. The [`RoPE`](@ref) tables cover
`2 * max_seq_len` positions. Use the same floating-point type for
`rope_theta` and `norm_eps`. Set `use_scaled_rope=true` to apply
`scale_factor` to the long wavelengths.

Call the model with an `Int` matrix of shape `(positions, batch)` and IDs
in `1:vocab_size`. It returns raw logits shaped `(vocab_size, positions, batch)`
and advances `model.pos` by the number of input positions. Use
`clear_cache=true` for independent batches. This resets the position and
disables storage. [`generate`](@ref) allocates caches for decoding.

`checkpoint_func` controls how each block is called. Its default runs the
block directly. For training, `Flux.Zygote.checkpointed` recomputes block
activations during the backward pass. `sdpa_func` selects the scaled
dot-product attention function.
Use [`forward_loss`](@ref) to score targets or train on a batch.

```jldoctest
julia> model = Transformer(20, 8, 1, 2, 1, 16, 24);

julia> size(model([1 2; 3 4; 5 6]; clear_cache=true))
(20, 3, 2)
```
"""
mutable struct Transformer{E<:Flux.Embedding,B<:Tuple{Vararg{TransformerBlock}},
                           N<:RMSNorm,O<:Dense,R<:RoPE}
    tok_embeddings::E
    layers::B
    norm::N
    output::O
    rope::R
    pos::Int
end

Flux.@layer Transformer trainable=(layers,)

function Transformer(
    vocab_size::Int, dim::Int, n_layers::Int, n_heads::Int,
    n_kv_heads::Int, max_seq_len::Int, ff_hidden_dim::Int;
    norm_eps::T=1f-5, qkv_bias=false, rope_theta::T=500000f0,
    use_scaled_rope=false, scale_factor=8,
) where T

    # Initialize each block separately so layers never share random weights.
    tok_embeddings = Flux.Embedding(vocab_size => dim)
    layers = Tuple(
        TransformerBlock(dim, n_heads, n_kv_heads, ff_hidden_dim; norm_eps, qkv_bias)
        for _ in 1:n_layers
    )
    norm = RMSNorm(dim; eps=norm_eps)
    output = Dense(dim => vocab_size; bias=false)

    # The whole stack shares one rotation table and starts with no processed tokens.
    rope = RoPE(dim ÷ n_heads, 2 * max_seq_len;
                theta=rope_theta, use_scaled=use_scaled_rope, scale_factor)
    return Transformer(tok_embeddings, layers, norm, output, rope, 0)
end

function clear_cache!(model::Transformer)

    # Reset both the rotary position and the per-layer storage.
    model.pos = 0
    for layer in model.layers
        clear!(layer.attention.cache)
    end
end

function config_cache!(model::Transformer, seq_length)

    # Reserve the same number of positions in every layer.
    for layer in model.layers
        config!(layer.attention.cache; seq_length)
    end
end

function extend_cache!(model::Transformer, additional_positions)

    # Early stopping can leave enough unused capacity for a short continuation.
    capacity = model.pos + additional_positions

    # Keep the capacity of each layer large enough for the full continuation.
    for layer in model.layers

        # Never shrink the buffer while copying an existing prefix.
        cache = layer.attention.cache
        if capacity > seq_length(cache)
            extend!(cache, capacity)
        end
    end
end

"""
    rerope_cache!(model, newstart, rope_theta; range=1:model.pos)

Change the rotary positions of cached keys in every layer and return
`nothing`. Supply a nonempty, contiguous, one-based `range` of populated
cache slots. The first selected key receives zero-based position `newstart`.

The inverse uses `model.rope[range]`, so the keys must still have their
original rotations. Replacement angles use a new [`RoPE`](@ref) table with
base `rope_theta` and its default scaling. The temporary table is built
on the CPU. Use this operation with CPU caches.

Values, slot indices, `model.pos` and the model's own table stay unchanged.
For example, `rerope_cache!(model, 0, 500000f0; range=5:8)` assigns positions
zero through three to the keys stored in slots five through eight.
"""
function rerope_cache!(model, newstart, rope_theta; range=1:model.pos)

    # The new table starts at a zero-based position and excludes the end position.
    width = first(model.layers).attention.head_dim
    oldrope = model.rope[range]
    stop = newstart + last(range) - first(range) + 1  # Include both endpoints.
    newrope = RoPE(width, stop; theta=rope_theta, start_pos=newstart)

    # Remove the original rotation before applying the new angles to the same slots.
    for layer in model.layers
        keys = layer.attention.cache.cache_k
        original = unrope(oldrope, keys[:, range, :, :])
        keys[:, range, :, :] .= newrope(original)
    end
end

"""
    scrape_cache(model::Transformer)

Copy the first `model.pos` keys and values from each layer into a named
tuple `(k, v)`. Each field is a vector in layer order. Each array has shape
`(head_dim, model.pos, n_kv_heads, batch_size)` and stays on its original
device. The copies are independent of later model updates.

Call this after a cached pass. A training pass may advance `model.pos`
without storing keys. To cache just a prompt, set `max_new_tokens=0` in
[`generate`](@ref). See [`append_cache!`](@ref) to restore the copy.

```jldoctest
julia> model = Transformer(20, 8, 1, 2, 1, 16, 24);

julia> generate(model, [2, 3]; max_new_tokens=0);

julia> size(scrape_cache(model).k[1])
(4, 2, 1, 1)
```
"""
function scrape_cache(model::Transformer)

    # Array slicing copies only populated slots, leaving unused capacity behind.
    slots = 1:model.pos
    keys = [layer.attention.cache.cache_k[:, slots, :, :] for layer in model.layers]
    values = [layer.attention.cache.cache_v[:, slots, :, :] for layer in model.layers]
    return (k=keys, v=values)
end

"""
    append_cache!(model, cache)

Copy a snapshot from [`scrape_cache`](@ref) after the current prefix in
each layer. Grow storage if necessary, advance `model.pos` by the snapshot
length and return the new position count.

Use matching model weights, layer order, head sizes, batch size and device.
Keys retain their rotation angles, so their positions must agree with the
destination. This operation does not recompute attention for a changed prefix.

```jldoctest
julia> model = Transformer(20, 8, 1, 2, 1, 16, 24);

julia> generate(model, [2, 3]; max_new_tokens=0);

julia> snapshot = scrape_cache(model); Jjama3.clear_cache!(model);

julia> append_cache!(model, snapshot)
2
```
"""
function append_cache!(model, cache)

    # Reserve room for the snapshot beyond the current prefix.
    count = size(first(cache.k), 2)
    stop = model.pos + count
    extend_cache!(model, count)

    # Each snapshot has one pair of arrays per layer in model order.
    slots = (model.pos + 1):stop  # Start after the existing prefix.
    for (i, layer) in enumerate(model.layers)
        layer.attention.cache.cache_k[:, slots, :, :] .= cache.k[i]
        layer.attention.cache.cache_v[:, slots, :, :] .= cache.v[i]
    end
    model.pos = stop
    return stop
end
