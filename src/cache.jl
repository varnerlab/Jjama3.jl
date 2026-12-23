"""
    KVCache(T; head_dim, seq_length=0, n_kv_heads, batch_size=1)
    KVCache(cache_k, cache_v)

Store the keys and values for one attention layer. Both arrays have shape
`(head_dim, seq_length, n_kv_heads, batch_size)`. The second axis gives the
allocated capacity. During cached decoding, `model.pos` counts the slots used.

The first form allocates zero-filled CPU arrays of element type `T`. With
`seq_length=0`, attention passes new keys and values through without storing
them. The second form uses the supplied four-dimensional arrays directly.
Give both arrays the same shape and concrete type.

Attention writes keys and values in place. When rotary embeddings are
enabled, only the keys are rotated before storage. Use `copy(cache)` for
independent buffers. Flux excludes these buffers from optimization.

```jldoctest
julia> cache = KVCache(Float32; head_dim=8, seq_length=12, n_kv_heads=2);

julia> size(cache.cache_k)
(8, 12, 2, 1)
```
"""
mutable struct KVCache{T,A<:AbstractArray{T,4}}
    cache_k::A
    cache_v::A
end

# Keep generation state out of the optimizer and copy both buffers when branching.
Flux.@layer KVCache trainable=()
Base.copy(cache::KVCache) = KVCache(copy(cache.cache_k), copy(cache.cache_v))

# Read the dimensions from storage so resizing cannot leave stale metadata.
head_dim(cache::KVCache) = size(cache.cache_k, 1)
seq_length(cache::KVCache) = size(cache.cache_k, 2)
n_kv_heads(cache::KVCache) = size(cache.cache_k, 3)
batch_size(cache::KVCache) = size(cache.cache_k, 4)

function KVCache(T; head_dim, seq_length=0, n_kv_heads, batch_size=1)

    # Give keys and values independent storage with identical axes.
    dims = (head_dim, seq_length, n_kv_heads, batch_size)
    return KVCache(zeros(T, dims), zeros(T, dims))
end

function config!(cache::KVCache; seq_length=seq_length(cache), batch_size=batch_size(cache))

    # Allocate replacement buffers on the same device as the original arrays.
    dims = (head_dim(cache), seq_length, n_kv_heads(cache), batch_size)
    cache.cache_k = fill!(similar(cache.cache_k, dims), 0)
    cache.cache_v = fill!(similar(cache.cache_v, dims), 0)
end

function extend!(cache::KVCache, new_total_length::Int)

    # Keep the old arrays alive while config! replaces the two fields.
    keys, values = cache.cache_k, cache.cache_v
    prefix = 1:seq_length(cache)
    config!(cache; seq_length=new_total_length)

    # Preserve all previously allocated positions at their original indices.
    cache.cache_k[:, prefix, :, :] .= keys
    cache.cache_v[:, prefix, :, :] .= values
end

# A zero capacity disables writes during a full training pass.
clear!(cache::KVCache) = config!(cache; seq_length=0)

function update!(cache::KVCache, start_pos::Int, xk::AbstractArray, xv::AbstractArray)

    # Training needs only the keys and values of the current input.
    if iszero(seq_length(cache))
        return xk, xv
    end

    # The number of cached tokens is also the offset of the first new token.
    stop = start_pos + size(xk, 2)
    positions = (start_pos + 1):stop  # Julia arrays start at one.
    cache.cache_k[:, positions, :, :] .= xk
    cache.cache_v[:, positions, :, :] .= xv

    # Exclude the unused capacity from the attention calculation.
    return cache.cache_k[:, 1:stop, :, :], cache.cache_v[:, 1:stop, :, :]
end
