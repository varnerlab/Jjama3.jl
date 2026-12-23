# Scaled dot-product attention uses (features, positions, heads × batch).
# Score matrices have one row per key and one column per query.
function sdpa(xq::AbstractArray{T}, xk::AbstractArray{T}, xv::AbstractArray{T},
              mask::AbstractArray{T}, head_dim::Int) where T

    # Normalize over the keys available to each query.
    scores = batched_mul(batched_transpose(xk), xq) / sqrt(T(head_dim))
    weights = softmax(scores .+ mask; dims=1)
    return batched_mul(xv, weights)
end

function sdpa_norrule(xq::AbstractArray{T}, xk::AbstractArray{T}, xv::AbstractArray{T},
                      mask::AbstractArray{T}, head_dim::Int) where T

    # Keep the primitive operations visible to Zygote as a reference for the custom rules.
    scores = batched_mul(batched_transpose(xk), xq) / sqrt(T(head_dim))
    weights = softmax(scores .+ mask; dims=1)
    return batched_mul(xv, weights)
end

function ChainRulesCore.rrule(::typeof(sdpa), xq::AbstractArray{T}, xk::AbstractArray{T},
                              xv::AbstractArray{T}, mask::AbstractArray{T}, head_dim::Int) where T

    # Save the attention probabilities for reuse during the backward pass.
    scale = sqrt(T(head_dim))
    scores = batched_mul(batched_transpose(xk), xq)
    weights = softmax(scores ./ scale .+ mask; dims=1)
    output = batched_mul(xv, weights)

    # Differentiate the weighted sum, then the scaled and masked softmax.
    function sdpa_pullback(doutput)

        # Each value contributes to every query that attended to its key.
        dv = batched_mul(doutput, batched_transpose(weights))
        dweights = batched_mul(batched_transpose(xv), doutput)

        # Subtract each column's weighted mean before undoing the score scaling.
        weighted_mean = sum(weights .* dweights; dims=1)
        dscores = (weights .* (dweights .- weighted_mean)) ./ scale
        dq = batched_mul(xk, dscores)
        dk = batched_mul(xq, batched_transpose(dscores))
        return NoTangent(), dq, dk, dv, NoTangent(), NoTangent()
    end
    return output, sdpa_pullback
end

function keychunked_sdpa(xq::AbstractArray{T,3}, xk::AbstractArray{T,3},
                         xv::AbstractArray{T,3}, mask::AbstractArray{T},
                         head_dim::Int; k_chunk_size::Int=128) where {T<:Real}

    # Track a running maximum, softmax denominator and weighted value for each query.
    k_len = size(xk, 2)
    q_len = size(xq, 2)
    groups = size(xq, 3)
    scale = one(T) / sqrt(T(head_dim))
    partial_max = fill!(similar(xq, 1, q_len, groups), -Inf)
    partial_expw = fill!(similar(xq, 1, q_len, groups), zero(T))
    partial_vals = fill!(similar(xq, head_dim, q_len, groups), zero(T))

    # Reuse the same work arrays even when the last chunk has fewer keys.
    attn = fill!(similar(xq, k_chunk_size, q_len, groups), zero(T))
    local_max = fill!(similar(xq, 1, q_len, groups), zero(T))
    new_max = similar(local_max)
    w_old = similar(local_max)
    w_new = similar(local_max)
    chunk_sum = similar(local_max)
    valpart = fill!(similar(xq, head_dim, q_len, groups), zero(T))

    # Process one key range at a time, keeping all queries in each product.
    for start in 1:k_chunk_size:k_len

        # Match the value and score slices to the number of keys in this chunk.
        keys = start:min(start + k_chunk_size - 1, k_len)  # Inclusive final key.
        k = view(xk, :, keys, :)
        v = view(xv, :, keys, :)
        scores = view(attn, 1:length(keys), :, :)

        # During single-token decoding a 1 × 1 mask broadcasts across all keys.
        chunk_mask = length(mask) > 1 ? view(mask, keys, :, :) : mask
        batched_mul!(scores, batched_transpose(k), xq, scale, 0)
        scores .+= chunk_mask

        # Express old and new exponential sums relative to the larger maximum.
        local_max .= maximum(scores; dims=1)
        @. new_max = max(partial_max, local_max)
        @. w_old = exp(partial_max - new_max)
        @. w_new = exp(local_max - new_max)
        @. scores = exp(scores - local_max)

        # Rescale the accumulated numerator and denominator before adding this chunk.
        partial_vals .*= w_old
        partial_expw .*= w_old
        chunk_sum .= sum(scores; dims=1) .* w_new
        partial_expw .+= chunk_sum
        batched_mul!(valpart, v, scores)
        valpart .*= w_new
        partial_vals .+= valpart
        partial_max .= new_max
    end

    # Normalize only after all key ranges have contributed.
    return partial_vals ./ partial_expw
end

function chunk_weights!(weights, scores, xq, xk, mask, positions, scale)

    # A query chunk still attends to every key. Match its mask columns to the query range.
    queries = view(xq, :, positions, :)
    batched_mul!(scores, batched_transpose(xk), queries, 1 / scale)
    weights .= softmax(scores .+ view(mask, :, positions); dims=1)
    return weights
end

function querychunked_sdpa(xq::AbstractArray{T,3}, xk::AbstractArray{T,3},
                           xv::AbstractArray{T,3}, mask::AbstractArray{T},
                           head_dim::Int; q_chunk_size::Int=128) where {T<:Real}

    # Bound the score storage by the number of queries in a single chunk.
    q_len = size(xq, 2)
    width = min(q_chunk_size, q_len)
    scale = sqrt(T(head_dim))
    output = similar(xq)
    scores = similar(xq, size(xv, 2), width, size(xq, 3))
    weights = similar(scores)

    # Each chunk writes a disjoint set of output columns.
    for start in 1:q_chunk_size:q_len

        # Only the leading columns of the workspace are valid for a short final chunk.
        positions = start:min(start + width - 1, q_len)
        columns = 1:length(positions)
        probs = view(weights, :, columns, :)
        chunk_weights!(probs, view(scores, :, columns, :), xq, xk, mask, positions, scale)
        batched_mul!(view(output, :, positions, :), xv, probs)
    end
    return output
end

function ChainRulesCore.rrule(::typeof(querychunked_sdpa), xq::AbstractArray{T},
                              xk::AbstractArray{T}, xv::AbstractArray{T},
                              mask::AbstractArray{T}, head_dim::Int; q_chunk_size=128) where T

    # Recompute attention probabilities in the pullback to avoid storing the full matrix.
    output = querychunked_sdpa(xq, xk, xv, mask, head_dim; q_chunk_size)

    # Accumulate key and value derivatives across all query chunks.
    function sdpa_pullback(doutput)

        # Every query column is written once. Keys and values start with zero contributions.
        q_len = size(xq, 2)
        width = min(q_chunk_size, q_len)
        scale = sqrt(T(head_dim))
        dq = similar(xq)
        dk = fill!(similar(xk), 0)
        dv = fill!(similar(xv), 0)

        # The four work arrays all have axes (keys, queries in chunk, heads × batch).
        weights = similar(xq, size(xv, 2), width, size(xq, 3))
        dweights = similar(weights)
        dscores = similar(weights)
        scores = similar(weights)

        # Reuse the forward pass's mask and range for each chunk.
        for start in 1:q_chunk_size:q_len

            # Distinguish absolute sequence positions from local workspace columns.
            positions = start:min(start + width - 1, q_len)
            columns = 1:length(positions)
            dy = view(doutput, :, positions, :)
            probs = view(weights, :, columns, :)
            dp = view(dweights, :, columns, :)
            ds = view(dscores, :, columns, :)
            chunk_weights!(probs, view(scores, :, columns, :), xq, xk, mask, positions, scale)

            # A final multiplier of one adds the new value derivative to previous chunks.
            batched_mul!(dv, dy, batched_transpose(probs), one(T), one(T))
            batched_mul!(dp, batched_transpose(xv), dy)

            # Apply the softmax derivative over keys independently for each query.
            weighted_mean = sum(probs .* dp; dims=1)
            ds .= (probs .* (dp .- weighted_mean)) ./ scale
            batched_mul!(dk, view(xq, :, positions, :), batched_transpose(ds), one(T), one(T))
            batched_mul!(view(dq, :, positions, :), xk, ds)
        end
        return NoTangent(), dq, dk, dv, NoTangent(), NoTangent()
    end
    return output, sdpa_pullback
end
