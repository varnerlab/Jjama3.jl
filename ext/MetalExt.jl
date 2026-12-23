module MetalExt

# Specialize the attention rules and batched products for device arrays.
using Metal  # MtlArray storage and Metal Performance Shaders
using NNlib  # Batched multiplication and transpose
import Jjama3
import ChainRulesCore: rrule, unthunk, AbstractZero, NoTangent, ZeroTangent

function metal_attention_rule(f, q::MtlArray{T,3}, k, v, mask, head_dim; kwargs...) where T

    # Select the generic attention rule explicitly to avoid dispatching back to this extension.
    signature = Tuple{typeof(f), AbstractArray{T}, AbstractArray{T},
                      AbstractArray{T}, AbstractArray{T}, Int}
    output, back = invoke(rrule, signature, f, q, k, v, mask, head_dim; kwargs...)

    # Evaluate Zygote's deferred derivative once before matrix products or chunk views.
    function metal_pullback(doutput)

        # Resolve a deferred derivative on the device before inspecting its type.
        dy = unthunk(doutput)

        # Only the query, key and value have gradients. Skip all products for zero input.
        if dy isa AbstractZero
            return NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent(), NoTangent(), NoTangent()
        end
        return back(dy)
    end
    return output, metal_pullback
end

# Restrict the standard attention rule to Metal query, key and value tensors.
function rrule(f::typeof(Jjama3.sdpa), q::MtlArray{T,3}, k::MtlArray{T,3},
               v::MtlArray{T,3}, mask::AbstractArray{T}, head_dim::Int) where T
    return metal_attention_rule(f, q, k, v, mask, head_dim)
end

# Preserve the caller's query chunk size in the chunked attention rule.
function rrule(f::typeof(Jjama3.querychunked_sdpa), q::MtlArray{T,3}, k::MtlArray{T,3},
               v::MtlArray{T,3}, mask::AbstractArray{T}, head_dim::Int; kwargs...) where T
    return metal_attention_rule(f, q, k, v, mask, head_dim; kwargs...)
end

function NNlib.batched_mul(a::MtlArray, b::MtlArray)

    # MPS takes a single batch axis. Flatten all axes after the matrix dimensions.
    rows, cols = size(a, 1), size(b, 2)
    left = reshape(a, rows, size(a, 2), :)
    right = reshape(b, size(b, 1), cols, :)

    # Restore the original head and batch axes after the device product.
    result = Metal.zeros(rows, cols, size(left, 3))
    Metal.MPS.matmul!(result, left, right)
    return reshape(result, rows, cols, size(a)[3:end]...)
end

# Materialize the permutation so subsequent products receive Metal buffers.
function NNlib.PermutedDimsArray(a::MtlArray, perm)
    return permutedims(a, perm)
end

function NNlib.batched_transpose(a::MtlArray)

    # Swap matrix axes without reordering the independent products.
    return permutedims(a, (2, 1, 3:ndims(a)...))
end

end
