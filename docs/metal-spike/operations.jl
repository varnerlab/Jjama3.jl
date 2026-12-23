# Check the actual Jjama3 functions with nonsymmetric inputs and upstream derivatives.
using NNlib, Test             # Batched operations and assertions
using LowRankLayers           # Adapters with nonzero factors
using ChainRulesCore          # Explicit pullbacks, deferred and zero derivatives
include("models.jl")

# Verify that the Metal extension is active before allocating the test inputs.
Random.seed!(1234)
@assert Metal.functional()
@assert Base.get_extension(Jjama3, :MetalExt) !== nothing
Metal.allowscalar(false)

function check_op(label, f, args...; reference=f)

    # A random linear objective avoids the constant derivative of sum(softmax(x)).
    @testset "$label" begin
        actual = Flux.gpu.(args)
        cpu_out = reference(args...)
        gpu_out = f(actual...)
        @test gpu_out isa MtlArray
        @test Array(gpu_out) ≈ cpu_out rtol=1f-3

        # Supply the same upstream derivative on both devices.
        seed = randn(Float32, size(cpu_out))
        gpu_seed = MtlArray(seed)
        cpu_grad = Flux.gradient((xs...) -> sum(seed .* reference(xs...)), args...)
        gpu_grad = Flux.gradient((xs...) -> sum(gpu_seed .* f(xs...)), actual...)

        # Check every returned gradient, including the fields of composite layers.
        errors = Dict{String,Float64}()
        compare!(errors, cpu_grad, gpu_grad, label)
        @test !isempty(errors)
        println(label, "  ", maximum(values(errors)))
        flush(stdout)
        @test all(v -> v <= 1e-3, values(errors))
    end
end

@testset "Float32 Metal gradients" begin

    # Repeated token IDs force the embedding derivative to accumulate contributions.
    ids = [1 4; 3 1; 2 1; 3 2; 1 5]
    mid = MtlArray(ids)
    check_op("embedding", e -> e(e.weight isa MtlArray ? mid : ids), Flux.Embedding(8 => 16))

    # Exercise rotary positions, repeated key and value heads, and normalization.
    h = randn(Float32, 16, 5, 2)
    r = randn(Float32, 8, 5, 2, 2)
    check_op("RoPE", (rot, x) -> rot(x), RoPE(8, 5; use_scaled=false), r)
    check_op("repeat_kv", x -> Jjama3.repeat_kv(x, 2), r)
    check_op("RMSNorm", (layer, x) -> layer(x), RMSNorm(16), h)

    # Exercise the two attention products both directly and through the custom pullback.
    q, k, v = ntuple(_ -> randn(Float32, 8, 5, 4), 3)
    scores = randn(Float32, 5, 5, 4)
    check_op("key-query", (a,b) -> batched_mul(batched_transpose(a), b), k, q)
    check_op("value-probability", batched_mul, v, scores)
    check_op("softmax", x -> softmax(x; dims=1), scores)
    mask = Jjama3.create_mask(h)
    gpu_mask = Jjama3.create_mask(MtlArray(h))
    @test Array(gpu_mask) == mask
    check_op("causal softmax", x -> softmax(x .+ (x isa MtlArray ? gpu_mask : mask); dims=1), scores)

    # Use ordinary CPU autodiff as an independent oracle for both custom rules.
    oracle = (a,b,c) -> Jjama3.sdpa_norrule(a,b,c,mask,8)
    check_op("attention", (a,b,c) -> Jjama3.sdpa(a,b,c,gpu_mask,8), q,k,v; reference=oracle)
    chunked = (a,b,c) -> Jjama3.querychunked_sdpa(a,b,c,gpu_mask,8; q_chunk_size=3)
    check_op("chunked attention", chunked, q,k,v; reference=oracle)

    # Exercise dense, deferred and zero derivatives independently of the Zygote version.
    gq, gk, gv = MtlArray.((q,k,v))
    upstream = MtlArray(randn(Float32, size(q)))

    # Vary the rule while holding the query, key, value and incoming gradient fixed.
    for (f, options) in ((Jjama3.sdpa, (;)), (Jjama3.querychunked_sdpa, (; q_chunk_size=3)))

        # The chunked rule must also include its two-position final chunk.
        _, back = rrule(f, gq, gk, gv, gpu_mask, 8; options...)
        direct = back(upstream)
        deferred = back(@thunk(upstream))
        @test all(i -> Array(direct[i]) ≈ Array(deferred[i]), 2:4)
        @test all(t -> t isa AbstractZero, back(ZeroTangent()))
    end

    # Make both LoRA factors contribute so a zero initial projection cannot hide an error.
    lora = LoRADense(Dense(16 => 8), 4)
    randn!(lora.proj2.weight)
    check_op("LoRA", (layer, x) -> layer(x), lora, h)

    # Compare the derivative of the scalar cross-entropy used by forward_loss.
    @testset "cross-entropy" begin
        logits = randn(Float32, 8, 5, 2)
        glogits = MtlArray(logits)
        @test Jjama3.loss(logits, ids) ≈ Jjama3.loss(glogits, mid) rtol=1f-3
        dx = only(Flux.gradient(x -> Jjama3.loss(x, ids), logits))
        gx = only(Flux.gradient(x -> Jjama3.loss(x, mid), glogits))

        # Transfer the derivative once and use the CPU norm as the scale.
        delta = norm(Array(gx) - dx)
        scale = norm(dx)
        println("cross-entropy  ", delta / scale)
        @test delta <= 1f-3 * scale
    end
end
