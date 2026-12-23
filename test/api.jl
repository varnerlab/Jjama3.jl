using Flux            # Compare full and chunked attention derivatives
using ChainRulesCore  # Evaluate the custom pullback with an explicit array derivative

@testset "Text and target positions" begin

    # Keep character indices one-based and preserve unknown characters as missing matches.
    alphabet = collect("aéβ")
    @test decode(alphabet, encode(alphabet, "éaβ")) == "éaβ"
    @test only(encode(alphabet, "?")) === nothing
    @test pad_and_batch([[1, 2], [3]], 1) == [1 3; 2 1]

    # An empty token cannot advance a choice. A multibyte prefix ends on a character boundary.
    pick = structured_choice(["éa", "éβ"], ["", "é", "a", "β", "stop"], 5)
    @test [pick(Float32[9, 1, 2, 3, 5]) for _ in 1:3] == [2, 4, 5]
    invalid = structured_choice(["x"], ["a", "b"], 2)
    @test_throws ArgumentError invalid(Float32[1, 0])

    # Check the exact separators between roles, including the final assistant newline.
    chars = collect(Char(0):Char(127))
    llama = "<|start_header_id|>system<|end_header_id|>\ns\n<|eot_id|>" *
            "<|start_header_id|>user<|end_header_id|>\n\nu<|eot_id|>" *
            "<|start_header_id|>assistant<|end_header_id|>"
    smol = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n" *
           "<|im_start|>assistant\n"
    @test decode(chars, llama3_instruct_prompt(chars, "s", "u")) == llama
    @test decode(chars, smollm2_instruct_prompt(chars, "s", "u")) == smol
    @test occursin("helpful assistant", decode(chars, llama3_assistant_prompt(chars, "u")))
    @test occursin("SmolLM", decode(chars, smollm2_assistant_prompt(chars, "u")))

    # The second target alone must determine the masked loss, even with a weight of two.
    scores = reshape(Float32[0, 2, 3, 0], 2, 2, 1)
    targets = reshape([1, 1], 2, 1)
    mask = reshape(Float32[0, 2], 1, 2, 1)
    @test Jjama3.loss(scores, targets; loss_mask=mask) ≈ log1p(exp(-3f0)) atol=1f-6
end

@testset "Cache positions and generation" begin

    # Create spare capacity by stopping at the first generated token.
    model = Transformer(8, 8, 2, 2, 1, 16, 12)
    prompt = [2, 3]
    @test generate(model, prompt; sampler=x -> 4, end_token=4) == [2, 3, 4]
    @test model.pos == 2
    @test prompt == [2, 3]
    snapshot = scrape_cache(model)
    @test size(first(snapshot.k)) == (4, 2, 1, 1)

    # A continuation returns only this call's prompt and new tokens.
    result = generate(model, [4]; clear_cache=false, max_new_tokens=2, sampler=x -> 5)
    @test result == [4, 5, 5]
    @test model.pos == 4
    Jjama3.clear_cache!(model)
    @test append_cache!(model, snapshot) == 2
    @test scrape_cache(model) == snapshot

    # Compare a restored prefix with an uninterrupted forward pass.
    generate(model, [4]; max_new_tokens=0, clear_cache=false)
    continued = scrape_cache(model)
    generate(model, [2, 3, 4]; max_new_tokens=0)
    fresh = scrape_cache(model)
    @test all(isapprox.(continued.k, fresh.k))
    @test all(isapprox.(continued.v, fresh.v))

    # Rotating a selected key leaves the other slots, values and snapshot unchanged.
    @test rerope_cache!(model, 0, 500000f0; range=2:2) === nothing
    rotated = scrape_cache(model)
    @test rotated.v == fresh.v
    @test rotated.k[1][:, [1, 3], :, :] == fresh.k[1][:, [1, 3], :, :]
    @test rotated.k[1][:, 2:2, :, :] ≈ unrope(model.rope[2:2], fresh.k[1][:, 2:2, :, :])
end

@testset "Attention with a partial final chunk" begin

    # Use different query and key counts so a transpose mistake changes the result.
    q = randn(Float32, 4, 5, 2)
    k = randn(Float32, 4, 7, 2)
    v = randn(Float32, 4, 7, 2)
    mask = zeros(Float32, 7, 5)
    upstream = randn(Float32, size(q))
    reference = Jjama3.sdpa_norrule(q, k, v, mask, 4)
    @test Jjama3.keychunked_sdpa(q, k, v, mask, 4; k_chunk_size=3) ≈ reference

    # Differentiate the primitive formula independently of both custom pullbacks.
    gradients = Flux.gradient(q, k, v) do queries, keys, values
        output = Jjama3.sdpa_norrule(queries, keys, values, mask, 4)
        sum(upstream .* output)
    end

    # Compare each derivative using a dense upstream array on the CPU.
    for (attention, options) in ((Jjama3.sdpa, (;)), (Jjama3.querychunked_sdpa, (; q_chunk_size=3)))
        output, back = rrule(attention, q, k, v, mask, 4; options...)
        @test output ≈ reference
        actual = back(upstream)[2:4]  # The first entry is the tangent for the function.
        @test all(isapprox.(actual, gradients))
    end
end

@testset "SafeTensors round trip" begin

    # Use nonzero biases to distinguish restored values from initialization.
    model = Transformer(8, 8, 1, 2, 1, 16, 12; qkv_bias=true)
    attn = model.layers[1].attention
    attn.wq.bias .= 0.1f0
    attn.wk.bias .= 0.2f0
    attn.wv.bias .= 0.3f0
    config = Dict{Symbol,Any}(
        :model_type => "qwen2", :vocab_size => 8, :hidden_size => 8,
        :num_hidden_layers => 1, :num_attention_heads => 2, :num_key_value_heads => 1,
        :max_position_embeddings => 16, :intermediate_size => 12, :rms_norm_eps => 1f-5,
        :rope_theta => 500000f0, :tie_word_embeddings => false,
    )
    tokens = [1 2; 3 4]
    expected = model(tokens)

    # Isolate all output files from user checkpoints.
    mktempdir() do dir

        # The alternate loader must accept the same configuration and weights.
        path = joinpath(dir, "full.safetensors")
        @test export_model(model, path) === nothing
        restored = load_llama321B_from_safetensors(path, config)
        @test restored(tokens) ≈ expected
        @test restored.layers[1].attention.wk.bias == attn.wk.bias

        # Split the embedding into its own shard and load the two files in reverse order.
        weights = Jjama3.SafeTensors.load_safetensors(path)
        embedding = pop!(weights, "model.embed_tokens.weight")
        @test embedding == model.tok_embeddings.weight'
        first_path = joinpath(dir, "embedding.safetensors")
        last_path = joinpath(dir, "layers.safetensors")
        Jjama3.SafeTensors.serialize(first_path, Dict("model.embed_tokens.weight" => embedding))
        Jjama3.SafeTensors.serialize(last_path, weights)
        split_model = load_llama3_from_safetensors([last_path, first_path], config)
        @test split_model(tokens) ≈ expected

        # The initially zero second projection must leave the base logits unchanged.
        lora = load_llama3_from_safetensors(path, config; add_lora_to=[:Q, :V], lora_dim=2)
        @test length(Flux.trainables(lora)) == 4
        @test lora(tokens) ≈ expected

        # A tied checkpoint uses one tensor to initialize separate Flux arrays.
        config[:tie_word_embeddings] = true
        @test_throws ErrorException load_llama3_from_safetensors(path, config)
        delete!(weights, "lm_head.weight")
        tied_path = joinpath(dir, "tied.safetensors")
        Jjama3.SafeTensors.serialize(tied_path, weights)
        tied = load_llama3_from_safetensors([first_path, tied_path], config)
        @test tied.output.weight == embedding
    end
end
