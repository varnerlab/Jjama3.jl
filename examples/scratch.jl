# Run this character-model example in a fresh session with abs.txt in the working directory.
using Jjama3        # Character encoding, transformer and checkpoint functions
using Flux          # Automatic differentiation and AdamW
using StatsBase     # Sampling without replacement
using UnicodePlots  # Loss history in the terminal
using JSON3         # Configuration file for the exported model

# This example overrides the package-wide Flux traversal for the current Julia session.
# Train the embedding, all block projections, normalization weights and output layer.
Flux.@layer Jjama3.Transformer trainable=(tok_embeddings, layers, norm, output)
Flux.@layer Jjama3.Attention trainable=(wq, wk, wv, wo)
Flux.@layer Jjama3.TransformerBlock trainable=(attention, feed_forward, attention_norm, ffn_norm)

# Keep one source of dimensions for construction and checkpoint loading.
alphabet = collect(">ACDEFGHIKLMNPQRSTVWY.")
config = Dict{Symbol,Any}(
    :model_type => "llama",
    :vocab_size => length(alphabet),
    :hidden_size => 128,
    :num_hidden_layers => 12,
    :num_attention_heads => 8,
    :num_key_value_heads => 4,
    :max_position_embeddings => 8192,
    :intermediate_size => 160,
    :rms_norm_eps => 1f-5,
    :rope_theta => 500000f0,
    :tie_word_embeddings => false,
)
model = Transformer(
    config[:vocab_size], config[:hidden_size], config[:num_hidden_layers],
    config[:num_attention_heads], config[:num_key_value_heads],
    config[:max_position_embeddings], config[:intermediate_size];
    norm_eps=config[:rms_norm_eps], rope_theta=config[:rope_theta],
)

# The first and last alphabet entries mark the boundaries of a sequence.
prompt = encode(alphabet, ">")
stop = only(encode(alphabet, "."))
lines = readlines("abs.txt")
data = [">" * line * "." for line in lines if !occursin("X", line)]

function show_sample(model, alphabet, prompt, stop)

    # Allow the full vocabulary for the samples displayed during and after training.
    sampler = top_pk_sampler(; p=1f0, k=length(alphabet))
    generate(model, prompt; max_new_tokens=500, tokenizer_for_printing=alphabet,
             end_token=stop, sampler)
    println()
end

function train!(model, data, alphabet, prompt, stop)

    # Keep the optimizer state and current learning rate local to this run.
    initial_rate = 0.001f0
    rate = initial_rate
    state = Flux.setup(AdamW(rate), model)
    losses = Float32[]

    # Draw ten distinct examples per update and pad them with the stop ID.
    for step in 1:2001
        indices = sample(eachindex(data), 10; replace=false)
        sequences = [encode(alphabet, data[i]) for i in indices]
        tokens = pad_and_batch(sequences, stop)

        # Each input predicts the following token. Padding contributes to this example's loss.
        value, grads = Flux.withgradient(model) do net
            forward_loss(net, tokens[1:end-1, :], tokens[2:end, :])
        end
        Flux.update!(state, model, only(grads))
        push!(losses, value)
        println(step, " ", value)

        # Show a sample after the first update and every hundred updates thereafter.
        if mod(step, 100) == 1
            show_sample(model, alphabet, prompt, stop)
            display(lineplot(losses; width=150, height=30))
        end

        # Reduce the rate linearly over 500 updates, with a positive floor.
        if step > 1500
            rate = max(rate - initial_rate / 500, 1f-7)
            Flux.adjust!(state, rate)
        end
    end
end

# Display ten continuations from the same trained model.
train!(model, data, alphabet, prompt, stop)
for i in 1:10
    println(">", i)
    show_sample(model, alphabet, prompt, stop)
end

# Store the rounded weights and matching model configuration in separate files.
weights_path = "tinyabllama.safetensors"
config_path = "tinyabllama_config.json"
to_bfloat16(x) = Jjama3.SafeTensors.BFloat16.(x)
export_model(model, weights_path; type_convert=to_bfloat16)
open(config_path, "w") do io
    JSON3.pretty(io, JSON3.write(config))
    println(io)
end

# Check the current run's rounded weights rather than expecting a fixed random training result.
saved_config = JSON3.read(read(config_path, String))
restored = load_llama3_from_safetensors(weights_path, saved_config)
original = Jjama3.checkpoint_tensors(model)
reloaded = Jjama3.checkpoint_tensors(restored)
@assert keys(original) == keys(reloaded)
@assert all(reloaded[name] == to_bfloat16(weight) for (name, weight) in original)
