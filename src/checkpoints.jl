# Use the same file names and tensor orientations for loading and saving.
function checkpoint_tensors(model)

    # Flux stores embedding vectors as columns. The checkpoint stores them as rows.
    tensors = Dict{String,AbstractArray}(
        "model.embed_tokens.weight" => model.tok_embeddings.weight',
        "lm_head.weight" => model.output.weight,
        "model.norm.weight" => model.norm.weight,
    )

    # Register each layer's projections and normalization weights without copying them.
    for (i, layer) in enumerate(model.layers)

        # Checkpoints number layers from zero. Julia tuples start at one.
        prefix = "model.layers.$(i - 1)"
        attn = layer.attention
        ff = layer.feed_forward
        tensors["$prefix.self_attn.q_proj.weight"] = attn.wq.weight
        tensors["$prefix.self_attn.k_proj.weight"] = attn.wk.weight
        tensors["$prefix.self_attn.v_proj.weight"] = attn.wv.weight
        tensors["$prefix.self_attn.o_proj.weight"] = attn.wo.weight

        # Qwen2 has bias vectors. Bias-free Flux layers use false as a marker.
        if attn.wq.bias isa AbstractArray
            tensors["$prefix.self_attn.q_proj.bias"] = attn.wq.bias
            tensors["$prefix.self_attn.k_proj.bias"] = attn.wk.bias
            tensors["$prefix.self_attn.v_proj.bias"] = attn.wv.bias
        end

        # Match the gated feed-forward order to the Hugging Face names.
        tensors["$prefix.mlp.gate_proj.weight"] = ff.w1.weight
        tensors["$prefix.mlp.down_proj.weight"] = ff.w2.weight
        tensors["$prefix.mlp.up_proj.weight"] = ff.w3.weight
        tensors["$prefix.input_layernorm.weight"] = layer.attention_norm.weight
        tensors["$prefix.post_attention_layernorm.weight"] = layer.ffn_norm.weight
    end
    return tensors
end

function load_shard!(tensors, path, tied)

    # A tied checkpoint supplies one vocabulary matrix for both ends of the model.
    weights = load_safetensors(path)

    # Reject two conflicting sources for a tied output layer.
    if tied && haskey(weights, "lm_head.weight")
        error("tie_word_embeddings was true, but lm_head.weight was present.")
    end

    # Copy only tensors carried by this shard into the preallocated layer arrays.
    for (name, weight) in weights

        # Ignore entries outside the architecture described by the configuration.
        if haskey(tensors, name)
            tensors[name] .= weight
        end
    end

    # The two Flux layers own separate arrays even when initialized from one tensor.
    if tied && haskey(weights, "model.embed_tokens.weight")
        tensors["lm_head.weight"] .= weights["model.embed_tokens.weight"]
    end
end

function add_adapters!(model, projections, rank)

    # FeedForward has immutable fields, so its projections cannot be replaced in place.
    if any(name -> name in projections, (:w1, :w2, :w3))
        throw(ArgumentError("Feed-forward adapters are unsupported. Use :Q, :K, :V or :O."))
    end

    # Keep projection order fixed so seeded runs draw the same initial factors.
    for (name, field) in ((:Q, :wq), (:K, :wk), (:V, :wv), (:O, :wo))

        # Skip unrequested projections without drawing random initial values.
        name in projections || continue

        # Wrap this projection in every layer before moving to the next name.
        for layer in model.layers
            attn = layer.attention
            dense = getproperty(attn, field)
            setproperty!(attn, field, LoRADense(dense, rank))
        end
    end
    return model
end

"""
    load_llama3_from_safetensors(path::String, config; T=Float32,
                                 add_lora_to=Symbol[], lora_dim=0)
    load_llama3_from_safetensors(paths::Vector{String}, config; kwargs...)

Load a CPU [`Transformer`](@ref) from one SafeTensors file or a vector
containing every shard. Supply the parsed Hugging Face `config.json` with
symbol keys, for example a `JSON3.Object`. The loader relies on Hugging
Face weight names and rotary layout for Llama 3, SmolLM2 and Qwen2 models.

The configuration supplies the vocabulary, hidden and intermediate sizes,
layer and head counts, maximum position count, normalization epsilon, rotary
base, model type and embedding tie flag. Set `rope_scaling.factor` when
providing a scaling object. Absent or null `rope_scaling` gives a factor
of one. For `model_type="qwen2"` the attention projections include
query, key and value biases. A tied checkpoint must omit `lm_head.weight`.
The loader copies the embeddings into a separate output matrix in that case.

- `T` sets the type of the normalization and rotary parameters. Flux's
  dense and embedding layers keep their default initialization types.
- `add_lora_to` selects projections for low-rank adaptation (LoRA).
  Use `[:Q, :V]` and set `lora_dim` to the desired positive rank to train
  only the adapters in every block. By default Flux trains the full query
  or value projection wherever it has no adapter. Flux skips the key
  (`:K`) and output (`:O`) branches even if you add adapters to them.
  Feed-forward adapters are unsupported.
- Include every shard exactly once. Unknown tensors are skipped, missing
  tensors keep their initial values and later shards overwrite earlier ones.
  Loading a partial checkpoint can therefore leave random weights.

```julia
using JSON3, Jjama3
config = JSON3.read(read("config.json", String))
model = load_llama3_from_safetensors("model.safetensors", config;
                                     add_lora_to=[:Q, :V], lora_dim=64)
```
"""
function load_llama3_from_safetensors(paths::Vector{String}, config;
                                      T=Float32, add_lora_to=Symbol[], lora_dim=0)

    # A missing or null scaling entry gives a scale factor of one.
    config = Dict(config)
    scaling = get(config, :rope_scaling, nothing)
    scale_factor = isnothing(scaling) ? 1f0 : scaling[:factor]

    # Build the target arrays before reading any of the potentially large shards.
    model = Transformer(
        config[:vocab_size], config[:hidden_size], config[:num_hidden_layers],
        config[:num_attention_heads], config[:num_key_value_heads],
        config[:max_position_embeddings], config[:intermediate_size];
        qkv_bias=config[:model_type] == "qwen2",
        norm_eps=T(config[:rms_norm_eps]), rope_theta=T(config[:rope_theta]),
        use_scaled_rope=true, scale_factor,
    )

    # Reclaim each shard's temporary CPU arrays before opening the next file.
    tensors = checkpoint_tensors(model)
    for path in paths
        load_shard!(tensors, path, config[:tie_word_embeddings])
        GC.gc()
    end

    # Attach the low-rank updates only after all pretrained weights are in place.
    if !isempty(add_lora_to)
        add_adapters!(model, add_lora_to, lora_dim)
    end
    return model
end

# A single file follows the same configuration and weight rules as a sharded model.
function load_llama3_from_safetensors(path::String, config; kwargs...)
    return load_llama3_from_safetensors([path], config; kwargs...)
end

"""
    load_llama321B_from_safetensors(path_or_paths, config; T=Float32,
                                    add_lora_to=Symbol[], lora_dim=0)

Alternate name for [`load_llama3_from_safetensors`](@ref). Supply one
file path or a vector of shard paths and the parsed configuration. The
configuration determines the returned CPU transformer's size. This name
does not select a checkpoint or force a specific model size.

`T` controls normalization and rotary types. For query and value adapters
pass `add_lora_to=[:Q, :V]` with a positive `lora_dim`. For example,
`load_llama321B_from_safetensors("model.safetensors", config)` loads
the supplied weights without adapters.
"""
function load_llama321B_from_safetensors(path_or_paths, config; kwargs...)
    return load_llama3_from_safetensors(path_or_paths, config; kwargs...)
end

"""
    export_model(model, output_path; type_convert=identity)

Write a dense CPU [`Transformer`](@ref) to one SafeTensors file at
`output_path`, replacing any existing file. Return `nothing`. The export
includes embedding, projection, bias and normalization arrays in Hugging
Face layout. Use a model without LoRA wrappers. This function does not
merge adapters or save a separate adapter checkpoint.

`type_convert` receives each array in file orientation and must return an
array of the same shape with a supported element type. The default keeps
the original precision. The output always includes `lm_head.weight`, so
set `tie_word_embeddings=false` in the configuration used for reloading.
Keep the configuration and tokenizer separately. Cache and optimizer
state are excluded.

```jldoctest
julia> model = Transformer(20, 8, 1, 2, 1, 16, 24);

julia> mktempdir() do dir
           path = joinpath(dir, "model.safetensors")
           export_model(model, path; type_convert=x -> Float32.(x))
           filesize(path) > 0
       end
true
```
"""
function export_model(model, output_path; type_convert=identity)

    # Convert in checkpoint orientation so the embedding has one row per token.
    weights = checkpoint_tensors(model)
    for (name, tensor) in weights
        weights[name] = type_convert(tensor)
    end

    # Serialize the dense weights without training or generation state.
    SafeTensors.serialize(output_path, weights)
    return nothing
end
