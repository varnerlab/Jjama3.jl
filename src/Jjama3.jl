module Jjama3

# Build and differentiate the transformer layers.
using Flux            # Layers, parameter traversal and cross-entropy
using LinearAlgebra   # Triangular causal mask
using NNlib           # Batched matrix products and softmax
using LowRankLayers   # LoRA projections
using ChainRulesCore  # Custom attention pullbacks

# Read and write checkpoints and expose the sampler functions under their original names.
using SafeTensors
using LogitSamplers: argmax_sampler, top_pk_sampler, min_p_sampler, top_nσ_sampler

# The attention layers store one key/value cache per block.
include("cache.jl")
include("layers.jl")
include("sdpa.jl")
export KVCache, scrape_cache, append_cache!, rerope_cache!
export FeedForward, RMSNorm, RoPE, unrope, Attention, TransformerBlock, Transformer

# Evaluate token batches or generate a single continuation.
include("model.jl")
include("sampling.jl")
export forward_inference, forward_loss, loss
export generate, argmax_sampler, top_pk_sampler, top_nσ_sampler, min_p_sampler

# Prepare text inputs and exchange model weights with Hugging Face checkpoints.
include("utils.jl")
include("checkpoints.jl")
export encode, decode, pad_and_batch, structured_choice
export llama3_instruct_prompt, llama3_assistant_prompt
export smollm2_instruct_prompt, smollm2_assistant_prompt
export load_llama3_from_safetensors, load_llama321B_from_safetensors, export_model

end
