```@meta
CurrentModule = Jjama3
```

# Jjama3.jl

Jjama3 uses one-based token IDs. For a batch, put one sequence in each
column of an `Int` matrix. For generation, pass a single vector. The model
returns vocabulary scores, and a sampler selects the next token.

## Load and save weights

```@docs
load_llama3_from_safetensors
load_llama321B_from_safetensors
export_model
```

## Prepare text and batches

```@docs
encode
decode
pad_and_batch
llama3_assistant_prompt
llama3_instruct_prompt
smollm2_assistant_prompt
smollm2_instruct_prompt
```

## Score a batch

```@docs
forward_inference
forward_loss
loss
```

## Generate and sample

```@docs
generate
argmax_sampler
top_pk_sampler
min_p_sampler
top_nσ_sampler
structured_choice
```

## Build a transformer

```@docs
Transformer
TransformerBlock
Attention
FeedForward
RMSNorm
RoPE
unrope
```

## Manage cached positions

```@docs
KVCache
scrape_cache
append_cache!
rerope_cache!
```

## Index

```@index
```
