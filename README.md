# Jjama3 - Hackable Llama3.1 and Llama3.2 (text) in Julia

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://MurrellGroup.github.io/Jjama3.jl/dev/)
[![Build Status](https://github.com/MurrellGroup/Jjama3.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/MurrellGroup/Jjama3.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/MurrellGroup/Jjama3.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/MurrellGroup/Jjama3.jl)

## Latest

- Now with support for Qwen 2.5 (eg. [base](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e), [Qwen2.5-Coder](https://huggingface.co/collections/Qwen/qwen25-coder-66eaa22e6f99801bf65b0c2f), and [Qwen2.5-Math](https://huggingface.co/collections/Qwen/qwen25-math-66eaa240a1b7d5ee65f1da3e)).

## Installation

Add JSON3 for loading the configs, and the unregistered HuggingFaceTokenizers dependency for tokenization, in addition to Jjama3:
```
] add JSON3
  add HuggingFaceTokenizers
  add https://github.com/MurrellGroup/Jjama3.jl
```

## Quickstart

Download a Llama3 model `config.json`, `tokenizer.json`, and model safetensor weights from Hugging Face. Eg. [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/main). Note: Hugging Face Llama3 models use a different RoPE convention to the original Meta implementation, and their weights have been permuted. This package works with the Huggingface convention, so if you load from the original Meta-Llama weights from a different source you'll need to do something horrible.

```julia
using JSON3, Jjama3
import HuggingFaceTokenizers

config = JSON3.read(read("SmolLM2-360M-Instruct/config.json", String))
model = load_llama3_from_safetensors("SmolLM2-360M-Instruct/model.safetensors", config)
tkn = HuggingFaceTokenizers.from_file(HuggingFaceTokenizers.Tokenizer, "SmolLM2-360M-Instruct/tokenizer.json")

prompt = smollm2_assistant_prompt(tkn,"Tell me the two worst things about Python.")
generate(model, prompt,
        max_new_tokens=500,
        tokenizer_for_printing=tkn,
        end_token = encode(tkn, "<|im_end|>")[end]);
```

## Capability

- Works with Llama3.1 and Llama3.2 models (also including SmolLM2), loaded from Huggingface safetensors.
- Sampling accelerated with KV caching.
- RoPE scaling (for exceeding the model's max training-time context length) is implemented, but likely incorrect with KV cache. Be careful if you're using with really long sequences.
- Imported models are trainable (with Flux), including with low-rank (ie. LoRA) finetuning.
- Sampling, training, etc compatible with CUDA, where everything is much faster.
- On Apple GPUs, load Metal before moving the model and inputs to the GPU. The [Metal checks](docs/metal-spike/report.md) cover attention gradients and LoRA training. The [Qwen2.5-7B example](docs/metal-spike/qwen7b-lora/README.md) includes a checkpoint reload test.


## Samplers

The transformer emits "logits" which control the probability of the next token. A sampler takes these logits and converts them into a probability distribution over the vocabulary, and then samples from this distribution. There are [a few samplers available](https://github.com/MurrellGroup/LogitSamplers.jl), including argmax, top-p, top-k, min-p, and top-nσ. These can substantially affect the output of the model.

```julia
prompt = smollm2_assistant_prompt(tkn,"Tell me the two worst things about Python.");

generate(model, prompt,
        max_new_tokens=500,
        tokenizer_for_printing=tkn,
        end_token = encode(tkn, "<|im_end|>")[end],
        sampler = top_nσ_sampler());
```

## Structured Sampling

You can pass in a custom sampler that places additional constraints on the sampling process. As an example, `structured_choice` is a sampler that always selects from a set of predefined options:

```julia
question = "In a Bayesian model, what do we call the probability distribution of parameters given the data?"
choices = ["Prior",
           "Likelihood",
           "Marginal Likelihood",
           "Evidence",
           "Posterior"]

vocab = [decode(tkn, [i], skip_special_tokens = false) for i in 1:size(model.output.weight,1)]
eos = encode(tkn, "<|im_end|>")[end]

sysprompt = "You are an expert in Statistics and Probability Theory who answers questions in as few words as possible."
prompt = smollm2_instruct_prompt(tkn, sysprompt, question)

generate(model, prompt,
        max_new_tokens=100,
        tokenizer_for_printing=tkn,
        end_token = eos,
        sampler = structured_choice(choices, vocab, eos));
```

This strategy can be extended to force the model outputs to follow specific formats.

## Finetuning

By default, Flux trains the query and value projections in each block. Adding low-rank adapters (LoRA) to both projections limits updates to the adapter matrices. The example uses one short conversation so you can see the output change over five updates.

```julia
using Jjama3, JSON3, Flux
import HuggingFaceTokenizers

# Load the configuration and tokenizer from the same checkpoint.
config = JSON3.read(read("SmolLM2-360M-Instruct/config.json", String))
tkn = HuggingFaceTokenizers.from_file(HuggingFaceTokenizers.Tokenizer, "SmolLM2-360M-Instruct/tokenizer.json")
eos = encode(tkn, "<|im_end|>")[end]

# Attach rank-64 adapters to the query and value projections.
model = load_llama3_from_safetensors("SmolLM2-360M-Instruct/model.safetensors", config,
                                        add_lora_to = [:Q, :V], lora_dim = 64)

# Record a response before the first update.
prompt = smollm2_assistant_prompt(tkn, "What language is the best for deep learning?");
generate(model, prompt, max_new_tokens=50, tokenizer_for_printing=tkn, end_token = eos);

# Keep the role delimiters when combining the prompt and completion.
ugh = "Ugh, bruh, what a stupid question.<|im_end|>"
trainsample = decode(tkn, prompt, skip_special_tokens = false) * ugh;
train_toks = encode(tkn, trainsample);

# Initialize AdamW for the trainable adapter matrices.
opt_state = Flux.setup(AdamW(0.001f0), model);

# Shift the targets by one token and keep the single batch column.
inputs = train_toks[1:end-1, :]
targets = train_toks[2:end, :]

# Evaluate the same prompt after each of five updates.
for i in 1:5

    # Differentiate with respect to the model and update the trainable weights.
    grads = Flux.gradient(model) do m
        forward_loss(m, inputs, targets)
    end
    Flux.update!(opt_state, model, only(grads))

    # Show the response after the current update.
    println(i)
    generate(model, prompt,
            max_new_tokens=50,
            tokenizer_for_printing=tkn,
            end_token = eos)
    println()
end

# Check how training on one conversation affects an unrelated question.
prompt = smollm2_assistant_prompt(tkn, "Explain how tides work?");
generate(model, prompt,
        max_new_tokens=500,
        tokenizer_for_printing=tkn,
        end_token = eos,
        sampler = top_nσ_sampler());
```

## CUDA GPU

In addition to `JSON3` and `Jjama3`, ensure `CUDA.jl` and `Flux.jl` are installed.

```julia
using CUDA, Flux, JSON3, Jjama3
```

You might also need to install `cuDNN` and run `using cuDNN` on some systems.

For sampling, you can pass `device = gpu` to the `generate` function:

```julia
# Move model parameters and input batches to the same device.
model = gpu(model)

prompt = smollm2_assistant_prompt(tkn,"Tell me the two worst things about Python.")
generate(model, prompt,
        max_new_tokens=500,
        tokenizer_for_printing=tkn,
        end_token = encode(tkn, "<|im_end|>")[end],
        device = gpu);  # Transfer each new token batch to the GPU.
```

And if you're training, the data needs to be on the GPU:

```julia
model = gpu(model)

train_toks = encode(tkn, "This is a test.")
gpu_train_toks = gpu(train_toks)

forward_loss(model, gpu_train_toks[1:end-1,:], gpu_train_toks[2:end,:])
```

## See also

- https://lux.csail.mit.edu/stable/tutorials/advanced/4_Qwen3
- https://github.com/cafaxo/Llama2.jl/tree/master/src
