# LoRA fine-tuning on Apple Metal

**The 20-step SmolLM2 run succeeded. Two fixed normalization constants failed the strict gradient check.** All 224 trainable adapter derivatives across SmolLM2 and Qwen2.5 met the 0.001 relative error limit. In total, 922 of 924 derivatives passed. The Julia tokenizer matched every reference ID on the two test sets.

I tested [Jjama3 revision f3498e3](https://github.com/MurrellGroup/Jjama3.jl/commit/f3498e385bd0a5daa18dffd1ab5ca4b2b46f2f53) on an 80-core M3 Ultra with 512 GiB of unified memory. The model environment used Julia 1.13.5, Metal 1.13.0, Flux 0.16.16, NNlib 0.9.62 and Zygote 0.7.23. Device visibility varied between processes. The reported GPU runs verified a working device and Metal arrays. Metal warned that unified storage can still permit scalar access even when scalar indexing is disabled.

## What failed

The README training loss already differentiated on this installation before the patch. A separate weighted attention loss reproduced a failure when Zygote supplied the upstream derivative as a deferred calculation. The [standard attention pullback](../../src/sdpa.jl#L34) passed it directly to `batched_mul`. The [query-chunked pullback](../../src/sdpa.jl#L169) called `view` on it. Both raised `MethodError`. Passing the evaluated array succeeded.

[MetalExt.jl](../../ext/MetalExt.jl) now evaluates that derivative once with `unthunk` and calls the existing pullback. A zero derivative skips the products. Both methods dispatch only on Metal query, key and value tensors. The standard CPU pullback also failed for the weighted loss. That path stayed unchanged as requested. CUDA was not tested.

The four upstream CPU tests passed before and after the change. The [operation tests](operations.jl) passed 51 of 51 checks. They covered repeated embedding IDs, rotary positions, key and value replication, RMSNorm, both attention products, softmax, causal masking, both attention rules, nonzero LoRA factors and cross-entropy. The independent CPU reference differentiated the attention formula without its custom rule. The highest relative error in the operation tests was 2.29 × 10⁻⁷.

## Gradient and training results

Both models used Float32 with rank-64 query and value adapters, seed 1234 and batch size one. SmolLM2 used the README conversation and completion. Qwen used the same question alone. I compared every returned scalar and array by its location in the gradient tree. Relative error was the Euclidean norm of the difference divided by the CPU norm. A zero CPU derivative required an exactly zero Metal derivative. The comparison kept the original 0.001 threshold.

| Model | CPU loss | Metal loss | Derivatives within limit | Largest adapter error | Largest overall error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [SmolLM2-360M](results/smol.tsv) | 3.8213449 | 3.8213444 | 484 / 486 | 0.0000165 | 0.0021003 |
| [Qwen2.5-0.5B](results/qwen.tsv) | 4.0043645 | 4.0043610 | 438 / 438 | 0.0000220 | 0.0002041 |

The two failures involved the derivative with respect to the small constant added before taking a square root in RMSNorm. In feed-forward layers 5 and 25, absolute differences of 2.95 × 10⁻⁷ and 1.90 × 10⁻⁹ gave relative errors of 0.00210 and 0.00166. These constants were outside the optimizer. Switching to native Metal multiplication reduced the worst error to 0.00111. A separate direct RMSNorm derivative still missed the threshold, so I left that experiment out of the patch.

[The training log](results/losses.tsv) records the initial loss and each of 20 updates with AdamW at 0.001. Loss decreased after every update to 0.00300175 on CPU and 0.00300156 on Metal. The largest gap was about 0.0000102. Both factors in every adapter changed. A sampled frozen query projection stayed identical. This single example established that the optimizer could fit the training input. Generalization remains untested.

## Qwen2.5 timing

Each entry is the median seconds per batch of three measurements after a warm-up. The forward measurement included cross-entropy. The combined measurement also computed the full gradient tree and excluded the optimizer update. Both devices used the same 32-token inputs formed by repeating the Qwen question. Transfers and explicit garbage collection occurred outside the measured interval. Metal synchronized before and after each sample.

| Model | Batch | CPU forward | Metal forward | CPU forward + backward | Metal forward + backward |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.5B](results/timings-0.5B.tsv) | 1 | 0.102 | 0.058 | 0.702 | 0.226 |
| 0.5B | 8 | 1.236 | 0.092 | 4.528 | 0.270 |
| [7B](results/timings-7B.tsv) | 1 | 1.568 | 0.141 | 19.243 | 1.503 |
| 7B | 8 | 16.074 | 0.303 | 43.994 | 2.300 |

These were exploratory wall-clock measurements with one Julia thread and 24 BLAS threads. Other checks ran during portions of the benchmark. The CPU 7B batch-one combined samples ranged from 17.73 to 30.87 seconds. Use the linked samples to assess variability before projecting throughput.

## Tokenizer comparison

[BytePairEncoding 0.5.2 with a Julia loader](encode.jl) matched HuggingFaceTokenizers 0.1.1 with its Python tokenizers 0.23.3 dependency on 1,000 of 1,000 strings for each model. The [corpus](samples.jl) crossed 40 snippets with 25 contexts and covered whitespace, multilingual text, combining marks, emoji, digits, code and special tokens. The two training inputs also matched the reference encoding.

The comparison used Qwen2.5-0.5B-Instruct and the public Unsloth distribution of Llama-3.2-1B-Instruct. Meta’s endpoint returned HTTP 401. The Unsloth file had a different Git blob ID. Both encoders read the same public file, so this result applies to that file only. TextEncodeBase failed to precompile on Julia 1.13.5. The pure Julia encoder ran on 1.12.7. The package tokenizer remained unchanged pending Julia 1.13 compatibility and broader testing.

## Follow-up on 7B training

The [Qwen2.5-7B training run](qwen7b-lora/README.md) measured 20 optimizer updates, checked all base weights, evaluated held-out tickets and reloaded the adapters in a fresh Julia process. The Float32 base weights occupied about 28.4 GiB. The highest sampled Metal allocation was 233.13 GiB. The run did not establish the minimum memory requirement for training or test longer contexts.

[Reproduction commands](reproduce.md) cover dependency setup, the [pinned model revisions](fetch.jl), raw CPU references, the comparison scripts and the timing runs.
