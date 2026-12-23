# Fine-tuning Qwen2.5-7B-Instruct on the M3 Ultra

After 20 LoRA updates on Metal, the model routed 8 of 9 unseen Julia support tickets correctly, up from 4. It corrected four errors and retained every correct answer. All 26 responses matched token for token after reloading the saved adapter in a fresh Julia process.

| Measure | Before | After 20 updates | After reload |
|:--|--:|--:|--:|
| Training tickets correct | 4/15 | 15/15 | 15/15 |
| Held-out tickets correct | 4/9 | 8/9 | 8/9 |
| Unrelated questions correct | 2/2 | 2/2 | 2/2 |
| Training loss | 1.1077 | 0.0044 | 0.0044 |
| Held-out loss | 0.8899 | 0.1902 | 0.1902 |

## What the model learned

I wrote 24 synthetic tickets and assigned a color to each topic. Red meant packages and environments, green meant data import, and blue meant plotting. The prompt listed the allowed colors without explaining their meaning. I used five tickets per topic for training and held back three per topic for evaluation.

For “Can I arrange several charts side by side?” the model changed its answer from green to blue. It still missed “My tick marks overlap when I rotate the horizontal labels.” It changed red to green when the expected answer was blue. The two unrelated answers stayed “Paris” and “42”. The [full comparison](results/responses.tsv) shows the limits of this small test. It gives little evidence about longer conversations or performance on other tasks.

I used greedy decoding over the full vocabulary with a limit of eight new tokens. A response had to match the answer and end-of-turn token exactly. The loss averages cross-entropy over those two tokens per ticket, excluding prompts, padding and the unrelated questions.

## Training and verification

The run used Julia 1.13.5, Metal.jl 1.13.0 and the patched Jjama3 checkout at `f3498e3` on an 80-core M3 Ultra with 512 GiB of unified memory. I loaded Qwen in Float32, set the random seed to 1234 and added rank-64 LoRA adapters to the query and value projections in all 28 layers. AdamW used a learning rate of 0.0002. Each of four passes used the same five batches of three tickets, one per topic.

All 112 adapter matrices changed and all 20,185,088 trained values were finite. The [weight audit](results/audit.json) covered all 339 base tensors. Their 7,615,616,512 Float32 values matched the original CPU copy bit for bit. The normalization constants and rotary position tables also matched. The [77 MiB checkpoint](results/adapters.safetensors) contains only the adapters in Jjama3’s one-based layer layout. It omits optimizer state. The [reload test](reload.jl) checked every adapter bit on the GPU and reproduced both loss values exactly.

## Time and memory

The [20 synchronized updates](results/steps.tsv) took 99.83 seconds. The first update included compilation and took 46.26 seconds. Updates 2–20 took 53.57 seconds in total, with a median of 2.50 seconds. Throughput was 46.65 non-padding input tokens per second including prompts, or 2.13 supervised target tokens per second. These times exclude loading, evaluation, verification and file operations.

Metal reported 28.63 GiB allocated before the updates. The highest of 2,221 [allocation samples](results/performance.json) was 233.13 GiB. Allocations repeatedly fell back near 29 GiB. Sampling can miss short peaks, and this run does not establish the minimum memory required. The Julia process reached 66.10 GiB of resident memory by the end of training. The two counters measure different aspects of shared memory and should not be added.

## Reproduce the run

Run these commands from this directory using the patched checkout. The bundled [examples](examples.json) include the exact token IDs. To verify the saved results without loading the model, run the following commands.

```sh
spike="$HOME/Desktop/julia_work/Jjama3.jl/docs/metal-spike"
julia --project="$spike" -e 'using Pkg; Pkg.instantiate()'
julia --project="$spike" check.jl results
```

To test the adapter independently, use the original cached model while it exists. Otherwise [fetch7.jl](fetch7.jl) downloads about 15 GB to a new cache and checks the [file digests](checkpoint.sha256). The replay uses a separate output directory so the original measurements stay intact.

```sh
model="/private/tmp/jjama3-metal.1poPZWYi/models/Qwen2.5-7B-Instruct"
test -d "$model" || model="$spike/cache/Qwen2.5-7B-Instruct"
julia --project="$spike" fetch7.jl "$model"
replay=$(mktemp -d)
cp results/{adapters.safetensors,after.json,final.json} "$replay/"
julia --threads=2 --project="$spike" reload.jl "$model" "$replay"
```

To repeat training with the same model and examples, use a new output directory. Each Julia command runs in its own process.

```sh
run=$(mktemp -d "$PWD/run.XXXXXXXX")
julia --threads=2 --project="$spike" baseline.jl "$model" "$run"
julia --threads=2 --project="$spike" fit.jl "$model" "$run"
julia --threads=2 --project="$spike" reload.jl "$model" "$run"
julia --project="$spike" decode.jl "$model" "$run" before after reloaded
julia --project="$spike" check.jl "$run"
```
