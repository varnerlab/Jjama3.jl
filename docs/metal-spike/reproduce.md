# Reproducing the Metal checks

Run these commands from the repository root. The model environment uses the local Jjama3 checkout. The encoder and the reference wrapper have separate environments so that training never loads Python. The commands use Julia 1.13.5 for models and Julia 1.12.7 for BytePairEncoding because TextEncodeBase failed to precompile on Julia 1.13.5.

## Set up and check the device

```sh
spike=docs/metal-spike
data="$spike/cache"
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project="$spike" -e 'using Pkg; Pkg.instantiate(); using Metal; Metal.versioninfo(); @assert Metal.functional()'
julia --project="$spike" "$spike/operations.jl"
```

The operation tests require a Metal device. They use ordinary CPU differentiation of the attention formula as the reference for the two custom Metal pullbacks. This avoids invoking the CPU pullback that also failed with a deferred derivative.

## Prepare inputs and compare token IDs

The default download includes SmolLM2 and Qwen2.5-0.5B plus the public Llama 3.2 tokenizer. The optional timing command below adds about 15 GB of 7B weights. Keep the cache outside version control.

```sh
julia --project="$spike" "$spike/fetch.jl" "$data"
julia +1.12.7 --project="$spike/bpe" -e 'using Pkg; Pkg.instantiate()'
julia +1.12.7 --project="$spike/bpe" "$spike/encode.jl" "$data"
julia --project="$spike/reference" -e 'using Pkg; Pkg.instantiate()'
julia --project="$spike/reference" "$spike/reference.jl" "$data"
julia +1.12.7 --project="$spike/bpe" "$spike/compare.jl" "$data"
```

Only the reference run uses HuggingFaceTokenizers and its Python dependency. The two encoders compare zero-based IDs with default special tokens. The `input.txt` files use Jjama3’s one-based IDs. Each `mismatches.json` records both sequences and the original string for any disagreement.

## Compare gradients and run 20 updates

Each model check saves the loss, token IDs and complete CPU gradient tree to a local Julia serialization file. It writes all relative errors before testing the threshold. Run each command independently so a failed comparison remains visible and the remaining experiments can still run.

```sh
smol="$data/SmolLM2-360M-Instruct"
qwen="$data/Qwen2.5-0.5B-Instruct"
julia --project="$spike" "$spike/models.jl" "$smol" "$data/smol"
julia --project="$spike" "$spike/models.jl" "$qwen" "$data/qwen"
julia --project="$spike" "$spike/train.jl" "$smol" "$data/losses.tsv"
```

To compare multiplication algorithms against the same CPU reference, run the following command with the file you just generated. The script reports errors for each algorithm and leaves the default unchanged.

```sh
julia --project="$spike" "$spike/precision.jl" "$smol" "$data/smol.jls" "$data/smol" auto MPSGraph MPS native simd tensor
```

## Time the two Qwen models

Run one checkpoint at a time. The timing script holds both CPU and Metal copies and requests the full model gradient. Check memory availability before running the 7B case on a smaller machine. Each table includes all three samples in seconds per batch.

```sh
julia --project="$spike" "$spike/fetch.jl" "$data" --timing
julia --project="$spike" "$spike/timing.jl" "$qwen" "$qwen/input.txt" "$data/timings-0.5B.tsv"
julia --project="$spike" "$spike/timing.jl" "$data/Qwen2.5-7B-Instruct" "$qwen/input.txt" "$data/timings-7B.tsv"
```
