# Pin the model files used in the comparisons, including the public Llama tokenizer.
using JSON3, Downloads  # Revision metadata and model file transfers
const sources = [
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    ("unsloth/Llama-3.2-1B-Instruct", "5a8abab4a5d6f164389b1079fb721cfab8d7126c"),
    ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
]

function fetch_model(root, repo, revision)

    # Avoid mixing different releases in a directory that already holds a checkpoint.
    path = mkpath(joinpath(root, basename(repo)))
    stamp = joinpath(path, "revision.txt")

    # Reject a cached checkpoint whose revision differs from the requested one.
    if isfile(stamp) && !endswith(strip(read(stamp, String)), revision)
        error("Another revision is present at $path")
    end
    url = "https://huggingface.co/api/models/$repo/revision/$revision?blobs=true"
    meta = JSON3.read(read(Downloads.download(url), String))
    @assert meta.sha == revision

    # Download only the tokenizer for Llama and the complete weight set for the other models.
    for file in meta.siblings

        # Accept only the expected top-level model filenames.
        name = file.rfilename
        is_weight = occursin(r"^model(-\d+-of-\d+)?\.safetensors$", name)  # Full file or numbered shard.
        need_weights = !startswith(repo, "unsloth/")
        needed = name == "tokenizer.json" || (need_weights && (name == "config.json" || is_weight))
        needed || continue

        # Publish a new file only after its size matches the revision metadata.
        dest = joinpath(path, name)
        isfile(dest) && filesize(dest) == file.size && continue
        ispath(dest) && error("Existing file has an unexpected size at $dest")
        println(repo, " ", name)
        Downloads.download("https://huggingface.co/$repo/resolve/$revision/$name", dest * ".part")
        filesize(dest * ".part") == file.size || error("Incomplete download of $name")
        mv(dest * ".part", dest)
    end
    write(stamp, revision * "\n")
end

# The 7B weights are needed only for timing.
for (repo, revision) in sources
    endswith(repo, "7B-Instruct") && !("--timing" in ARGS) && continue
    fetch_model(ARGS[1], repo, revision)
end
