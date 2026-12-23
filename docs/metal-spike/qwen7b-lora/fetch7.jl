# Retrieve the Qwen revision used in this run and check each file against the original.
using Downloads, SHA  # Stream model files and verify each pinned digest
const revision = "a09a35458c702b33eeacc393d103063234e8bc28"
const source = "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/$revision"
const folder = mkpath(abspath(only(ARGS)))
const stamp = joinpath(folder, "revision.txt")
const files = readlines(joinpath(@__DIR__, "checkpoint.sha256"))

# Reject a mixed model directory before opening or downloading large files.
if isfile(stamp) && strip(read(stamp, String)) != revision
    error("A different revision is already present in $folder")
end
names = Set(last(split(line)) for line in files)
@assert length(names) == length(files) == 7
unexpected = filter(name -> endswith(name, ".safetensors") && !(name in names), readdir(folder))
isempty(unexpected) || error("Unexpected weight files in $folder: $unexpected")

# Stream the file contents through SHA so the check fits in memory on smaller machines.
function verify(path, digest)
    bytes2hex(open(sha256, path)) == digest || error("Checksum mismatch for $path")
end

# Keep verified files and publish each new download only after its contents match.
for line in files

    # Each line records the expected SHA-256 digest and the model filename.
    digest, name = split(line)
    dest = joinpath(folder, name)

    # Use the local file if available and download only a missing file.
    if isfile(dest)

        # Verify cached weights without contacting the model host.
        verify(dest, digest)
    else

        # Remove incomplete temporary files automatically on download failure.
        mktempdir(folder) do tmp

            # Rename the verified file on the same filesystem.
            path = Downloads.download("$source/$name", joinpath(tmp, name))
            verify(path, digest)
            mv(path, dest)
        end
    end
    println("Verified ", name)
end

# Mark the model ready only when all four shards, the index and both JSON inputs match.
isfile(stamp) || write(stamp, revision * "\n")
