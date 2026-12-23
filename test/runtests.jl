using Jjama3     # Public model and tokenizer API
using Test       # Group assertions by the contract being checked
using JSON3      # Fixture configuration
using Downloads  # Fetch the published fixture when a local copy is unavailable

# Keep a missing binding or an undocumented export from silently disappearing from help.
@testset "Public API documentation" begin
    docs = Base.Docs.meta(Jjama3)
    for name in names(Jjama3)

        # Julia also lists the module itself among its exported names.
        name == :Jjama3 && continue
        @test isdefined(Jjama3, name)
        @test haskey(docs, Base.Docs.Binding(Jjama3, name))
    end
end

# Check the small, self-contained examples before running the checkpoint regression.
include("api.jl")

function fixture_path(filename)

    # Allow the same two upstream files to be used in an offline test run.
    if haskey(ENV, "JJAMA3_TEST_FIXTURES")
        return joinpath(ENV["JJAMA3_TEST_FIXTURES"], filename)
    end
    base = "https://raw.githubusercontent.com/MurrellGroup/Jjama3.jl/aminoacid-model/"
    return Downloads.download(base * filename)
end

@testset "Published character model" begin

    # Use the same tokenizer and fixed model for every attention implementation.
    config = JSON3.read(read(fixture_path("tinyabllama_config.json"), String))
    path = fixture_path("tinyabllama.safetensors")
    model = load_llama3_from_safetensors([path], config)
    alphabet = collect(">ACDEFGHIKLMNPQRSTVWY.")
    prompt = encode(alphabet, ">")
    stop = only(encode(alphabet, "."))

    # The reference includes the prompt followed by 100 greedy predictions.
    expected = [
        1, 15, 19, 15, 11, 19, 5, 17, 7, 7, 7, 19, 19, 15, 14, 7, 16, 17, 11, 16,
        11, 17, 3, 2, 2, 17, 7, 6, 18, 6, 17, 17, 21, 7, 12, 8, 20, 19, 16, 15,
        2, 14, 7, 10, 7, 11, 5, 20, 19, 2, 19, 9, 17, 21, 4, 7, 17, 13, 10, 21,
        21, 2, 4, 17, 19, 10, 7, 16, 6, 18, 9, 17, 16, 4, 13, 17, 10, 13, 18, 11,
        21, 11, 15, 12, 13, 17, 11, 16, 2, 5, 4, 18, 2, 19, 21, 21, 3, 2, 10, 4,
        16,
    ]

    # Compare all token IDs, including those predicted from a single cached query.
    for attention in (Jjama3.sdpa, Jjama3.keychunked_sdpa,
                      Jjama3.querychunked_sdpa, Jjama3.sdpa_norrule)
        @test generate(model, prompt; end_token=stop, sdpa_func=attention) == expected
    end
end
