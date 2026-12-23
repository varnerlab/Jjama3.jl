using Jjama3      # Public bindings and their docstrings
using Documenter  # HTML generation and doctests

# Give doctests the same exported names as a session with Jjama3 loaded.
DocMeta.setdocmeta!(Jjama3, :DocTestSetup, :(using Jjama3); recursive=true)

# Check the API reference and run its examples before building the site.
makedocs(;
    modules=[Jjama3],
    authors="murrellb <murrellb@gmail.com> and contributors",
    sitename="Jjama3.jl",
    format=Documenter.HTML(;
        canonical="https://varnerlab.org/Jjama3.jl/",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

# Serve Documenter's HTML directly from the root of the publishing branch.
touch(joinpath(@__DIR__, "build", ".nojekyll"))

# Local builds and pull requests run the same doctests without publishing.
if get(ENV, "GITHUB_REF", "") == "refs/heads/main"
    deploydocs(;
        repo="github.com/varnerlab/Jjama3.jl",
        devbranch="main",
        branch="gh-pages",
        versions=nothing,
    )
end
