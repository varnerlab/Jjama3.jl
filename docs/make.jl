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
        canonical="https://MurrellGroup.github.io/Jjama3.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

# Documenter publishes only from a configured CI deployment.
deploydocs(;
    repo="github.com/MurrellGroup/Jjama3.jl",
    devbranch="main",
)
