# Use the Julia encoder already checked against the reference Qwen tokenizer.
include(joinpath(ARGS[1], "docs", "metal-spike", "encode.jl"))
encode_prompt = encoder(ARGS[2])
turn_end = only(encode_prompt("<|im_end|>")) + 1  # Julia vocabulary indices start at one.
const instruction = "Route each Julia support ticket. Reply with exactly one lowercase word: red, green, or blue."

# Fix the task before training. Each batch of three tickets contains one example per class.
const cases = [
    ("train","red","Pkg.add fails to install a dependency."),
    ("train","green","How do I read a CSV file into a DataFrame?"),
    ("train","blue","How do I add a legend to my scatter plot?"),
    ("train","red","I need to pin a library to a specific version."),
    ("train","green","The table I loaded has no column names."),
    ("train","blue","How can I change the color of a plotted line?"),
    ("train","red","Pkg.instantiate cannot resolve my project environment."),
    ("train","green","My input file uses tabs instead of commas."),
    ("train","blue","The axis labels are cut off in my figure."),
    ("train","red","How do I update the packages in Project.toml?"),
    ("train","green","I want to import a spreadsheet into Julia."),
    ("train","blue","Can I save a histogram as a PNG?"),
    ("train","red","How can I activate an isolated package environment?"),
    ("train","green","CSV.read turns empty fields into strings."),
    ("train","blue","How do I draw a curve on logarithmic axes?"),
    ("test","green","The first few rows are comments. Can I skip them when parsing my file?"),
    ("test","red","Two dependencies require incompatible versions. What can I do?"),
    ("test","blue","I want to overlay a dashed trend line on my data points."),
    ("test","blue","Can I arrange several charts side by side?"),
    ("test","green","How do I load a semicolon-delimited text table?"),
    ("test","red","How do I remove an unused package from my project?"),
    ("test","red","Which command creates a new Julia environment in this folder?"),
    ("test","blue","My tick marks overlap when I rotate the horizontal labels."),
    ("test","green","How can I bring the second sheet of an Excel workbook into a DataFrame?"),
    ("control","Paris","What is the capital of France? Reply with only the city name."),
    ("control","42","What is six times seven? Reply with the number only.")
]

# Encode prompts and answers separately to mark the exact target positions.
function example(record)

    # Keep the two control questions independent of the routing instruction.
    split_name, answer, ticket = record
    system = split_name == "control" ? "You are a helpful assistant." : instruction
    prompt = "<|im_start|>system\n$system<|im_end|>\n<|im_start|>user\n$ticket<|im_end|>\n<|im_start|>assistant\n"

    # Check that the answer boundary preserves the tokenization of the full conversation.
    ids = encode_prompt(prompt) .+ 1  # Convert the zero-based tokenizer output to Jjama3 IDs.
    targets = encode_prompt(answer * "<|im_end|>") .+ 1
    @assert last(targets) == turn_end
    @assert split_name == "control" || length(targets) == 2
    @assert vcat(ids, targets) == encode_prompt(prompt * answer * "<|im_end|>") .+ 1
    return (; split_name, answer, ticket, ids, targets)
end

# Preserve the original examples and the exact one-based IDs for reruns.
rows = example.(cases)
@assert length(unique(row.ticket for row in rows)) == length(rows)
write(joinpath(@__DIR__, "examples.json"), JSON3.write(rows))
println("End token ", turn_end, "   prompt lengths ", extrema(length(row.ids) for row in rows))

# Summarize the split sizes and target sequences for inspection.
for label in ("train","test","control")

    # Select only the records assigned to this split.
    selected = filter(r -> r.split_name == label, rows)
    println(label, " ", length(selected), " ", unique(r.targets for r in selected))
end
