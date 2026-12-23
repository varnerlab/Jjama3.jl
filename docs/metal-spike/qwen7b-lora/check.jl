# Verify the saved run independently of model evaluation and aggregate the step log.
using JSON3, Statistics  # Parse saved metrics and recompute the timing summaries
root = ARGS[1]
readresult(name) = JSON3.read(read(joinpath(root,name*".json"),String))
before, after = readresult("before-text"), readresult("after-text")
start, finish, restored = readresult("baseline"), readresult("final"), readresult("reload")
perf, audit = readresult("performance"), readresult("audit")

# Confirm that the decoded text agrees with the saved token IDs and the original labels.
data = JSON3.read(read(joinpath(@__DIR__,"examples.json"), String))
@assert length(before) == length(after) == length(data) == restored.identical_responses == 26

# Check the baseline and fine-tuned outputs against the same targets.
for (stage, replies) in (("before", before), ("after", after))

    # Recompute the exact-match flags from the full answer and end-of-turn sequence.
    tokens = readresult(stage)
    @assert length(tokens) == length(data)
    @assert all(r.correct == (ids == item.targets) for (r,ids,item) in zip(replies,tokens,data))
    @assert all(r.expected == item.answer && r.ticket == item.ticket for (r,item) in zip(replies,data))
end

# Check that the model restored in a fresh process produced all original fine-tuned responses.
@assert readresult("after") == readresult("reloaded")
@assert readresult("after-text") == readresult("reloaded-text")
@assert audit.changed == restored.arrays == 112 && audit.base_count == 339
@assert audit.trained_parameters == 20_185_088
@assert audit.adapter_bytes == filesize(joinpath(root,"adapters.safetensors"))
@assert start.train == audit.initial_loss
@assert finish.train == audit.final_loss
@assert isapprox(finish.train,restored.train; rtol=1e-5) && isapprox(finish.test,restored.test; rtol=1e-5)

# Cross-check wall times and throughput with all 20 synchronized updates.
lines = readlines(joinpath(root,"steps.tsv"))
rows = [parse.(Float64,split(line,'\t')) for line in lines[2:end]]
@assert length(rows)==20 && first.(rows)==collect(1:20)
@assert all(row -> all(isfinite,row), rows)
measured = rows[2:end]  # Exclude only the first update, which compiled the backward pass.
t = sum(row[4] for row in measured)
@assert isapprox(sum(row[4] for row in rows),perf.all_update_s)
@assert isapprox(t,perf.measured_s) && isapprox(sum(row[5] for row in measured)/t,perf.tokens_s)
@assert isapprox(median([row[4] for row in measured]),perf.median_s)
@assert perf.samples > 0
println("Seconds ", perf.all_update_s, "  peak GiB Metal ",perf.peak_metal_bytes/2^30,
        "  RSS ",perf.process_peak_bytes/2^30,"  measured inputs/s ",perf.tokens_s)
println("Loss before ",start," after ",finish," restored ",restored)

# Compare the four passes in the same batch order.
for epoch in 1:4

    # Report pre-update losses across one complete set of five batches.
    indices = (5*epoch-4):(5*epoch)  # Five consecutive batches per pass.
    println("Pass ",epoch," mean of batch losses ", mean(rows[i][3] for i in indices))
end

# Preserve exact answers including whitespace using JSON string escaping in the TSV.
open(joinpath(root,"responses.tsv"),"w") do io

    # Pair the original and trained responses on each ticket.
    println(io,"split\tticket\texpected\tbefore\tafter\tbefore_exact\tafter_exact")

    # Preserve the original ticket order in the comparison table.
    for (a, b) in zip(before, after)

        # Never count different prompts or targets as a paired comparison.
        @assert a.ticket == b.ticket && a.expected == b.expected && a.split == b.split
        println(io,join((a.split,a.ticket,a.expected,JSON3.write(a.reply),JSON3.write(b.reply),a.correct,b.correct),'\t'))
    end
end

# Report the number of correct responses for each split.
for group in ("train","test","control")

    # Check exact response accuracy separately for each set.
    indices = findall(r -> r.split == group, before)
    println(group," correct ", count(i -> before[i].correct,indices), " -> ",
            count(i -> after[i].correct,indices), " of ", length(indices))
end
