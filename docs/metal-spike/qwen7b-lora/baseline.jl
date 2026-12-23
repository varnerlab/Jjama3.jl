# Measure free responses and masked losses from an independent, untrained adapter instance.
include("task.jl")

# Record trainable and frozen sizes before scoring any tickets.
m = on_metal(checkpoint(folder))
train_data, test_data = batches("train"), batches("test")
println("Trainable elements ", sum(length, values(adapters(m))))
println("Frozen arrays ", length(baseweights(m)), "  elements ", sum(length, values(baseweights(m))))
println("Loaded GiB ", Metal.device().currentAllocatedSize/gib)
flush(stdout)

# Save the losses and greedy responses for the zero-update model.
baseline = (; train=score(m,train_data), test=score(m,test_data))
println("Before updates ", baseline)
flush(stdout)
write(joinpath(out,"baseline.json"), JSON3.write(baseline))
responses(m,"before")
