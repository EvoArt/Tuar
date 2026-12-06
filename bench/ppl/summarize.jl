# Summarise a PPL benchmark run: julia --project=<pplenv> bench/ppl/summarize.jl <out dir>
# Reads <out>/results.csv (system,model,seed,seconds,leapfrogs,gradient_us) and the draws each
# run wrote, computes the bulk effective sample size of the reported parameters the same way for
# every system (MCMCDiagnosticTools), and prints a markdown table per model with medians over
# seeds: wall time (warm-up + 1000 draws), leapfrog steps per kept draw, microseconds per
# gradient, the smallest ESS and the smallest ESS per second.
using MCMCChains, Statistics
const MDT = MCMCChains.MCMCDiagnosticTools

out = ARGS[1]
rows = [split(l, ",") for l in eachline(joinpath(out, "results.csv")) if !isempty(strip(l))]

function draws(file)
    ls = collect(eachline(file))
    hdr = split(ls[1], ",")
    X = reduce(vcat, [permutedims(parse.(Float64, split(l, ","))) for l in ls[2:end]])
    return hdr, X
end

table = Dict{String,Vector{Any}}()
for r in rows
    sys, model, seed = r[1], r[2], r[3]
    secs, steps, gus = parse(Float64, r[4]), parse(Int, r[5]), parse(Float64, r[6])
    hdr, X = draws(joinpath(out, "$sys-$model-$seed.csv"))
    e = MDT.ess(reshape(X, size(X, 1), 1, size(X, 2)))
    push!(get!(table, "$model|$sys", Any[]), (secs, steps / size(X, 1), gus, minimum(e), minimum(e) / secs))
end

for model in unique(r[2] for r in rows)
    println("\n### ", model, "\n")
    println("| system | seconds | leapfrogs / draw | µs / gradient | min ESS | min ESS / s | seeds |")
    println("|---|---:|---:|---:|---:|---:|---:|")
    for sys in unique(r[1] for r in rows)
        v = get(table, "$model|$sys", nothing)
        v === nothing && continue
        med(i) = median([x[i] for x in v])
        println("| $sys | ", round(med(1); digits = 2), " | ", round(med(2); digits = 1), " | ", round(med(3); digits = 1),
                " | ", round(Int, med(4)), " | ", round(med(5); digits = 1), " | ", length(v), " |")
    end
end
