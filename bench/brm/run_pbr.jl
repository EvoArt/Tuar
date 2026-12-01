# PracticalBayesianRegression side of the brm benchmark (Julia, env_pbr on the cluster):
#   julia -t 4 --project=ENV run_pbr.jl DATADIR [model ...]
# Same models, data, defaults and settings as run_tuar.tuar; prints the same RESULT / PAR lines. Each
# model is first fitted once with a short run (JIT compilation, printed as COMPILE), then timed.
using PracticalBayesianRegression, Random, JSON3, DelimitedFiles, Statistics, LinearAlgebra
import MCMCDiagnosticTools
BLAS.set_num_threads(1)
datadir = ARGS[1]
selected = length(ARGS) > 1 ? ARGS[2:end] : String[]
index = JSON3.read(read(joinpath(datadir, "models.json"), String))
function read_csv(file)
    M, header = readdlm(file, ','; header=true)
    cols = map(enumerate(vec(header))) do (j, h)
        v = M[:, j]
        Symbol(h) => (all(x -> x isa Number, v) ? (all(x -> x isa Integer, v) ? Int.(v) : Float64.(v)) : string.(v))
    end
    return NamedTuple(cols)
end
headline(v) = occursin(r"^(b_|sd_|cor_|sigma$|shape$|nu$|phi$)", v)
for m in index
    isempty(selected) || m.name in selected || continue
    d = read_csv(joinpath(datadir, m.csv))
    f = bf(strip.(split(m.formula, ";"))...)
    lk = get(m, :link, "")
    fam = lk == "" ? brmsfamily(m.family) : brmsfamily(m.family; link=lk)
    # ns per log density + gradient at a random point (as Tuar's _brm_grad_ns)
    ld, _ = build_model(f, d; family=fam)
    ws = fresh_workspace(ld)
    dim = PracticalBayesianRegression.LogDensityProblems.dimension(ld)
    xg = rand(MersenneTwister(1), dim) .- 0.5
    gg = zeros(dim)
    reps = m.name == "bigK" ? 200 : 2000
    best = Inf
    for _ in 1:6
        t = time_ns()
        for _ in 1:reps
            logdensity_and_gradient!(gg, ws, xg)
        end
        best = min(best, (time_ns() - t) / reps)
    end
    println("GRAD PBR ", m.name, " dim ", dim, " ns ", round(Int, best))
    tc = @elapsed brm(f, d; family=fam, chains=4, iter=200, warmup=100, seed=99)
    println("COMPILE PBR ", m.name, " ", tc)
    tw = @elapsed fit = brm(f, d; family=fam, chains=4, iter=2000, warmup=1000, seed=1)
    ch = fit.sampling_time
    ndiv = try Int(sum(fit.chain[PracticalBayesianRegression.FlexiChains.Extra("divergent__")])) catch; -1 end
    ex(k) = try mean(fit.chain[PracticalBayesianRegression.FlexiChains.Extra(k)]) catch; NaN end
    println("RESULT PBR ", m.name, " ", tw, " ", maximum(ch), " ", mean(ch), " ", ndiv, " ", ex("n_leapfrog__"), " ", ex("stepsize__"))
    for v in filter(headline, variables(fit))
        x = Matrix{Float64}(draws(fit, v))
        arr = reshape(x, size(x, 1), size(x, 2), 1)
        println("PAR PBR ", m.name, " ", v, " ", mean(x), " ", std(vec(x)), " ",
                only(MCMCDiagnosticTools.rhat(arr; kind=:rank)), " ", only(MCMCDiagnosticTools.ess(arr; kind=:bulk)), " ",
                only(MCMCDiagnosticTools.ess(arr; kind=:tail)))
    end
    flush(stdout)
end
