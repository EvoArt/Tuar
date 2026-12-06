# Turing's NUTS on the benchmark models (models.jl), as run_tuar.tuar does for Tuar: a short run
# first (compilation), then 1000 warm-up and 1000 kept iterations, timed; then the gradient of
# the log density on the unconstrained scale (what NUTS calls), timed over repeated calls.
# Appends `turing-<backend>,model,seed,seconds,leapfrogs,gradient_us` to <out>/results.csv.
#     julia --project=<pplenv> bench/ppl/run_turing.jl <out dir> <seeds, e.g. 1,2,3> <forwarddiff|reversediff|mooncake>
using Random
include("models.jl")
using Turing: DynamicPPL
import ReverseDiff, Mooncake

out, seeds, backend = ARGS[1], parse.(Int, split(ARGS[2], ",")), ARGS[3]
adtype = backend == "forwarddiff" ? AutoForwardDiff() :
         backend == "reversediff" ? AutoReverseDiff(; compile = true) :
         backend == "mooncake" ? AutoMooncake(; config = nothing) : error("backend $backend")

function loaded(name)
    for (k, m) in Base.loaded_modules
        k.name == name && return m
    end
    error("$name is not loaded")
end
const LDP = loaded("LogDensityProblems")
const LDPAD = loaded("LogDensityProblemsAD")

function gradient_us(m)
    vi = DynamicPPL.link(DynamicPPL.VarInfo(m), m)
    ldf = try
        DynamicPPL.LogDensityFunction(m, vi)
    catch
        DynamicPPL.LogDensityFunction(vi, m, DynamicPPL.DefaultContext())
    end
    θ = vi[:]
    ∇ = try
        LDPAD.ADgradient(adtype, ldf; x = θ)
    catch
        LDPAD.ADgradient(adtype, ldf)
    end
    LDP.logdensity_and_gradient(∇, θ)
    n = 100
    while true
        t0 = time()
        s = 0.0
        for k in 1:n
            s += LDP.logdensity_and_gradient(∇, θ)[1]
        end
        dt = time() - t0
        dt > 0.5 && return 1e6 * dt / n
        n *= 4
    end
end

for seed in seeds, (name, m, params) in benchmark_models()
    sample(Xoshiro(seed + 100), m, NUTS(10, 0.8; adtype = adtype), 20; progress = false)
    t0 = time()
    ch = sample(Xoshiro(seed), m, NUTS(1000, 0.8; adtype = adtype), 1000; progress = false)
    secs = time() - t0
    steps = vec(ch[:n_steps])
    cols = [vec(ch[Symbol(p)]) for p in params]
    open(joinpath(out, "turing-$backend-$name-$seed.csv"), "w") do io
        println(io, join(params, ","))
        for i in 1:length(steps)
            println(io, join([c[i] for c in cols], ","))
        end
    end
    gus = gradient_us(m)
    open(joinpath(out, "results.csv"), "a") do io
        println(io, "turing-$backend,$name,$seed,$secs,$(Int(sum(steps))),$gus")
    end
    println(name, ": ", round(secs; digits = 2), " s, ", Int(sum(steps)), " leapfrog steps, gradient ", round(gus; digits = 2), " µs")
    flush(stdout)
end
