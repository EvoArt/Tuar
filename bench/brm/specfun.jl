# ns per call of SpecialFunctions' loggamma, digamma, trigamma (and log) over 0.5..20, the same
# loop as specfun.rs's `specfun_speed` test. julia --project=<env with StatsFuns> specfun.jl
# SpecialFunctions is in the env's manifest (via StatsFuns), not a direct dependency
const SF = Base.require(Base.PkgId(Base.UUID("276daf66-3868-5448-9aa4-cd146d93841b"), "SpecialFunctions"))
xs = [0.5 + 19.5 * (i + 0.5) / 1000 for i in 0:999]
function run(f, xs)
    s = 0.0
    best = Inf
    for _ in 1:20
        t = time_ns()
        for x in xs
            s += f(x)
        end
        best = min(best, (time_ns() - t) / length(xs))
    end
    return best, s
end
for (name, f) in (("loggamma", SF.loggamma), ("digamma", SF.digamma), ("trigamma", SF.trigamma), ("log", log))
    run(f, xs)
    b, _ = run(f, xs)
    println("SPECFUN Julia ", name, " ", round(b; digits = 1), " ns")
end
