# J side of the brm benchmark: the PracticalBayesianRegression/brms benchmark models (data from
# PBR's benchmarks/brms/gen_data.jl, on the cluster), brms's default priors, 4 chains in parallel,
# 1000 warm-up + 1000 draws. Prints, per model, one RESULT line (wall s, slowest chain s, mean
# chain s, divergences) and one PAR line per parameter (mean, sd, R-hat, bulk ESS, tail ESS), the
# format run_pbr.jl prints too; RESULT also has the mean leapfrog steps per draw and step size.
# The model lines were generated from the benchmark index; @DATA@ / @ONLY@ are set by run_j.sh.
using DataFrames, CSV
const DATA = "@DATA@"
const ONLY = "@ONLY@"

function report(name, fit, wall)
    tm = fit.times
    ch = tm[:, 1] .+ tm[:, 2]
    s = size(fit.stats, 1)
    println("RESULT J ", name, " ", wall, " ", maximum(ch), " ", sum(ch) / length(ch), " ", round(Int, sum(fit.stats[:, 6])), " ",
            sum(fit.stats[:, 5]) / s, " ", sum(fit.stats[:, 3]) / s)
    for j in 1:length(fit.names)
        v = fit.names[j]
        startswith(v, "r_") && continue
        s = _par_stats(fit, j)
        println("PAR J ", name, " ", v, " ", s[1], " ", s[2], " ", s[7], " ", s[8], " ", s[9])
    end
end

function run(name, f)
    (ONLY == "" || occursin(" " * name * " ", " " * ONLY * " ")) || return nothing
    d = CSV.read(DATA * "/" * name * ".csv", DataFrame)
    t = time()
    fit = f(d)
    report(name, fit, time() - t)
end

run("gauss_fe", d -> brm(y ~ x1 + x2 + x3, d, Normal(); seed = 1))
run("gauss_ri", d -> brm(y ~ x + (1 | g), d, Normal(); seed = 1))
run("gauss_rs", d -> brm(y ~ x + (1 + x | g), d, Normal(); seed = 1))
run("crossed", d -> brm(y ~ x + (1 | g1) + (1 | g2), d, Normal(); seed = 1))
run("bern_ri", d -> brm(y ~ x1 + x2 + (1 | g), d, Bernoulli(); seed = 1))
run("pois_ri", d -> brm(y ~ x + (1 | g), d, Poisson(); seed = 1))
run("binom_ri", d -> brm(y | trials(n) ~ x + (1 | g), d, Binomial(); seed = 1))
run("negbin", d -> brm(y ~ x1 + x2, d, NegativeBinomial(); seed = 1))
run("gamma", d -> brm(y ~ x, d, Gamma(); seed = 1))
run("student", d -> brm(y ~ x, d, TDist(3); seed = 1))
run("bigK", d -> brm(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50, d, Normal(); seed = 1))
run("lognormal", d -> brm(y ~ x, d, LogNormal(); seed = 1))
run("beta_ri", d -> brm(y ~ x + (1 | g), d, Beta(); seed = 1))
run("weibull", d -> brm(y ~ x, d, Weibull(); seed = 1))
run("probit", d -> brm(y ~ x, d, Bernoulli(), ProbitLink(); seed = 1))
