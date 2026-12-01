# Gradient benchmarks shared by Tuar (bench/ad/run_tuar.tuar) and Julia (bench/ad/run_julia.jl). Valid
# Tuar and Julia: the driver defines `BACKEND` and `prepare_grad(f, x, data...)`, which returns a
# zero-argument function computing ∇ₓ f(x, data...) (Julia: a prepared DifferentiationInterface
# gradient; Tuar: `gradient`). Data come from formulas, not random streams, so every language sees
# the same inputs. Each line printed is
#     RESULT_AD <backend> <workload> <n> <p> <metric> <seconds> <checksum>
# metric: first (first gradient in this process for the workload, including compilation or
# preparation), primal, grad (warm, median), score (hand-written gradient, warm, median).
using Distributions, StatsFuns, LinearAlgebra

# median time of one call: samples of k calls each, about 2 ms per sample
function timeit(f)
    f()
    k = 1
    while true
        t0 = time_ns()
        for r in 1:k
            f()
        end
        t = (time_ns() - t0) / 1e9
        if t > 0.002 || k > 1000000
            break
        end
        k = 2 * k
    end
    ts = zeros(15)
    for s in 1:15
        t0 = time_ns()
        for r in 1:k
            f()
        end
        ts[s] = (time_ns() - t0) / 1e9 / k
    end
    sort(ts)[8]
end

function report(workload, n, p, metric, t, check)
    println("RESULT_AD ", BACKEND, " ", workload, " ", n, " ", p, " ", metric, " ", t, " ", check)
end

# ---------------------------------------------------------------- Poisson regression, a loop
# over observations with Distributions' densities (examples/mcmc.tuar)
function poisson_logpost(θ, x, counts)
    a = θ[1]
    b = θ[2]
    lp = logpdf(Normal(0, 5), a) + logpdf(Normal(0, 5), b)
    for i in eachindex(x)
        lp += logpdf(Poisson(exp(a + b * x[i])), counts[i])
    end
    lp
end
function poisson_score(θ, x, counts)
    a = θ[1]
    b = θ[2]
    ga = -a / 25
    gb = -b / 25
    for i in eachindex(x)
        r = counts[i] - exp(a + b * x[i])
        ga += r
        gb += r * x[i]
    end
    [ga, gb]
end

# ---------------------------------------------------------------- logistic regression, matrix
# formulation (examples/logistic.tuar)
function logistic_loglik(β, X, y)
    η = X * β
    sum(y .* η .- log1pexp.(η))
end
logistic_score(β, X, y) = X' * (y .- logistic.(X * β))

# ---------------------------------------------------------------- linear regression, scalar loops
function linreg_loglik(β, X, y)
    n = size(X, 1)
    p = size(X, 2)
    s = 0.0
    for i in 1:n
        η = 0.0
        for j in 1:p
            η += X[i, j] * β[j]
        end
        r = y[i] - η
        s -= r * r / 2
    end
    s
end
function linreg_score(β, X, y)
    n = size(X, 1)
    p = size(X, 2)
    g = zeros(p)
    for i in 1:n
        η = 0.0
        for j in 1:p
            η += X[i, j] * β[j]
        end
        r = y[i] - η
        for j in 1:p
            g[j] += r * X[i, j]
        end
    end
    g
end

function run_workload(name, f, score, θ, data...)
    n = length(data[end])
    p = length(θ)
    t0 = time_ns()
    g = prepare_grad(f, θ, data...)
    g1 = g()
    first = (time_ns() - t0) / 1e9
    check = sum(g1)
    hs = score(θ, data...)
    ok = maximum(abs.(g1 .- hs)) <= 1e-8 * (1 + maximum(abs.(hs)))
    report(name, n, p, "first", first, check)
    if !ok
        report(name, n, p, "mismatch", 0.0, sum(hs))
    end
    report(name, n, p, "primal", timeit(() -> f(θ, data...)), check)
    report(name, n, p, "grad", timeit(g), check)
    report(name, n, p, "score", timeit(() -> score(θ, data...)), check)
end

for n in (300, 20000)
    x = [sin(0.37 * i) for i in 1:n]
    counts = [floor(Int, exp(0.5 + 0.8 * x[i]) * (1 + 0.5 * cos(1.3 * i))) for i in 1:n]
    run_workload("poisson", poisson_logpost, poisson_score, [0.4, 0.7], x, counts)
end
for n in (50, 20000)
    for p in (2, 200)
        X = [j == 1 ? 1.0 : sin(0.1 * i * j + 0.3 * j) for i in 1:n, j in 1:p]
        y = [cos(0.7 * i) > 0.2 ? 1.0 : 0.0 for i in 1:n]
        β = [0.3 * cos(1.0 * j) / sqrt(p) for j in 1:p]
        run_workload("logistic", logistic_loglik, logistic_score, β, X, y)
        yl = [sin(0.21 * i) + 0.1 * cos(3.1 * i) for i in 1:n]
        run_workload("linreg", linreg_loglik, linreg_score, β, X, yl)
    end
end
