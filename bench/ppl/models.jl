# Benchmark models: Statistical Rethinking's cafés (varying slopes, LKJ Cholesky, non-centred)
# and chimpanzees (varying intercepts, non-centred), and a Poisson GLMM. One source, run by Tuar
# (run_tuar.tuar) and by Turing (run_turing.jl); bench/ppl/stan has the same models in Stan.
# The data are deterministic (no random number generator), so every system sees the same data.
using Turing, LinearAlgebra, Statistics

# deterministic stand-ins for uniform and standard normal draws
_u(i) = (x = sin(i * 12.9898 + 78.233) * 43758.5453; x - floor(x))
_n(i) = sqrt(-2 * log(1 - _u(2i))) * cos(2π * _u(2i + 1))

function cafe_data()
    a, b, σ_a, σ_b, ρ = 3.5, -1.0, 1.0, 0.5, -0.7
    ncafe, nvisit = 20, 10
    cafe = repeat(1:ncafe, inner = nvisit)
    afternoon = repeat([0, 1], ncafe * nvisit ÷ 2)
    ab = zeros(2, ncafe)
    for c in 1:ncafe
        z1, z2 = _n(c), _n(1000 + c)
        ab[1, c] = a + σ_a * z1
        ab[2, c] = b + σ_b * (ρ * z1 + sqrt(1 - ρ^2) * z2)
    end
    wait = [ab[1, cafe[i]] + ab[2, cafe[i]] * afternoon[i] + 0.5 * _n(2000 + i) for i in 1:length(cafe)]
    return (cafe, afternoon, wait)
end

function chimp_data()
    a = [-0.5, 3.5, -0.8, -0.8, -0.5, 0.5, 1.8]
    b = [-0.1, 0.4, -0.5, 0.3]
    actor, block, treatment, pulled = Int[], Int[], Int[], Int[]
    i = 0
    for ac in 1:7, bl in 1:6, tr in 1:4, rep in 1:3
        i += 1
        η = a[ac] + 0.2 * _n(100 + bl) + b[tr]
        push!(actor, ac)
        push!(block, bl)
        push!(treatment, tr)
        push!(pulled, _u(3000 + i) < 1 / (1 + exp(-η)) ? 1 : 0)
    end
    return (actor, block, treatment, pulled)
end

function glmm_data()
    ngroup, nper = 50, 20
    g = repeat(1:ngroup, inner = nper)
    x = [_n(4000 + i) for i in 1:length(g)]
    y = zeros(Int, length(g))
    for i in 1:length(g)
        λ = exp(0.5 + 0.7 * _n(200 + g[i]) + 0.3 * x[i])
        # inverse-cdf Poisson draw
        k, p = 0, exp(-λ)
        F, u = p, _u(5000 + i)
        while u > F && k < 1000
            k += 1
            p *= λ / k
            F += p
        end
        y[i] = k
    end
    return (g, x, y)
end

@model function cafes(cafe, afternoon, wait)
    a ~ Normal(5, 2)
    b ~ Normal(-1, 0.5)
    σ_cafe ~ filldist(Exponential(1), 2)
    σ ~ Exponential(1)
    F ~ LKJCholesky(2, 2)
    z ~ filldist(Normal(), 2, 20)
    ab = [a, b] .+ Diagonal(σ_cafe) * F.L * z
    wait .~ Normal.(ab[1, cafe] .+ ab[2, cafe] .* afternoon, σ)
end

@model function chimps(actor, block, treatment, pulled)
    ā ~ Normal(0, 1.5)
    σ_a ~ Exponential(1)
    σ_g ~ Exponential(1)
    za ~ filldist(Normal(), 7)
    zg ~ filldist(Normal(), 6)
    b ~ filldist(Normal(0, 0.5), 4)
    p = ā .+ σ_a .* za[actor] .+ σ_g .* zg[block] .+ b[treatment]
    pulled .~ BernoulliLogit.(p)
end

@model function glmm(g, x, y)
    α ~ Normal(0, 1)
    β ~ Normal(0, 1)
    σ ~ Exponential(1)
    z ~ filldist(Normal(), 50)
    η = α .+ σ .* z[g] .+ β .* x
    y .~ Poisson.(exp.(η))
end

# (model, the scalar parameters whose effective sample size is reported)
benchmark_models() = [
    ("cafes", cafes(cafe_data()...), ["a", "b", "σ", "σ_cafe[1]"]),
    ("chimps", chimps(chimp_data()...), ["ā", "σ_a", "σ_g", "b[1]"]),
    ("glmm", glmm(glmm_data()...), ["α", "β", "σ", "z[1]"]),
]
