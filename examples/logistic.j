# Logistic regression by Newton's method (IRLS), i.e. a binomial GLM by hand, with Wald tests
# and a likelihood-ratio test against the intercept-only model. Same file runs in Julia.
#
#     j examples/logistic.j
using LinearAlgebra, Random, Distributions, StatsFuns, Printf

Random.seed!(7)
n = 2000
age = rand(Uniform(20, 80), n)
dose = rand(Poisson(3.0), n)
η = -4.0 .+ 0.05 .* age .+ 0.4 .* dose
y = [rand(Bernoulli(logistic(e))) for e in η]

X = [ones(n) age dose]

function loglik(β, X, y)
    η = X * β
    sum(y .* η .- log1pexp.(η))
end

function irls(X, y; tol = 1e-10, maxiter = 50)
    β = zeros(size(X, 2))
    for iter in 1:maxiter
        μ = logistic.(X * β)
        w = μ .* (1 .- μ)
        g = X' * (y .- μ)             # score
        H = X' * (w .* X)             # Fisher information
        step = cholesky(Symmetric(H)) \ g
        β += step
        if maximum(abs.(step)) < tol
            return β, H, iter
        end
    end
    error("IRLS did not converge")
end

β, H, iters = irls(X, y)
se = sqrt.(diag(inv(H)))
z = β ./ se
@printf("converged in %d iterations\n", iters)
@printf("%-12s %9s %9s %8s %10s\n", "", "Estimate", "Std.Err", "z", "Pr(>|z|)")
for (name, b, s, zz) in zip(["(Intercept)", "age", "dose"], β, se, z)
    @printf("%-12s %9.4f %9.4f %8.2f %10.2e\n", name, b, s, zz, 2 * ccdf(Normal(), abs(zz)))
end

# likelihood-ratio test against the intercept-only model
β0, _, _ = irls(ones(n, 1), y)
LR = 2 * (loglik(β, X, y) - loglik(β0, ones(n, 1), y))
@printf("LR = %.2f on 2 df, p = %.3e\n", LR, ccdf(Chisq(2), LR))
@printf("AIC = %.2f\n", -2 * loglik(β, X, y) + 2 * length(β))
