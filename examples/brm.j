# A multilevel Poisson regression with brm: counts y depend on x, with an intercept per site g.
# Runs in J, and in Julia with PracticalBayesianRegression.jl (same brm syntax).
using PracticalBayesianRegression, Random, Distributions

Random.seed!(1)
n, J = 600, 20
x = randn(n)
site = rand(1:J, n)
effect = 0.5 .* randn(J)
y = [rand(Poisson(exp(0.4 + 0.3 * x[i] + effect[site[i]]))) for i in 1:n]
d = (y = y, x = x, g = ["site" * lpad(string(s), 2, "0") for s in site])

fit = brm(@bf(y ~ x + (1 | g)), d; family = poisson(), seed = 1)
display(fit)
println()
println(fixef(fit))
