# Linear regression by hand: simulate data, fit by least squares, standard errors, t tests,
# R². Runs unchanged in J and in Julia (with Distributions installed).
#
#     j examples/regression.j
using LinearAlgebra, Random, Distributions, Printf

Random.seed!(2024)
n = 500
x1 = randn(n)
x2 = rand(Uniform(0, 10), n)
group = rand(Bernoulli(0.3), n)
y = 1.5 .+ 2.0 .* x1 .- 0.3 .* x2 .+ 0.8 .* group .+ rand(Normal(0, 1.2), n)

X = [ones(n) x1 x2 group]          # design matrix (Bool column becomes 0/1)
names = ["(Intercept)", "x1", "x2", "group"]

β = X \ y                           # least squares (QR)
res = y - X * β
p = size(X, 2)
σ² = res'res / (n - p)               # residual variance
V = σ² * inv(X'X)                    # covariance of β
se = sqrt.(diag(V))
t = β ./ se
pval = 2 .* ccdf.(TDist(n - p), abs.(t))
R² = 1 - res'res / sum(abs2, y .- mean(y))

println("Coefficients:")
@printf("%-12s %10s %10s %8s %10s\n", "", "Estimate", "Std.Error", "t", "Pr(>|t|)")
for j in 1:p
    @printf("%-12s %10.4f %10.4f %8.2f %10.2e\n", names[j], β[j], se[j], t[j], pval[j])
end
@printf("\nResidual standard error: %.4f on %d degrees of freedom\n", sqrt(σ²), n - p)
@printf("R-squared: %.4f\n", R²)

# the same fit through the normal equations and a Cholesky factorization
C = cholesky(Symmetric(X'X))
β2 = C \ (X'y)
println("max |β(QR) - β(Cholesky)| = ", maximum(abs.(β - β2)) < 1e-10 ? "< 1e-10" : "large")
