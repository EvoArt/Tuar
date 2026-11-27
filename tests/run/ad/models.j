# Derivatives of statistical models against hand-written ones (the acceptance tests of
# autodiff.MD): the Poisson log posterior of examples/mcmc.j and the logistic log likelihood of
# examples/logistic.j, with forward mode, Jacobians and Hessians.
using Random, Distributions, LinearAlgebra, StatsFuns

Random.seed!(11)
n = 300
x = rand(Normal(0, 1), n)
counts = [rand(Poisson(exp(0.5 + 0.8 * xi))) for xi in x]
function logpost(a, b, x, counts)
    lp = logpdf(Normal(0, 5), a) + logpdf(Normal(0, 5), b)
    for i in eachindex(x)
        lp += logpdf(Poisson(exp(a + b * x[i])), counts[i])
    end
    lp
end
obj(θ, x, counts) = logpost(θ[1], θ[2], x, counts)
for θ in ([0.4, 0.7], [0.0, 0.0], [1.0, -0.5])
    v, g = value_and_gradient(obj, θ, x, counts)
    λ = exp.(θ[1] .+ θ[2] .* x)
    r = counts .- λ
    score = [sum(r) - θ[1] / 25, dot(x, r) - θ[2] / 25]
    info = [sum(λ) + 1 / 25 dot(x, λ); dot(x, λ) sum(x .^ 2 .* λ) + 1 / 25]
    println(v == obj(θ, x, counts), " ", g ≈ score, " ", hessian(obj, θ, x, counts) ≈ -info)
end
println(gradient(obj, [0.4, 0.7], x, counts))

Random.seed!(7)
m = 200
age = rand(Uniform(20, 80), m)
dose = rand(Poisson(3.0), m)
X = [ones(m) age dose]
y = [rand(Bernoulli(logistic(-4.0 + 0.05 * a + 0.4 * d))) ? 1.0 : 0.0 for (a, d) in zip(age, dose)]
function loglik(β, X, y)
    η = X * β
    sum(y .* η .- log1pexp.(η))
end
for β in ([-3.0, 0.04, 0.3], [0.0, 0.0, 0.0], [-5.0, 0.07, 0.5])
    μ = logistic.(X * β)
    w = μ .* (1 .- μ)
    g = gradient(loglik, β, X, y)
    H = hessian(loglik, β, X, y)
    v = [1.0, -0.01, 0.2]
    println(g ≈ X' * (y .- μ), " ", H ≈ -(X' * (w .* X)), " ", H ≈ H', " ", hvp(loglik, β, v, X, y) ≈ -(X' * (w .* (X * v))))
end

# forward mode: directional derivatives agree with the gradient
β = [-3.0, 0.04, 0.3]
v = [0.5, 0.01, -0.2]
val, dv = jvp(loglik, β, v, X, y)
println(val == loglik(β, X, y), " ", dv ≈ dot(gradient(loglik, β, X, y), v))
println(derivative(t -> t^3, 2.0), " ", hessian(t -> t^3, 2.0), " ", derivative(sin, 0.0))

# a non-square Jacobian: orientation and dot(J v, w) = dot(v, J'w)
f2(t) = [t[1]^2, t[1] * t[2], sin(t[2])]
J = jacobian(f2, [1.0, 2.0])
println(size(J), " ", J ≈ [2.0 0.0; 2.0 1.0; 0.0 cos(2.0)])
p = [1.0, 2.0]
vv = [0.3, -0.7]
ww = [1.0, 2.0, -1.0]
_, Jv = jvp(f2, p, vv)
_, Jtw = vjp(f2, p, ww)
println(dot(Jv, ww) ≈ dot(vv, Jtw), " ", Jtw ≈ J' * ww)

# a two-parameter likelihood with a nonzero mixed partial
nl(θ, z) = sum(normlogpdf.(θ[1], exp(θ[2]), z))
z = [0.3, -1.2, 2.5, 0.9]
H = hessian(nl, [0.1, 0.2], z)
σ = exp(0.2)
println(H ≈ [-length(z) / σ^2 -2 * sum(z .- 0.1) / σ^2; -2 * sum(z .- 0.1) / σ^2 -2 * sum((z .- 0.1) .^ 2) / σ^2])
