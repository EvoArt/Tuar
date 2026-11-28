# brm: Bayesian regression models (stdlib/brms.j + crates/j-vm/src/bayes). J-only: the output is
# J's own (checked by hand against the simulation truth and, for the benchmark data sets, against
# brms; see docs/brm.md). Draws depend only on the seed, not on the number of threads.
using Random, DataFrames
Random.seed!(3)
n = 300
x = randn(n)
gi = rand(1:12, n)
a = 0.5 .* randn(12)
g = ["g" * lpad(string(k), 2, "0") for k in gi]
y = [rand(Poisson(exp(0.3 + 0.6 * x[i] + a[gi[i]]))) for i in 1:n]
d = DataFrame(y = y, x = x, g = g)

# the summary without its timing line
function show_fit(fit)
    for l in split(sprint(show, fit), "\n")
        occursin("sampled in", l) || println(l)
    end
end

fit = brm(y ~ x + (1 | g), d, Poisson(); chains = 2, iter = 600, seed = 11)
show_fit(fit)
println()
println(prior_summary(fit))
println(fixef(fit))
println(size(fit.draws), " ", length(variables(fit)), " ", variables(fit)[1:4])
println(size(posterior_epred(fit)), " ", size(log_lik(fit)), " ", size(posterior_linpred(fit)))
f = fitted(fit)
println(nrow(f), " ", round(f.Estimate[1]; digits = 2))
nd = DataFrame(x = [0.0, 1.0], g = ["g01", "g01"])
println(size(posterior_epred(fit; newdata = nd)))
println(length(fit["b_x"]), " ", round(sum(fit["b_x"]) / length(fit["b_x"]); digits = 2))
println(nrow(ranef(fit)), " ", names(as_draws_df(fit))[end - 3:end])

# brms's syntax: family keyword, priors as prior(...) or by parameter name
fit2 = brm(@formula(y ~ x + (1 | g)), d; family = poisson(), chains = 2, iter = 400, seed = 2,
           prior = [prior("normal(0, 1)"; class = :b), prior(Exponential(1); class = :sd)])
println(prior_summary(fit2))
fit3 = brm(y ~ x + (1 | g), d, Poisson(); chains = 1, iter = 300, seed = 2,
           prior = (b_x = Normal(0, 0.5), Intercept = "normal(0, 2)", sd_g = "exponential(2)"))
println(prior_summary(fit3))

# correlated intercepts and slopes, gaussian
Random.seed!(5)
xs = randn(n)
u = randn(12)
v = 0.3 .* randn(12)
yg = [1.0 + (0.5 + v[gi[i]]) * xs[i] + 0.7 * u[gi[i]] + randn() for i in 1:n]
dg = DataFrame(y = yg, x = xs, g = g)
fg = brm(y ~ x + (1 + x | g), dg; chains = 2, iter = 600, seed = 4)
show_fit(fg)
println()

# binomial with trials, uncorrelated group terms
tr = rand(5:15, n)
yb = [rand(Binomial(tr[i], logistic(-0.2 + 0.8 * xs[i]))) for i in 1:n]
db = DataFrame(y = yb, n = tr, x = xs, g = g)
fb = brm(y | trials(n) ~ x + (1 + x || g), db, Binomial(); chains = 2, iter = 400, seed = 9)
println(variables(fb)[1:5])
println(round(sum(fb["b_x"]) / length(fb["b_x"]); digits = 2))

# nuts on any log density with a gradient (here by hand; `value_and_gradient` gives one by AD)
lpg(θ) = (-0.5 * ((θ[1] - 1.0)^2 + (θ[2] + 2.0)^2 / 4), [-(θ[1] - 1.0), -(θ[2] + 2.0) / 4])
ch = nuts(lpg, zeros(2); chains = 2, iter = 1000, seed = 3, names = ["mu", "nu"])
for l in split(sprint(show, ch), "\n")
    occursin("step size", l) || println(l)
end

# errors
try
    brm(y ~ x, d, Poisson(), IdentityLink())
catch e
    println(e)
end
try
    brm(y ~ x, d, Poisson(); prior = prior("normal(0, 1)"; class = :sigma))
catch e
    println(e)
end
try
    brm(y ~ x, d, Poisson(); prior = prior("wobble(0, 1)"))
catch e
    println(e)
end
try
    posterior_epred(fit; newdata = DataFrame(x = [0.0], g = ["zz"]))
catch e
    println(e)
end
