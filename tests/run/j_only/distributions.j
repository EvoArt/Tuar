# Distributions: expected output is Julia's (Distributions 0.25.123, StatsFuns 1.5.1). Values
# J computes with its own incomplete gamma/beta functions are printed rounded (`r`).
using Distributions, Random

r(x) = round(x; sigdigits = 11)

ds = [Normal(1, 2), Normal(), Uniform(-1, 3), Exponential(2.5), Gamma(2.5, 1.5), Gamma(0.4, 2.0),
      Gamma(1, 3), Beta(2, 3), Beta(0.5, 0.7), LogNormal(0.3, 0.8), Cauchy(1, 2), Chisq(3),
      TDist(4.5), Laplace(1, 2), Logistic(-1, 0.5), Weibull(1.5, 2)]
for d in ds
    println(d)
    # Weibull's moments use gamma(x): Julia calls openlibm's tgamma, J musl's (1 ulp apart)
    m = d isa Weibull ? r : identity
    println("  mean ", m(mean(d)), " var ", m(var(d)), " std ", m(std(d)))
    println("  params ", params(d), " min ", minimum(d), " max ", maximum(d))
end

# densities: bit-exact formulas
xs = [-1.5, 0.0, 0.3, 1.0, 2.7, 10.0]
for d in ds
    println(d, " logpdf ", [logpdf(d, x) for x in xs])
    println(d, " pdf ", [pdf(d, x) for x in xs])
end

# cdfs and quantiles
for d in [Normal(1, 2), Normal(), Uniform(-1, 3), Exponential(2.5), LogNormal(0.3, 0.8), Cauchy(1, 2), Laplace(1, 2), Logistic(-1, 0.5), Weibull(1.5, 2)]
    println(d, " cdf ", [cdf(d, x) for x in xs])
    println(d, " ccdf ", [ccdf(d, x) for x in xs])
    println(d, " quantile ", [quantile(d, p) for p in [0.001, 0.1, 0.5, 0.75, 0.999]])
end
for d in [Normal(1, 2), Exponential(2.5), Logistic(-1, 0.5), Weibull(1.5, 2)]
    println(d, " logcdf ", [logcdf(d, x) for x in xs])
    println(d, " logccdf ", [logccdf(d, x) for x in xs])
end
for d in [Gamma(2.5, 1.5), Gamma(0.4, 2.0), Beta(2, 3), Beta(0.5, 0.7), Chisq(3), TDist(4.5)]
    println(d, " cdf ", [r(cdf(d, x)) for x in xs])
    println(d, " quantile ", [r(quantile(d, p)) for p in [0.001, 0.1, 0.5, 0.75, 0.999]])
end

# discrete
dd = [Bernoulli(0.3), Binomial(10, 0.3), Binomial(200, 0.7), Poisson(3.5), Poisson(40.0),
      NegativeBinomial(3, 0.4), Geometric(0.2), DiscreteUniform(1, 6)]
ks = [-1, 0, 1, 3, 7, 150]
for d in dd
    println(d)
    println("  mean ", mean(d), " var ", var(d), " params ", params(d), " mode ", mode(d))
    println("  logpdf ", [logpdf(d, k) for k in ks])
    println("  pdf ", [pdf(d, k) for k in ks])
    println("  cdf ", [r(cdf(d, k)) for k in ks])
    println("  quantile ", [quantile(d, p) for p in [0.0, 0.01, 0.3, 0.5, 0.9, 0.999]])
end

# random draws: same seed, same numbers as Julia
Random.seed!(123)
for d in vcat(ds, dd)
    println(d, " rand ", rand(d), " ", rand(d, 4))
end
Random.seed!(7)
println(rand(Binomial(30, 0.5), 5))
println(rand(Binomial(1000, 0.02), 5))
println(rand(Binomial(1000, 0.97), 5))
println(rand(Poisson(2.0), 8))
println(rand(Poisson(120.0), 8))
println(rand(Gamma(7.5, 0.2), 3))
println(rand(Beta(4, 0.5), 3))
rng = Xoshiro(42)
println(rand(rng, Normal(5, 0.1)), " ", rand(rng, Gamma(3, 1), 2), " ", rand(rng, Poisson(9)))

# loglikelihood, broadcasting, errors
x = [0.5, 1.5, 2.5]
println(loglikelihood(Normal(1, 2), x), " ", logpdf.(Normal(1, 2), x), " ", sum(logpdf.(Poisson(2), [0, 1, 2])))
println(quantile.(Normal(), [0.025, 0.975]))
try
    Normal(0, -1)
catch e
    println(e)
end
try
    Uniform(2, 1)
catch e
    println(e)
end
