# Precompile workload: run at build time (j-cli/build.rs) with every call compiled, and the
# native code of everything it compiles (each call and its whole call tree) built into `j`.
# A user's call with the same argument types (Float64 / Int64, the same distribution type) then
# runs native code from its first call, and user code compiled by the JIT calls it directly.
#
# Add calls here for standard-library functions people call in hot code. Calls must not fail.

rng = default_rng()
xf = 0.7
xi = 3
v = [0.1, 0.5, 2.0]
vi = [0, 1, 3]

# constructors, as people write them
Normal(); Normal(0, 1); Normal(0.0, 1.0); Normal(0, 1.0); Normal(0.0, 1)
Uniform(); Uniform(0, 1); Uniform(0.0, 1.0)
Exponential(); Exponential(2); Exponential(2.0)
Gamma(2, 3); Gamma(2.0, 3.0); Gamma(2.0)
Beta(2, 3); Beta(2.0, 3.0)
LogNormal(0, 1); LogNormal(0.0, 1.0)
Cauchy(0, 1); Cauchy(0.0, 1.0)
Chisq(3); Chisq(3.0)
TDist(4); TDist(4.0)
Laplace(0, 1); Laplace(0.0, 1.0)
Logistic(0, 1); Logistic(0.0, 1.0)
Weibull(1.5, 2); Weibull(1.5, 2.0)
Bernoulli(0.3)
Binomial(10, 0.3); Binomial(10)
Poisson(3); Poisson(3.5)
NegativeBinomial(3, 0.4); NegativeBinomial(3.0, 0.4)
Geometric(0.2)
DiscreteUniform(1, 6)
FDist(3, 7); FDist(3.0, 7.0); InverseGamma(2, 3); InverseGamma(2.0, 3.0); InverseGaussian(1.0, 2.0); BernoulliLogit(0.3)

continuous = (Normal(0.0, 1.0), Uniform(0.0, 1.0), Exponential(1.0), Gamma(2.0, 1.0), Gamma(0.5, 1.0),
              Beta(2.0, 3.0), LogNormal(0.0, 1.0), Cauchy(0.0, 1.0), Chisq(3.0), TDist(4.0),
              Laplace(0.0, 1.0), Logistic(0.0, 1.0), Weibull(1.5, 1.0), FDist(3.0, 7.0), InverseGamma(2.0, 3.0),
              InverseGaussian(1.0, 2.0))
for d in continuous
    pdf(d, xf); logpdf(d, xf); cdf(d, xf); ccdf(d, xf); logcdf(d, xf); logccdf(d, xf)
    pdf(d, xi); logpdf(d, xi); cdf(d, xi); ccdf(d, xi)
    quantile(d, 0.3); cquantile(d, 0.3)
    mean(d); var(d); std(d); median(d); params(d); minimum(d); maximum(d); insupport(d, xf)
    rand(d); rand(rng, d); rand(d, 3); rand(rng, d, 3)
    loglikelihood(d, v); loglikelihood(d, xf)
end

discrete = (Bernoulli(0.3), Binomial(10, 0.3), Binomial(200, 0.6), Poisson(3.5), Poisson(40.0),
            NegativeBinomial(3.0, 0.4), Geometric(0.2), DiscreteUniform(1, 6), BernoulliLogit(0.3))
for d in discrete
    pdf(d, xi); logpdf(d, xi); cdf(d, xi); ccdf(d, xi)
    pdf(d, xf); logpdf(d, xf); cdf(d, xf)
    quantile(d, 0.3)
    mean(d); var(d); std(d); params(d); minimum(d); insupport(d, xi)
    rand(d); rand(rng, d); rand(d, 3)
    loglikelihood(d, vi); loglikelihood(d, xi)
end

# the density functions people call directly
normpdf(xf); normlogpdf(xf); normcdf(xf); normccdf(xf); normlogcdf(xf); norminvcdf(0.3)
normpdf(0.0, 1.0, xf); normlogpdf(0.0, 1.0, xf); normcdf(0.0, 1.0, xf)
gammalogpdf(2.0, 1.0, xf); betalogpdf(2.0, 3.0, 0.4); poislogpdf(3.5, 2); binomlogpdf(10, 0.3, 2)
tdistlogpdf(4.0, xf)

# models: the per-observation IRLS loops and the small dense solves of lm/glm, for the usual
# families and links (a first `glm` fit then runs native code)
Xp = hcat(ones(6), [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
yb = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
yc = [1.0, 0.0, 2.0, 3.0, 2.0, 5.0]
lm(Xp, yc); glm(Xp, yc, Normal())
glm(Xp, yb, Binomial()); glm(Xp, yb, Binomial(), ProbitLink()); glm(Xp, yb, Bernoulli())
glm(Xp, yc, Poisson()); glm(Xp, yc .+ 1.0, Gamma()); glm(Xp, yc .+ 1.0, Gamma(), LogLink())
glm(Xp, yc, NegativeBinomial(2.0), LogLink())
# the display of results (its number formatting and forest glyphs)
df_p = DataFrame(y = yb, x = Xp[:, 2], g = ["a", "b", "a", "b", "a", "b"])
_glm_text(_ui_plain(), glm(@formula(y ~ x + g), df_p, Binomial())); _lm_text(_ui_plain(), lm(@formula(y ~ x + g), df_p))
_glm_text(_UI(true, 100), glm(Xp, yc, Poisson()))
