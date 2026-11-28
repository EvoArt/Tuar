# FDist, InverseGamma, InverseGaussian, BernoulliLogit. The numbers agree exactly with Julia's
# (Distributions 0.25.135, StatsFuns 2.3.1; checked on the cluster). The .out is J's: distributions
# print in Distributions 0.25.123's form (`FDist{Float64}(ν1=3.0, ν2=7.0)`), as all of J's do,
# while 0.25.135 prints `FDist(3.0, 7.0)`. Values J computes with its own incomplete gamma/beta
# functions or Newton iterations are printed rounded (`r`).
using Distributions, Random, StatsFuns

r(x) = round(x; sigdigits = 10)

for d in [FDist(3, 7), FDist(0.5, 12.5), FDist(40, 2)]
    println(d, " ", mean(d), " ", var(d), " ", mode(d), " ", params(d))
    for x in [0.0, 0.3, 1.0, 2.5, 30.0]
        println("  ", x, " ", logpdf(d, x), " ", pdf(d, x), " ", r(cdf(d, x)), " ", r(ccdf(d, x)))
    end
    println("  q ", r(quantile(d, 0.1)), " ", r(quantile(d, 0.5)), " ", r(quantile(d, 0.975)))
end
println(logpdf(FDist(3, 7), -1.0), " ", logpdf(FDist(3, 7), 1e300), " ", logpdf(FDist(2, 3), 1e-320))

for d in [InverseGamma(2.5, 1.5), InverseGamma(0.7, 3.0), InverseGamma(5.0)]
    println(d, " ", mean(d), " ", var(d), " ", mode(d), " ", params(d), " ", shape(d), " ", scale(d))
    for x in [0.2, 1.0, 4.0]
        println("  ", x, " ", logpdf(d, x), " ", pdf(d, x), " ", r(cdf(d, x)), " ", r(ccdf(d, x)), " ", r(logcdf(d, x)))
    end
    println("  q ", r(quantile(d, 0.05)), " ", r(quantile(d, 0.5)), " ", r(cquantile(d, 0.05)))
end

for d in [InverseGaussian(1.0, 2.0), InverseGaussian(3.0, 0.5), InverseGaussian(2.0)]
    println(d, " ", mean(d), " ", var(d), " ", mode(d), " ", params(d))
    for x in [0.1, 1.0, 5.0]
        println("  ", x, " ", logpdf(d, x), " ", pdf(d, x), " ", r(cdf(d, x)), " ", r(ccdf(d, x)), " ", r(logcdf(d, x)), " ", r(logccdf(d, x)))
    end
    println("  q ", r(quantile(d, 0.25)), " ", r(quantile(d, 0.9)))
end

for d in [BernoulliLogit(0.3), BernoulliLogit(-40.0), BernoulliLogit(25.0), BernoulliLogit()]
    println(d, " ", succprob(d), " ", failprob(d), " ", mean(d), " ", var(d), " ", mode(d), " ", median(d))
    println("  ", logpdf(d, 0), " ", logpdf(d, 1), " ", logpdf(d, true), " ", pdf(d, 1), " ", logpdf(d, 2), " ", cdf(d, 0), " ", ccdf(d, 0), " ", quantile(d, 0.5))
end

Random.seed!(42)
println(rand(FDist(3, 7)), " ", rand(InverseGamma(2.5, 1.5)), " ", rand(InverseGaussian(1.0, 2.0)), " ", rand(BernoulliLogit(0.3)))
rng = Xoshiro(7)
println(rand(rng, FDist(3, 7), 3), " ", rand(rng, InverseGamma(2.5, 1.5), 3), " ", rand(rng, InverseGaussian(3.0, 0.5), 3), " ", rand(rng, BernoulliLogit(0.3), 5))
println(sum(logpdf.(BernoulliLogit.([-1.0, 0.0, 2.0]), [0, 1, 1])))
println(logaddexp(1.0, 2.0), " ", logaddexp(-Inf, 0.0), " ", logsubexp(2.0, 1.0), " ", logaddexp(Inf, Inf))
