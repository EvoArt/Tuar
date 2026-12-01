# Cold start of everyday statistics: densities, cdfs, quantiles and draws, run as a fresh process
# (tools/cluster/run_cold.sh times whole runs). Valid Julia too (with Distributions).
using Distributions, Random
Random.seed!(1)
d = Normal(10, 2)
println(pdf(d, 11.5), " ", cdf(d, 11.5), " ", quantile(d, 0.975))
println(logpdf(Poisson(3), 5), " ", cdf(Binomial(20, 0.3), 7), " ", quantile(Gamma(2, 3), 0.5), " ", ccdf(TDist(10), 2.1))
x = rand(d, 1000)
println(sum(logpdf.(d, x)), " ", mean(x), " ", std(x))
