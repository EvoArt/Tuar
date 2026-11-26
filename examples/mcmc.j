# Bayesian inference with a random-walk Metropolis sampler: Poisson counts with a log-linear
# rate, Normal priors. The log-density and the sampler loop are compiled by J's JIT.
#
#     j examples/mcmc.j
using Random, Distributions, Statistics, Printf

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

function rwmh(x, counts, iters, step)
    a, b = 0.0, 0.0
    lp = logpost(a, b, x, counts)
    as = zeros(iters)
    bs = zeros(iters)
    accepted = 0
    for t in 1:iters
        a2 = a + step * randn()
        b2 = b + step * randn()
        lp2 = logpost(a2, b2, x, counts)
        if log(rand()) < lp2 - lp
            a, b, lp = a2, b2, lp2
            accepted += 1
        end
        as[t] = a
        bs[t] = b
    end
    as, bs, accepted / iters
end

t0 = time_ns()
as, bs, acc = rwmh(x, counts, 20_000, 0.05)
t = (time_ns() - t0) / 1e9
keep = 5001:20_000
@printf("acceptance rate %.2f\n", acc)
for (name, s) in (("a", as[keep]), ("b", bs[keep]))
    q = quantile(s, [0.025, 0.5, 0.975])
    @printf("%s: mean %.3f  sd %.3f  95%% CI [%.3f, %.3f]\n", name, mean(s), std(s), q[1], q[3])
end
@printf("(20000 iterations x %d observations in %.2f s)\n", n, t)
