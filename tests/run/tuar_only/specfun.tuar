# Special functions; expected output is Julia's (SpecialFunctions 2.5, LogExpFunctions 0.3.29,
# StatsFuns 1.5.1), recorded by running this file in Julia with those packages loaded.
xs = [0.1, 0.5, 1.0, 2.5, 7.3, 12.0, 30.5, 100.0, 1234.5]
for x in xs
    println(loggamma(x), " ", digamma(x), " ", trigamma(x), " ", erf(x / 10), " ", erfc(x / 10), " ", lstirling_asym(x))
end
for p in [1e-300, 1e-120, 1e-20, 0.001, 0.05, 0.3, 0.5, 0.7, 0.95, 0.999]
    println(erfinv(2p - 1), " ", erfcinv(2p), " ", log1pmx(p - 0.5), " ", logmxp1(p + 0.2), " ", log1mexp(-p), " ", logistic(10p - 3), " ", logit(p), " ", log1pexp(40p - 20))
end
for (a, b) in [(0.5, 0.5), (2.0, 3.0), (1.5, 9.0), (10.0, 20.0), (100.0, 300.5), (0.1, 50.0)]
    println(logbeta(a, b), " ", xlogy(a, b), " ", xlog1py(a, b / 1000))
end
# xlogy(x, y) is x * log(y): a negative y is log's DomainError even when x == 0 (as Julia)
for (f, x, y) in [(xlogy, 1.0, -2.0), (xlogy, 0.0, -1.0), (xlog1py, 0.0, -3.0)]
    try
        f(x, y)
    catch e
        println(typeof(e), " ", e.val)
    end
end
println(xlogy(0.0, 0.0), " ", xlog1py(0.0, -1.0), " ", xlogy.(0.0, [0.0, 2.0]))
