# J code of the jkernels R package. `j build --r .` compiles every `Base.@ccallable` function
# (and everything it calls) to C in src/ and writes the R functions to R/j_exports.R.
# This is also a valid Julia file.

# --- logistic regression -----------------------------------------------------------------------

log1pexp_(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

Base.@ccallable function logistic_ll(y::Vector{Float64}, X::Matrix{Float64}, beta::Vector{Float64})::Float64
    size(X, 1) == length(y) || error("X must have one row per observation")
    size(X, 2) == length(beta) || error("X must have one column per coefficient")
    eta = X * beta
    s = 0.0
    for i in eachindex(y)
        s += y[i] * eta[i] - log1pexp_(eta[i])
    end
    s
end

Base.@ccallable function logistic_grad(y::Vector{Float64}, X::Matrix{Float64}, beta::Vector{Float64})::Vector{Float64}
    eta = X * beta
    g = zeros(length(beta))
    for j in 1:size(X, 2)
        s = 0.0
        for i in eachindex(y)
            s += X[i, j] * (y[i] - logistic(eta[i]))
        end
        g[j] = s
    end
    g
end

# --- random-walk Metropolis for the mean and log-sd of a normal sample -------------------------

function normal_lp(y, mu, logsd)
    sd = exp(logsd)
    s = 0.0
    for v in y
        s += -0.5 * ((v - mu) / sd)^2
    end
    s - length(y) * logsd - 0.5 * mu^2 / 100.0
end

# rand()/randn() use R's generator in the package, so set.seed() makes runs reproducible
Base.@ccallable function rwmh_normal(y::Vector{Float64}, n::Int, step::Float64)::Matrix{Float64}
    draws = zeros(n, 2)
    mu = 0.0
    logsd = 0.0
    lp = normal_lp(y, mu, logsd)
    for t in 1:n
        mu2 = mu + step * randn()
        logsd2 = logsd + step * randn()
        lp2 = normal_lp(y, mu2, logsd2)
        if log(rand()) < lp2 - lp
            mu, logsd, lp = mu2, logsd2, lp2
        end
        draws[t, 1] = mu
        draws[t, 2] = exp(logsd)
    end
    draws
end

# --- a struct returned to R as a named list --------------------------------------------------------

struct Summary
    n::Int
    mean::Float64
    sd::Float64
    min::Float64
    max::Float64
end

Base.@ccallable function summary_stats(x::Vector{Float64})::Summary
    n = length(x)
    n > 1 || error("need at least two values")
    m = sum(x) / n
    v = 0.0
    for e in x
        v += (e - m)^2
    end
    Summary(n, m, sqrt(v / (n - 1)), minimum(x), maximum(x))
end
