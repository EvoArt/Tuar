# Univariate distributions: the Distributions.jl API (types, pdf/logpdf/cdf/quantile, moments,
# rand). Formulas and samplers follow Distributions.jl 0.25 / StatsFuns.jl 1.5 operation for
# operation, so densities and random draws match Julia's for the same seed. CDFs and quantiles
# that Julia computes with Rmath or SpecialFunctions' incomplete gamma/beta use J's own
# implementations (accurate to ~1e-14, not always the same last bit).
#
# Parameters are Float64 (Int for counts): Normal(1, 2) is Julia's Normal{Float64}.

abstract type Distribution end
abstract type UnivariateDistribution <: Distribution end
abstract type ContinuousUnivariateDistribution <: UnivariateDistribution end
abstract type DiscreteUnivariateDistribution <: UnivariateDistribution end

const _log2π = 1.8378770664093456
const _logπ = 1.1447298858494002
const _invsqrt2 = 0.7071067811865476
const _invsqrt2π = 0.3989422804014327
const _sqrt2 = 1.4142135623730951
const _logtwo = 0.6931471805599453
const _loghalf = -0.6931471805599453
const _invπ = 0.3183098861837907

# Distributions' @check_args: _check_dom(cond, name, value, condition) and _check_arg(cond, name,
# condition) are builtins (so compiled code can call them).

# ----------------------------------------------------------------------------- generic methods

pdf(d::UnivariateDistribution, x::Real) = exp(logpdf(d, x))
ccdf(d::UnivariateDistribution, x::Real) = 1 - cdf(d, x)
logcdf(d::UnivariateDistribution, x::Real) = log(cdf(d, x))
logccdf(d::UnivariateDistribution, x::Real) = log(ccdf(d, x))
cquantile(d::UnivariateDistribution, p::Real) = quantile(d, 1 - p)
std(d::UnivariateDistribution) = sqrt(var(d))
insupport(d::UnivariateDistribution, x::Real) = minimum(d) <= x <= maximum(d)
loglikelihood(d::UnivariateDistribution, x::Real) = logpdf(d, x)
function loglikelihood(d::UnivariateDistribution, xs::AbstractArray)
    s = 0.0
    for x in xs
        s += logpdf(d, x)
    end
    s
end
succprob(d::DiscreteUnivariateDistribution) = d.p
failprob(d::DiscreteUnivariateDistribution) = 1 - d.p

rand(d::UnivariateDistribution) = rand(default_rng(), d)
rand(d::UnivariateDistribution, n::Integer) = rand(default_rng(), d, n)
rand(d::UnivariateDistribution, m::Integer, n::Integer) = rand(default_rng(), d, m, n)
rand(d::UnivariateDistribution, dims::Tuple) = rand(default_rng(), d, dims...)
rand(rng::AbstractRNG, d::UnivariateDistribution, dims::Tuple) = rand(rng, d, dims...)
# fallback: inversion
rand(rng::AbstractRNG, d::ContinuousUnivariateDistribution) = quantile(d, rand(rng))
function rand(rng::AbstractRNG, d::ContinuousUnivariateDistribution, n::Integer)
    x = zeros(n)
    for i in 1:n
        x[i] = rand(rng, d)
    end
    x
end
function rand(rng::AbstractRNG, d::DiscreteUnivariateDistribution, n::Integer)
    x = zeros(Int, n)
    for i in 1:n
        x[i] = rand(rng, d)
    end
    x
end
rand(rng::AbstractRNG, d::UnivariateDistribution, m::Integer, n::Integer) = reshape(rand(rng, d, m * n), m, n)

# discrete quantile by search: the smallest k in the support with cdf(d, k) >= p
function _discrete_quantile(d::DiscreteUnivariateDistribution, p::Real, guess)
    0 <= p <= 1 || throw(DomainError(p, "quantile: p must be in [0, 1]"))
    lo = minimum(d)
    p == 0 && return lo
    k = max(lo, floor(Int, guess))
    if cdf(d, k) >= p
        while k > lo && cdf(d, k - 1) >= p
            k -= 1
        end
    else
        k += 1
        while cdf(d, k) < p
            k += 1
        end
    end
    k
end

# ------------------------------------------------------------------------------------- Normal

struct Normal <: ContinuousUnivariateDistribution
    μ::Float64
    σ::Float64
    function Normal(μ::Real, σ::Real)
        _check_dom(σ >= 0, "Normal", float(σ), "σ >= zero(σ)")
        new(μ, σ)
    end
end
Normal(μ::Real) = Normal(μ, 1.0)
Normal() = Normal(0.0, 1.0)
const Gaussian = Normal
Base.show(io::IO, d::Normal) = print(io, "Normal{Float64}(μ=", d.μ, ", σ=", d.σ, ")")
params(d::Normal) = (d.μ, d.σ)
location(d::Normal) = d.μ
scale(d::Normal) = d.σ
mean(d::Normal) = d.μ
median(d::Normal) = d.μ
mode(d::Normal) = d.μ
var(d::Normal) = abs2(d.σ)
std(d::Normal) = d.σ
skewness(d::Normal) = 0.0
kurtosis(d::Normal) = 0.0
entropy(d::Normal) = (_log2π + 1) / 2 + log(d.σ)
minimum(d::Normal) = -Inf
maximum(d::Normal) = Inf
insupport(d::Normal, x::Real) = true

normpdf(z::Real) = exp(-abs2(z) / 2) * _invsqrt2π
normlogpdf(z::Real) = -(abs2(z) + _log2π) / 2
normcdf(z::Real) = erfc(-z * _invsqrt2) / 2
normccdf(z::Real) = erfc(z * _invsqrt2) / 2
normlogcdf(z::Real) = z < -1.0 ? log(erfcx(-z * _invsqrt2) / 2) - abs2(z) / 2 : log1p(-erfc(z * _invsqrt2) / 2)
normlogccdf(z::Real) = z > 1.0 ? log(erfcx(z * _invsqrt2) / 2) - abs2(z) / 2 : log1p(-erfc(-z * _invsqrt2) / 2)
norminvcdf(p::Real) = -erfcinv(2 * p) * _sqrt2
norminvccdf(p::Real) = erfcinv(2 * p) * _sqrt2
function normpdf(μ::Real, σ::Real, x::Real)
    if σ == 0
        if x == μ
            z = (x - μ) / 1.0
        else
            z = (x - μ) / σ
            σ = 1.0
        end
    else
        z = (x - μ) / σ
    end
    normpdf(z) / σ
end
function normlogpdf(μ::Real, σ::Real, x::Real)
    if σ == 0
        if x == μ
            z = (x - μ) / 1.0
        else
            z = (x - μ) / σ
            σ = 1.0
        end
    else
        z = (x - μ) / σ
    end
    normlogpdf(z) - log(σ)
end
_normz(μ, σ, x) = σ == 0 && x == μ ? (1.0 - 0.0) / σ : (x - μ) / σ
normcdf(μ::Real, σ::Real, x::Real) = normcdf(_normz(μ, σ, x))
normccdf(μ::Real, σ::Real, x::Real) = normccdf(_normz(μ, σ, x))
normlogcdf(μ::Real, σ::Real, x::Real) = normlogcdf(_normz(μ, σ, x))
normlogccdf(μ::Real, σ::Real, x::Real) = normlogccdf(_normz(μ, σ, x))
_normx(μ, σ, z) = isinf(z) && σ == 0 ? μ + 1.0 * z : μ + σ * z
norminvcdf(μ::Real, σ::Real, p::Real) = _normx(μ, σ, norminvcdf(p))
norminvccdf(μ::Real, σ::Real, p::Real) = _normx(μ, σ, norminvccdf(p))

pdf(d::Normal, x::Real) = normpdf(d.μ, d.σ, x)
logpdf(d::Normal, x::Real) = normlogpdf(d.μ, d.σ, x)
cdf(d::Normal, x::Real) = normcdf(d.μ, d.σ, x)
ccdf(d::Normal, x::Real) = normccdf(d.μ, d.σ, x)
logcdf(d::Normal, x::Real) = normlogcdf(d.μ, d.σ, x)
logccdf(d::Normal, x::Real) = normlogccdf(d.μ, d.σ, x)
quantile(d::Normal, p::Real) = norminvcdf(d.μ, d.σ, p)
cquantile(d::Normal, p::Real) = norminvccdf(d.μ, d.σ, p)
rand(rng::AbstractRNG, d::Normal) = muladd(d.σ, randn(rng), d.μ)
function rand(rng::AbstractRNG, d::Normal, n::Integer)
    x = randn(rng, n)
    for i in 1:n
        x[i] = muladd(d.σ, x[i], d.μ)
    end
    x
end

# ------------------------------------------------------------------------------------ Uniform

struct Uniform <: ContinuousUnivariateDistribution
    a::Float64
    b::Float64
    function Uniform(a::Real, b::Real)
        _check_arg(a < b, "Uniform", "a < b")
        new(a, b)
    end
end
Uniform() = Uniform(0.0, 1.0)
Base.show(io::IO, d::Uniform) = print(io, "Uniform{Float64}(a=", d.a, ", b=", d.b, ")")
params(d::Uniform) = (d.a, d.b)
location(d::Uniform) = d.a
scale(d::Uniform) = d.b - d.a
mean(d::Uniform) = d.a / 2 + d.b / 2
median(d::Uniform) = mean(d)
mode(d::Uniform) = mean(d)
var(d::Uniform) = (w = d.b - d.a; w^2 / 12)
skewness(d::Uniform) = 0.0
kurtosis(d::Uniform) = -6 / 5
entropy(d::Uniform) = log(d.b - d.a)
minimum(d::Uniform) = d.a
maximum(d::Uniform) = d.b
pdf(d::Uniform, x::Real) = insupport(d, x) ? inv(d.b - d.a) : 0.0
logpdf(d::Uniform, x::Real) = insupport(d, x) ? -log(d.b - d.a) : -Inf
cdf(d::Uniform, x::Real) = clamp((x - d.a) / (d.b - d.a), 0, 1)
ccdf(d::Uniform, x::Real) = clamp((d.b - x) / (d.b - d.a), 0, 1)
quantile(d::Uniform, p::Real) = d.a + p * (d.b - d.a)
cquantile(d::Uniform, p::Real) = d.b + p * (d.a - d.b)
rand(rng::AbstractRNG, d::Uniform) = d.a + (d.b - d.a) * rand(rng)
function rand(rng::AbstractRNG, d::Uniform, n::Integer)
    x = rand(rng, n)
    for i in 1:n
        x[i] = d.a + x[i] * (d.b - d.a)
    end
    x
end

# -------------------------------------------------------------------------------- Exponential

struct Exponential <: ContinuousUnivariateDistribution
    θ::Float64
    function Exponential(θ::Real)
        _check_dom(θ > 0, "Exponential", float(θ), "θ > zero(θ)")
        new(θ)
    end
end
Exponential() = Exponential(1.0)
Base.show(io::IO, d::Exponential) = print(io, "Exponential{Float64}(θ=", d.θ, ")")
params(d::Exponential) = (d.θ,)
scale(d::Exponential) = d.θ
rate(d::Exponential) = inv(d.θ)
mean(d::Exponential) = d.θ
median(d::Exponential) = _logtwo * d.θ
mode(d::Exponential) = 0.0
var(d::Exponential) = d.θ^2
skewness(d::Exponential) = 2.0
kurtosis(d::Exponential) = 6.0
entropy(d::Exponential) = 1.0 + log(d.θ)
minimum(d::Exponential) = 0.0
maximum(d::Exponential) = Inf
_zval(d::Exponential, x::Real) = max(x / d.θ, 0)
function pdf(d::Exponential, x::Real)
    λ = rate(d)
    z = λ * exp(-λ * max(x, 0))
    x < 0 ? 0.0 : z
end
function logpdf(d::Exponential, x::Real)
    λ = rate(d)
    z = log(λ) - λ * x
    x < 0 ? -Inf : z
end
cdf(d::Exponential, x::Real) = -expm1(-_zval(d, x))
ccdf(d::Exponential, x::Real) = exp(-_zval(d, x))
logcdf(d::Exponential, x::Real) = log1mexp(-_zval(d, x))
logccdf(d::Exponential, x::Real) = -_zval(d, x)
quantile(d::Exponential, p::Real) = -(log1p(-p) * d.θ)
cquantile(d::Exponential, p::Real) = -(log(p) * d.θ)
rand(rng::AbstractRNG, d::Exponential) = randexp(rng) * d.θ
function rand(rng::AbstractRNG, d::Exponential, n::Integer)
    x = randexp(rng, n)
    for i in 1:n
        x[i] = x[i] * d.θ
    end
    x
end

# -------------------------------------------------------------------------------------- Gamma

struct Gamma <: ContinuousUnivariateDistribution
    α::Float64
    θ::Float64
    function Gamma(α::Real, θ::Real)
        _check_dom(α > 0, "Gamma", float(α), "α > zero(α)")
        _check_dom(θ > 0, "Gamma", float(θ), "θ > zero(θ)")
        new(α, θ)
    end
end
Gamma(α::Real) = Gamma(α, 1.0)
Gamma() = Gamma(1.0, 1.0)
Base.show(io::IO, d::Gamma) = print(io, "Gamma{Float64}(α=", d.α, ", θ=", d.θ, ")")
params(d::Gamma) = (d.α, d.θ)
shape(d::Gamma) = d.α
scale(d::Gamma) = d.θ
rate(d::Gamma) = 1 / d.θ
mean(d::Gamma) = d.α * d.θ
var(d::Gamma) = d.α * d.θ^2
skewness(d::Gamma) = 2 / sqrt(d.α)
kurtosis(d::Gamma) = 6 / d.α
mode(d::Gamma) = d.α >= 1 ? d.θ * (d.α - 1) : error("Gamma has no mode when shape < 1")
entropy(d::Gamma) = d.α + loggamma(d.α) + (1 - d.α) * digamma(d.α) + log(d.θ)
minimum(d::Gamma) = 0.0
maximum(d::Gamma) = Inf
median(d::Gamma) = quantile(d, 0.5)

function gammalogpdf(k::Real, θ::Real, x::Real)
    xθ = max(x, 0) / θ
    val = -loggamma(k) - log(θ) - xθ
    if isfinite(xθ)
        val += xlogy(k - 1, xθ)
    end
    x < 0 ? -Inf : val
end
gammapdf(k::Real, θ::Real, x::Real) = exp(gammalogpdf(k, θ, x))
gammacdf(k::Real, θ::Real, x::Real) = _gamma_p(k, max(0, x) / θ)
gammaccdf(k::Real, θ::Real, x::Real) = _gamma_q(k, max(0, x) / θ)
function gammalogcdf(k::Real, θ::Real, x::Real)
    l = _gamma_p(k, max(0, x) / θ)
    l < 0.7 ? log(l) : log1p(-_gamma_q(k, max(0, x) / θ))
end
function gammalogccdf(k::Real, θ::Real, x::Real)
    u = _gamma_q(k, max(0, x) / θ)
    u < 0.7 ? log(u) : log1p(-_gamma_p(k, max(0, x) / θ))
end
gammainvcdf(k::Real, θ::Real, p::Real) = θ * gamma_inc_inv(k, p, 1 - p)
gammainvccdf(k::Real, θ::Real, p::Real) = θ * gamma_inc_inv(k, 1 - p, p)

pdf(d::Gamma, x::Real) = gammapdf(d.α, d.θ, x)
logpdf(d::Gamma, x::Real) = gammalogpdf(d.α, d.θ, x)
cdf(d::Gamma, x::Real) = gammacdf(d.α, d.θ, x)
ccdf(d::Gamma, x::Real) = gammaccdf(d.α, d.θ, x)
logcdf(d::Gamma, x::Real) = gammalogcdf(d.α, d.θ, x)
logccdf(d::Gamma, x::Real) = gammalogccdf(d.α, d.θ, x)
quantile(d::Gamma, p::Real) = gammainvcdf(d.α, d.θ, p)
cquantile(d::Gamma, p::Real) = gammainvccdf(d.α, d.θ, p)

# Marsaglia & Tsang (Distributions' GammaMTSampler), for shape >= 1
function _rand_gamma_mt(rng, α, θ)
    d = α - 1 / 3
    c = inv(3 * sqrt(d))
    κ = d * θ
    r = 0.0331
    while true
        x = randn(rng)
        cbrt_v = 1 + c * x
        while cbrt_v <= 0.0
            x = randn(rng)
            cbrt_v = 1 + c * x
        end
        v = cbrt_v^3
        u = rand(rng)
        xsq = x^2
        if u < 1 - r * xsq^2 || log(u) < xsq / 2 + d * logmxp1(v)
            return v * κ
        end
    end
end
function _rand_gamma(rng, α, θ)
    if α < 1.0
        # GammaIPSampler: Gamma(1 + α) * U^(1/α)
        x = _rand_gamma_mt(rng, 1 + α, θ)
        e = randexp(rng)
        return x * exp(-inv(α) * e)
    elseif α == 1.0
        return randexp(rng) * θ
    else
        return _rand_gamma_mt(rng, α, θ)
    end
end
rand(rng::AbstractRNG, d::Gamma) = _rand_gamma(rng, d.α, d.θ)

# --------------------------------------------------------------------------------------- Beta

struct Beta <: ContinuousUnivariateDistribution
    α::Float64
    β::Float64
    function Beta(α::Real, β::Real)
        _check_dom(α > 0, "Beta", float(α), "α > zero(α)")
        _check_dom(β > 0, "Beta", float(β), "β > zero(β)")
        new(α, β)
    end
end
Beta(α::Real) = Beta(α, α)
Beta() = Beta(1.0, 1.0)
Base.show(io::IO, d::Beta) = print(io, "Beta{Float64}(α=", d.α, ", β=", d.β, ")")
params(d::Beta) = (d.α, d.β)
mean(d::Beta) = d.α / (d.α + d.β)
function var(d::Beta)
    s = d.α + d.β
    (d.α * d.β) / (abs2(s) * (s + 1))
end
function mode(d::Beta)
    (d.α > 1 && d.β > 1) || error("Beta: mode is defined only when α > 1 and β > 1")
    (d.α - 1) / (d.α + d.β - 2)
end
skewness(d::Beta) = 2 * (d.β - d.α) * sqrt(d.α + d.β + 1) / ((d.α + d.β + 2) * sqrt(d.α * d.β))
minimum(d::Beta) = 0.0
maximum(d::Beta) = 1.0
median(d::Beta) = quantile(d, 0.5)

function betalogpdf(α::Real, β::Real, x::Real)
    y = clamp(x, 0, 1)
    val = xlogy(α - 1, y) + xlog1py(β - 1, -y) - logbeta(α, β)
    x < 0 || x > 1 ? -Inf : val
end
betacdf(α::Real, β::Real, x::Real) = _beta_p(α, β, clamp(x, 0, 1))
betaccdf(α::Real, β::Real, x::Real) = _beta_q(α, β, clamp(x, 0, 1))

pdf(d::Beta, x::Real) = exp(betalogpdf(d.α, d.β, x))
logpdf(d::Beta, x::Real) = betalogpdf(d.α, d.β, x)
cdf(d::Beta, x::Real) = betacdf(d.α, d.β, x)
ccdf(d::Beta, x::Real) = betaccdf(d.α, d.β, x)
quantile(d::Beta, p::Real) = _beta_inv(d.α, d.β, p)
cquantile(d::Beta, p::Real) = _beta_cinv(d.α, d.β, p)
function rand(rng::AbstractRNG, d::Beta)
    α, β = d.α, d.β
    if (α <= 1.0) && (β <= 1.0)
        while true
            u = rand(rng)
            v = rand(rng)
            x = u^inv(α)
            y = v^inv(β)
            if x + y <= 1.0
                if x + y > 0
                    return x / (x + y)
                else
                    logX = log(u) / α
                    logY = log(v) / β
                    logM = logX > logY ? logX : logY
                    logX -= logM
                    logY -= logM
                    return exp(logX - log(exp(logX) + exp(logY)))
                end
            end
        end
    else
        g1 = _rand_gamma(rng, α, 1.0)
        g2 = _rand_gamma(rng, β, 1.0)
        return g1 / (g1 + g2)
    end
end

# ---------------------------------------------------------------------------------- LogNormal

struct LogNormal <: ContinuousUnivariateDistribution
    μ::Float64
    σ::Float64
    function LogNormal(μ::Real, σ::Real)
        _check_dom(σ >= 0, "LogNormal", float(σ), "σ ≥ zero(σ)")
        new(μ, σ)
    end
end
LogNormal(μ::Real) = LogNormal(μ, 1.0)
LogNormal() = LogNormal(0.0, 1.0)
Base.show(io::IO, d::LogNormal) = print(io, "LogNormal{Float64}(μ=", d.μ, ", σ=", d.σ, ")")
params(d::LogNormal) = (d.μ, d.σ)
mean(d::LogNormal) = exp(d.μ + d.σ^2 / 2)
median(d::LogNormal) = exp(d.μ)
mode(d::LogNormal) = exp(d.μ - d.σ^2)
function var(d::LogNormal)
    σ2 = d.σ^2
    (exp(σ2) - 1) * exp(2 * d.μ + σ2)
end
minimum(d::LogNormal) = 0.0
maximum(d::LogNormal) = Inf
function pdf(d::LogNormal, x::Real)
    if x <= 0
        logx = -Inf
        x = 1.0
    else
        logx = log(x)
    end
    normpdf(d.μ, d.σ, logx) / x
end
function logpdf(d::LogNormal, x::Real)
    if x <= 0
        logx = -Inf
        b = 0.0
    else
        logx = log(x)
        b = logx
    end
    normlogpdf(d.μ, d.σ, logx) - b
end
_logpos(x) = x <= 0 ? -Inf : log(x)
cdf(d::LogNormal, x::Real) = normcdf(d.μ, d.σ, _logpos(x))
ccdf(d::LogNormal, x::Real) = normccdf(d.μ, d.σ, _logpos(x))
logcdf(d::LogNormal, x::Real) = normlogcdf(d.μ, d.σ, _logpos(x))
logccdf(d::LogNormal, x::Real) = normlogccdf(d.μ, d.σ, _logpos(x))
quantile(d::LogNormal, p::Real) = exp(norminvcdf(d.μ, d.σ, p))
cquantile(d::LogNormal, p::Real) = exp(norminvccdf(d.μ, d.σ, p))
rand(rng::AbstractRNG, d::LogNormal) = exp(muladd(d.σ, randn(rng), d.μ))
function rand(rng::AbstractRNG, d::LogNormal, n::Integer)
    x = randn(rng, n)
    for i in 1:n
        x[i] = exp(muladd(d.σ, x[i], d.μ))
    end
    x
end

# ------------------------------------------------------------------------------------- Cauchy

struct Cauchy <: ContinuousUnivariateDistribution
    μ::Float64
    σ::Float64
    function Cauchy(μ::Real, σ::Real)
        _check_dom(σ > 0, "Cauchy", float(σ), "σ > zero(σ)")
        new(μ, σ)
    end
end
Cauchy(μ::Real) = Cauchy(μ, 1.0)
Cauchy() = Cauchy(0.0, 1.0)
Base.show(io::IO, d::Cauchy) = print(io, "Cauchy{Float64}(μ=", d.μ, ", σ=", d.σ, ")")
params(d::Cauchy) = (d.μ, d.σ)
location(d::Cauchy) = d.μ
scale(d::Cauchy) = d.σ
mean(d::Cauchy) = NaN
var(d::Cauchy) = NaN
median(d::Cauchy) = d.μ
mode(d::Cauchy) = d.μ
minimum(d::Cauchy) = -Inf
maximum(d::Cauchy) = Inf
_log1psq(x) = (ax = abs(x); ax < 9.007199254740992e15 ? log1p(abs2(ax)) : 2 * log(ax))
pdf(d::Cauchy, x::Real) = 1 / (π * d.σ * (1 + ((x - d.μ) / d.σ)^2))
logpdf(d::Cauchy, x::Real) = -(_log1psq((x - d.μ) / d.σ) + _logπ + log(d.σ))
cdf(d::Cauchy, x::Real) = _invπ * atan(x - d.μ, d.σ) + 0.5
ccdf(d::Cauchy, x::Real) = _invπ * atan(d.μ - x, d.σ) + 0.5
quantile(d::Cauchy, p::Real) = d.μ + d.σ * tan(π * (p - 0.5))
cquantile(d::Cauchy, p::Real) = d.μ + d.σ * tan(π * (0.5 - p))

# -------------------------------------------------------------------------------------- Chisq

struct Chisq <: ContinuousUnivariateDistribution
    ν::Float64
    function Chisq(ν::Real)
        _check_dom(ν > 0, "Chisq", float(ν), "ν > zero(ν)")
        new(ν)
    end
end
Base.show(io::IO, d::Chisq) = print(io, "Chisq{Float64}(ν=", d.ν, ")")
params(d::Chisq) = (d.ν,)
dof(d::Chisq) = d.ν
mean(d::Chisq) = d.ν
var(d::Chisq) = 2 * d.ν
mode(d::Chisq) = d.ν > 2 ? d.ν - 2 : 0.0
median(d::Chisq) = quantile(d, 0.5)
minimum(d::Chisq) = 0.0
maximum(d::Chisq) = Inf
pdf(d::Chisq, x::Real) = gammapdf(d.ν / 2, 2.0, x)
logpdf(d::Chisq, x::Real) = gammalogpdf(d.ν / 2, 2.0, x)
cdf(d::Chisq, x::Real) = gammacdf(d.ν / 2, 2.0, x)
ccdf(d::Chisq, x::Real) = gammaccdf(d.ν / 2, 2.0, x)
logcdf(d::Chisq, x::Real) = gammalogcdf(d.ν / 2, 2.0, x)
logccdf(d::Chisq, x::Real) = gammalogccdf(d.ν / 2, 2.0, x)
quantile(d::Chisq, p::Real) = gammainvcdf(d.ν / 2, 2.0, p)
cquantile(d::Chisq, p::Real) = gammainvccdf(d.ν / 2, 2.0, p)
rand(rng::AbstractRNG, d::Chisq) = _rand_gamma(rng, d.ν / 2, 2.0)

# -------------------------------------------------------------------------------------- TDist

struct TDist <: ContinuousUnivariateDistribution
    ν::Float64
    function TDist(ν::Real)
        _check_dom(ν > 0, "TDist", float(ν), "ν > zero(ν)")
        new(ν)
    end
end
Base.show(io::IO, d::TDist) = print(io, "TDist{Float64}(ν=", d.ν, ")")
params(d::TDist) = (d.ν,)
dof(d::TDist) = d.ν
mean(d::TDist) = d.ν > 1 ? 0.0 : NaN
median(d::TDist) = 0.0
mode(d::TDist) = 0.0
function var(d::TDist)
    ν = d.ν
    isinf(ν) && return 1.0
    ν > 2 ? ν / (ν - 2) : ν > 1 ? Inf : NaN
end
minimum(d::TDist) = -Inf
maximum(d::TDist) = Inf
function tdistlogpdf(ν::Real, x::Real)
    isinf(ν) && return normlogpdf(x)
    νp12 = (ν + 1) / 2
    loggamma(νp12) - (_logπ + log(ν)) / 2 - loggamma(ν / 2) - νp12 * log1p(x^2 / ν)
end
_fdistccdf(ν1, ν2, x) = betaccdf(ν1 / 2, ν2 / 2, inv(1 + ν2 / (ν1 * max(0, x))))
function tdistcdf(ν::Real, x::Real)
    if isinf(ν)
        normcdf(x)
    elseif x < 0
        _fdistccdf(1.0, ν, x^2) / 2
    else
        1 - _fdistccdf(1.0, ν, x^2) / 2
    end
end
function _fdistinvccdf(ν1, ν2, y)
    x = _beta_cinv(ν1 / 2, ν2 / 2, y)
    x / (1 - x) * ν2 / ν1
end
function tdistinvcdf(ν::Real, p::Real)
    if isinf(ν)
        norminvcdf(p)
    elseif p < 0.5
        -sqrt(_fdistinvccdf(1.0, ν, 2 * p))
    else
        sqrt(_fdistinvccdf(1.0, ν, 2 * (1 - p)))
    end
end
pdf(d::TDist, x::Real) = exp(tdistlogpdf(d.ν, x))
logpdf(d::TDist, x::Real) = tdistlogpdf(d.ν, x)
cdf(d::TDist, x::Real) = tdistcdf(d.ν, x)
ccdf(d::TDist, x::Real) = tdistcdf(d.ν, -x)
quantile(d::TDist, p::Real) = tdistinvcdf(d.ν, p)
cquantile(d::TDist, p::Real) = -tdistinvcdf(d.ν, p)
function rand(rng::AbstractRNG, d::TDist)
    ν = d.ν
    z = sqrt(_rand_gamma(rng, ν / 2, 2.0) / ν)
    randn(rng) / (isinf(ν) ? 1.0 : z)
end

# ----------------------------------------------------------------------------- Laplace, Logistic

struct Laplace <: ContinuousUnivariateDistribution
    μ::Float64
    θ::Float64
    function Laplace(μ::Real, θ::Real)
        _check_dom(θ > 0, "Laplace", float(θ), "θ > zero(θ)")
        new(μ, θ)
    end
end
Laplace(μ::Real) = Laplace(μ, 1.0)
Laplace() = Laplace(0.0, 1.0)
Base.show(io::IO, d::Laplace) = print(io, "Laplace{Float64}(μ=", d.μ, ", θ=", d.θ, ")")
params(d::Laplace) = (d.μ, d.θ)
location(d::Laplace) = d.μ
scale(d::Laplace) = d.θ
mean(d::Laplace) = d.μ
median(d::Laplace) = d.μ
mode(d::Laplace) = d.μ
var(d::Laplace) = 2 * d.θ^2
minimum(d::Laplace) = -Inf
maximum(d::Laplace) = Inf
pdf(d::Laplace, x::Real) = exp(-abs((x - d.μ) / d.θ)) / (2 * d.θ)
logpdf(d::Laplace, x::Real) = -(abs((x - d.μ) / d.θ) + log(2 * d.θ))
cdf(d::Laplace, x::Real) = (z = (x - d.μ) / d.θ; z < 0 ? exp(z) / 2 : 1 - exp(-z) / 2)
ccdf(d::Laplace, x::Real) = (z = (x - d.μ) / d.θ; z > 0 ? exp(-z) / 2 : 1 - exp(z) / 2)
quantile(d::Laplace, p::Real) = p < 1 / 2 ? d.μ + log(2 * p) * d.θ : d.μ + -log(2 * (1 - p)) * d.θ
rand(rng::AbstractRNG, d::Laplace) = d.μ + d.θ * randexp(rng) * ifelse(rand(rng, Bool), 1, -1)

struct Logistic <: ContinuousUnivariateDistribution
    μ::Float64
    θ::Float64
    function Logistic(μ::Real, θ::Real)
        _check_dom(θ > 0, "Logistic", float(θ), "θ > zero(θ)")
        new(μ, θ)
    end
end
Logistic(μ::Real) = Logistic(μ, 1.0)
Logistic() = Logistic(0.0, 1.0)
Base.show(io::IO, d::Logistic) = print(io, "Logistic{Float64}(μ=", d.μ, ", θ=", d.θ, ")")
params(d::Logistic) = (d.μ, d.θ)
location(d::Logistic) = d.μ
scale(d::Logistic) = d.θ
mean(d::Logistic) = d.μ
median(d::Logistic) = d.μ
mode(d::Logistic) = d.μ
var(d::Logistic) = (π * d.θ)^2 / 3
minimum(d::Logistic) = -Inf
maximum(d::Logistic) = Inf
pdf(d::Logistic, x::Real) = (lz = logistic(-abs((x - d.μ) / d.θ)); lz * (1 - lz) / d.θ)
logpdf(d::Logistic, x::Real) = (u = -abs((x - d.μ) / d.θ); u - 2 * log1pexp(u) - log(d.θ))
cdf(d::Logistic, x::Real) = logistic((x - d.μ) / d.θ)
ccdf(d::Logistic, x::Real) = logistic(-(x - d.μ) / d.θ)
logcdf(d::Logistic, x::Real) = -log1pexp(-(x - d.μ) / d.θ)
logccdf(d::Logistic, x::Real) = -log1pexp((x - d.μ) / d.θ)
quantile(d::Logistic, p::Real) = d.μ + logit(p) * d.θ
cquantile(d::Logistic, p::Real) = d.μ + -logit(p) * d.θ

# ------------------------------------------------------------------------------------ Weibull

struct Weibull <: ContinuousUnivariateDistribution
    α::Float64
    θ::Float64
    function Weibull(α::Real, θ::Real)
        _check_dom(α > 0, "Weibull", float(α), "α > zero(α)")
        _check_dom(θ > 0, "Weibull", float(θ), "θ > zero(θ)")
        new(α, θ)
    end
end
Weibull(α::Real) = Weibull(α, 1.0)
Weibull() = Weibull(1.0, 1.0)
Base.show(io::IO, d::Weibull) = print(io, "Weibull{Float64}(α=", d.α, ", θ=", d.θ, ")")
params(d::Weibull) = (d.α, d.θ)
shape(d::Weibull) = d.α
scale(d::Weibull) = d.θ
mean(d::Weibull) = d.θ * gamma(1 + 1 / d.α)
median(d::Weibull) = d.θ * _logtwo^(1 / d.α)
var(d::Weibull) = d.θ^2 * gamma(1 + 2 / d.α) - mean(d)^2
minimum(d::Weibull) = 0.0
maximum(d::Weibull) = Inf
_zval(d::Weibull, x::Real) = (max(x, 0) / d.θ)^d.α
_xval(d::Weibull, z::Real) = d.θ * z^(1 / d.α)
function pdf(d::Weibull, x::Real)
    z = abs(x) / d.θ
    res = (d.α / d.θ) * z^(d.α - 1) * exp(-z^d.α)
    x < 0 || isinf(x) ? 0.0 : res
end
function logpdf(d::Weibull, x::Real)
    z = abs(x) / d.θ
    res = log(d.α / d.θ) + xlogy(d.α - 1, z) - z^d.α
    x < 0 || isinf(x) ? -Inf : res
end
cdf(d::Weibull, x::Real) = -expm1(-_zval(d, x))
ccdf(d::Weibull, x::Real) = exp(-_zval(d, x))
logcdf(d::Weibull, x::Real) = log1mexp(-_zval(d, x))
logccdf(d::Weibull, x::Real) = -_zval(d, x)
quantile(d::Weibull, p::Real) = _xval(d, -log1p(-p))
cquantile(d::Weibull, p::Real) = _xval(d, -log(p))
rand(rng::AbstractRNG, d::Weibull) = _xval(d, randexp(rng))

# ---------------------------------------------------------------------------------- Bernoulli

struct Bernoulli <: DiscreteUnivariateDistribution
    p::Float64
    function Bernoulli(p::Real)
        _check_dom(0 <= p <= 1, "Bernoulli", float(p), "zero(p) <= p <= one(p)")
        new(p)
    end
end
Bernoulli() = Bernoulli(0.5)
Base.show(io::IO, d::Bernoulli) = print(io, "Bernoulli{Float64}(p=", d.p, ")")
params(d::Bernoulli) = (d.p,)
mean(d::Bernoulli) = d.p
var(d::Bernoulli) = d.p * (1 - d.p)
mode(d::Bernoulli) = ifelse(d.p > 1 / 2, 1, 0)
median(d::Bernoulli) = ifelse(d.p <= 1 / 2, 0, 1)
minimum(d::Bernoulli) = 0
maximum(d::Bernoulli) = 1
pdf(d::Bernoulli, x::Real) = x == 0 ? 1 - d.p : (x == 1 ? d.p : 0.0)
logpdf(d::Bernoulli, x::Real) = log(pdf(d, x))
cdf(d::Bernoulli, x::Real) = x < 0 ? 0.0 : (x < 1 ? 1 - d.p : 1.0)
ccdf(d::Bernoulli, x::Real) = x < 0 ? 1.0 : (x < 1 ? d.p : 0.0)
quantile(d::Bernoulli, p::Real) = 0 <= p <= 1 ? (p <= 1 - d.p ? 0.0 : 1.0) : NaN
rand(rng::AbstractRNG, d::Bernoulli) = rand(rng) <= d.p
function rand(rng::AbstractRNG, d::Bernoulli, n::Integer)
    x = falses(n)
    for i in 1:n
        x[i] = rand(rng) <= d.p
    end
    x
end

# ----------------------------------------------------------------------------------- Binomial

struct Binomial <: DiscreteUnivariateDistribution
    n::Int
    p::Float64
    function Binomial(n::Integer, p::Real)
        _check_dom(n >= 0, "Binomial", n, "n >= zero(n)")
        _check_dom(0 <= p <= 1, "Binomial", float(p), "zero(p) <= p <= one(p)")
        new(n, p)
    end
end
Binomial(n::Integer) = Binomial(n, 0.5)
Binomial() = Binomial(1, 0.5)
Base.show(io::IO, d::Binomial) = print(io, "Binomial{Float64}(n=", d.n, ", p=", d.p, ")")
params(d::Binomial) = (d.n, d.p)
ntrials(d::Binomial) = d.n
mean(d::Binomial) = d.n * d.p
var(d::Binomial) = d.n * d.p * (1 - d.p)
function mode(d::Binomial)
    (n, p) = params(d)
    n > 0 ? floor(Int, (n + 1) * d.p) : 0
end
median(d::Binomial) = quantile(d, 0.5)
minimum(d::Binomial) = 0
maximum(d::Binomial) = d.n
insupport(d::Binomial, x::Real) = isinteger(x) && 0 <= x <= d.n

function binomlogpdf(n::Real, p::Real, k::Real)
    m = clamp(k, 0, n)
    val = min(0, betalogpdf(m + 1, n - m + 1, p) - log(n + 1))
    0 <= k <= n && isinteger(k) ? val : -Inf
end
function binomcdf(n::Real, p::Real, k::Real)
    isnan(k) && return k
    res = betaccdf(max(0, floor(k) + 1), max(0, n - floor(k)), p)
    isone(p) ? (k >= n ? 1.0 : 0.0) : res
end
function binomccdf(n::Real, p::Real, k::Real)
    isnan(k) && return k
    res = betacdf(max(0, floor(k) + 1), max(0, n - floor(k)), p)
    isone(p) ? (k < n ? 1.0 : 0.0) : res
end
pdf(d::Binomial, x::Real) = exp(binomlogpdf(d.n, d.p, x))
logpdf(d::Binomial, x::Real) = binomlogpdf(d.n, d.p, x)
cdf(d::Binomial, x::Real) = binomcdf(d.n, d.p, x)
ccdf(d::Binomial, x::Real) = binomccdf(d.n, d.p, x)
quantile(d::Binomial, p::Real) = _discrete_quantile(d, p, d.n * d.p + quantile(Normal(), p) * sqrt(var(d)))

# BinomialGeomSampler (n r <= 10)
function _rand_binom_geom(rng, n, prob)
    if prob <= 0.5
        comp = false
        scale = -1.0 / log1p(-prob)
    else
        comp = true
        scale = prob < 1.0 ? -1.0 / log(prob) : Inf
    end
    y = 0
    x = 0
    while true
        er = randexp(rng)
        v = er * scale
        if v > n
            break
        end
        y += ceil(Int, v)
        if y > n
            break
        end
        x += 1
    end
    comp ? n - x : x
end

# BinomialTPESampler (Kachitvichyanukul & Schmeiser's BTPE)
function _rand_binom_btpe(rng, n, prob)
    if prob <= 0.5
        comp = false
        r = prob
        q = 1.0 - prob
    else
        comp = true
        r = 1.0 - prob
        q = prob
    end
    nrq = n * r * q
    fM = (n + 1) * r
    M = floor(fM)
    Mi = round(Int, M)
    p1 = floor(2.195 * sqrt(nrq) - 4.6 * q) + 0.5
    xM = M + 0.5
    xL = xM - p1
    xR = xM + p1
    c = 0.134 + 20.5 / (15.3 + M)
    a = (fM - xL) / (fM - xL * r)
    λL = a * (1.0 + 0.5 * a)
    a = (xR - fM) / (xR * q)
    λR = a * (1.0 + 0.5 * a)
    p2 = p1 * (1.0 + 2.0 * c)
    p3 = p2 + c / λL
    p4 = p3 + c / λR
    y = 0
    while true
        u = p4 * rand(rng)
        v = rand(rng)
        if u <= p1
            y = floor(Int, xM - p1 * v + u)
            break
        elseif u <= p2
            x = xL + (u - p1) / c
            v = v * c + 1.0 - abs(M - x + 0.5) / p1
            if v > 1
                continue
            end
            y = floor(Int, x)
        elseif u <= p3
            y = floor(Int, xL + log(v) / λL)
            if y < 0
                continue
            end
            v *= (u - p2) * λL
        else
            y = floor(Int, xR - log(v) / λR)
            if y > n
                continue
            end
            v *= (u - p3) * λR
        end
        k = abs(y - Mi)
        if (k <= 20) || (k >= 0.5 * nrq - 1)
            S = r / q
            a = S * (n + 1)
            F = 1.0
            if Mi < y
                for i in (Mi + 1):y
                    F *= a / i - S
                end
            elseif Mi > y
                for i in (y + 1):Mi
                    F /= a / i - S
                end
            end
            if v > F
                continue
            end
            break
        else
            ρ = (k / nrq) * ((k * (k / 3.0 + 0.625) + 1.0 / 6.0) / nrq + 0.5)
            t = -k^2 / (2.0 * nrq)
            A = log(v)
            if A < t - ρ
                break
            elseif A > t + ρ
                continue
            end
            x1 = Float64(y + 1)
            f1 = Float64(Mi + 1)
            z = Float64(n + 1 - Mi)
            w = Float64(n - y + 1)
            if A > (xM * log(f1 / x1) + ((n - Mi) + 0.5) * log(z / w) + (y - Mi) * log(w * r / (x1 * q)) +
                    lstirling_asym(f1) + lstirling_asym(z) + lstirling_asym(x1) + lstirling_asym(w))
                continue
            end
            break
        end
    end
    comp ? n - y : y
end

function rand(rng::AbstractRNG, d::Binomial)
    p, n = d.p, d.n
    r = p <= 0.5 ? p : 1.0 - p
    y = r * n <= 10.0 ? _rand_binom_geom(rng, n, r) : _rand_binom_btpe(rng, n, r)
    p <= 0.5 ? y : n - y
end

# ------------------------------------------------------------------------------------ Poisson

struct Poisson <: DiscreteUnivariateDistribution
    λ::Float64
    function Poisson(λ::Real)
        _check_dom(λ >= 0, "Poisson", float(λ), "λ >= zero(λ)")
        new(λ)
    end
end
Poisson() = Poisson(1.0)
Base.show(io::IO, d::Poisson) = print(io, "Poisson{Float64}(λ=", d.λ, ")")
params(d::Poisson) = (d.λ,)
rate(d::Poisson) = d.λ
mean(d::Poisson) = d.λ
var(d::Poisson) = d.λ
mode(d::Poisson) = floor(Int, d.λ)
skewness(d::Poisson) = 1.0 / sqrt(d.λ)
kurtosis(d::Poisson) = 1.0 / d.λ
median(d::Poisson) = quantile(d, 0.5)
minimum(d::Poisson) = 0
maximum(d::Poisson) = Inf
insupport(d::Poisson, x::Real) = isinteger(x) && x >= 0

function poislogpdf(λ::Real, x::Real)
    val = xlogy(x, λ) - λ - loggamma(x + 1)
    x >= 0 && isinteger(x) ? val : -Inf
end
pdf(d::Poisson, x::Real) = exp(poislogpdf(d.λ, x))
logpdf(d::Poisson, x::Real) = poislogpdf(d.λ, x)
cdf(d::Poisson, x::Real) = gammaccdf(max(0, floor(x + 1)), 1, d.λ)
ccdf(d::Poisson, x::Real) = gammacdf(max(0, floor(x + 1)), 1, d.λ)
quantile(d::Poisson, p::Real) = _discrete_quantile(d, p, d.λ + quantile(Normal(), p) * sqrt(d.λ))

function _poisson_procf(μ, K, s)
    ω = 0.3989422804014327 / s
    b1 = 0.041666666666666664 / μ
    b2 = 0.3 * b1 * b1
    c3 = 0.14285714285714285 * b1 * b2
    c2 = b2 - 15 * c3
    c1 = b1 - 6 * b2 + 45 * c3
    c0 = 1 - b1 + 3 * b2 - 15 * c3
    if K < 10
        px = -μ
        py = μ^K / factorial(K)
    else
        δ = 0.08333333333333333 / K
        δ -= 4.8 * δ^3
        V = (μ - K) / K
        px = K * log1pmx(V) - δ
        py = 0.3989422804014327 / sqrt(K)
    end
    X = (K - μ + 0.5) / s
    X2 = X^2
    fx = -X2 / 2
    fy = ω * (((c3 * X2 + c2) * X2 + c1) * X2 + c0)
    (px, py, fx, fy)
end

# Ahrens & Dieter (Distributions' PoissonADSampler), for μ >= 6
function _rand_poisson_ad(rng, μ)
    s = sqrt(μ)
    d = 6 * μ^2
    L = floor(Int, μ - 1.1484)
    G = μ + s * randn(rng)
    if G >= 0.0
        K = floor(Int, G)
        if K >= L
            return K
        end
        U = rand(rng)
        if d * U >= (μ - K)^3
            return K
        end
        px, py, fx, fy = _poisson_procf(μ, K, s)
        if fy * (1 - U) <= py * exp(px - fx)
            return K
        end
    end
    while true
        E = randexp(rng)
        U = 2 * rand(rng) - 1.0
        T = 1.8 + copysign(E, U)
        if T <= -0.6744
            continue
        end
        K = floor(Int, μ + s * T)
        px, py, fx, fy = _poisson_procf(μ, K, s)
        c = 0.1069 / μ
        if c * abs(U) <= py * exp(px + E) - fy * exp(fx + E)
            return K
        end
    end
end
function _rand_poisson(rng, μ)
    if μ < 6
        n = 0
        c = randexp(rng)
        while c < μ
            n += 1
            c += randexp(rng)
        end
        return n
    end
    _rand_poisson_ad(rng, μ)
end
rand(rng::AbstractRNG, d::Poisson) = _rand_poisson(rng, d.λ)

# --------------------------------------------------------------------------- NegativeBinomial

struct NegativeBinomial <: DiscreteUnivariateDistribution
    r::Float64
    p::Float64
    function NegativeBinomial(r::Real, p::Real)
        _check_dom(r > 0, "NegativeBinomial", float(r), "r > zero(r)")
        _check_dom(0 < p <= 1, "NegativeBinomial", float(p), "zero(p) < p <= one(p)")
        new(r, p)
    end
end
NegativeBinomial(r::Real) = NegativeBinomial(r, 0.5)
NegativeBinomial() = NegativeBinomial(1.0, 0.5)
Base.show(io::IO, d::NegativeBinomial) = print(io, "NegativeBinomial{Float64}(r=", d.r, ", p=", d.p, ")")
params(d::NegativeBinomial) = (d.r, d.p)
mean(d::NegativeBinomial) = (1 - d.p) * d.r / d.p
var(d::NegativeBinomial) = (1 - d.p) * d.r / (d.p * d.p)
mode(d::NegativeBinomial) = floor(Int, (1 - d.p) * (d.r - 1) / d.p)
median(d::NegativeBinomial) = quantile(d, 0.5)
minimum(d::NegativeBinomial) = 0
maximum(d::NegativeBinomial) = Inf
insupport(d::NegativeBinomial, x::Real) = isinteger(x) && x >= 0
function logpdf(d::NegativeBinomial, k::Real)
    r, p = d.r, d.p
    z = xlogy(r, p) + xlog1py(k, -p)
    iszero(k) && return z
    insupport(d, k) ? z - log(k + r) - logbeta(r, k + 1) : -Inf
end
pdf(d::NegativeBinomial, k::Real) = exp(logpdf(d, k))
cdf(d::NegativeBinomial, x::Real) = x < 0 ? 0.0 : betacdf(d.r, floor(x) + 1, d.p)
ccdf(d::NegativeBinomial, x::Real) = x < 0 ? 1.0 : betaccdf(d.r, floor(x) + 1, d.p)
quantile(d::NegativeBinomial, p::Real) = _discrete_quantile(d, p, mean(d) + quantile(Normal(), p) * sqrt(var(d)))
rand(rng::AbstractRNG, d::NegativeBinomial) = isone(d.p) ? 0 : _rand_poisson(rng, _rand_gamma(rng, d.r, (1 - d.p) / d.p))

# ---------------------------------------------------------------------------- InverseGaussian

# LogExpFunctions' logaddexp / logsubexp: log(exp(x) + exp(y)), log(|exp(x) - exp(y)|)
function logaddexp(x::Real, y::Real)
    if x < y
        diff = x - y
        mx = y
    else
        diff = x == y ? 0.0 : y - x
        mx = !isnan(y) ? x : y
    end
    mx + log1pexp(diff)
end
logsubexp(x::Real, y::Real) = max(x, y) + log1mexp(-abs(x - y))

# Newton's method from the mode for a continuous quantile (Distributions' quantile_newton uses
# Roots.jl's Newton/ITP; the result agrees to about 1e-12 relative, not always to the last bit)
function _quantile_newton(d, p::Real, xs::Real)
    if 0 < p < 1
        x = xs + (p - cdf(d, xs)) / pdf(d, xs)
        x0 = xs
        k = 0
        while abs(x - x0) > max(abs(x), abs(x0)) * 1e-12 && k < 100
            x0 = x
            x = x0 + (p - cdf(d, x0)) / pdf(d, x0)
            x = x <= minimum(d) ? (x0 + minimum(d)) / 2 : x
            k += 1
        end
        return x
    end
    p == 0 && return float(minimum(d))
    p == 1 && return float(maximum(d))
    NaN
end

struct InverseGaussian <: ContinuousUnivariateDistribution
    μ::Float64
    λ::Float64
    function InverseGaussian(μ::Real, λ::Real)
        _check_dom(μ > 0, "InverseGaussian", float(μ), "μ > zero(μ)")
        _check_dom(λ > 0, "InverseGaussian", float(λ), "λ > zero(λ)")
        new(μ, λ)
    end
end
InverseGaussian(μ::Real) = InverseGaussian(μ, 1.0)
InverseGaussian() = InverseGaussian(1.0, 1.0)
Base.show(io::IO, d::InverseGaussian) = print(io, "InverseGaussian{Float64}(μ=", d.μ, ", λ=", d.λ, ")")
params(d::InverseGaussian) = (d.μ, d.λ)
shape(d::InverseGaussian) = d.λ
mean(d::InverseGaussian) = d.μ
var(d::InverseGaussian) = d.μ^3 / d.λ
skewness(d::InverseGaussian) = 3 * sqrt(d.μ / d.λ)
kurtosis(d::InverseGaussian) = 15 * d.μ / d.λ
function mode(d::InverseGaussian)
    r = d.μ / d.λ
    d.μ * (sqrt(1 + (3 * r / 2)^2) - (3 * r / 2))
end
median(d::InverseGaussian) = quantile(d, 0.5)
minimum(d::InverseGaussian) = 0.0
maximum(d::InverseGaussian) = Inf
pdf(d::InverseGaussian, x::Real) = x > 0 ? sqrt(d.λ / (2π * x^3)) * exp(-d.λ * (x - d.μ)^2 / (2 * d.μ^2 * x)) : 0.0
logpdf(d::InverseGaussian, x::Real) = x > 0 ? (log(d.λ) - (_log2π + 3 * log(x)) - d.λ * (x - d.μ)^2 / (d.μ^2 * x)) / 2 : -Inf
function cdf(d::InverseGaussian, x::Real)
    y = max(x, 0)
    u = sqrt(d.λ / y)
    v = y / d.μ
    z = clamp(normcdf(u * (v - 1)) + exp(2 * d.λ / d.μ + normlogcdf(-u * (v + 1))), 0, 1)
    isinf(x) && x > 0 ? 1.0 : z
end
function ccdf(d::InverseGaussian, x::Real)
    y = max(x, 0)
    u = sqrt(d.λ / y)
    v = y / d.μ
    z = clamp(normccdf(u * (v - 1)) - exp(2 * d.λ / d.μ + normlogcdf(-u * (v + 1))), 0, 1)
    isinf(x) && x > 0 ? 0.0 : z
end
function logcdf(d::InverseGaussian, x::Real)
    y = max(x, 0)
    u = sqrt(d.λ / y)
    v = y / d.μ
    z = logaddexp(normlogcdf(u * (v - 1)), 2 * d.λ / d.μ + normlogcdf(-u * (v + 1)))
    isinf(x) && x > 0 ? 0.0 : z
end
function logccdf(d::InverseGaussian, x::Real)
    y = max(x, 0)
    u = sqrt(d.λ / y)
    v = y / d.μ
    z = logsubexp(normlogccdf(u * (v - 1)), 2 * d.λ / d.μ + normlogcdf(-u * (v + 1)))
    isinf(x) && x > 0 ? -Inf : z
end
quantile(d::InverseGaussian, p::Real) = _quantile_newton(d, p, mode(d))
function rand(rng::AbstractRNG, d::InverseGaussian)
    μ, λ = d.μ, d.λ
    z = randn(rng)
    v = z * z
    w = μ * v
    x1 = μ + μ / (2 * λ) * (w - sqrt(w * (4 * λ + w)))
    p1 = μ / (μ + x1)
    u = rand(rng)
    u >= p1 ? μ^2 / x1 : x1
end

# -------------------------------------------------------------------------------------- FDist

struct FDist <: ContinuousUnivariateDistribution
    ν1::Float64
    ν2::Float64
    function FDist(ν1::Real, ν2::Real)
        _check_dom(ν1 > 0, "FDist", float(ν1), "ν1 > zero(ν1)")
        _check_dom(ν2 > 0, "FDist", float(ν2), "ν2 > zero(ν2)")
        new(ν1, ν2)
    end
end
Base.show(io::IO, d::FDist) = print(io, "FDist{Float64}(ν1=", d.ν1, ", ν2=", d.ν2, ")")
params(d::FDist) = (d.ν1, d.ν2)
mean(d::FDist) = d.ν2 > 2 ? d.ν2 / (d.ν2 - 2) : NaN
mode(d::FDist) = d.ν1 > 2 ? ((d.ν1 - 2) / d.ν1) * (d.ν2 / (d.ν2 + 2)) : 0.0
function var(d::FDist)
    ν1, ν2 = d.ν1, d.ν2
    ν2 > 4 ? 2 * ν2^2 * (ν1 + ν2 - 2) / (ν1 * (ν2 - 2)^2 * (ν2 - 4)) : NaN
end
median(d::FDist) = quantile(d, 0.5)
minimum(d::FDist) = 0.0
maximum(d::FDist) = Inf

# StatsFuns 2.3's fdistlogpdf: in terms of r = ν1 x / ν2, symmetric in the degrees of freedom
function fdistlogpdf(ν1::Real, ν2::Real, x::Real)
    a = ν1 / 2
    b = ν2 / 2
    lbeta = logbeta(a, b)
    ν1ν2 = ν1 / ν2
    r = ν1ν2 * x
    invr = inv(r)
    if x < 0
        return -Inf
    elseif isfinite(invr)
        blog1pr = isinf(r) ? xlogy(b, ν1ν2) + xlogy(b, x) : xlog1py(b, r)
        return -xlog1py(a, invr) - blog1pr - log(x) - lbeta
    end
    xlogy(a, ν1ν2) + xlogy(a - 1, x) - xlog1py(a + b, r) - lbeta
end
function _fdist_u(ν1, ν2, x)
    r = (ν1 * max(0, x)) / ν2
    r > 1 ? inv(1 + inv(r)) : r / (1 + r)
end
fdistcdf(ν1::Real, ν2::Real, x::Real) = betacdf(ν1 / 2, ν2 / 2, _fdist_u(ν1, ν2, x))
fdistccdf(ν1::Real, ν2::Real, x::Real) = betaccdf(ν1 / 2, ν2 / 2, _fdist_u(ν1, ν2, x))
function fdistinvcdf(ν1::Real, ν2::Real, p::Real)
    x = _beta_inv(ν1 / 2, ν2 / 2, p)
    (ν2 * x) / (ν1 * (1 - x))
end
pdf(d::FDist, x::Real) = exp(fdistlogpdf(d.ν1, d.ν2, x))
logpdf(d::FDist, x::Real) = fdistlogpdf(d.ν1, d.ν2, x)
cdf(d::FDist, x::Real) = fdistcdf(d.ν1, d.ν2, x)
ccdf(d::FDist, x::Real) = fdistccdf(d.ν1, d.ν2, x)
quantile(d::FDist, p::Real) = fdistinvcdf(d.ν1, d.ν2, p)
rand(rng::AbstractRNG, d::FDist) = (d.ν2 * _rand_gamma(rng, d.ν1 / 2, 2.0)) / (d.ν1 * _rand_gamma(rng, d.ν2 / 2, 2.0))

# ------------------------------------------------------------------------------- InverseGamma

struct InverseGamma <: ContinuousUnivariateDistribution
    α::Float64
    θ::Float64
    function InverseGamma(α::Real, θ::Real)
        _check_dom(α > 0, "InverseGamma", float(α), "α > zero(α)")
        _check_dom(θ > 0, "InverseGamma", float(θ), "θ > zero(θ)")
        new(α, θ)
    end
end
InverseGamma(α::Real) = InverseGamma(α, 1.0)
InverseGamma() = InverseGamma(1.0, 1.0)
# Distributions.jl shows the Gamma it wraps
Base.show(io::IO, d::InverseGamma) = print(io, "InverseGamma{Float64}(invd=", Gamma(d.α, 1 / d.θ), ", θ=", d.θ, ")")
params(d::InverseGamma) = (d.α, d.θ)
shape(d::InverseGamma) = d.α
scale(d::InverseGamma) = d.θ
rate(d::InverseGamma) = 1 / d.θ
mean(d::InverseGamma) = d.α > 1 ? d.θ / (d.α - 1) : Inf
mode(d::InverseGamma) = d.θ / (d.α + 1)
var(d::InverseGamma) = d.α > 2 ? d.θ^2 / ((d.α - 1)^2 * (d.α - 2)) : Inf
skewness(d::InverseGamma) = d.α > 3 ? 4 * sqrt(d.α - 2) / (d.α - 3) : NaN
median(d::InverseGamma) = quantile(d, 0.5)
minimum(d::InverseGamma) = 0.0
maximum(d::InverseGamma) = Inf
logpdf(d::InverseGamma, x::Real) = d.α * log(d.θ) - loggamma(d.α) - (d.α + 1) * log(x) - d.θ / x
pdf(d::InverseGamma, x::Real) = exp(logpdf(d, x))
cdf(d::InverseGamma, x::Real) = gammaccdf(d.α, 1 / d.θ, inv(max(x, 0)))
ccdf(d::InverseGamma, x::Real) = gammacdf(d.α, 1 / d.θ, inv(max(x, 0)))
logcdf(d::InverseGamma, x::Real) = gammalogccdf(d.α, 1 / d.θ, inv(max(x, 0)))
logccdf(d::InverseGamma, x::Real) = gammalogcdf(d.α, 1 / d.θ, inv(max(x, 0)))
quantile(d::InverseGamma, p::Real) = inv(gammainvccdf(d.α, 1 / d.θ, p))
cquantile(d::InverseGamma, p::Real) = inv(gammainvcdf(d.α, 1 / d.θ, p))
rand(rng::AbstractRNG, d::InverseGamma) = 1 / _rand_gamma(rng, d.α, 1 / d.θ)

# ----------------------------------------------------------------------------- BernoulliLogit

# A Bernoulli by its log-odds: the log-probabilities stay accurate in the tails
struct BernoulliLogit <: DiscreteUnivariateDistribution
    logitp::Float64
end
BernoulliLogit() = BernoulliLogit(0.0)
Base.show(io::IO, d::BernoulliLogit) = print(io, "BernoulliLogit{Float64}(logitp=", d.logitp, ")")
params(d::BernoulliLogit) = (d.logitp,)
succprob(d::BernoulliLogit) = logistic(d.logitp)
failprob(d::BernoulliLogit) = logistic(-d.logitp)
logsuccprob(d::BernoulliLogit) = -log1pexp(-d.logitp)
logfailprob(d::BernoulliLogit) = -log1pexp(d.logitp)
mean(d::BernoulliLogit) = succprob(d)
var(d::BernoulliLogit) = succprob(d) * failprob(d)
mode(d::BernoulliLogit) = d.logitp > 0 ? 1 : 0
median(d::BernoulliLogit) = d.logitp > 0
minimum(d::BernoulliLogit) = false
maximum(d::BernoulliLogit) = true
insupport(d::BernoulliLogit, x::Real) = x == 0 || x == 1
pdf(d::BernoulliLogit, x::Real) = x == 0 ? failprob(d) : (x == 1 ? succprob(d) : 0.0)
logpdf(d::BernoulliLogit, x::Real) = x == 0 ? logfailprob(d) : (x == 1 ? logsuccprob(d) : -Inf)
cdf(d::BernoulliLogit, x::Real) = x < 0 ? 0.0 : (x < 1 ? failprob(d) : 1.0)
ccdf(d::BernoulliLogit, x::Real) = x < 0 ? 1.0 : (x < 1 ? succprob(d) : 0.0)
logcdf(d::BernoulliLogit, x::Real) = x < 0 ? -Inf : (x < 1 ? logfailprob(d) : 0.0)
logccdf(d::BernoulliLogit, x::Real) = x < 0 ? 0.0 : (x < 1 ? logsuccprob(d) : -Inf)
quantile(d::BernoulliLogit, p::Real) = 0 <= p <= 1 ? (p <= failprob(d) ? 0.0 : 1.0) : NaN
rand(rng::AbstractRNG, d::BernoulliLogit) = logit(rand(rng)) <= d.logitp
function rand(rng::AbstractRNG, d::BernoulliLogit, n::Integer)
    x = falses(n)
    for i in 1:n
        x[i] = logit(rand(rng)) <= d.logitp
    end
    x
end

# ---------------------------------------------------------------------------------- Geometric

struct Geometric <: DiscreteUnivariateDistribution
    p::Float64
    function Geometric(p::Real)
        _check_dom(0 < p <= 1, "Geometric", float(p), "zero(p) < p <= one(p)")
        new(p)
    end
end
Geometric() = Geometric(0.5)
Base.show(io::IO, d::Geometric) = print(io, "Geometric{Float64}(p=", d.p, ")")
params(d::Geometric) = (d.p,)
mean(d::Geometric) = (1 - d.p) / d.p
var(d::Geometric) = (1 - d.p) / abs2(d.p)
mode(d::Geometric) = 0.0
minimum(d::Geometric) = 0
maximum(d::Geometric) = Inf
insupport(d::Geometric, x::Real) = isinteger(x) && x >= 0
logpdf(d::Geometric, x::Real) = insupport(d, x) ? log(d.p) + log1p(-d.p) * x : -Inf
function cdf(d::Geometric, x::Real)
    n = max(floor(Int, x) + 1, 0)
    d.p < 1 / 2 ? -expm1(log1p(-d.p) * n) : 1 - (1 - d.p)^n
end
function ccdf(d::Geometric, x::Real)
    n = max(floor(Int, x) + 1, 0)
    d.p < 1 / 2 ? exp(log1p(-d.p) * n) : (1 - d.p)^n
end
function _geom_invlogccdf(d::Geometric, lp::Real)
    if lp > 0 || isnan(lp)
        return NaN
    elseif isinf(lp)
        return Inf
    elseif lp == 0
        return 0.0
    end
    max(ceil(lp / log1p(-d.p)) - 1, 0.0)
end
quantile(d::Geometric, p::Real) = _geom_invlogccdf(d, log1p(-p))
cquantile(d::Geometric, p::Real) = _geom_invlogccdf(d, log(p))
rand(rng::AbstractRNG, d::Geometric) = d.p == 0.5 ? leading_zeros(rand(rng, Int)) : floor(Int, -randexp(rng) / log1p(-d.p))

# ---------------------------------------------------------------------------- DiscreteUniform

struct DiscreteUniform <: DiscreteUnivariateDistribution
    a::Int
    b::Int
    pv::Float64
    function DiscreteUniform(a::Real, b::Real)
        _check_arg(a <= b, "DiscreteUniform", "a <= b")
        new(a, b, 1 / (b - a + 1))
    end
end
DiscreteUniform(b::Real) = DiscreteUniform(0, b)
DiscreteUniform() = DiscreteUniform(0, 1)
Base.show(io::IO, d::DiscreteUniform) = print(io, "DiscreteUniform(a=", d.a, ", b=", d.b, ")")
params(d::DiscreteUniform) = (d.a, d.b)
span(d::DiscreteUniform) = d.b - d.a + 1
mean(d::DiscreteUniform) = d.a / 2 + d.b / 2
median(d::DiscreteUniform) = fld(d.a + d.b, 2)
var(d::DiscreteUniform) = (span(d)^2 - 1.0) / 12.0
mode(d::DiscreteUniform) = d.a
minimum(d::DiscreteUniform) = d.a
maximum(d::DiscreteUniform) = d.b
insupport(d::DiscreteUniform, x::Real) = isinteger(x) && d.a <= x <= d.b
pdf(d::DiscreteUniform, x::Real) = insupport(d, x) ? d.pv : 0.0
logpdf(d::DiscreteUniform, x::Real) = log(pdf(d, x))
function cdf(d::DiscreteUniform, x::Real)
    x = floor(Int, x)
    x < d.a ? 0.0 : (x >= d.b ? 1.0 : (x - d.a + 1) * d.pv)
end
quantile(d::DiscreteUniform, p::Real) = iszero(p) ? d.a : d.a - 1 + ceil(Int, p * span(d))
rand(rng::AbstractRNG, d::DiscreteUniform) = rand(rng, d.a:d.b)
