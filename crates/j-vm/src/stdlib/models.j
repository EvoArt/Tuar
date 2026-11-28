# Statistical models: StatsModels.jl formulas and GLM.jl's `lm`, `glm` and `negbin`.
#
# Formulas. `@formula(y ~ a + b & c + log(d))` (or a bare `y ~ ...`) is lowered by J (J has no
# quoting) to `_formula(:y, (:a, (:b, :c), _fterm("log(d)", (:d,), (d,) -> log(d))))`: a term is
# a column Symbol, a FunctionTerm, or a Tuple of those (an interaction); integers set the
# intercept and `a * b` arrives as `_star(a, b)`.
#
# A model frame (`_schema`) then decides, from the data, how each factor of each term becomes
# columns, exactly as StatsModels 0.7 does: numeric (and Bool) columns are continuous; any other
# column is categorical with dummy coding against its first sorted level ("group: b"), promoted to
# full dummy coding (one column per level) when the term without it is not already in the model
# (`y ~ 0 + group`, `x & group` without `group`); interactions multiply columns with the first
# factor varying fastest ("x & group: b"). Rows with a missing value in any used column are dropped.
#
# Fitting follows GLM.jl 1.9.5: the pivoted Cholesky factorization of X'X (LAPACK's dpstrf with
# its default tolerance) decides the rank, and coefficients of columns that are linearly dependent
# on earlier ones are 0 with NaN statistics (`dropcollinear = true`). `glm` is GLM.jl's iteratively
# reweighted least squares step for step (starting values, step-halving, convergence test, the
# covariance from the last iteration's weights), so estimates agree with GLM.jl to rounding.
# The per-observation work (links, variance functions, deviance residuals) is in small J functions
# over Float64 vectors that the JIT compiles.

# ------------------------------------------------------------------------------------ formulas

struct FunctionTerm
    label::String   # the call as Julia prints it, e.g. "log(x + 1)"
    syms            # the columns it reads (a Tuple of Symbols), in order of first appearance
    f               # a function of those columns' values in one row
end
_fterm(label, syms, f) = FunctionTerm(label, syms, f)
Base.show(io::IO, t::FunctionTerm) = print(io, ":(", t.label, ")")

struct FormulaTerm
    lhs
    rhs
    intercept
end

_factors(t::Tuple) = t
_factors(t) = (t,)
_fkey(f::Symbol) = string(f)
_fkey(f::FunctionTerm) = f.label
_fshow(f::Symbol) = string(f)
_fshow(f::FunctionTerm) = ":(" * f.label * ")"
# identity of a term as a set of factors (StatsModels' `termsyms`): `a & b` is `b & a`
_tkey(t) = sort([_fkey(f) for f in _factors(t)])
_tname(t) = join([_fkey(f) for f in _factors(t)], " & ")
_tshow(t) = join([_fshow(f) for f in _factors(t)], " & ")
# the old name, kept for code that used it
_tsyms(t) = _factors(t)

# `a * b * c`: every main effect and every interaction of the arguments
function _star(ts...)
    k = length(ts)
    out = []
    for mask in 1:(2^k - 1)
        fs = []
        for i in 1:k
            if (mask >> (i - 1)) & 1 == 1
                append!(fs, collect(_factors(ts[i])))
            end
        end
        push!(out, length(fs) == 1 ? fs[1] : (fs...,))
    end
    out
end

function _formula(lhs, rhs::Tuple)
    icpt = true
    flat = []
    for t in rhs
        if t isa Integer
            icpt = t == 1
        elseif t isa AbstractVector
            append!(flat, t)
        else
            push!(flat, t)
        end
    end
    ts = []
    seen = []
    for t in flat
        k = _tkey(t)
        if !(k in seen)
            push!(seen, k)
            push!(ts, t)
        end
    end
    # StatsModels orders terms by degree (stable)
    sorted = []
    for d in 1:maximum([length(_factors(t)) for t in ts]; init = 0)
        for t in ts
            length(_factors(t)) == d && push!(sorted, t)
        end
    end
    FormulaTerm(lhs, sorted, icpt)
end

function Base.show(io::IO, f::FormulaTerm)
    names = [_tshow(t) for t in f.rhs]
    f.intercept ? pushfirst!(names, "1") : pushfirst!(names, "0")
    print(io, _fshow(f.lhs), " ~ ", join(names, " + "))
end

# names of the terms (before the data decide how categorical terms are coded)
coefnames(f::FormulaTerm) = f.intercept ? ["(Intercept)"; [_tname(t) for t in f.rhs]] : [_tname(t) for t in f.rhs]

# every column a formula reads (`lhs = false`: only the right-hand side's)
function _formula_syms(f::FormulaTerm; lhs::Bool = true)
    out = Symbol[]
    for t in (lhs ? vcat([f.lhs], f.rhs) : f.rhs)
        for g in _factors(t)
            for s in (g isa Symbol ? (g,) : g.syms)
                s in out || push!(out, s)
            end
        end
    end
    out
end

# ---------------------------------------------------------------------------------- model frame

struct _Factor
    key::String     # column name or function label
    src             # Symbol or FunctionTerm
    levels          # categorical: the levels, sorted; continuous: nothing
    full::Bool      # categorical: one column per level (no reference level)
end

struct _Schema
    formula
    terms           # per right-hand-side term, its factors (Vector of _Factor)
    names           # coefficient names
end

function _mf_col(df::DataFrame, s::Symbol)
    i = _df_find(df, s)
    i == 0 && throw(ArgumentError("formula: there is no column :$s in the data (columns: $(join(names(df), ", ")))"))
    return df._cols[i], df._miss[i]
end

# rows with a value in every column `syms` (StatsModels drops rows with missing values)
function _mf_rows(df::DataFrame, syms)
    keep = fill(true, nrow(df))
    for s in syms
        c, m = _mf_col(df, s)
        if m !== nothing
            keep = keep .& .!m
        end
        if eltype(c) === Any
            for k in eachindex(keep)
                c[k] === nothing && (keep[k] = false)
            end
        end
    end
    findall(keep)
end

_fvals(df, f::Symbol, rows) = _mf_col(df, f)[1][rows]
function _fvals(df, f::FunctionTerm, rows)
    args = [_mf_col(df, s)[1][rows] for s in f.syms]
    length(args) == 1 && return map(f.f, args[1])
    n = length(rows)
    return [f.f([a[i] for a in args]...) for i in 1:n]
end

function _isnumeric(v)
    T = eltype(v)
    (T === Float64 || T === Int64 || T === Bool) && return true
    for x in v
        x === nothing && continue
        return x isa Number
    end
    return true
end

_fnames(fac::_Factor) = fac.levels === nothing ? [fac.key] : [fac.key * ": " * string(l) for l in (fac.full ? fac.levels : fac.levels[2:end])]

function _fcols(fac::_Factor, df, rows)
    v = _fvals(df, fac.src, rows)
    n = length(v)
    fac.levels === nothing && return reshape(Float64.(v), n, 1)
    lv = fac.levels
    off = fac.full ? 0 : 1
    codes = _levelcodes(v, lv)
    k = n == 0 || minimum(codes) > 0 ? nothing : findfirst(c -> c == 0, codes)
    k === nothing || throw(ArgumentError("$(fac.key): value $(repr(v[k])) is not one of the levels the model was fitted with ($(join([repr(l) for l in lv], ", ")))"))
    _dummy_cols(codes, length(lv) - off, off)
end

# indicator columns from level codes: column c - off is 1 where the code is c
function _dummy_cols(codes::Vector{Int}, k::Int, off::Int)
    n = length(codes)
    M = zeros(n, k)
    for i in 1:n
        c = codes[i] - off
        if c > 0
            M[i, c] = 1.0
        end
    end
    M
end

# columns of an interaction: products of its factors' columns, the first factor varying fastest
function _kron_cols(blocks)
    M = blocks[1]
    for b in blocks[2:end]
        n = size(M, 1)
        k1 = size(M, 2)
        k2 = size(b, 2)
        R = zeros(n, k1 * k2)
        for j2 in 1:k2
            for j1 in 1:k1
                R[:, (j2 - 1) * k1 + j1] = M[:, j1] .* b[:, j2]
            end
        end
        M = R
    end
    M
end
function _kron_names(facs)
    names = _fnames(facs[1])
    for f in facs[2:end]
        out = String[]
        for b in _fnames(f)
            for a in names
                push!(out, a * " & " * b)
            end
        end
        names = out
    end
    names
end

# The model frame of formula `f` on `df`: how every term is coded, and the rows used.
# `rows`: the rows to use (default: those with a value in every column the formula reads); brm
# passes one row set for the population- and group-level designs
function _schema(f::FormulaTerm, df::DataFrame; rows = nothing)
    rows === nothing && (rows = _mf_rows(df, _formula_syms(f)))
    already = []
    f.intercept && push!(already, ["1"])
    terms = []
    for t in f.rhs
        push!(already, _tkey(t))
        fs = _factors(t)
        facs = []
        for g in fs
            v = _fvals(df, g, rows)
            if _isnumeric(v)
                push!(facs, _Factor(_fkey(g), g, nothing, false))
            else
                lv = sort(unique(v))
                # full dummy coding unless the term without this factor is already in the model
                aliased = length(fs) == 1 ? ["1"] : sort([_fkey(h) for h in fs if _fkey(h) != _fkey(g)])
                full = !(aliased in already)
                full && push!(already, aliased)
                push!(facs, _Factor(_fkey(g), g, lv, full))
            end
        end
        push!(terms, facs)
    end
    names = f.intercept ? ["(Intercept)"] : String[]
    for facs in terms
        append!(names, _kron_names(facs))
    end
    return _Schema(f, terms, names), rows
end

function _modelmatrix(sch::_Schema, df, rows)
    n = length(rows)
    X = zeros(n, length(sch.names))
    k = 0
    if sch.formula.intercept
        X[:, 1] = ones(n)
        k = 1
    end
    for facs in sch.terms
        B = _kron_cols([_fcols(fac, df, rows) for fac in facs])
        for j in 1:size(B, 2)
            X[:, k + j] = B[:, j]
        end
        k += size(B, 2)
    end
    X
end

function _response(f::FormulaTerm, df, rows)
    v = _fvals(df, f.lhs, rows)
    _isnumeric(v) || throw(ArgumentError("the response $(_fshow(f.lhs)) must be numeric (or Bool)"))
    return Float64.(v)
end

function modelmatrix(f::FormulaTerm, df::DataFrame)
    sch, rows = _schema(f, df)
    _modelmatrix(sch, df, rows)
end

# ----------------------------------------------------------------------- dense least squares
#
# The pieces of GLM.jl's DensePredChol with a pivoted Cholesky factorization, on small p×p
# matrices (written as loops, compiled by the JIT).

# Pivoted Cholesky A[piv, piv] = U'U of a symmetric positive semidefinite matrix (upper triangle
# used), LAPACK's dpstf2 step for step; tol < 0 is LAPACK's default n·eps·max(diag(A)).
# Returns (U, piv, rank); rows rank+1:n of U are not meaningful.
function _pchol(A::Matrix{Float64}, tol::Float64)
    n = size(A, 1)
    U = copy(A)
    piv = zeros(Int, n)
    for i in 1:n
        piv[i] = i
    end
    n == 0 && return (U, piv, 0)
    work = zeros(n)
    pvt = 1
    ajj = U[1, 1]
    for i in 2:n
        if U[i, i] > ajj
            ajj = U[i, i]
            pvt = i
        end
    end
    (ajj <= 0.0 || isnan(ajj)) && return (U, piv, 0)
    dstop = tol < 0 ? n * 1.1102230246251565e-16 * ajj : tol
    rank = n
    for j in 1:n
        for i in j:n
            if j > 1
                work[i] += U[j - 1, i]^2
            end
        end
        if j > 1
            pvt = j
            ajj = U[j, j] - work[j]
            for i in (j + 1):n
                v = U[i, i] - work[i]
                if v > ajj
                    ajj = v
                    pvt = i
                end
            end
            if ajj <= dstop || isnan(ajj)
                U[j, j] = ajj
                rank = j - 1
                break
            end
        end
        if j != pvt
            U[pvt, pvt] = U[j, j]
            for k in 1:(j - 1)
                t = U[k, j]
                U[k, j] = U[k, pvt]
                U[k, pvt] = t
            end
            for k in (pvt + 1):n
                t = U[j, k]
                U[j, k] = U[pvt, k]
                U[pvt, k] = t
            end
            for k in (j + 1):(pvt - 1)
                t = U[j, k]
                U[j, k] = U[k, pvt]
                U[k, pvt] = t
            end
            t = work[j]
            work[j] = work[pvt]
            work[pvt] = t
            ti = piv[pvt]
            piv[pvt] = piv[j]
            piv[j] = ti
        end
        ajj = sqrt(ajj)
        U[j, j] = ajj
        r = 1.0 / ajj
        for i in (j + 1):n
            s = U[j, i]
            for k in 1:(j - 1)
                s -= U[k, j] * U[k, i]
            end
            U[j, i] = s * r
        end
    end
    for j in 1:n
        for i in (j + 1):n
            U[i, j] = 0.0
        end
    end
    return (U, piv, rank)
end

# unpivoted Cholesky of the leading r×r block of A (upper triangle used): U'U = A[1:r, 1:r];
# (U, 0), or (U, j) when the leading j×j block is not positive definite
function _chol_upper(A::Matrix{Float64}, r::Int)
    U = zeros(r, r)
    for j in 1:r
        s = A[j, j]
        for k in 1:(j - 1)
            s -= U[k, j]^2
        end
        s > 0.0 || return (U, j)
        d = sqrt(s)
        U[j, j] = d
        for i in (j + 1):r
            t = A[j, i]
            for k in 1:(j - 1)
                t -= U[k, j] * U[k, i]
            end
            U[j, i] = t / d
        end
    end
    (U, 0)
end

# x with U'U x = b, using the leading r×r block of U
function _chol_solve(U::Matrix{Float64}, r::Int, b::Vector{Float64})
    z = zeros(r)
    for i in 1:r
        s = b[i]
        for k in 1:(i - 1)
            s -= U[k, i] * z[k]
        end
        z[i] = s / U[i, i]
    end
    for i in r:-1:1
        s = z[i]
        for k in (i + 1):r
            s -= U[i, k] * z[k]
        end
        z[i] = s / U[i, i]
    end
    z
end

# the solution of (X'WX) δ = b given its factor: columns past the rank get -0.0 (GLM.jl)
function _pred_solve(U, piv, rank::Int, b::Vector{Float64})
    p = length(b)
    bp = b[piv]
    x = fill(-0.0, p)
    if rank > 0
        x[1:rank] = _chol_solve(U, rank, bp[1:rank])
    end
    out = zeros(p)
    out[piv] = x
    out
end

# (X'WX)⁻¹ from its factor, NaN in the rows and columns of dropped coefficients
function _pred_inv(U, piv, rank::Int)
    p = length(piv)
    M = fill(NaN, p, p)
    for j in 1:rank
        e = zeros(rank)
        e[j] = 1.0
        c = _chol_solve(U, rank, e)
        for i in 1:rank
            M[i, j] = c[i]
        end
    end
    ip = zeros(Int, p)
    for i in 1:p
        ip[piv[i]] = i
    end
    M[ip, ip]
end

# X'WX and X'Wr for diagonal weights w
function _xtwx(X::Matrix{Float64}, w::Vector{Float64}, r::Vector{Float64})
    n, p = size(X)
    A = zeros(p, p)
    b = zeros(p)
    for j in 1:p
        sb = 0.0
        for i in 1:n
            sb += X[i, j] * w[i] * r[i]
        end
        b[j] = sb
        for k in j:p
            s = 0.0
            for i in 1:n
                s += X[i, j] * w[i] * X[i, k]
            end
            A[j, k] = s
            A[k, j] = s
        end
    end
    (A, b)
end

# one weighted least-squares solve with a fixed pivot order (GLM.jl's delbeta! with weights)
function _wls(X, w, r, piv, rank)
    A, b = _xtwx(X, w, r)
    U, info = _chol_upper(A[piv, piv], rank)
    info == 0 || throw(PosDefException(info))
    (U, _pred_solve(U, piv, rank, b))
end

function _hasintercept(X::Matrix{Float64})
    n, p = size(X)
    for j in 1:p
        ones_ = true
        for i in 1:n
            if X[i, j] != 1.0
                ones_ = false
                break
            end
        end
        ones_ && return true
    end
    false
end

function _weightsvec(w, n)
    w === nothing && return Float64[]
    length(w) == 0 && return Float64[]
    length(w) == n || throw(DimensionMismatch("weights have length $(length(w)), but there are $n observations"))
    Float64.(w)
end

# ------------------------------------------------------------------------------------------ lm

struct LinearModel
    schema      # _Schema (nothing for lm(X, y))
    X
    y
    wts         # prior frequency weights (empty: none)
    beta
    U           # pivoted Cholesky factor of X'WX
    piv
    rank::Int
    mu
    rss
    nulldev
    intercept::Bool
end

function _lm(sch, X::Matrix{Float64}, y::Vector{Float64}, wts, dropcollinear)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("number of rows in X and y must match"))
    w = _weightsvec(wts, n)
    A, Xty = _xtwx(X, isempty(w) ? ones(n) : w, y)
    U, piv, rank = _pchol(A, -1.0)
    if !dropcollinear && rank < p
        throw(PosDefException(rank + 1))
    end
    # installed into a zero start as GLM.jl does (a dropped column's -0.0 step becomes 0.0)
    beta = zeros(p) .+ _pred_solve(U, piv, rank, Xty)
    mu = X * beta
    r = y - mu
    rss = isempty(w) ? sum(abs2, r) : sum(abs2.(r) .* w)
    icpt = _hasintercept(X)
    m0 = icpt ? (isempty(w) ? sum(y) / n : dot(y, w) / sum(w)) : 0.0
    nulldev = isempty(w) ? sum(abs2, y .- m0) : sum(abs2.(y .- m0) .* w)
    LinearModel(sch, X, y, w, beta, U, piv, rank, mu, rss, nulldev, icpt)
end

function lm(f::FormulaTerm, df::DataFrame; weights = nothing, wts = nothing, dropcollinear::Bool = true)
    sch, rows = _schema(f, df)
    w = weights === nothing ? wts : weights
    w = w === nothing ? nothing : Float64.(w)[rows]
    _lm(sch, _modelmatrix(sch, df, rows), _response(f, df, rows), w, dropcollinear)
end
lm(X::AbstractMatrix, y::AbstractVector; weights = nothing, wts = nothing, dropcollinear::Bool = true) =
    _lm(nothing, Float64.(X), Float64.(y), weights === nothing ? wts : weights, dropcollinear)

# --------------------------------------------------------------------------- lm accessors

vcov(m::LinearModel) = _pred_inv(m.U, m.piv, m.rank) .* (m.rss / dof_residual(m))
dof(m::LinearModel) = m.rank + 1
deviance(m::LinearModel) = m.rss
nulldeviance(m::LinearModel) = m.nulldev
residuals(m::LinearModel) = m.y - m.mu
dispersion(m::LinearModel, sqr::Bool = false) = (s = m.rss / dof_residual(m); dof_residual(m) > 0 ? (sqr ? s : sqrt(s)) : Inf)
r2(m::LinearModel) = 1 - m.rss / m.nulldev
adjr2(m::LinearModel) = 1 - (1 - r2(m)) * (nobs(m) - m.intercept) / dof_residual(m)
loglikelihood(m::LinearModel) = -nobs(m) / 2 * (log(2π * m.rss / nobs(m)) + 1)
nullloglikelihood(m::LinearModel) = -nobs(m) / 2 * (log(2π * m.nulldev / nobs(m)) + 1)
predict(m::LinearModel, df::DataFrame) = _newX(m, df) * m.beta
predict(m::LinearModel, X::AbstractMatrix) = Float64.(X) * m.beta

function confint(m::LinearModel; level = 0.95)
    se = stderror(m)
    q = quantile(TDist(dof_residual(m)), (1 - level) / 2)
    hcat(m.beta + q * se, m.beta - q * se)
end

# ---------------------------------------------------------------------------------- links

abstract type Link end
abstract type Link01 <: Link end
struct CauchitLink <: Link01 end
struct CloglogLink <: Link01 end
struct IdentityLink <: Link end
struct InverseLink <: Link end
struct InverseSquareLink <: Link end
struct LogitLink <: Link01 end
struct LogLink <: Link end
struct NegativeBinomialLink <: Link
    θ::Float64
end
struct PowerLink <: Link
    λ::Float64
end
struct ProbitLink <: Link01 end
struct SqrtLink <: Link end

Base.show(io::IO, ::CauchitLink) = print(io, "CauchitLink()")
Base.show(io::IO, ::CloglogLink) = print(io, "CloglogLink()")
Base.show(io::IO, ::IdentityLink) = print(io, "IdentityLink()")
Base.show(io::IO, ::InverseLink) = print(io, "InverseLink()")
Base.show(io::IO, ::InverseSquareLink) = print(io, "InverseSquareLink()")
Base.show(io::IO, ::LogitLink) = print(io, "LogitLink()")
Base.show(io::IO, ::LogLink) = print(io, "LogLink()")
Base.show(io::IO, l::NegativeBinomialLink) = print(io, "NegativeBinomialLink(", l.θ, ")")
Base.show(io::IO, l::PowerLink) = print(io, "PowerLink(", l.λ, ")")
Base.show(io::IO, ::ProbitLink) = print(io, "ProbitLink()")
Base.show(io::IO, ::SqrtLink) = print(io, "SqrtLink()")

linkfun(::CauchitLink, μ::Real) = tan(pi * (μ - 0.5))
linkinv(::CauchitLink, η::Real) = 0.5 + atan(η) / pi
mueta(::CauchitLink, η::Real) = 1.0 / (pi * (1.0 + abs2(η)))
function inverselink(::CauchitLink, η::Real)
    μ = atan(η) / π
    μ += 0.5
    return μ, inv(π * (1 + abs2(η))), 1 - μ
end

linkfun(::CloglogLink, μ::Real) = log(-log1p(-μ))
linkinv(::CloglogLink, η::Real) = -expm1(-exp(η))
mueta(::CloglogLink, η::Real) = exp(η) * exp(-exp(η))
function inverselink(::CloglogLink, η::Real)
    expη = exp(η)
    μ = -expm1(-expη)
    omμ = exp(-expη)
    return μ, expη * omμ, omμ
end

linkfun(::IdentityLink, μ::Real) = μ
linkinv(::IdentityLink, η::Real) = η
mueta(::IdentityLink, η::Real) = 1.0
inverselink(::IdentityLink, η::Real) = (η, 1.0, NaN)

linkfun(::InverseLink, μ::Real) = inv(μ)
linkinv(::InverseLink, η::Real) = inv(η)
mueta(::InverseLink, η::Real) = -inv(abs2(η))
function inverselink(::InverseLink, η::Real)
    μ = inv(η)
    return μ, -abs2(μ), NaN
end

linkfun(::InverseSquareLink, μ::Real) = inv(abs2(μ))
linkinv(::InverseSquareLink, η::Real) = inv(sqrt(η))
mueta(::InverseSquareLink, η::Real) = -inv(2η * sqrt(η))
function inverselink(::InverseSquareLink, η::Real)
    μ = inv(sqrt(η))
    return μ, -μ / (2η), NaN
end

linkfun(::LogitLink, μ::Real) = logit(μ)
linkinv(::LogitLink, η::Real) = logistic(η)
function mueta(::LogitLink, η::Real)
    expabs = exp(-abs(η))
    denom = 1 + expabs
    return (expabs / denom) / denom
end
function inverselink(::LogitLink, η::Real)
    expabs = exp(-abs(η))
    opexpabs = 1 + expabs
    deriv = (expabs / opexpabs) / opexpabs
    if η < 0
        μ = expabs / opexpabs
        omμ = 1 / opexpabs
    else
        μ = 1 / opexpabs
        omμ = expabs / opexpabs
    end
    return μ, deriv, omμ
end

linkfun(::LogLink, μ::Real) = log(μ)
linkinv(::LogLink, η::Real) = exp(η)
mueta(::LogLink, η::Real) = exp(η)
function inverselink(::LogLink, η::Real)
    μ = exp(η)
    return μ, μ, NaN
end

linkfun(l::NegativeBinomialLink, μ::Real) = log(μ / (μ + l.θ))
linkinv(l::NegativeBinomialLink, η::Real) = -exp(η) * l.θ / expm1(η)
mueta(l::NegativeBinomialLink, η::Real) = -exp(η) * l.θ / expm1(η)
function inverselink(l::NegativeBinomialLink, η::Real)
    μ = -exp(η) * l.θ / expm1(η)
    return μ, μ * (1 + μ / l.θ), NaN
end

linkfun(l::PowerLink, μ::Real) = l.λ == 0 ? log(μ) : μ^l.λ
linkinv(l::PowerLink, η::Real) = l.λ == 0 ? exp(η) : η^(1 / l.λ)
mueta(l::PowerLink, η::Real) = l.λ == 0 ? exp(η) : (1 / l.λ) * η^(1 / l.λ - 1)
function inverselink(l::PowerLink, η::Real)
    if l.λ == 0
        μ = exp(η)
        return μ, μ, NaN
    end
    invλ = inv(l.λ)
    return η^invλ, invλ * η^(invλ - 1), NaN
end

linkfun(::ProbitLink, μ::Real) = -_sqrt2 * erfcinv(2μ)
linkinv(::ProbitLink, η::Real) = erfc(-η / _sqrt2) / 2
mueta(::ProbitLink, η::Real) = exp(-abs2(η) / 2) * _invsqrt2π
inverselink(::ProbitLink, η::Real) = (normcdf(η), normpdf(η), normccdf(η))

linkfun(::SqrtLink, μ::Real) = sqrt(μ)
linkinv(::SqrtLink, η::Real) = abs2(η)
mueta(::SqrtLink, η::Real) = 2η
inverselink(::SqrtLink, η::Real) = (abs2(η), 2η, NaN)

canonicallink(::Bernoulli) = LogitLink()
canonicallink(::Binomial) = LogitLink()
canonicallink(::Gamma) = InverseLink()
canonicallink(::Geometric) = LogLink()
canonicallink(::InverseGaussian) = InverseSquareLink()
canonicallink(d::NegativeBinomial) = NegativeBinomialLink(d.r)
canonicallink(::Normal) = IdentityLink()
canonicallink(::Poisson) = LogLink()

# ----------------------------------------------------------------------- families (GLM.jl)

glmvar(::Union{Bernoulli, Binomial}, μ::Real) = μ * (1 - μ)
glmvar(::Gamma, μ::Real) = abs2(μ)
glmvar(::Geometric, μ::Real) = μ * (1 + μ)
glmvar(::InverseGaussian, μ::Real) = μ^3
glmvar(d::NegativeBinomial, μ::Real) = μ * (1 + μ / d.r)
glmvar(::Normal, μ::Real) = 1.0
glmvar(::Poisson, μ::Real) = μ

mustart(::Bernoulli, y, wt) = (y + 0.5) / 2
mustart(::Binomial, y, wt) = (wt * y + 0.5) / (wt + 1)
mustart(::Union{Gamma, InverseGaussian}, y, wt) = iszero(y) ? 0.1 : float(y)
mustart(::Geometric, y, wt) = iszero(y) ? float(y) + 1 / 6 : float(y)
mustart(::NegativeBinomial, y, wt) = iszero(y) ? float(y) + 1 / 6 : float(y)
mustart(::Normal, y, wt) = y
mustart(::Poisson, y, wt) = float(y) + 0.1

function devresid(::Bernoulli, y, μ::Real)
    y == 1 && return -2 * log(μ)
    y == 0 && return -2 * log1p(-μ)
    throw(ArgumentError("y should be 0 or 1 (got $y)"))
end
function devresid(::Binomial, y, μ::Real)
    y == 1 && return -2 * log(μ)
    y == 0 && return -2 * log1p(-μ)
    return 2 * (y * (log(y) - log(μ)) + (1 - y) * (log1p(-y) - log1p(-μ)))
end
devresid(::Gamma, y, μ::Real) = -2 * (log(y / μ) - (y - μ) / μ)
devresid(::Geometric, y, μ::Real) = μ == 0 ? NaN : 2 * (xlogy(y, y / μ) - xlogy(y + 1, (y + 1) / (μ + 1)))
devresid(::InverseGaussian, y, μ::Real) = abs2(y - μ) / (y * abs2(μ))
devresid(d::NegativeBinomial, y, μ::Real) = μ == 0 ? NaN : 2 * (xlogy(y, y / μ) + xlogy(y + d.r, (μ + d.r) / (y + d.r)))
devresid(::Normal, y, μ::Real) = abs2(y - μ)
devresid(::Poisson, y, μ::Real) = 2 * (xlogy(y, y / μ) - (y - μ))

dispersion_parameter(d) = true
dispersion_parameter(::Union{Bernoulli, Binomial, Poisson}) = false

function _safe_int(x)
    r = round(Int, x)
    abs(x - r) <= eps(x) && return r
    error("InexactError: Int64 (a Binomial count times its weight must be a whole number)")
end

loglik_obs(::Bernoulli, y, μ, wt, ϕ) = wt * logpdf(Bernoulli(μ), y)
loglik_obs(::Binomial, y, μ, wt, ϕ) = logpdf(Binomial(_safe_int(wt), μ), _safe_int(y * wt))
loglik_obs(::Gamma, y, μ, wt, ϕ) = wt * logpdf(Gamma(inv(ϕ), μ * ϕ), y)
loglik_obs(::Geometric, y, μ, wt, ϕ) = wt * logpdf(Geometric(1 / (μ + 1)), y)
loglik_obs(::InverseGaussian, y, μ, wt, ϕ) = wt * logpdf(InverseGaussian(μ, inv(ϕ)), y)
loglik_obs(::Normal, y, μ, wt, ϕ) = wt * logpdf(Normal(μ, sqrt(ϕ)), y)
loglik_obs(::Poisson, y, μ, wt, ϕ) = wt * logpdf(Poisson(μ), y)
loglik_obs(d::NegativeBinomial, y, μ, wt, ϕ) = wt * logpdf(NegativeBinomial(d.r, d.r / (μ + d.r)), y)

# the canonical link makes dμ/dη the variance function: the working weight is dμ/dη
_cancancel(d, l) = false
_cancancel(::Union{Bernoulli, Binomial}, ::LogitLink) = true
_cancancel(::NegativeBinomial, ::NegativeBinomialLink) = true
_cancancel(::Normal, ::IdentityLink) = true
_cancancel(::Poisson, ::LogLink) = true

# the index of the first y outside the family's support (0: none); a loop the JIT compiles,
# with the error raised by the caller
function _first_bad(d::Binomial, y::Vector{Float64})
    for i in eachindex(y)
        0 <= y[i] <= 1 || return i
    end
    0
end
function _first_bad(d, y::Vector{Float64})
    for i in eachindex(y)
        insupport(d, y[i]) || return i
    end
    0
end
function _checky(d, y::Vector{Float64})
    i = _first_bad(d, y)
    i == 0 && return nothing
    d isa Binomial && throw(ArgumentError("$(y[i]) in y is not in [0,1]"))
    throw(ArgumentError("y must be in the support of D"))
end

# ------------------------------------------------------- IRLS: one observation, then all of them

# (μ, working residual, working weight, squared deviance residual) at linear predictor η
function _glm_obs(d, l, y::Float64, η::Float64)
    μ, dμdη, omμ = inverselink(l, η)
    wr = (y - μ) / dμdη
    ww = _cancancel(d, l) ? dμdη : abs2(dμdη) / glmvar(d, μ)
    return (μ, wr, ww, devresid(d, y, μ))
end

# Binomial with a link on (0, 1): forms that stay finite when μ(1-μ) underflows (GLM.jl)
function _glm_obs(d::Union{Bernoulli, Binomial}, l::Link01, y::Float64, η::Float64)
    μ, dμdη, omμ = inverselink(l, η)
    wr, ww = _weights_residuals(y, η, μ, omμ, dμdη, l)
    return (μ, wr, ww, devresid(d, y, μ))
end

function _glm_obs(d::NegativeBinomial, l::NegativeBinomialLink, y::Float64, η::Float64)
    μ, dμdη, omμ = inverselink(l, η)
    return (μ, (y - μ) / dμdη, dμdη, devresid(d, y, μ))
end

function _weights_residuals(y, η, μ, omμ, dμdη, l::LogitLink)
    if iszero(dμdη)
        wr = y == 1 ? 1.0 : -1.0
    else
        wr = (y == 1 ? omμ : y - μ) / dμdη
    end
    return wr, μ * omμ
end
function _weights_residuals(y, η, μ, omμ, dμdη, l::ProbitLink)
    μomμ = μ * omμ
    iszero(μomμ) && return (1 / abs(η), dμdη)
    return (y == 1 ? omμ : y - μ) / dμdη, abs2(dμdη) / μomμ
end
function _weights_residuals(y, η, μ, omμ, dμdη, l::CloglogLink)
    if y == 1
        wr = exp(-η)
    else
        emη = exp(-η)
        if iszero(emη)
            wr = -Inf
        elseif isinf(emη)
            wr = -1.0
        else
            wr = (y - μ) / omμ * emη
        end
    end
    ww = exp(2 * η) / expm1(exp(η))
    return wr, isnan(ww) ? 0.0 : ww
end
_weights_residuals(y, η, μ, omμ, dμdη, l::Link01) = ((y == 1 ? omμ : y - μ) / dμdη, abs2(dμdη) / (μ * omμ))

function _glm_update(d, l, y::Vector{Float64}, eta::Vector{Float64})
    n = length(y)
    mu = zeros(n)
    wr = zeros(n)
    ww = zeros(n)
    dr = zeros(n)
    for i in 1:n
        m, r, w, v = _glm_obs(d, l, y[i], eta[i])
        mu[i] = m
        wr[i] = r
        ww[i] = w
        dr[i] = v
    end
    return (mu, wr, ww, dr)
end

function _initialeta(d, l, y::Vector{Float64}, wts::Vector{Float64}, off::Vector{Float64})
    n = length(y)
    eta = zeros(n)
    for i in 1:n
        eta[i] = linkfun(l, mustart(d, y[i], length(wts) == 0 ? 1.0 : wts[i]))
    end
    length(off) == 0 ? eta : eta .- off
end

# the state of the response at linear predictor `lp` (GlmResp after updateμ!)
struct _GlmState
    eta
    mu
    wrkres
    wrkwt
    devres
end
function _glm_state(d, l, y, lp, wts, off)
    eta = isempty(off) ? lp : lp .+ off
    mu, wr, ww, dr = _glm_update(d, l, y, eta)
    if !isempty(wts)
        dr = dr .* wts
        ww = ww .* wts
    end
    _GlmState(eta, mu, wr, ww, dr)
end

# DomainErrors during a step (e.g. a negative mean under an identity link) halve the step
_isdomain(e) = e isa DomainError

struct GeneralizedLinearModel
    schema
    X
    y
    d
    link
    wts
    offset
    beta
    U           # Cholesky factor of X'WX (pivoted order) from the last iteration
    piv
    rank::Int
    st          # _GlmState at the estimate
    iter::Int
    intercept::Bool
    maxiter::Int
    minstepfac::Float64
    atol::Float64
    rtol::Float64
end

# ----------------------------------------------------------------------- shared model accessors

formula(m::Union{LinearModel, GeneralizedLinearModel}) = m.schema === nothing ? throw(ArgumentError("model was fitted without a formula")) : m.schema.formula
coef(m::Union{LinearModel, GeneralizedLinearModel}) = m.beta
coefnames(m::Union{LinearModel, GeneralizedLinearModel}) = m.schema === nothing ? ["x$j" for j in 1:size(m.X, 2)] : m.schema.names
modelmatrix(m::Union{LinearModel, GeneralizedLinearModel}) = m.X
response(m::Union{LinearModel, GeneralizedLinearModel}) = m.y
weights(m::Union{LinearModel, GeneralizedLinearModel}) = m.wts
nobs(m::Union{LinearModel, GeneralizedLinearModel}) = isempty(m.wts) ? Float64(length(m.y)) : sum(m.wts)
stderror(m::Union{LinearModel, GeneralizedLinearModel}) = sqrt.(diag(vcov(m)))
fitted(m::LinearModel) = m.mu
fitted(m::GeneralizedLinearModel) = m.st.mu
predict(m::Union{LinearModel, GeneralizedLinearModel}) = fitted(m)
hasintercept(m::Union{LinearModel, GeneralizedLinearModel}) = m.intercept
aic(m::Union{LinearModel, GeneralizedLinearModel}) = -2 * loglikelihood(m) + 2 * dof(m)
bic(m::Union{LinearModel, GeneralizedLinearModel}) = -2 * loglikelihood(m) + dof(m) * log(nobs(m))
function aicc(m::Union{LinearModel, GeneralizedLinearModel})
    k = dof(m)
    n = nobs(m)
    -2 * loglikelihood(m) + 2k + 2k * (k + 1) / (n - k - 1)
end
dof_residual(m::Union{LinearModel, GeneralizedLinearModel}) = nobs(m) - dof(m) + 1
function cor(m::Union{LinearModel, GeneralizedLinearModel})
    V = vcov(m)
    s = 1 ./ sqrt.(diag(V))
    V .* s .* s'
end

# the model matrix of new data, coded as in the fit
function _newX(m::Union{LinearModel, GeneralizedLinearModel}, df::DataFrame)
    m.schema === nothing && throw(ArgumentError("model was fitted without a formula: pass a model matrix"))
    f = m.schema.formula
    rows = _mf_rows(df, _formula_syms(f; lhs = false))
    length(rows) == nrow(df) || throw(ArgumentError("predict: the new data have missing values in columns the model uses"))
    _modelmatrix(m.schema, df, rows)
end

function _irls(sch, X::Matrix{Float64}, y::Vector{Float64}, d, l, wts, off; dropcollinear::Bool = true, maxiter::Integer = 30,
               minstepfac::Real = 0.001, atol::Real = 1e-6, rtol::Real = 1e-6, start = nothing, verbose::Bool = false)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("number of rows in X and y must match"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be positive"))
    0 < minstepfac < 1 || throw(ArgumentError("minstepfac must be in (0, 1)"))
    w = _weightsvec(wts, n)
    o = off === nothing ? Float64[] : Float64.(off)
    length(o) == 0 || length(o) == n || throw(DimensionMismatch("offset must have length $n or length 0 but was $(length(o))"))
    _checky(d, y)
    _, piv, rank = _pchol(X' * X, -1.0)
    if !dropcollinear && rank < p
        throw(PosDefException(rank + 1))
    end
    st = _glm_state(d, l, y, _initialeta(d, l, y, w, o), w, o)
    if start === nothing || isempty(start)
        z = st.eta .+ st.wrkres
        isempty(o) || (z = z .- o)
        U, delbeta = _wls(X, st.wrkwt, z, piv, rank)
        beta0 = zeros(p)
        st = _glm_state(d, l, y, X * muladd.(1.0, delbeta, beta0), w, o)
        beta0 = beta0 .+ delbeta .* 1.0
    else
        beta0 = Float64.(start)
        U = zeros(rank, rank)
        st = _glm_state(d, l, y, X * beta0, w, o)
    end
    devold = sum(st.devres)
    cvg = false
    iter = 0
    for i in 1:maxiter
        iter = i
        f = 1.0
        dev = Inf
        delbeta = zeros(p)
        try
            U, delbeta = _wls(X, st.wrkwt, st.wrkres, piv, rank)
            st = _glm_state(d, l, y, X * muladd.(f, delbeta, beta0), w, o)
            dev = sum(st.devres)
        catch e
            _isdomain(e) ? (dev = Inf) : rethrow(e)
        end
        # step-halving while the deviance does not decrease (rtol*dev allows for rounding)
        while dev > devold + rtol * dev
            f /= 2
            f > minstepfac || error("step-halving failed at beta0 = $beta0")
            try
                st = _glm_state(d, l, y, X * muladd.(f, delbeta, beta0), w, o)
                dev = sum(st.devres)
            catch e
                _isdomain(e) ? (dev = Inf) : rethrow(e)
            end
        end
        beta0 = beta0 .+ delbeta .* f
        verbose && println("Iteration: $i, deviance: $dev, diff.dev.:$(devold - dev)")
        if devold - dev < max(rtol * devold, atol)
            cvg = true
            break
        end
        isfinite(dev) || error("the deviance is not finite (iteration $i)")
        devold = dev
    end
    cvg || error("failure to converge after $maxiter iterations")
    GeneralizedLinearModel(sch, X, y, d, l, w, o, beta0, U, piv, rank, st, iter, _hasintercept(X), maxiter, Float64(minstepfac),
                           Float64(atol), Float64(rtol))
end

function glm(f::FormulaTerm, df::DataFrame, d::UnivariateDistribution, l::Link = canonicallink(d); weights = nothing, wts = nothing,
             offset = nothing, kwargs...)
    sch, rows = _schema(f, df)
    w = weights === nothing ? wts : weights
    w = w === nothing ? nothing : Float64.(w)[rows]
    o = offset === nothing ? nothing : Float64.(offset)[rows]
    _irls(sch, _modelmatrix(sch, df, rows), _response(f, df, rows), d, l, w, o; kwargs...)
end
glm(X::AbstractMatrix, y::AbstractVector, d::UnivariateDistribution, l::Link = canonicallink(d); weights = nothing, wts = nothing,
    offset = nothing, kwargs...) =
    _irls(nothing, Float64.(X), Float64.(y), d, l, weights === nothing ? wts : weights, offset; kwargs...)

# --------------------------------------------------------------------------- glm accessors

deviance(m::GeneralizedLinearModel) = sum(m.st.devres)
dof(m::GeneralizedLinearModel) = dispersion_parameter(m.d) ? m.rank + 1 : m.rank
linpred(m::GeneralizedLinearModel) = m.st.eta

function dispersion(m::GeneralizedLinearModel, sqr::Bool = false)
    dispersion_parameter(m.d) || return 1.0
    dofr = dof_residual(m)
    s = sum(m.st.wrkwt .* abs2.(m.st.wrkres)) / dofr
    dofr > 0 || return Inf
    sqr ? s : sqrt(s)
end

vcov(m::GeneralizedLinearModel) = _pred_inv(m.U, m.piv, m.rank) .* dispersion(m, true)

# Σ loglik_obs over the observations (μ[i], or one mean μ0 for every observation when μ is empty)
function _loglik_sum(d, y::Vector{Float64}, mu::Vector{Float64}, μ0::Float64, wts::Vector{Float64}, ϕ::Float64)
    ll = 0.0
    unit = length(wts) == 0
    one_mean = length(mu) == 0
    for i in eachindex(y)
        ll += loglik_obs(d, y[i], one_mean ? μ0 : mu[i], unit ? 1.0 : wts[i], ϕ)
    end
    ll
end

# Σ wᵢ devresid(yᵢ, μ0) for one mean μ0
function _devresid_sum(d, y::Vector{Float64}, μ0::Float64, wts::Vector{Float64})
    dev = 0.0
    unit = length(wts) == 0
    for i in eachindex(y)
        dev += (unit ? 1.0 : wts[i]) * devresid(d, y[i], μ0)
    end
    dev
end

function loglikelihood(m::GeneralizedLinearModel)
    ϕ = deviance(m) / (isempty(m.wts) ? length(m.y) : sum(m.wts))
    _loglik_sum(m.d, m.y, m.st.mu, 0.0, m.wts, ϕ)
end

# the null model: intercept only (or nothing at all), with the same offset and weights
function _nullmodel(m::GeneralizedLinearModel)
    X = ones(length(m.y), 1)
    _irls(nothing, X, m.y, m.d, m.link, m.wts, m.offset; maxiter = m.maxiter, minstepfac = m.minstepfac, atol = m.atol, rtol = m.rtol)
end

function _nullmean(m::GeneralizedLinearModel)
    m.intercept && return isempty(m.wts) ? sum(m.y) / length(m.y) : dot(m.y, m.wts) / sum(m.wts)
    return linkinv(m.link, 0.0)
end

function nulldeviance(m::GeneralizedLinearModel)
    isempty(m.offset) && return _devresid_sum(m.d, m.y, _nullmean(m), m.wts)
    m.intercept && return deviance(_nullmodel(m))
    return sum(_glm_state(m.d, m.link, m.y, zeros(length(m.y)), m.wts, m.offset).devres)
end

function nullloglikelihood(m::GeneralizedLinearModel)
    if isempty(m.offset)
        ϕ = nulldeviance(m) / (isempty(m.wts) ? length(m.y) : sum(m.wts))
        return _loglik_sum(m.d, m.y, Float64[], _nullmean(m), m.wts, ϕ)
    end
    m.intercept && return loglikelihood(_nullmodel(m))
    error("nullloglikelihood: a model with an offset and no intercept has no null model to fit")
end

# pseudo-R² (StatsAPI): McFadden's by default
function r2(m::GeneralizedLinearModel, variant::Symbol = :McFadden)
    ll = loglikelihood(m)
    ll0 = nullloglikelihood(m)
    variant === :McFadden && return 1 - ll / ll0
    variant === :CoxSnell && return 1 - exp(2 * (ll0 - ll) / nobs(m))
    variant === :Nagelkerke && return (1 - exp(2 * (ll0 - ll) / nobs(m))) / (1 - exp(2 * ll0 / nobs(m)))
    variant === :devianceratio && return 1 - deviance(m) / nulldeviance(m)
    throw(ArgumentError("r2: variant must be :McFadden, :CoxSnell, :Nagelkerke or :devianceratio"))
end

# residuals; GLM.jl defines none for GLMs, J gives R's choice of types (deviance by default)
function residuals(m::GeneralizedLinearModel; type::Symbol = :deviance)
    y = m.y
    mu = m.st.mu
    type === :response && return y - mu
    type === :working && return copy(m.st.wrkres)
    type === :deviance && return sign.(y - mu) .* sqrt.(m.st.devres)
    if type === :pearson
        w = isempty(m.wts) ? ones(length(y)) : m.wts
        return [(y[i] - mu[i]) * sqrt(w[i]) / sqrt(glmvar(m.d, mu[i])) for i in eachindex(y)]
    end
    throw(ArgumentError("residuals: type must be :deviance, :pearson, :response or :working"))
end

function confint(m::GeneralizedLinearModel; level = 0.95)
    se = stderror(m)
    q = quantile(Normal(), (1 - level) / 2)
    hcat(m.beta + q * se, m.beta - q * se)
end

function _glm_predict(m::GeneralizedLinearModel, X, offset, interval, level)
    eta = X * m.beta
    if !isempty(m.offset)
        (offset !== nothing && length(offset) == size(X, 1)) ||
            throw(ArgumentError("fit with offset, so `offset` kw arg must be an offset of length `size(newX, 1)`"))
        eta = eta .+ offset
    elseif offset !== nothing && length(offset) > 0
        throw(ArgumentError("fit without offset, so value of `offset` kw arg does not make sense"))
    end
    mu = [linkinv(m.link, e) for e in eta]
    interval === nothing && return mu
    interval === :confidence || throw(ArgumentError("only :confidence intervals are defined"))
    q = quantile(Normal(), (1 + level) / 2)
    V = vcov(m)
    sd = [sqrt(dot(X[i, :], V * X[i, :])) for i in 1:size(X, 1)]
    lo = [linkinv(m.link, eta[i] - q * sd[i]) for i in eachindex(eta)]
    hi = [linkinv(m.link, eta[i] + q * sd[i]) for i in eachindex(eta)]
    DataFrame(prediction = mu, lower = lo, upper = hi)
end
predict(m::GeneralizedLinearModel, df::DataFrame; offset = nothing, interval = nothing, level = 0.95) =
    _glm_predict(m, _newX(m, df), offset, interval, level)
predict(m::GeneralizedLinearModel, X::AbstractMatrix; offset = nothing, interval = nothing, level = 0.95) =
    _glm_predict(m, Float64.(X), offset, interval, level)

# ---------------------------------------------------------------------------------- negbin

# maximum-likelihood θ of a negative binomial with means μ (GLM.jl's Newton iteration)
function _mle_for_θ(y::Vector{Float64}, μ::Vector{Float64}, wts::Vector{Float64}, maxiter, tol)
    unit = length(wts) == 0
    n = unit ? length(y) : sum(wts)
    s = 0.0
    for i in eachindex(y)
        s += (unit ? 1.0 : wts[i]) * (y[i] / μ[i] - 1)^2
    end
    θ = n / s
    for t in 1:maxiter
        θ = abs(θ)
        d1 = 0.0
        d2 = 0.0
        for i in eachindex(y)
            w = unit ? 1.0 : wts[i]
            yi = y[i]
            μi = μ[i]
            d1 += w * ((yi + θ) / (μi + θ) + log(μi + θ) - 1 - log(θ) - digamma(θ + yi) + digamma(θ))
            d2 += w * (-(yi + θ) / (μi + θ)^2 + 2 / (μi + θ) - 1 / θ - trigamma(θ + yi) + trigamma(θ))
        end
        δ = d1 / d2
        abs(δ) <= tol && return θ
        θ = θ - δ
    end
    error("estimating the negative binomial dispersion θ failed to converge after $maxiter iterations (the data may be Poisson)")
end

function negbin(f, df, args...; initialθ::Real = Inf, maxiter::Integer = 30, minstepfac::Real = 0.001, atol::Real = 1e-6,
                rtol::Real = 1e-6, verbose::Bool = false, kwargs...)
    maxiter >= 1 || throw(ArgumentError("maxiter must be positive"))
    atol > 0 || throw(ArgumentError("atol must be positive"))
    rtol > 0 || throw(ArgumentError("rtol must be positive"))
    initialθ > 0 || throw(ArgumentError("initialθ must be positive"))
    d0 = isinf(initialθ) ? Poisson() : NegativeBinomial(initialθ)
    m = glm(f, df, d0, args...; maxiter = maxiter, atol = atol, rtol = rtol, verbose = verbose, kwargs...)
    y = m.y
    θ = _mle_for_θ(y, m.st.mu, m.wts, maxiter, rtol)
    dd = sqrt(2 * max(1, deviance(m)))
    δ = 1.0
    ll = loglikelihood(m)
    ll0 = ll + 2 * dd
    for i in 1:maxiter
        if abs(ll0 - ll) / dd + abs(δ) <= rtol
            return m
        end
        verbose && println("[ Alternating iteration ", i, ", θ = ", θ, " ]")
        m = glm(f, df, NegativeBinomial(θ), args...; maxiter = maxiter, atol = atol, rtol = rtol, verbose = verbose, kwargs...)
        prevθ = θ
        θ = _mle_for_θ(y, m.st.mu, m.wts, maxiter, rtol)
        δ = prevθ - θ
        ll0 = ll
        ll = loglikelihood(m)
    end
    error("negbin: failure to converge after $maxiter alternating iterations")
end

# ----------------------------------------------------------------------------- coeftable

struct CoefTable
    cols
    colnms
    rownms
    pvalcol
    teststatcol
    dof        # degrees of freedom of the test statistics (Inf: z; for the 50% band of the display)
    level
end

_levstr(level) = isinteger(level * 100) ? string(round(Int, level * 100)) : string(level * 100)

function coeftable(m::LinearModel; level = 0.95)
    se = stderror(m)
    t = m.beta ./ se
    d = TDist(dof_residual(m))
    p = [isnan(x) ? NaN : 2 * ccdf(d, abs(x)) for x in t]
    ci = confint(m; level = level)
    lv = _levstr(level)
    CoefTable([m.beta, se, t, p, ci[:, 1], ci[:, 2]], ["Coef.", "Std. Error", "t", "Pr(>|t|)", "Lower $lv%", "Upper $lv%"],
              coefnames(m), 4, 3, dof_residual(m), level)
end

function coeftable(m::GeneralizedLinearModel; level = 0.95)
    cc = coef(m)
    se = stderror(m)
    zz = cc ./ se
    p = [isnan(z) ? NaN : 2 * ccdf(Normal(), abs(z)) for z in zz]
    ci = se * quantile(Normal(), (1 - level) / 2)
    lv = _levstr(level)
    CoefTable([cc, se, zz, p, cc + ci, cc - ci], ["Coef.", "Std. Error", "z", "Pr(>|z|)", "Lower $lv%", "Upper $lv%"], coefnames(m),
              4, 3, Inf, level)
end

# ------------------------------------------------------------------------------- display
#
# Deliberately not GLM.jl's text: a header block, the coefficients as a rounded table with a
# forest plot of their intervals, and lines of fit statistics (see display.j for the style).
# `display` (and the REPL) use colour on a colour terminal; `show`/`print` give the same in plain
# text.

# Each row is shown to the precision of its standard error (two significant figures of it), so a
# slope per gram and one per kilogram both read sensibly; scientific when that needs over 6
# decimals or the estimate is huge.
function _coef_row_text(est, se, lo, hi)
    isfinite(se) || return ("0", "—", "—", "—")
    sci = abs(est) >= 1e7 || (isfinite(se) && se != 0 && _digits_for(se, 2) >= 6 && se < 1e-5)
    f = sci ? (x -> isfinite(x) ? @sprintf("%.2e", x) : string(x)) : (x -> _fixed(x, _digits_for(se, 2)))
    return (f(est), f(se), f(lo), f(hi))
end

# The coefficient table as text, for terminal width `ui.width` (the forest column is dropped
# when it does not fit). `scale[i]`, when given, multiplies coefficient i for the forest glyphs
# only: with sd(xᵢ)/sd(y) they show standardised effects, so slopes of predictors in different
# units share one axis (an OLS interval on its own axis is the same symmetric picture every time).
function _coef_table(ui::_UI, ct::CoefTable; scale = nothing, perlab = "per SD")
    names = ct.rownms
    n = length(names)
    est = ct.cols[1]
    se = ct.cols[2]
    stat = ct.cols[ct.teststatcol]
    p = ct.cols[ct.pvalcol]
    lo = ct.cols[5]
    hi = ct.cols[6]
    q50 = quantile(TDist(ct.dof), 0.75)
    qs = [(lo[i], est[i] - q50 * se[i], est[i], est[i] + q50 * se[i], hi[i]) for i in 1:n]
    # intercepts get no glyph: they sit on the response scale and would squash every slope
    drawn = [names[i] != "(Intercept)" && all(isfinite, qs[i]) for i in 1:n]
    tone = [lo[i] > 0 ? _UI_POS : hi[i] < 0 ? _UI_NEG : _UI_NULL for i in 1:n]
    txt = [_coef_row_text(est[i], se[i], lo[i], hi[i]) for i in 1:n]
    estp = [t[1] for t in txt]
    ests = [_sty(ui, txt[i][1]; color = drawn[i] && tone[i] != _UI_NULL ? tone[i] : 0, bold = true) for i in 1:n]
    tstat = [isfinite(x) ? _fixed(x, 2) : "" for x in stat]
    pv = [isnan(x) ? "" : _pval(x) for x in p]
    cols = Any[_dalign(estp, ests), _dalign([t[2] for t in txt], [t[2] for t in txt]), _dalign(tstat, tstat),
               pv, _dalign([t[3] for t in txt], [t[3] for t in txt]), _dalign([t[4] for t in txt], [t[4] for t in txt])]
    lv = _levstr(ct.level)
    bold = s -> _sty(ui, s; bold = true)
    head = [bold("Estimate"), bold("Std.Error"), bold(ct.colnms[ct.teststatcol]), bold("p"), bold("l-$lv% CI"), bold("u-$lv% CI")]
    align = [:r, :r, :r, :r, :r, :r]
    plain = _table(ui, names, [head], cols, align)
    if scale !== nothing
        qs = [(s = scale[i]; q = qs[i]; (q[1] * s, q[2] * s, q[3] * s, q[4] * s, q[5] * s)) for i in 1:n]
        drawn = [drawn[i] && all(isfinite, qs[i]) for i in 1:n]
    end
    any(drawn) || return plain
    idx = findall(drawn)
    ax = _axis(qs[idx])
    shared = _shared_axis_ok(qs[idx], ax)
    forest = [drawn[i] ? _forest(ui, qs[i], shared ? ax : _row_axis(qs[i]), tone[i]) : "" for i in 1:n]
    cap = shared ? _axis_caption(ax) : rpad("per-row scale", _FOREST_W)
    head2 = vcat(fill("", 6), [_sty(ui, cap; color = _UI_KEY)])
    lab = scale === nothing ? "$lv% interval" : "$lv% CI $perlab"
    t = _table(ui, names, [vcat(head, [bold(lab)]), head2], vcat(cols, Any[forest]), vcat(align, [:l]))
    return _table_width(t) <= ui.width ? t : plain
end

Base.show(io::IO, ct::CoefTable) = print(io, _coef_table(_ui_plain(), ct))
_show_plain(io, ct::CoefTable) = print(io, _coef_table(_ui_display(), ct))

# the formula, lightly highlighted: response bold, operators dimmed
function _hl_formula(ui::_UI, f::FormulaTerm)
    op = s -> _sty(ui, s; color = _UI_KEY)
    terms = [join([_fshow(s) for s in _factors(t)], op(" & ")) for t in f.rhs]
    pushfirst!(terms, f.intercept ? "1" : "0")
    return _sty(ui, _fshow(f.lhs); bold = true) * op(" ~ ") * join(terms, op(" + "))
end

function _sd(v)
    n = length(v)
    n > 1 || return NaN
    mu = sum(v) / n
    return sqrt(sum(abs2, v .- mu) / (n - 1))
end

_plural(k, w) = string(k, " ", w, k == 1 ? "" : "s")
# a count (residual degrees of freedom, a sum of frequency weights) without ".0"
_count(x) = isinteger(x) && abs(x) < 1e15 ? string(round(Int, x)) : _sig(x, 6)

# the header block shared by lm and glm: model, formula (or design), data
function _model_head(ui::_UI, b, title, sub, m)
    key = s -> _sty(ui, s; color = _UI_KEY)
    println(b, _ui_key(ui, "Model"), _sty(ui, title; bold = true), key(" · " * sub))
    if m.schema === nothing
        println(b, _ui_key(ui, "Design"), "model matrix ", size(m.X, 1), "×", size(m.X, 2))
    else
        println(b, _ui_key(ui, "Formula"), _hl_formula(ui, m.schema.formula))
    end
    n = length(m.y)
    k = length(m.beta)
    data = string(n, " observations") * key(" · ") * _plural(k, "coefficient") * key(" · ") * _count(nobs(m) - m.rank) * " residual df"
    if m.rank < k
        data *= key(" · ") * _sty(ui, string(k - m.rank, " aliased (collinear)"); color = _UI_WARN)
    end
    isempty(m.wts) || (data *= key(" · ") * "weighted (sum " * _sig(sum(m.wts), 4) * ")")
    println(b, _ui_key(ui, "Data"), data)
    println(b)
end

function _lm_text(ui::_UI, m::LinearModel)
    ct = coeftable(m)
    sy = _sd(m.y)
    scale = [sy > 0 ? _sd(m.X[:, j]) / sy : NaN for j in 1:length(m.beta)]
    tab = _coef_table(ui, ct; scale = scale)
    w = _table_width(tab)
    df = dof_residual(m)
    key = s -> _sty(ui, s; color = _UI_KEY)
    b = IOBuffer()
    _model_head(ui, b, "Linear regression", "ordinary least squares", m)
    println(b, _section(ui, "Coefficients", w))
    println(b, tab)
    # fit statistics: how well, then the likelihood and information criteria
    fit = String[]
    push!(fit, key("R² ") * _fixed(r2(m), 3) * key(" (adjusted ") * _fixed(adjr2(m), 3) * key(")"))
    push!(fit, key("σ ") * _sig(sqrt(m.rss / df), 3))
    df1 = m.rank - (m.intercept ? 1 : 0)
    if df1 > 0 && df > 0 && m.rss > 0
        F = ((m.nulldev - m.rss) / df1) / (m.rss / df)
        pF = cdf(Beta(df / 2, df1 / 2), df / (df + df1 * F))   # P(F(df1, df) > F)
        push!(fit, key("F ") * _sig(F, 4) * key(" on $df1 and " * _count(df) * " df, p ") * _pval(pF))
    end
    ic = [key("log-lik ") * _fixed(loglikelihood(m), 2), key("AIC ") * _fixed(aic(m), 1), key("BIC ") * _fixed(bic(m), 1)]
    width = max(w, 60)
    println(b, _ui_items(ui, fit, width))
    print(b, _ui_items(ui, ic, width))
    return String(take!(b))
end

Base.show(io::IO, m::LinearModel) = print(io, _lm_text(_ui_plain(), m))
_show_plain(io, m::LinearModel) = print(io, _lm_text(_ui_display(), m))

_family_name(::Bernoulli) = "Bernoulli"
_family_name(::Binomial) = "binomial"
_family_name(::Gamma) = "gamma"
_family_name(::Geometric) = "geometric"
_family_name(::InverseGaussian) = "inverse Gaussian"
_family_name(d::NegativeBinomial) = "negative binomial (θ = " * _sig(d.r, 4) * ")"
_family_name(::Normal) = "Gaussian"
_family_name(::Poisson) = "Poisson"
_family_name(d) = string(typeof(d))

_link_name(::CauchitLink) = "cauchit"
_link_name(::CloglogLink) = "complementary log-log"
_link_name(::IdentityLink) = "identity"
_link_name(::InverseLink) = "inverse"
_link_name(::InverseSquareLink) = "inverse square"
_link_name(::LogitLink) = "logit"
_link_name(::LogLink) = "log"
_link_name(::NegativeBinomialLink) = "canonical (log μ/(μ+θ))"
_link_name(l::PowerLink) = "power " * string(l.λ)
_link_name(::ProbitLink) = "probit"
_link_name(::SqrtLink) = "square root"

_glm_title(d::Union{Bernoulli, Binomial}, ::LogitLink) = "Logistic regression"
_glm_title(d::Union{Bernoulli, Binomial}, ::ProbitLink) = "Probit regression"
_glm_title(d::Poisson, ::LogLink) = "Poisson regression"
_glm_title(d::NegativeBinomial, l) = "Negative binomial regression"
_glm_title(d::Gamma, l) = "Gamma regression"
_glm_title(d::Normal, ::IdentityLink) = "Linear regression"
_glm_title(d, l) = "Generalized linear model"

function _glm_text(ui::_UI, m::GeneralizedLinearModel)
    ct = coeftable(m)
    # glyphs on the linear-predictor scale per SD of each column, so slopes share one axis
    scale = [_sd(m.X[:, j]) for j in 1:length(m.beta)]
    tab = _coef_table(ui, ct; scale = scale, perlab = "per SD of x")
    w = _table_width(tab)
    key = s -> _sty(ui, s; color = _UI_KEY)
    b = IOBuffer()
    sub = _family_name(m.d) * " family, " * _link_name(m.link) * " link · IRLS, " * _plural(m.iter, "iteration")
    _model_head(ui, b, _glm_title(m.d, m.link), sub, m)
    println(b, _section(ui, "Coefficients", w))
    println(b, tab)
    n = nobs(m)
    rdf = n - m.rank
    fit = String[]
    push!(fit, key("deviance ") * _sig(deviance(m), 5) * key(" on " * _count(rdf) * " df"))
    nd = nulldeviance(m)
    ndf = n - (m.intercept ? 1 : 0)
    push!(fit, key("null ") * _sig(nd, 5) * key(" on " * _count(ndf) * " df"))
    if !dispersion_parameter(m.d) && ndf > rdf
        # likelihood-ratio test against the null model (dispersion fixed at 1)
        chi = nd - deviance(m)
        push!(fit, key("χ² ") * _sig(chi, 4) * key(" on " * _count(ndf - rdf) * " df, p ") * _pval(ccdf(Chisq(ndf - rdf), chi)))
    end
    if dispersion_parameter(m.d) && !(m.d isa NegativeBinomial)
        push!(fit, key("dispersion ") * _sig(dispersion(m, true), 4))
    end
    ic = [key("log-lik ") * _fixed(loglikelihood(m), 2), key("AIC ") * _fixed(aic(m), 1), key("BIC ") * _fixed(bic(m), 1)]
    width = max(w, 60)
    println(b, _ui_items(ui, fit, width))
    print(b, _ui_items(ui, ic, width))
    return String(take!(b))
end

Base.show(io::IO, m::GeneralizedLinearModel) = print(io, _glm_text(_ui_plain(), m))
_show_plain(io, m::GeneralizedLinearModel) = print(io, _glm_text(_ui_display(), m))
