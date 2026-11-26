# StatsModels.jl formulas and GLM.jl's `lm`, first cut: numeric columns, interactions (`a & b`,
# `a * b`), intercept control (`0 +`, `1 +`). Categorical and function terms, and `glm`, are next.
#
# `@formula(y ~ a + b & c)` is lowered by J (no quoting in J) to `_formula(:y, (:a, (:b, :c)))`:
# a term is a column Symbol or a Tuple of Symbols (an interaction).

struct FormulaTerm
    lhs
    rhs
    intercept
end

_tsyms(t::Symbol) = (t,)
_tsyms(t::Tuple) = t
_star(a, b) = [a, b, (_tsyms(a)..., _tsyms(b)...)]
_tname(t::Symbol) = string(t)
_tname(t::Tuple) = join([string(s) for s in t], " & ")

function _formula(lhs, rhs::Tuple)
    icpt = true
    ts = []
    for t in rhs
        if t isa Integer
            icpt = t == 1
        elseif t isa AbstractVector
            for u in t
                u in ts || push!(ts, u)
            end
        else
            t in ts || push!(ts, t)
        end
    end
    # StatsModels orders terms by degree (stable)
    sorted = []
    for d in 1:8
        for t in ts
            length(_tsyms(t)) == d && push!(sorted, t)
        end
    end
    FormulaTerm(lhs, sorted, icpt)
end

function Base.show(io::IO, f::FormulaTerm)
    names = [_tname(t) for t in f.rhs]
    f.intercept ? pushfirst!(names, "1") : pushfirst!(names, "0")
    print(io, f.lhs, " ~ ", join(names, " + "))
end

_tcol(df, t::Symbol) = Float64.(df[!, t])
function _tcol(df, t::Tuple)
    v = _tcol(df, t[1])
    for k in 2:length(t)
        v = v .* _tcol(df, t[k])
    end
    v
end

coefnames(f::FormulaTerm) = f.intercept ? ["(Intercept)"; [_tname(t) for t in f.rhs]] : [_tname(t) for t in f.rhs]

function modelmatrix(f::FormulaTerm, df::DataFrame)
    off = f.intercept ? 1 : 0
    X = ones(nrow(df), length(f.rhs) + off)
    for j in 1:length(f.rhs)
        X[:, j + off] = _tcol(df, f.rhs[j])
    end
    X
end

# ------------------------------------------------------------------------------------- lm

struct LinearModel
    formula
    X
    y
    beta
    vcov
    rss
    tss
end

function lm(f::FormulaTerm, df::DataFrame)
    X = modelmatrix(f, df)
    y = Float64.(df[!, f.lhs])
    C = cholesky(X' * X)
    beta = C \ (X' * y)
    r = y - X * beta
    rss = sum(abs2, r)
    n, p = size(X)
    vc = (rss / (n - p)) .* inv(C)
    tss = f.intercept ? sum(abs2, y .- sum(y) / n) : sum(abs2, y)
    LinearModel(f, X, y, beta, vc, rss, tss)
end

formula(m::LinearModel) = m.formula
coef(m::LinearModel) = m.beta
vcov(m::LinearModel) = m.vcov
stderror(m::LinearModel) = [sqrt(m.vcov[i, i]) for i in 1:length(m.beta)]
nobs(m::LinearModel) = Float64(length(m.y))
dof_residual(m::LinearModel) = Float64(length(m.y) - length(m.beta))
deviance(m::LinearModel) = m.rss
fitted(m::LinearModel) = m.X * m.beta
residuals(m::LinearModel) = m.y - m.X * m.beta
predict(m::LinearModel) = fitted(m)
predict(m::LinearModel, df::DataFrame) = modelmatrix(m.formula, df) * m.beta
r2(m::LinearModel) = 1 - m.rss / m.tss
adjr2(m::LinearModel) = 1 - (1 - r2(m)) * (nobs(m) - (m.formula.intercept ? 1 : 0)) / dof_residual(m)
loglikelihood(m::LinearModel) = -nobs(m) / 2 * (log(2π * m.rss / nobs(m)) + 1)
aic(m::LinearModel) = -2 * loglikelihood(m) + 2 * (length(m.beta) + 1)
bic(m::LinearModel) = -2 * loglikelihood(m) + (length(m.beta) + 1) * log(nobs(m))

function confint(m::LinearModel; level = 0.95)
    se = stderror(m)
    q = quantile(TDist(dof_residual(m)), (1 - level) / 2)
    hcat(m.beta + q * se, m.beta - q * se)
end

# ----------------------------------------------------------------------------- coeftable

struct CoefTable
    cols
    colnms
    rownms
    pvalcol
    teststatcol
end

function coeftable(m::LinearModel; level = 0.95)
    se = stderror(m)
    t = m.beta ./ se
    d = TDist(dof_residual(m))
    p = [2 * ccdf(d, abs(x)) for x in t]
    ci = confint(m; level = level)
    lv = string(round(Int, 100 * level))
    CoefTable([m.beta, se, t, p, ci[:, 1], ci[:, 2]], ["Coef.", "Std. Error", "t", "Pr(>|t|)", "Lower $lv%", "Upper $lv%"], coefnames(m.formula), 4, 3)
end

Base.show(io::IO, ct::CoefTable) = print(io, _coeftable_show(ct.rownms, ct.colnms, ct.cols, ct.pvalcol, ct.teststatcol))

function Base.show(io::IO, m::LinearModel)
    print(io, "StatsModels.TableRegressionModel{LinearModel{GLM.LmResp{Vector{Float64}}, GLM.DensePredChol{Float64, LinearAlgebra.CholeskyPivoted{Float64, Matrix{Float64}, Vector{Int64}}}}, Matrix{Float64}}\n\n")
    print(io, m.formula, "\n\nCoefficients:\n")
    show(io, coeftable(m))
end
