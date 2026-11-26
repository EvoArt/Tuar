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
    dof        # residual degrees of freedom of the t statistics (for the 50% band of the display)
    level
end

function coeftable(m::LinearModel; level = 0.95)
    se = stderror(m)
    t = m.beta ./ se
    d = TDist(dof_residual(m))
    p = [2 * ccdf(d, abs(x)) for x in t]
    ci = confint(m; level = level)
    lv = string(round(Int, 100 * level))
    CoefTable([m.beta, se, t, p, ci[:, 1], ci[:, 2]], ["Coef.", "Std. Error", "t", "Pr(>|t|)", "Lower $lv%", "Upper $lv%"],
              coefnames(m.formula), 4, 3, dof_residual(m), level)
end

# ------------------------------------------------------------------------------- display
#
# Deliberately not GLM.jl's text: a header block, the coefficients as a rounded table with a
# forest plot of their intervals, and a line of fit statistics (see display.j for the style).
# `display` (and the REPL) use colour on a colour terminal; `show`/`print` give the same in plain
# text.

# Each row is shown to the precision of its standard error (two significant figures of it), so a
# slope per gram and one per kilogram both read sensibly; scientific when that needs over 6
# decimals or the estimate is huge.
function _coef_row_text(est, se, lo, hi)
    sci = abs(est) >= 1e7 || (isfinite(se) && se != 0 && _digits_for(se, 2) >= 6 && se < 1e-5)
    f = sci ? (x -> isfinite(x) ? @sprintf("%.2e", x) : string(x)) : (x -> _fixed(x, _digits_for(se, 2)))
    return (f(est), f(se), f(lo), f(hi))
end

# The coefficient table as text, for terminal width `ui.width` (the forest column is dropped
# when it does not fit). `scale[i]`, when given, multiplies coefficient i for the forest glyphs
# only: with sd(xᵢ)/sd(y) they show standardised effects, so slopes of predictors in different
# units share one axis (an OLS interval on its own axis is the same symmetric picture every time).
function _coef_table(ui::_UI, ct::CoefTable; scale = nothing)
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
    tstat = [_fixed(x, 2) for x in stat]
    pv = [_pval(x) for x in p]
    cols = Any[_dalign(estp, ests), _dalign([t[2] for t in txt], [t[2] for t in txt]), _dalign(tstat, tstat),
               pv, _dalign([t[3] for t in txt], [t[3] for t in txt]), _dalign([t[4] for t in txt], [t[4] for t in txt])]
    lv = string(round(Int, 100 * ct.level))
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
    lab = scale === nothing ? "$lv% interval" : "$lv% CI per SD"
    t = _table(ui, names, [vcat(head, [bold(lab)]), head2], vcat(cols, Any[forest]), vcat(align, [:l]))
    return _table_width(t) <= ui.width ? t : plain
end

Base.show(io::IO, ct::CoefTable) = print(io, _coef_table(_ui_plain(), ct))
_show_plain(io, ct::CoefTable) = print(io, _coef_table(_ui_display(), ct))

# the formula, lightly highlighted: response bold, operators dimmed
function _hl_formula(ui::_UI, f::FormulaTerm)
    op = s -> _sty(ui, s; color = _UI_KEY)
    terms = [join([string(s) for s in _tsyms(t)], op(" & ")) for t in f.rhs]
    pushfirst!(terms, f.intercept ? "1" : "0")
    return _sty(ui, string(f.lhs); bold = true) * op(" ~ ") * join(terms, op(" + "))
end

function _sd(v)
    n = length(v)
    n > 1 || return NaN
    mu = sum(v) / n
    return sqrt(sum(abs2, v .- mu) / (n - 1))
end

function _lm_text(ui::_UI, m::LinearModel)
    ct = coeftable(m)
    sy = _sd(m.y)
    scale = [sy > 0 ? _sd(m.X[:, j]) / sy : NaN for j in 1:length(m.beta)]
    tab = _coef_table(ui, ct; scale = scale)
    w = _table_width(tab)
    n = length(m.y)
    k = length(m.beta)
    df = n - k
    key = s -> _sty(ui, s; color = _UI_KEY)
    b = IOBuffer()
    println(b, _ui_key(ui, "Model"), _sty(ui, "Linear regression"; bold = true), key(" · ordinary least squares"))
    println(b, _ui_key(ui, "Formula"), _hl_formula(ui, m.formula))
    println(b, _ui_key(ui, "Data"), n, " observations", key(" · "), k, k == 1 ? " coefficient" : " coefficients",
            key(" · "), df, " residual df")
    println(b)
    println(b, _section(ui, "Coefficients", w))
    println(b, tab)
    # fit statistics: how well, then the likelihood and information criteria
    fit = String[]
    push!(fit, key("R² ") * _fixed(r2(m), 3) * key(" (adjusted ") * _fixed(adjr2(m), 3) * key(")"))
    push!(fit, key("σ ") * _sig(sqrt(m.rss / df), 3))
    df1 = k - (m.formula.intercept ? 1 : 0)
    if df1 > 0 && df > 0 && m.rss > 0
        F = ((m.tss - m.rss) / df1) / (m.rss / df)
        pF = cdf(Beta(df / 2, df1 / 2), df / (df + df1 * F))   # P(F(df1, df) > F)
        push!(fit, key("F ") * _sig(F, 4) * key(" on $df1 and $df df, p ") * _pval(pF))
    end
    ic = [key("log-lik ") * _fixed(loglikelihood(m), 2), key("AIC ") * _fixed(aic(m), 1), key("BIC ") * _fixed(bic(m), 1)]
    width = max(w, 60)
    println(b, _ui_items(ui, fit, width))
    print(b, _ui_items(ui, ic, width))
    return String(take!(b))
end

Base.show(io::IO, m::LinearModel) = print(io, _lm_text(_ui_plain(), m))
_show_plain(io, m::LinearModel) = print(io, _lm_text(_ui_display(), m))
