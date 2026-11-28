# Bayesian regression models in the style of R's brms: `brm(y ~ x + (1 | g), df, Poisson())`.
#
# The model is what brms fits: one linear predictor for the mean,
#     eta = offset + Intercept + Xc * b + sum over group terms of Z * r[group],
# with the population-level design centred (Xc = X - colmeans; the reported b_Intercept is
# Intercept - means' b, as brms), group-level effects non-centred (r = diag(sd) * L * z with
# z ~ N(0, 1) and L the Cholesky factor of their correlation matrix, LKJ prior), the auxiliary
# parameters (sigma, shape, nu, phi) as scalars, and brms's default priors.
#
# The work is split in two. This file (run once per model) parses the formula, builds the design
# matrices (the same model-frame rules as `lm`/`glm`, with brms's names), chooses the priors and
# formats the result. The sampler and the log density, with a closed-form gradient, are compiled
# into J itself (crates/j-vm/src/bayes: Stan's NUTS and windowed adaptation, chains in parallel
# on threads), which is why a first `brm` call samples immediately: there is nothing to compile.
# The approach is PracticalBayesianRegression.jl's.
#
# Also: `nuts(f, x0)` samples any log density `f(x) -> (logdensity, gradient)` with the same
# sampler, so a model brm does not cover can be written by hand (`value_and_gradient` gives the
# gradient by automatic differentiation).

# ------------------------------------------------------------------------- formula terms

# `(1 + x | g)` (correlated) or `(1 + x || g)`; `group` holds one Symbol, or several for `g1:g2`
struct GroupTerm
    terms
    group
    correlated::Bool
end
_reterm(ts, gs, corr) = GroupTerm(ts, gs, corr)
_gterm_text(t) = t isa Integer ? string(t) : _tname(t)
_gname(t::GroupTerm) = join([string(s) for s in t.group], ":")
_fkey(t::GroupTerm) = "(" * join([_gterm_text(x) for x in t.terms], " + ") * (t.correlated ? " | " : " || ") * _gname(t) * ")"
_fshow(t::GroupTerm) = _fkey(t)

# brms addition terms on the response: `y | trials(n)`, `y | weights(w)`
struct Addition
    name::String
    args
end
_addition(name, args) = Addition(name, args)
_add_text(a::Addition) = a.name * "(" * join([string(x) for x in a.args], ", ") * ")"

struct ResponseTerm
    y
    adds
end
_resp(y, adds) = ResponseTerm(y, adds)
_fkey(r::ResponseTerm) = _fkey(r.y)
_fshow(r::ResponseTerm) = _fshow(r.y) * " | " * join([_add_text(a) for a in r.adds], " + ")

# ------------------------------------------------------------------------------- families

struct BrmsFamily
    name::String   # brms's name
    link::String
end
Base.show(io::IO, f::BrmsFamily) = print(io, f.name, "(link = \"", f.link, "\")")

_linkname(l::String) = l
_linkname(l::Symbol) = string(l)
_linkname(::LogitLink) = "logit"
_linkname(::ProbitLink) = "probit"
_linkname(::LogLink) = "log"
_linkname(::IdentityLink) = "identity"
_fam(name, link, def) = BrmsFamily(name, link === nothing ? def : _linkname(link))

gaussian(; link = nothing) = _fam("gaussian", link, "identity")
student(; link = nothing) = _fam("student", link, "identity")
lognormal(; link = nothing) = _fam("lognormal", link, "identity")
bernoulli(; link = nothing) = _fam("bernoulli", link, "logit")
poisson(; link = nothing) = _fam("poisson", link, "log")
negbinomial(; link = nothing) = _fam("negbinomial", link, "log")
gammafamily(; link = nothing) = _fam("gamma", link, "log")
weibull(; link = nothing) = _fam("weibull", link, "log")
betafamily(; link = nothing) = _fam("beta", link, "logit")
exponentialfamily(; link = nothing) = _fam("exponential", link, "log")
binomialfamily(; link = nothing) = _fam("binomial", link, "logit")

# a Distributions.jl type as the family, as `glm` takes it
_brms_family(f::BrmsFamily, link) = link === nothing ? f : BrmsFamily(f.name, _linkname(link))
_brms_family(::Normal, link) = _fam("gaussian", link, "identity")
_brms_family(::TDist, link) = _fam("student", link, "identity")
_brms_family(::LogNormal, link) = _fam("lognormal", link, "identity")
_brms_family(::Bernoulli, link) = _fam("bernoulli", link, "logit")
_brms_family(::Binomial, link) = _fam("binomial", link, "logit")
_brms_family(::Poisson, link) = _fam("poisson", link, "log")
_brms_family(::NegativeBinomial, link) = _fam("negbinomial", link, "log")
_brms_family(::Gamma, link) = _fam("gamma", link, "log")
_brms_family(::Weibull, link) = _fam("weibull", link, "log")
_brms_family(::Beta, link) = _fam("beta", link, "logit")
_brms_family(::Exponential, link) = _fam("exponential", link, "log")

function _aux_names(f::BrmsFamily)
    f.name in ("gaussian", "lognormal") && return ["sigma"]
    f.name == "student" && return ["sigma", "nu"]
    f.name in ("negbinomial", "gamma", "weibull") && return ["shape"]
    f.name == "beta" && return ["phi"]
    return String[]
end

const _BRM_LINKS = ["gaussian identity", "student identity", "lognormal identity", "bernoulli logit", "bernoulli probit",
                    "binomial logit", "poisson log", "negbinomial log", "gamma log", "exponential log", "beta logit", "weibull log"]

# ---------------------------------------------------------------------------------- priors
#
# A prior is `[kind, a, b, c]` (the kinds of crates/j-vm/src/bayes/prior.rs), or `[-1, eta]` for
# LKJ. Written as brms's strings ("normal(0, 5)", "student_t(3, 0, 2.5)"), as Distributions.jl
# objects (Normal(0, 5), Exponential(1)), or `nothing` for flat.

const _PRIOR_NAMES = ["normal", "student_t", "cauchy", "exponential", "gamma", "inv_gamma", "lognormal", "beta", "uniform", "logistic", "double_exponential"]

struct BrmsLKJ
    eta::Float64
end
lkj(eta) = BrmsLKJ(Float64(eta))

struct BrmsPrior
    vec::Vector{Float64}
    class::String
    coef::String
    group::String
end

"""
    prior(p; class = :b, coef = "", group = "")

A prior for `brm(...; prior = [...])`, as brms's `prior()`: `p` is a brms string
(`"normal(0, 1)"`, `"student_t(3, 0, 2.5)"`, `"exponential(1)"`, `"lkj(2)"`), a distribution
(`Normal(0, 1)`, `Exponential(1)`, `Gamma(2, 10)`, `lkj(2)`), or `nothing` (flat). `class` is
`:b`, `:Intercept`, `:sd`, `:cor`, `:sigma`, `:shape`, `:nu` or `:phi`; `coef` and `group` narrow
it to one coefficient or grouping factor. The most specific prior wins.
"""
prior(p; class = "b", coef = "", group = "", dpar = "") = BrmsPrior(_prior_vec(p), string(class), string(coef), string(group))

_prior_vec(v::Vector{Float64}) = v
_prior_vec(::Nothing) = [0.0, 0.0, 0.0, 0.0]
_prior_vec(l::BrmsLKJ) = [-1.0, l.eta, 0.0, 0.0]
_prior_vec(d::Normal) = (p = params(d); [1.0, p[1], p[2], 0.0])
_prior_vec(d::TDist) = [2.0, params(d)[1], 0.0, 1.0]
_prior_vec(d::Cauchy) = (p = params(d); [3.0, p[1], p[2], 0.0])
_prior_vec(d::Exponential) = [4.0, 1 / params(d)[1], 0.0, 0.0]
_prior_vec(d::Gamma) = (p = params(d); [5.0, p[1], 1 / p[2], 0.0])
_prior_vec(d::InverseGamma) = (p = params(d); [6.0, p[1], p[2], 0.0])
_prior_vec(d::LogNormal) = (p = params(d); [7.0, p[1], p[2], 0.0])
_prior_vec(d::Beta) = (p = params(d); [8.0, p[1], p[2], 0.0])
_prior_vec(d::Uniform) = (p = params(d); [9.0, p[1], p[2], 0.0])
_prior_vec(d::Logistic) = (p = params(d); [10.0, p[1], p[2], 0.0])
_prior_vec(d::Laplace) = (p = params(d); [11.0, p[1], p[2], 0.0])
function _prior_vec(s::String)
    s = strip(s)
    isempty(s) && return [0.0, 0.0, 0.0, 0.0]
    k = findfirst('(', s)
    (k === nothing || s[end] != ')') && throw(ArgumentError("cannot read the prior \"$s\" (write e.g. \"normal(0, 1)\")"))
    name = strip(s[1:(k - 1)])
    args = [parse(Float64, strip(a)) for a in split(s[(k + 1):(end - 1)], ",")]
    name == "lkj" && return [-1.0, args[1], 0.0, 0.0]
    i = findfirst(==(name), _PRIOR_NAMES)
    i === nothing && throw(ArgumentError("prior family \"$name\" is not supported (supported: $(join(_PRIOR_NAMES, ", ")), lkj)"))
    need = name == "student_t" ? 3 : name == "exponential" ? 1 : 2
    length(args) == need || throw(ArgumentError("prior \"$s\": $name takes $need arguments"))
    return vcat([Float64(i)], args, zeros(3 - need))
end

_g(x) = isinteger(x) && abs(x) < 1e15 ? string(round(Int, x)) : string(x)
function _prior_text(v)
    k = round(Int, v[1])
    k == 0 && return "(flat)"
    k == -1 && return "lkj(" * _g(v[2]) * ")"
    name = _PRIOR_NAMES[k]
    n = name == "student_t" ? 3 : name == "exponential" ? 1 : 2
    return name * "(" * join([_g(v[1 + i]) for i in 1:n], ", ") * ")"
end

# the user's priors as a vector of BrmsPrior, from `nothing`, one prior, a vector, or a
# NamedTuple keyed by class or parameter name: `(b = Normal(0, 1), sd_g = Exponential(1),
# b_x = "normal(0, 5)", sigma = Exponential(1))`
_user_priors(::Nothing) = []
_user_priors(p::BrmsPrior) = [p]
_user_priors(v::AbstractVector) = [p for p in v]
function _user_priors(nt::NamedTuple)
    out = []
    for k in keys(nt)
        key = string(k)
        v = _prior_vec(getfield(nt, k))
        if startswith(key, "b_")
            push!(out, BrmsPrior(v, "b", key[3:end], ""))
        elseif startswith(key, "sd_") || startswith(key, "cor_")
            cls = startswith(key, "sd_") ? "sd" : "cor"
            rest = key[(length(cls) + 2):end]
            parts = split(rest, "__")
            push!(out, BrmsPrior(v, cls, length(parts) > 1 ? string(parts[2]) : "", string(parts[1])))
        else
            push!(out, BrmsPrior(v, key, "", ""))
        end
    end
    return out
end

# the most specific user prior for (class, coef, group), else the default
function _pick(user, class, coef, group, default)
    best = nothing
    score = -1
    for p in user
        p.class == class || continue
        (p.coef == "" || p.coef == coef) || continue
        (p.group == "" || p.group == group) || continue
        s = (p.coef != "" ? 2 : 0) + (p.group != "" ? 1 : 0)
        if s >= score
            best = p
            score = s
        end
    end
    return best === nothing ? (default, "default") : (best.vec, "user")
end

_tmedian(x) = median(x)
_rmad(x) = 1.4826 * median(abs.(x .- median(x)))

# brms's default location and scale (def_scale_prior) from the response on the link scale
function _loc_scale(link, y)
    link in ("identity", "log", "inverse", "sqrt") || return (0.0, 2.5)
    yy = Float64[]
    for v in y
        u = link == "identity" ? Float64(v) :
            link == "log" ? (w = v == 0 ? 0.1 : Float64(v); w > 0 ? log(w) : NaN) :
            link == "inverse" ? 1 / (v == 0 ? 0.1 : Float64(v)) :
            (v >= 0 ? sqrt(Float64(v)) : NaN)
        push!(yy, u)
    end
    any(isnan, yy) && return (0.0, 2.5)
    s = round(_rmad(yy); digits = 1)
    scale = isfinite(s) ? max(2.5, s) : 2.5
    loc = round(median(yy); digits = 1)
    return (isfinite(loc) ? loc : 0.0, scale)
end

function _default_prior(fam::BrmsFamily, class, y)
    plink = fam.name == "lognormal" ? "log" : fam.link
    loc, scale = _loc_scale(plink, y)
    class == "Intercept" && return [2.0, 3.0, loc, scale]
    class == "b" && return [0.0, 0.0, 0.0, 0.0]
    class == "sd" && return [2.0, 3.0, 0.0, scale]
    class == "cor" && return [-1.0, 1.0, 0.0, 0.0]
    class == "sigma" && return [2.0, 3.0, 0.0, _loc_scale(fam.name == "lognormal" ? "log" : "identity", y)[2]]
    class == "shape" && return fam.name == "negbinomial" ? [6.0, 0.4, 0.3, 0.0] : [5.0, 0.01, 0.01, 0.0]
    class == "nu" && return [5.0, 2.0, 0.1, 0.0]
    class == "phi" && return [5.0, 0.01, 0.01, 0.0]
    return [0.0, 0.0, 0.0, 0.0]
end

# ------------------------------------------------------------------------------ the model

struct _BrmGroup
    term::GroupTerm
    name::String           # "g", or "g1:g2"
    sch                    # the schema of its terms (for new data)
    coefs::Vector{String}  # brms coefficient names ("Intercept", "x")
    levels::Vector{String}
    idx::Vector{Int}
    Z::Matrix{Float64}
    correlated::Bool
    sd_priors::Matrix{Float64}
    lkj::Float64
end

struct _BrmModel
    formula::FormulaTerm
    family::BrmsFamily
    yterm
    adds
    sch
    intercept::Bool
    bnames::Vector{String}
    X::Matrix{Float64}     # centred, without the intercept column
    means::Vector{Float64}
    y::Vector{Float64}
    trials::Vector{Float64}
    weights::Vector{Float64}
    groups
    int_prior::Vector{Float64}
    b_priors::Matrix{Float64}
    aux_priors::Matrix{Float64}
    prior_rows             # (class, coef, group, prior text, source) per parameter
end

# brms's names for design columns: StatsModels' "group: b" is R's "groupb", "x & z" is "x:z";
# brms then drops or spells out characters Stan cannot use in a name
function _brms_name(s)
    s = replace(replace(s, " & " => ":"), ": " => "")
    b = IOBuffer()
    for c in s
        if c == '+'
            print(b, "P")
        elseif c == '-'
            print(b, "M")
        elseif c == '*'
            print(b, "MU")
        elseif c == '/'
            print(b, "D")
        elseif c == '^'
            print(b, "E")
        elseif c == '='
            print(b, "EQ")
        elseif !(c in (' ', '(', ')', '[', ']', ',', '"', '\'', '?'))
            print(b, c)
        end
    end
    return String(take!(b))
end

function _syms_of(t)
    t isa Integer && return Symbol[]
    out = Symbol[]
    for g in _factors(t)
        for s in (g isa Symbol ? (g,) : g.syms)
            s in out || push!(out, s)
        end
    end
    return out
end

function _levels_of(df, syms, rows)
    cols = [_fvals(df, s, rows) for s in syms]
    if length(cols) == 1
        v = cols[1]
        lv = sort(unique(v))
        return [string(x) for x in lv], [string(x) for x in v]
    end
    vals = [join([string(c[i]) for c in cols], "_") for i in 1:length(rows)]
    return sort(unique(vals)), vals
end

function _check_response(fam, y, trials)
    n = fam.name
    if n == "bernoulli"
        all(v -> v == 0 || v == 1, y) || throw(ArgumentError("brm: a bernoulli response must be 0/1 (or Bool)"))
    elseif n in ("poisson", "negbinomial")
        all(v -> v >= 0 && isinteger(v), y) || throw(ArgumentError("brm: a $n response must be counts (non-negative integers)"))
    elseif n == "binomial"
        all(i -> y[i] >= 0 && y[i] <= trials[i] && isinteger(y[i]), 1:length(y)) ||
            throw(ArgumentError("brm: a binomial response must be counts between 0 and trials"))
    elseif n in ("gamma", "lognormal", "weibull", "exponential")
        all(v -> v > 0, y) || throw(ArgumentError("brm: a $n response must be positive"))
    elseif n == "beta"
        all(v -> 0 < v && v < 1, y) || throw(ArgumentError("brm: a beta response must lie strictly between 0 and 1"))
    end
end

function _brm_model(f::FormulaTerm, df::DataFrame, fam::BrmsFamily, prior)
    (fam.name * " " * fam.link) in _BRM_LINKS ||
        throw(ArgumentError("brm: family $(fam.name) with link $(fam.link) is not supported yet (supported: $(join(_BRM_LINKS, ", ")))"))
    user = _user_priors(prior)
    resp = f.lhs
    yterm = resp isa ResponseTerm ? resp.y : resp
    adds = resp isa ResponseTerm ? collect(resp.adds) : []
    fixed = [t for t in f.rhs if !(t isa GroupTerm)]
    gterms = [t for t in f.rhs if t isa GroupTerm]
    # one row set for every part of the model: rows with a value in every column it reads
    syms = _syms_of(yterm)
    for t in fixed
        append!(syms, _syms_of(t))
    end
    for a in adds
        append!(syms, [s for s in a.args if s isa Symbol])
    end
    for g in gterms
        for t in g.terms
            append!(syms, _syms_of(t))
        end
        append!(syms, collect(g.group))
    end
    rows = _mf_rows(df, unique(syms))
    n = length(rows)
    n > 0 || throw(ArgumentError("brm: no complete rows in the data"))
    fe = FormulaTerm(yterm, fixed, f.intercept)
    sch, _ = _schema(fe, df; rows = rows)
    Xf = _modelmatrix(sch, df, rows)
    names = sch.names
    y = Float64.(_fvals(df, yterm, rows))
    trials = Float64[]
    weights = Float64[]
    for a in adds
        v = length(a.args) == 1 && a.args[1] isa Symbol ? Float64.(_fvals(df, a.args[1], rows)) :
            length(a.args) == 1 ? fill(Float64(a.args[1]), n) : throw(ArgumentError("brm: $(_add_text(a)) takes one argument"))
        if a.name == "trials"
            trials = v
        elseif a.name == "weights"
            weights = v
        else
            throw(ArgumentError("brm: the addition term $(a.name)() is not supported yet (trials, weights are)"))
        end
    end
    if fam.name == "binomial" && isempty(trials)
        all(v -> v == 0 || v == 1, y) || throw(ArgumentError("brm: a binomial model needs the number of trials: y | trials(n) ~ ..."))
        trials = ones(n)
    end
    _check_response(fam, y, isempty(trials) ? ones(n) : trials)
    icpt = f.intercept
    keep = icpt ? (2:size(Xf, 2)) : (1:size(Xf, 2))
    X = Xf[:, keep]
    bnames = [_brms_name(s) for s in names[keep]]
    k = length(bnames)
    means = icpt ? [sum(X[:, j]) / n for j in 1:k] : zeros(k)
    if icpt
        for j in 1:k
            X[:, j] = X[:, j] .- means[j]
        end
    end
    rowsP = []
    int_prior = [0.0, 0.0, 0.0, 0.0]
    if icpt
        v, src = _pick(user, "Intercept", "", "", _default_prior(fam, "Intercept", y))
        int_prior = v
        push!(rowsP, ("Intercept", "", "", _prior_text(v), src))
    end
    b_priors = zeros(k, 4)
    for j in 1:k
        v, src = _pick(user, "b", bnames[j], "", _default_prior(fam, "b", y))
        b_priors[j, :] = v
        push!(rowsP, ("b", bnames[j], "", _prior_text(v), src))
    end
    groups = []
    for g in gterms
        gf = _formula(yterm, g.terms)
        gsch, _ = _schema(gf, df; rows = rows)
        Z = _modelmatrix(gsch, df, rows)
        coefs = [s == "(Intercept)" ? "Intercept" : _brms_name(s) for s in gsch.names]
        q = length(coefs)
        q > 0 || throw(ArgumentError("brm: the group term $(_fkey(g)) has no columns"))
        levels, vals = _levels_of(df, collect(g.group), rows)
        idx = _levelcodes(vals, levels)
        gname = _gname(g)
        sdp = zeros(q, 4)
        for j in 1:q
            v, src = _pick(user, "sd", coefs[j], gname, _default_prior(fam, "sd", y))
            v[1] < 0 && throw(ArgumentError("brm: lkj() is a prior for class :cor, not :sd"))
            sdp[j, :] = v
            push!(rowsP, ("sd", coefs[j], gname, _prior_text(v), src))
        end
        corr = g.correlated && q > 1
        eta = 1.0
        if corr
            v, src = _pick(user, "cor", "", gname, _default_prior(fam, "cor", y))
            v[1] == -1 || throw(ArgumentError("brm: the prior of class :cor must be lkj(eta)"))
            eta = v[2]
            push!(rowsP, ("cor", "", gname, _prior_text(v), src))
        end
        push!(groups, _BrmGroup(g, gname, gsch, coefs, levels, idx, Z, corr, sdp, eta))
    end
    an = _aux_names(fam)
    aux_priors = zeros(length(an), 4)
    for j in 1:length(an)
        v, src = _pick(user, an[j], "", "", _default_prior(fam, an[j], y))
        aux_priors[j, :] = v
        push!(rowsP, (an[j], "", "", _prior_text(v), src))
    end
    for p in user
        known = p.class in ("Intercept", "b", "sd", "cor") || p.class in an
        known || throw(ArgumentError("brm: no parameters of class :$(p.class) in this model (classes: $(join(vcat(["Intercept", "b", "sd", "cor"], an), ", ")))"))
    end
    return _BrmModel(f, fam, yterm, adds, sch, icpt, bnames, X, means, y, trials, weights, groups, int_prior, b_priors,
                     aux_priors, rowsP)
end

# The model as the compiled sampler takes it (crates/j-vm/src/bayes/mod.rs `model_from`).
function _brm_spec(m::_BrmModel; X = m.X, y = m.y, trials = m.trials, weights = m.weights, groups = nothing,
                   chains = 1, iter = 0, warmup = 0, thin = 1, seed = 0, delta = 0.8, max_depth = 10, dense = false,
                   cores = 1, init = 2.0, prior_only = false)
    gs = groups === nothing ? [(idx = g.idx, nlev = length(g.levels), Z = g.Z, correlated = g.correlated,
                                sd_priors = g.sd_priors, lkj = g.lkj) for g in m.groups] : groups
    return (family = m.family.name, link = m.family.link, y = y, trials = trials, weights = weights, offset = Float64[],
            intercept = m.intercept, int_prior = m.int_prior, X = X, means = m.means, b_priors = m.b_priors,
            groups = gs, aux_priors = m.aux_priors, prior_only = prior_only, chains = chains, iter = iter,
            warmup = warmup, thin = thin, seed = seed, delta = delta, max_depth = max_depth, dense = dense,
            cores = cores, init = init)
end

# names of the reported parameters, in the order the sampler returns them
function _brm_names(m::_BrmModel)
    out = String[]
    m.intercept && push!(out, "b_Intercept")
    append!(out, ["b_" * c for c in m.bnames])
    for g in m.groups
        append!(out, ["sd_" * g.name * "__" * c for c in g.coefs])
        if g.correlated
            q = length(g.coefs)
            for j in 2:q
                for i in 1:(j - 1)
                    push!(out, "cor_" * g.name * "__" * g.coefs[i] * "__" * g.coefs[j])
                end
            end
        end
    end
    append!(out, _aux_names(m.family))
    for g in m.groups
        for c in g.coefs
            append!(out, ["r_" * g.name * "[" * l * "," * c * "]" for l in g.levels])
        end
    end
    return out
end

# ---------------------------------------------------------------------------------- fitting

struct BrmsFit
    model::_BrmModel
    names::Vector{String}
    draws::Matrix{Float64}    # draws × parameters (chain 1's draws first)
    udraws::Matrix{Float64}   # unconstrained, dimension × draws
    stats::Matrix{Float64}    # draws × (lp__, accept_stat__, stepsize__, treedepth__, n_leapfrog__, divergent__, energy__)
    chains::Int
    iter::Int
    warmup::Int
    thin::Int
    times::Matrix{Float64}    # chains × (warm-up, sampling) seconds
    seed::Int
    delta::Float64
    max_depth::Int
    metric::Symbol
    elapsed::Float64
    nobs::Int
end

"""
    brm(formula, data[, family[, link]]; prior, chains = 4, iter = 2000, warmup = iter ÷ 2, ...)

Fit a Bayesian regression model with NUTS, as R's brms: `y ~ x + (1 | g)`, `(1 + x | g)`,
`(1 + x || g)` (uncorrelated), `y | trials(n) ~ ...`, `y | weights(w) ~ ...`. The family is a
distribution (`Poisson()`, `Bernoulli()`, `Binomial()`, `NegativeBinomial()`, `Gamma()`,
`Normal()`, `TDist(3)`, `LogNormal()`, `Beta()`, `Weibull()`, `Exponential()`) or a brms family
(`family = poisson()`, `bernoulli(link = :probit)`); the default is gaussian. Priors default to
brms's; set them with `prior = [prior("normal(0, 1)"; class = :b), ...]` or a NamedTuple
`prior = (b = Normal(0, 1), sigma = Exponential(1))`.

Sampling: `chains`, `iter` (per chain, warm-up included), `warmup`, `thin`, `seed`, `delta`
(brms's adapt_delta), `max_depth` (max_treedepth), `metric = :diag` or `:dense`, `init` (radius
of the uniform initial values), `cores` (chains run in parallel; default: all of them).
"""
function brm(f::FormulaTerm, data, fam = nothing, link = nothing; family = nothing, prior = nothing, chains::Int = 4,
             iter::Int = 2000, warmup::Int = iter ÷ 2, thin::Int = 1, seed = nothing, delta = 0.8, max_depth::Int = 10,
             metric = :diag, init = 2.0, cores = nothing, threads::Bool = true, sample_prior = :no)
    t0 = time()
    df = data isa DataFrame ? data : DataFrame(; data...)
    fm = fam !== nothing ? _brms_family(fam, link) : family !== nothing ? _brms_family(family, link) :
         _brms_family(gaussian(), link)
    iter > warmup || throw(ArgumentError("brm: iter (per chain, warm-up included) must exceed warmup"))
    metric in (:diag, :dense) || throw(ArgumentError("brm: metric must be :diag or :dense"))
    m = _brm_model(f, df, fm, prior)
    nk = (iter - warmup) ÷ thin
    sd = seed === nothing ? rand(1:(2^31)) : Int(seed)
    nc = cores === nothing ? (threads ? min(chains, _cpu_threads()) : 1) : Int(cores)
    spec = _brm_spec(m; chains = chains, iter = nk, warmup = warmup, thin = thin, seed = sd, delta = Float64(delta),
                     max_depth = max_depth, dense = metric === :dense, cores = nc, init = Float64(init),
                     prior_only = Symbol(sample_prior) === :only)
    r = _brm_sample(spec)
    return BrmsFit(m, _brm_names(m), r.draws, r.udraws, r.stats, chains, iter, warmup, thin, r.times, sd, Float64(delta),
                   max_depth, metric, time() - t0, length(m.y))
end

# ------------------------------------------------------------------------------- accessors

variables(fit::BrmsFit) = fit.names
nobs(fit::BrmsFit) = fit.nobs
ndraws(fit::BrmsFit) = size(fit.draws, 1)
nchains(fit::BrmsFit) = fit.chains
_nkeep(fit::BrmsFit) = size(fit.draws, 1) ÷ fit.chains

function _var_index(fit::BrmsFit, name)
    k = findfirst(==(string(name)), fit.names)
    k === nothing && throw(ArgumentError("no parameter $(name) in the fit (see variables(fit))"))
    return k
end
Base.getindex(fit::BrmsFit, name::String) = fit.draws[:, _var_index(fit, name)]
Base.getindex(fit::BrmsFit, name::Symbol) = fit.draws[:, _var_index(fit, name)]

# mean, sd, 2.5%, 25%, 75%, 97.5% quantiles, R-hat, bulk and tail ESS of draws column j
function _par_stats(fit::BrmsFit, j)
    x = fit.draws[:, j]
    m = reshape(x, _nkeep(fit), fit.chains)
    s = length(x)
    mu = sum(x) / s
    sdv = sqrt(sum(abs2, x .- mu) / (s - 1))
    return (mu, sdv, quantile(x, 0.025), quantile(x, 0.25), quantile(x, 0.75), quantile(x, 0.975), _rhat(m), _ess_bulk(m), _ess_tail(m))
end

function _summary_df(fit::BrmsFit, idx, labels)
    st = [_par_stats(fit, j) for j in idx]
    return DataFrame([labels, [s[1] for s in st], [s[2] for s in st], [s[3] for s in st], [s[6] for s in st],
                      [s[7] for s in st], [s[8] for s in st], [s[9] for s in st]],
                     [:parameter, :Estimate, Symbol("Est.Error"), Symbol("Q2.5"), Symbol("Q97.5"), :Rhat, :Bulk_ESS, :Tail_ESS])
end

"""
    posterior_summary(fit)

Estimate (posterior mean), Est.Error (sd), 95% interval, R-hat and ESS of every parameter.
"""
posterior_summary(fit::BrmsFit) = _summary_df(fit, 1:length(fit.names), fit.names)

"""
    fixef(fit)

The population-level effects: posterior mean, sd and 95% interval (brms's `fixef`).
"""
function fixef(fit::BrmsFit)
    idx = [j for j in 1:length(fit.names) if startswith(fit.names[j], "b_")]
    return _summary_df(fit, idx, [fit.names[j][3:end] for j in idx])[:, [:parameter, :Estimate, Symbol("Est.Error"), Symbol("Q2.5"), Symbol("Q97.5")]]
end

"""
    ranef(fit)

The group-level effects per level: posterior mean, sd and 95% interval.
"""
function ranef(fit::BrmsFit)
    grp = String[]
    lev = String[]
    coef = String[]
    est = Float64[]
    err = Float64[]
    lo = Float64[]
    hi = Float64[]
    for g in fit.model.groups
        for c in g.coefs
            for l in g.levels
                x = fit["r_" * g.name * "[" * l * "," * c * "]"]
                mu = sum(x) / length(x)
                push!(grp, g.name)
                push!(lev, l)
                push!(coef, c)
                push!(est, mu)
                push!(err, sqrt(sum(abs2, x .- mu) / (length(x) - 1)))
                push!(lo, quantile(x, 0.025))
                push!(hi, quantile(x, 0.975))
            end
        end
    end
    return DataFrame([grp, lev, coef, est, err, lo, hi], [:group, :level, :coef, :Estimate, Symbol("Est.Error"), Symbol("Q2.5"), Symbol("Q97.5")])
end

"""
    as_draws_df(fit)

All draws as a DataFrame: one column per parameter, then `lp__` and `.chain`, `.iteration`,
`.draw` (as R's posterior package).
"""
function as_draws_df(fit::BrmsFit)
    s = ndraws(fit)
    nk = _nkeep(fit)
    cols = Any[fit.draws[:, j] for j in 1:length(fit.names)]
    push!(cols, fit.stats[:, 1])
    push!(cols, [(i - 1) ÷ nk + 1 for i in 1:s])
    push!(cols, [(i - 1) % nk + 1 for i in 1:s])
    push!(cols, collect(1:s))
    nm = vcat([Symbol(n) for n in fit.names], [:lp__, Symbol(".chain"), Symbol(".iteration"), Symbol(".draw")])
    return DataFrame(cols, nm)
end

"""
    nuts_params(fit)

Stan's sampler diagnostics per draw: lp__, accept_stat__, stepsize__, treedepth__, n_leapfrog__,
divergent__, energy__.
"""
nuts_params(fit::BrmsFit) = DataFrame([fit.stats[:, j] for j in 1:7],
                                      [:lp__, :accept_stat__, :stepsize__, :treedepth__, :n_leapfrog__, :divergent__, :energy__])

"""
    prior_summary(fit)

The prior of every parameter class, coefficient and group, and whether it was the default.
"""
function prior_summary(fit::BrmsFit)
    rs = fit.model.prior_rows
    return DataFrame([[r[4] for r in rs], [r[1] for r in rs], [r[2] for r in rs], [r[3] for r in rs], [r[5] for r in rs]],
                     [:prior, :class, :coef, :group, :source])
end

# ----------------------------------------------------------------------------- predictions

# the spec for new data (population design centred by the training means, group levels coded by
# the training levels)
function _brm_newspec(fit::BrmsFit, newdata)
    m = fit.model
    df = newdata isa DataFrame ? newdata : DataFrame(; newdata...)
    syms = Symbol[]
    for t in m.sch.terms
        for fac in t
            append!(syms, fac.src isa Symbol ? [fac.src] : collect(fac.src.syms))
        end
    end
    for g in m.groups
        for t in g.sch.terms
            for fac in t
                append!(syms, fac.src isa Symbol ? [fac.src] : collect(fac.src.syms))
            end
        end
        append!(syms, collect(g.term.group))
    end
    rows = _mf_rows(df, unique(syms))
    n = length(rows)
    Xf = _modelmatrix(m.sch, df, rows)
    keep = m.intercept ? (2:size(Xf, 2)) : (1:size(Xf, 2))
    X = Xf[:, keep]
    for j in 1:size(X, 2)
        X[:, j] = X[:, j] .- m.means[j]
    end
    gs = []
    for g in m.groups
        Z = _modelmatrix(g.sch, df, rows)
        _, vals = _levels_of(df, collect(g.term.group), rows)
        idx = _levelcodes(vals, g.levels)
        k = findfirst(==(0), idx)
        k === nothing || throw(ArgumentError("newdata: level $(vals[k]) of $(g.name) was not in the data the model was fitted to"))
        push!(gs, (idx = idx, nlev = length(g.levels), Z = Z, correlated = g.correlated, sd_priors = g.sd_priors, lkj = g.lkj))
    end
    trials = m.family.name == "binomial" ? ones(n) : Float64[]
    for a in m.adds
        if a.name == "trials" && a.args[1] isa Symbol && _df_find(df, a.args[1]) > 0
            trials = Float64.(_fvals(df, a.args[1], rows))
        end
    end
    return _brm_spec(m; X = X, y = ones(n), trials = trials, weights = Float64[], groups = gs)
end

_brm_evalspec(fit::BrmsFit, newdata) = newdata === nothing ? _brm_spec(fit.model) : _brm_newspec(fit, newdata)

"""
    posterior_linpred(fit; newdata = nothing)

Draws × observations matrix of the linear predictor (link scale).
"""
posterior_linpred(fit::BrmsFit; newdata = nothing) = _brm_eval(_brm_evalspec(fit, newdata), fit.udraws, :eta)

"""
    posterior_epred(fit; newdata = nothing)

Draws × observations matrix of the expected response (the mean of the family).
"""
posterior_epred(fit::BrmsFit; newdata = nothing) = _brm_eval(_brm_evalspec(fit, newdata), fit.udraws, :epred)

"""
    log_lik(fit)

Draws × observations matrix of the pointwise log-likelihood (normalised).
"""
log_lik(fit::BrmsFit) = _brm_eval(_brm_spec(fit.model), fit.udraws, :log_lik)

function _summ_cols(M)
    s, n = size(M)
    est = Float64[]
    err = Float64[]
    lo = Float64[]
    hi = Float64[]
    for i in 1:n
        x = M[:, i]
        mu = sum(x) / s
        push!(est, mu)
        push!(err, sqrt(sum(abs2, x .- mu) / (s - 1)))
        push!(lo, quantile(x, 0.025))
        push!(hi, quantile(x, 0.975))
    end
    return DataFrame([est, err, lo, hi], [:Estimate, Symbol("Est.Error"), Symbol("Q2.5"), Symbol("Q97.5")])
end

"""
    fitted(fit; newdata = nothing)

Posterior mean, sd and 95% interval of the expected response per observation.
"""
fitted(fit::BrmsFit; newdata = nothing) = _summ_cols(posterior_epred(fit; newdata = newdata))

"""
    posterior_predict(fit; newdata = nothing)

Draws × observations matrix of draws from the posterior predictive distribution.
"""
function posterior_predict(fit::BrmsFit; newdata = nothing)
    spec = _brm_evalspec(fit, newdata)
    eta = _brm_eval(spec, fit.udraws, :eta)
    aux = _brm_eval(spec, fit.udraws, :aux)
    return _brm_rng(fit.model.family.name, fit.model.family.link, eta, aux, spec.trials)
end

function _brm_rng(name, link, eta, aux, trials)
    s, n = size(eta)
    out = zeros(s, n)
    for i in 1:n
        for k in 1:s
            e = eta[k, i]
            a = aux[k, 1]
            out[k, i] = name == "gaussian" ? e + a * randn() :
                        name == "student" ? e + a * rand(TDist(aux[k, 2])) :
                        name == "lognormal" ? exp(e + a * randn()) :
                        name == "bernoulli" ? Float64(rand() < (link == "probit" ? normcdf(e) : logistic(e))) :
                        name == "binomial" ? Float64(rand(Binomial(round(Int, trials[i]), logistic(e)))) :
                        name == "poisson" ? Float64(rand(Poisson(exp(e)))) :
                        name == "negbinomial" ? Float64(rand(Poisson(rand(Gamma(a, exp(e) / a))))) :
                        name == "gamma" ? rand(Gamma(a, exp(e) / a)) :
                        name == "exponential" ? exp(e) * randexp() :
                        name == "beta" ? rand(Beta(logistic(e) * a, (1 - logistic(e)) * a)) :
                        name == "weibull" ? rand(Weibull(a, exp(e) / gamma(1 + 1 / a))) : NaN
        end
    end
    return out
end

# ------------------------------------------------------------------- generic sampling: nuts

struct NutsChains
    names::Vector{String}
    draws::Matrix{Float64}   # draws × parameters
    stats::Matrix{Float64}
    chains::Int
    times::Matrix{Float64}
end

"""
    nuts(f, x0; chains = 4, iter = 2000, warmup = iter ÷ 2, seed, delta = 0.8, max_depth = 10, metric = :diag)

Sample the density `f(x) -> (logdensity, gradient)` with NUTS (Stan's algorithm and adaptation,
the sampler `brm` uses), starting every chain at `x0`. For example, with automatic
differentiation: `nuts(x -> value_and_gradient(logp, x, data...), zeros(d))`. Chains run one
after the other (`f` is J code). Returns draws × parameters in `.draws`.
"""
function nuts(f, x0::Vector{Float64}; chains::Int = 4, iter::Int = 2000, warmup::Int = iter ÷ 2, seed = nothing,
              delta = 0.8, max_depth::Int = 10, metric = :diag, names = nothing)
    sd = seed === nothing ? rand(1:(2^31)) : Int(seed)
    d = length(x0)
    nk = iter - warmup
    D = zeros(chains * nk, d)
    S = zeros(chains * nk, 7)
    T = zeros(chains, 2)
    for c in 1:chains
        r = _nuts(f, x0; warmup = warmup, iter = nk, seed = sd * 1000 + c, delta = Float64(delta), max_depth = max_depth,
                  dense = metric === :dense)
        D[((c - 1) * nk + 1):(c * nk), :] = r.draws
        S[((c - 1) * nk + 1):(c * nk), :] = r.stats
        T[c, 1] = r.times[1]
        T[c, 2] = r.times[2]
    end
    nm = names === nothing ? ["x[" * string(i) * "]" for i in 1:d] : [string(s) for s in names]
    return NutsChains(nm, D, S, chains, T)
end

Base.getindex(c::NutsChains, name::String) = c.draws[:, findfirst(==(name), c.names)]

function _nuts_text(ui::_UI, c::NutsChains)
    nk = size(c.draws, 1) ÷ c.chains
    st = []
    for j in 1:length(c.names)
        x = c.draws[:, j]
        m = reshape(x, nk, c.chains)
        mu = sum(x) / length(x)
        push!(st, (mu, sqrt(sum(abs2, x .- mu) / (length(x) - 1)), quantile(x, 0.025), quantile(x, 0.25),
                   quantile(x, 0.75), quantile(x, 0.975), _rhat(m), _ess_bulk(m), _ess_tail(m)))
    end
    tab = _brm_table(ui, c.names, st, nothing, c.chains)
    b = IOBuffer()
    key = s -> _sty(ui, s; color = _UI_KEY)
    println(b, _ui_key(ui, "Sampler"), _sty(ui, "NUTS"; bold = true), key(" · " * string(c.chains) * " chains × " * string(nk) * " draws"))
    println(b)
    println(b, tab)
    print(b, _ui_items(ui, _sampler_items(ui, c.stats, c.times, nothing), max(_table_width(tab), 60)))
    return String(take!(b))
end
Base.show(io::IO, c::NutsChains) = print(io, _nuts_text(_ui_plain(), c))
_show_plain(io, c::NutsChains) = print(io, _nuts_text(_ui_display(), c))

# ---------------------------------------------------------------------------------- display

# A summary table: Estimate (mean), Est.Error (sd), 95% CI, R-hat, bulk and tail ESS, and when
# `forest` (per-row scale factors, or nothing) is given an interval picture on one shared axis.
function _brm_table(ui::_UI, labels, st, forest, chains)
    n = length(labels)
    txt = [_coef_row_text(s[1], s[2], s[3], s[6]) for s in st]
    tone = [s[3] > 0 ? _UI_POS : s[6] < 0 ? _UI_NEG : _UI_NULL for s in st]
    drawn = forest === nothing ? fill(false, n) : [isfinite(forest[i]) for i in 1:n]
    ests = [_sty(ui, txt[i][1]; color = drawn[i] && tone[i] != _UI_NULL ? tone[i] : 0, bold = true) for i in 1:n]
    rh = [isfinite(s[7]) ? @sprintf("%.2f", s[7]) : "—" for s in st]
    rhs = [isfinite(st[i][7]) && st[i][7] > 1.01 ? _sty(ui, rh[i]; color = _UI_WARN, bold = true) : rh[i] for i in 1:n]
    low = 100 * chains
    essc = v -> isfinite(v) ? string(round(Int, v)) : "—"
    eb = [essc(s[8]) for s in st]
    et = [essc(s[9]) for s in st]
    ebs = [isfinite(st[i][8]) && st[i][8] < low ? _sty(ui, eb[i]; color = _UI_WARN, bold = true) : eb[i] for i in 1:n]
    ets = [isfinite(st[i][9]) && st[i][9] < low ? _sty(ui, et[i]; color = _UI_WARN, bold = true) : et[i] for i in 1:n]
    col = j -> [t[j] for t in txt]
    cols = Any[_dalign(col(1), ests), _dalign(col(2), col(2)), _dalign(col(3), col(3)), _dalign(col(4), col(4)), rhs, ebs, ets]
    bold = s -> _sty(ui, s; bold = true)
    head = [bold("Estimate"), bold("Est.Error"), bold("l-95% CI"), bold("u-95% CI"), bold("R-hat"), bold("Bulk ESS"), bold("Tail ESS")]
    align = fill(:r, 7)
    plain = _table(ui, labels, [head], cols, align)
    any(drawn) || return plain
    qs = [(f = forest[i]; s = st[i]; (s[3] * f, s[4] * f, s[1] * f, s[5] * f, s[6] * f)) for i in 1:n]
    idx = findall(drawn)
    ax = _axis(qs[idx])
    shared = _shared_axis_ok(qs[idx], ax)
    pic = [drawn[i] ? _forest(ui, qs[i], shared ? ax : _row_axis(qs[i]), tone[i]) : "" for i in 1:n]
    cap = shared ? _axis_caption(ax) : rpad("per-row scale", _FOREST_W)
    head2 = vcat(fill("", 7), [_sty(ui, cap; color = _UI_KEY)])
    t = _table(ui, labels, [vcat(head, [bold("95% CI per SD of x")]), head2], vcat(cols, Any[pic]), vcat(align, [:l]))
    return _table_width(t) <= ui.width ? t : plain
end

function _sampler_items(ui::_UI, stats, times, max_depth)
    key = s -> _sty(ui, s; color = _UI_KEY)
    items = String[]
    nd = round(Int, sum(stats[:, 6]))
    push!(items, nd == 0 ? key("0 divergent transitions") :
                 _sty(ui, string(nd, " divergent transition", nd == 1 ? "" : "s", " (increase delta)"); color = _UI_WARN, bold = true))
    if max_depth !== nothing
        nt = count(v -> v >= max_depth, stats[:, 4])
        nt > 0 && push!(items, _sty(ui, string(nt, " draws hit max_depth ", max_depth); color = _UI_WARN))
    end
    push!(items, key("step size ") * _sig(sum(stats[:, 3]) / size(stats, 1), 2) * key(" · mean tree depth ") *
                 _fixed(sum(stats[:, 4]) / size(stats, 1), 1))
    return items
end

_brm_label(name) = name
function _brm_text(ui::_UI, fit::BrmsFit)
    m = fit.model
    key = s -> _sty(ui, s; color = _UI_KEY)
    b = IOBuffer()
    fam = m.family
    an = _aux_names(fam)
    links = "mu = " * fam.link * join(["; " * a * " = log" for a in an])
    println(b, _ui_key(ui, "Model"), _sty(ui, "Bayesian " * fam.name * " regression"; bold = true), key(" · " * links))
    println(b, _ui_key(ui, "Formula"), _hl_formula(ui, m.formula))
    data = string(fit.nobs, " observations")
    for g in m.groups
        data *= key(" · ") * g.name * ": " * string(length(g.levels)) * " levels"
    end
    println(b, _ui_key(ui, "Data"), data)
    nk = _nkeep(fit)
    println(b, _ui_key(ui, "Draws"), string(fit.chains, " chains × ", nk, " = ", fit.chains * nk), key(" post-warm-up draws · warm-up " *
            string(fit.warmup) * (fit.thin > 1 ? " · thin " * string(fit.thin) : "") * " · seed " * string(fit.seed)))
    println(b)
    tables = []
    for g in m.groups
        labs = String[]
        idx = Int[]
        for c in g.coefs
            push!(labs, "sd(" * c * ")")
            push!(idx, _var_index(fit, "sd_" * g.name * "__" * c))
        end
        if g.correlated
            q = length(g.coefs)
            for j in 2:q
                for i in 1:(j - 1)
                    push!(labs, "cor(" * g.coefs[i] * "," * g.coefs[j] * ")")
                    push!(idx, _var_index(fit, "cor_" * g.name * "__" * g.coefs[i] * "__" * g.coefs[j]))
                end
            end
        end
        push!(tables, ("~" * g.name * " (" * string(length(g.levels)) * " levels)", _brm_table(ui, labs, [_par_stats(fit, j) for j in idx], nothing, fit.chains)))
    end
    bidx = [j for j in 1:length(fit.names) if startswith(fit.names[j], "b_")]
    blabs = [fit.names[j][3:end] for j in bidx]
    scale = [blabs[i] == "Intercept" ? NaN : _sd_col(m.X[:, i - (m.intercept ? 1 : 0)]) for i in 1:length(bidx)]
    btab = isempty(bidx) ? nothing : _brm_table(ui, blabs, [_par_stats(fit, j) for j in bidx], scale, fit.chains)
    aidx = [_var_index(fit, a) for a in an]
    atab = isempty(aidx) ? nothing : _brm_table(ui, an, [_par_stats(fit, j) for j in aidx], nothing, fit.chains)
    w = 60
    for t in tables
        w = max(w, _table_width(t[2]))
    end
    btab === nothing || (w = max(w, _table_width(btab)))
    atab === nothing || (w = max(w, _table_width(atab)))
    if !isempty(tables)
        println(b, _section(ui, "Multilevel hyperparameters", w))
        for t in tables
            println(b, " ", _sty(ui, t[1]; bold = true))
            println(b, t[2])
        end
    end
    if btab !== nothing
        println(b, _section(ui, "Regression coefficients", w))
        println(b, btab)
    end
    if atab !== nothing
        println(b, _section(ui, "Further distributional parameters", w))
        println(b, atab)
    end
    items = _sampler_items(ui, fit.stats, fit.times, fit.max_depth)
    slow = maximum(fit.times[:, 1] .+ fit.times[:, 2])
    push!(items, key("sampled in ") * _sig(slow, 2) * key(" s per chain (warm-up ") * _sig(maximum(fit.times[:, 1]), 2) * key(" s)"))
    print(b, _ui_items(ui, items, w))
    return String(take!(b))
end

_sd_col(v) = (n = length(v); n > 1 ? sqrt(sum(abs2, v .- sum(v) / n) / (n - 1)) : NaN)

Base.show(io::IO, fit::BrmsFit) = print(io, _brm_text(_ui_plain(), fit))
_show_plain(io, fit::BrmsFit) = print(io, _brm_text(_ui_display(), fit))
summary(fit::BrmsFit) = fit
