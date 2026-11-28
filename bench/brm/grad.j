# ns per log density + gradient of brm's compiled density, for the benchmark models (compare
# with PBR's part A numbers). Run via run_j.sh-style substitution of @DATA@.
using DataFrames, CSV
const DATA = "@DATA@"
function g(name, f, fam)
    d = CSV.read(DATA * "/" * name * ".csv", DataFrame)
    m = _brm_model(f, d, _brms_family(fam, nothing), nothing)
    reps = name == "bigK" ? 200 : 2000
    s = _brm_spec(m)
    base = Inf
    simd = Inf
    for k in 1:3
        _brm_simd(false)
        base = min(base, _brm_grad_ns(s, reps)[1])
        _brm_simd(true)
        simd = min(simd, _brm_grad_ns(s, reps)[1])
    end
    ns, dim = _brm_grad_ns(s, 1)
    println("GRAD J ", name, " dim ", dim, " n ", length(m.y), " ns ", round(Int, simd), " baseline ", round(Int, base))
end
g("gauss_fe", y ~ x1 + x2 + x3, Normal())
g("gauss_ri", y ~ x + (1 | g), Normal())
g("gauss_rs", y ~ x + (1 + x | g), Normal())
g("crossed", y ~ x + (1 | g1) + (1 | g2), Normal())
g("bern_ri", y ~ x1 + x2 + (1 | g), Bernoulli())
g("pois_ri", y ~ x + (1 | g), Poisson())
g("binom_ri", y | trials(n) ~ x + (1 | g), Binomial())
g("negbin", y ~ x1 + x2, NegativeBinomial())
g("beta_ri", y ~ x + (1 | g), Beta())
g("bigK", y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50, Normal())
