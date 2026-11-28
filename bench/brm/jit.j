# Build-time compiled vs JIT-compiled density, same model, same sampler.
#
# gauss_ri (y ~ x + (1 | g), gaussian, brms default priors) three ways:
#   brm  : the density compiled into J (Rust, crates/j-vm/src/bayes), closed-form gradient
#   hand : the same density and closed-form gradient written as a J function (JIT-compiled)
#   ad   : the same density as a J function, gradient by J's automatic differentiation
# The parameter vector is laid out as brm's ([Intercept, b, log sd, z..., log sigma]), and the
# J versions are sampled by `nuts`, i.e. the same NUTS implementation, one chain at a time.
# Prints GRAD lines (ns per log density + gradient) and CHAIN lines (seconds per chain).
using DataFrames, CSV
const DATA = "@DATA@"

d = CSV.read(DATA * "/gauss_ri.csv", DataFrame)
y = Float64.(d.y)
xr = Float64.(d.x)
lv = sort(unique(d.g))
gi = _levelcodes(d.g, lv)
J = length(lv)
xm = sum(xr) / length(xr)
xc = xr .- xm                                  # centred, as brm
loc, sc = _loc_scale("identity", y)            # brms's default prior location / scale

# student_t(3, m, s) kernel and its derivative
st3(x, m, s) = -2.0 * log1p(((x - m) / s)^2 / 3)
dst3(x, m, s) = -4.0 * (x - m) / (3 * s * s + (x - m)^2)

function lp_hand(θ::Vector{Float64}, y::Vector{Float64}, x::Vector{Float64}, g::Vector{Int}, J::Int, loc::Float64, sc::Float64)
    n = length(y)
    a = θ[1]
    b = θ[2]
    lsd = θ[3]
    sd = exp(lsd)
    ls = θ[4 + J]
    s = exp(ls)
    is = 1 / s
    gr = zeros(length(θ))
    ll = 0.0
    ga = 0.0
    gb = 0.0
    gsd = 0.0
    gls = 0.0
    for i in 1:n
        zi = θ[3 + g[i]]
        e = a + b * x[i] + sd * zi
        r = (y[i] - e) * is
        ll += -r * r / 2 - ls
        w = r * is
        ga += w
        gb += w * x[i]
        gr[3 + g[i]] += w * sd
        gsd += w * zi
        gls += r * r - 1
    end
    lp = ll + st3(a, loc, sc) + st3(sd, 0.0, sc) + lsd + st3(s, 0.0, sc) + ls
    gr[1] = ga + dst3(a, loc, sc)
    gr[2] = gb
    gr[3] = sd * (gsd + dst3(sd, 0.0, sc)) + 1
    for j in 1:J
        zj = θ[3 + j]
        gr[3 + j] -= zj
        lp -= zj * zj / 2
    end
    gr[4 + J] = gls + s * dst3(s, 0.0, sc) + 1
    return (lp, gr)
end

function lp_ad(θ::Vector{Float64}, y::Vector{Float64}, x::Vector{Float64}, g::Vector{Int}, J::Int, loc::Float64, sc::Float64)
    n = length(y)
    a = θ[1]
    b = θ[2]
    sd = exp(θ[3])
    ls = θ[4 + J]
    s = exp(ls)
    ll = 0.0
    for i in 1:n
        r = (y[i] - (a + b * x[i] + sd * θ[3 + g[i]])) / s
        ll += -r * r / 2 - ls
    end
    lz = 0.0
    for j in 1:J
        lz -= θ[3 + j]^2 / 2
    end
    return ll + lz + st3(a, loc, sc) + st3(sd, 0.0, sc) + θ[3] + st3(s, 0.0, sc) + ls
end

dim = J + 4
θ0 = [0.1 * sin(k) for k in 1:dim]
# the two gradients agree
lh, gh = lp_hand(θ0, y, xc, gi, J, loc, sc)
la, ga = value_and_gradient(lp_ad, θ0, y, xc, gi, J, loc, sc)
println("CHECK value diff ", abs(lh - la), " max grad diff ", maximum(abs.(gh .- ga)))

function per_call(f, reps)
    best = Inf
    for k in 1:5
        t = time_ns()
        for r in 1:reps
            f()
        end
        best = min(best, (time_ns() - t) / reps)
    end
    return best
end
fh = () -> lp_hand(θ0, y, xc, gi, J, loc, sc)
fa = () -> value_and_gradient(lp_ad, θ0, y, xc, gi, J, loc, sc)
m = _brm_model(y ~ x + (1 | g), d, gaussian(), nothing)
println("GRAD brm ", round(Int, _brm_grad_ns(_brm_spec(m), 2000)[1]))
println("GRAD hand ", round(Int, per_call(fh, 2000)))
println("GRAD ad ", round(Int, per_call(fa, 2000)))

# sampling: 4 chains, 1000 + 1000, one chain at a time for all three
t = time()
fit = brm(y ~ x + (1 | g), d; chains = 4, cores = 1, seed = 1)
println("CHAIN brm ", sum(fit.times) / 4, " wall ", time() - t)
t = time()
ch = nuts(θ -> lp_hand(θ, y, xc, gi, J, loc, sc), zeros(dim); seed = 1)
println("CHAIN hand ", sum(ch.times) / 4, " wall ", time() - t)
t = time()
ca = nuts(θ -> value_and_gradient(lp_ad, θ, y, xc, gi, J, loc, sc), zeros(dim); seed = 1)
println("CHAIN ad ", sum(ca.times) / 4, " wall ", time() - t)
println("MEAN b: brm ", mean(fit["b_x"]), " hand ", mean(ch.draws[:, 2]), " ad ", mean(ca.draws[:, 2]))
println("MEAN sd: brm ", mean(fit["sd_g__Intercept"]), " hand ", mean(exp.(ch.draws[:, 3])), " ad ", mean(exp.(ca.draws[:, 3])))
println("LEAPFROG per draw: brm ", mean(fit.stats[:, 5]), " hand ", mean(ch.stats[:, 5]), " ad ", mean(ca.stats[:, 5]))
