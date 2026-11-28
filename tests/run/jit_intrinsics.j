# Scalar predicates, min/max and eps in compiled loops (native in the JIT), with the edge cases:
# signed zeros, NaN, infinities, subnormals, the largest float, and Int arguments.

xs = [0.0, -0.0, 1.0, -1.0, 2.5, NaN, Inf, -Inf, 5.0e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 1.0e-310, 3.0e15]
ys = [-0.0, 0.0, 1.0, NaN, -2.5, 1.0, -Inf, Inf, 0.0, 1.0e-310, 1.0, -1.0e-310, 3.0e15]
is_ = [0, 1, -1, 7, typemax(Int), typemin(Int)]

function preds(v)
    out = Int[]
    for x in v
        push!(out, iszero(x) + 2 * isone(x) + 4 * isnan(x) + 8 * isinf(x) + 16 * isfinite(x))
    end
    out
end
println(preds(xs))
println(preds(is_))

function minmax_all(a, b)
    lo = zeros(length(a))
    hi = zeros(length(a))
    for i in eachindex(a)
        lo[i] = min(a[i], b[i])
        hi[i] = max(a[i], b[i])
    end
    (lo, hi)
end
lo, hi = minmax_all(xs, ys)
println(lo)
println(hi)
println([signbit(x) for x in lo], [signbit(x) for x in hi])

function minmax_int(v)
    s = 0
    t = 0
    for x in v
        s += min(x, 3)
        t = max(t, x % 1000)
    end
    (s, t)
end
println(minmax_int(is_[1:4]))

function mixed(v)
    s = 0.0
    for x in v
        s += min(0, x - 1.5) + max(2, x)
    end
    s
end
println(mixed([1.0, 2.0, 3.0]))

function epss(v)
    out = Float64[]
    for x in v
        push!(out, eps(x))
    end
    out
end
println(epss(xs))
println(epss([1.0e-320, 4.9e-324, 1.0e-300, 0.5, 1024.0, 1.0e300]))

function empties(a, b)
    (isempty(a), isempty(b), length(a) == 0)
end
println(empties(Float64[], [1.0]))
