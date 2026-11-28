# More ahead-of-time cases (see kernels.j): in-out functions, growing vectors, structs as
# arguments, Bool inputs, stack traces through callees, integer wrap-around, recursion limits.

function normalize!(v)
    s = sum(v)
    for i in eachindex(v)
        v[i] /= s
    end
    v
end

Base.@ccallable function probs(w::Vector{Float64})::Vector{Float64}
    p = copy(w)
    normalize!(p)
    p
end
# call: probs([1.0, 3.0, 4.0])

Base.@ccallable function evens(n::Int)::Vector{Int}
    out = Int[]
    i = 0
    while length(out) < n
        if iseven(i)
            push!(out, i)
        end
        i += 1
    end
    out
end
# call: evens(6)
# call: evens(0)

struct Prior
    mu::Float64
    sd::Float64
end

lp(p::Prior, x) = -0.5 * ((x - p.mu) / p.sd)^2 - log(p.sd)

Base.@ccallable function logpost(p::Prior, xs::Vector{Float64})::Float64
    s = 0.0
    for x in xs
        s += lp(p, x)
    end
    s
end
# call: logpost(Prior(1.0, 2.0), [0.5, 1.5, 3.0])

Base.@ccallable function masked_sum(x::Vector{Float64}, m::Vector{Bool}, flip::Bool)::Float64
    s = 0.0
    for i in eachindex(x)
        if (m[i] && !flip) || (!m[i] && flip)
            s += x[i]
        end
    end
    s
end
# call: masked_sum([1.0, 2.0, 4.0], [true, false, true], false)
# call: masked_sum([1.0, 2.0, 4.0], [true, false, true], true)

inner(x) = x > 2.0 ? sqrt(-x) : x
middle(x) = 2 * inner(x)

Base.@ccallable outer(x::Float64)::Float64 = middle(x) + 1.0
# call: outer(1.0)
# call: outer(3.0)

Base.@ccallable function wrap(a::Int)::Int
    a * 3 + typemax(Int)
end
# call: wrap(5)

Base.@ccallable function powers(x::Float64, n::Int)::Vector{Float64}
    [x^k for k in -n:n]
end
# call: powers(1.5, 4)

Base.@ccallable function ipow(a::Int, b::Int)::Int
    a^b
end
# call: ipow(3, 13)
# call: ipow(2, -1)

depth(n) = n == 0 ? 0 : 1 + depth(n - 1)

Base.@ccallable godeep(n::Int)::Int = depth(n)
# call: godeep(1000)

Base.@ccallable function mat_stats(A::Matrix{Float64})::Tuple{Int,Int,Float64}
    s = 0.0
    for j in 1:size(A, 2)
        for i in 1:size(A, 1)
            s += A[i, j] * i / j
        end
    end
    (size(A, 1), size(A, 2), s)
end
# call: mat_stats([1.0 2.0 3.0; 4.0 5.0 6.0])

Base.@ccallable function fillz(n::Int, m::Int)::Matrix{Float64}
    A = zeros(n, m)
    for j in 1:m
        for i in 1:n
            A[i, j] = i + 10j
        end
    end
    A
end
# call: fillz(2, 3)

Base.@ccallable function clampsum(x::Vector{Float64}, lo::Float64, hi::Float64)::Float64
    s = 0.0
    for v in x
        s += clamp(v, lo, hi) + min(v, 0.0) + max(v, 1.0)
    end
    s
end
# call: clampsum([-2.0, 0.5, 3.0, NaN], 0.0, 1.0)

Base.@ccallable function roundings(x::Float64)::Tuple{Int,Int,Int,Int}
    (floor(Int, x), ceil(Int, x), round(Int, x), trunc(Int, x))
end
# call: roundings(2.5)
# call: roundings(-3.5)
# call: roundings(1.0e300)

# (cbrt, erf and the trigonometric functions come from the C library in compiled code and can
# differ from J's in the last bit; the functions J ports from Julia are bit-identical)
Base.@ccallable function special(x::Float64)::Vector{Float64}
    [exp10(x), log2(x), logistic(x), log1pexp(x), xlogy(x, 2.0), log1mexp(-x), logit(x / 2)]
end
# call: special(0.75)
