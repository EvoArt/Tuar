# Ahead-of-time compilation to C (`j build`): every `# call:` line is run by the interpreter/JIT
# and by the compiled C library (crates/j-jit/tests/aot.rs); the printed results must agree.

Base.@ccallable function sumsq(x::Vector{Float64})::Float64
    s = 0.0
    for v in x
        s += v * v
    end
    s
end
# call: sumsq([1.0, 2.0, 3.5])
# call: sumsq(Float64[])

Base.@ccallable function fib(n::Int)::Int
    n < 2 ? n : fib(n - 1) + fib(n - 2)
end
# call: fib(20)

Base.@ccallable function loglik(y::Vector{Float64}, X::Matrix{Float64}, beta::Vector{Float64})::Float64
    eta = X * beta
    s = 0.0
    for i in 1:length(y)
        s += y[i] * eta[i] - log1p(exp(eta[i]))
    end
    s
end
# call: loglik([1.0, 0.0, 1.0], [1.0 0.5; 1.0 -1.2; 1.0 2.0], [0.1, -0.3])

function poisson_ll(lam::Float64, k::Vector{Int})
    s = 0.0
    for v in k
        s += v * log(lam) - lam
    end
    s
end

Base.@ccallable grid_ll(k::Vector{Int}, lo::Float64, hi::Float64, n::Int)::Vector{Float64} = [poisson_ll(lo + (hi - lo) * (i - 1) / (n - 1), k) for i in 1:n]
# call: grid_ll([1, 3, 2, 5], 0.5, 4.0, 5)

Base.@ccallable function fused(x::Vector{Float64}, a::Float64)::Float64
    sum(exp.(a .* x) .- 1.0)
end
# call: fused([0.1, 0.2, -0.5, 3.0], 1.5)

Base.@ccallable function scaled(x::Vector{Float64}, a::Float64)::Vector{Float64}
    y = copy(x)
    for i in eachindex(y)
        y[i] *= a
    end
    y
end
# call: scaled([1.0, 2.0], 3.0)

Base.@ccallable function inplace(x::Vector{Float64})::Vector{Float64}
    x[1] = 99.0
    x
end
# call: inplace([1.0, 2.0, 3.0])

Base.@ccallable function counts(x::Vector{Float64}, t::Float64)::Int
    c = 0
    for v in x
        if v > t
            c += 1
        end
    end
    c
end
# call: counts([0.5, 1.5, 2.5, -1.0], 1.0)

struct Pt
    x::Float64
    y::Float64
end

norm2(p::Pt) = sqrt(p.x^2 + p.y^2)

Base.@ccallable function farthest(xs::Vector{Float64}, ys::Vector{Float64})::Pt
    best = Pt(0.0, 0.0)
    for i in 1:length(xs)
        p = Pt(xs[i], ys[i])
        if norm2(p) > norm2(best)
            best = p
        end
    end
    best
end
# call: farthest([1.0, -3.0, 2.0], [1.0, 0.5, 2.5])

Base.@ccallable function stats(x::Vector{Float64})::Tuple{Float64,Float64,Int}
    m = sum(x) / length(x)
    v = 0.0
    for e in x
        v += (e - m)^2
    end
    (m, v / (length(x) - 1), length(x))
end
# call: stats([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])

Base.@ccallable function at(x::Vector{Float64}, i::Int)::Float64
    x[i]
end
# call: at([1.0, 2.0], 2)
# call: at([1.0, 2.0], 3)

Base.@ccallable mysqrt(x::Float64)::Float64 = sqrt(x)
# call: mysqrt(2.0)
# call: mysqrt(-1.0)

Base.@ccallable function mathgrid(n::Int)::Vector{Float64}
    out = Float64[]
    for i in 1:n
        x = -20.0 + 40.0 * i / n
        push!(out, exp(x))
        push!(out, log(abs(x) + 1e-3))
        push!(out, log1p(abs(x)))
        push!(out, expm1(x / 7))
        push!(out, exp2(x))
        push!(out, log10(abs(x) + 0.5))
        push!(out, abs(x)^1.37)
        push!(out, x^7)
        # (sin/cos are left out: J uses msun's, compiled C the C library's; they can differ in
        # the last bit, see docs/aot-packages.md)
        push!(out, tanh(x))
    end
    out
end
# call: mathgrid(40)

Base.@ccallable function matmul(A::Matrix{Float64}, B::Matrix{Float64})::Matrix{Float64}
    A * B
end
# call: matmul([1.0 2.0; 3.0 4.0], [0.5 -1.0; 2.0 0.25])
# call: matmul([1.0 2.0; 3.0 4.0], [0.5 -1.0 3.0])

Base.@ccallable function intops(a::Int, b::Int)::Tuple{Int,Int,Int,Float64}
    (a ÷ b, a % b, a * b + typemax(Int), a / b)
end
# call: intops(17, 5)
# call: intops(-17, 5)
# call: intops(1, 0)

Base.@ccallable function maxabs(x::Vector{Float64})::Float64
    maximum(abs.(x))
end
# call: maxabs([1.0, -7.5, 3.0])

Base.@ccallable function flags(x::Vector{Float64})::Vector{Bool}
    x .> 0.0
end
# call: flags([1.0, -2.0, 0.0, 3.0])

Base.@ccallable function solve_quad(a::Float64, b::Float64, c::Float64)::Float64
    d = b^2 - 4a * c
    d < 0 && error("no real roots")
    (-b + sqrt(d)) / (2a)
end
# call: solve_quad(1.0, -3.0, 2.0)
# call: solve_quad(1.0, 0.0, 2.0)
