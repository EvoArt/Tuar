# Builtins, broadcasting and function arguments inside compiled functions
# (each function loops, so the JIT compiles it in auto mode too).
using Statistics
using LinearAlgebra

function reductions(x, k, x3)
    s = 0.0
    for r in 1:2
        s += sum(x) + prod(x3) + maximum(x) + minimum(x) + mean(x) + var(x) + std(x) + median(x)
    end
    s + sum(k) + prod(k) + maximum(k) + minimum(k) + mean(k) + median(k) + dot(x, x) + dot(k, k) + norm(x)
end
x = [0.5, -1.25, 3.0, 2.0, -0.0, 0.0, 7.5]
k = [3, -1, 4, 1, 5, 9, 2, 6]
x3 = [0.5, -1.25, 3.0]
println(reductions(x, k, x3))
println(median([1.0, 3.0, 2.0, 4.0]), " ", median([5, 1, 3]))

function sorting(x, k, k4)
    t = 0.0
    for r in 1:1
        y = sort(x)
        z = sort(k)
        println(y)
        println(z)
        println(reverse(z))
        println(cumsum(x))
        println(cumsum(k))
        println(cumprod(k4))
        w = copy(x)
        w[1] = 100.0
        println(x[1], " ", w[1])
        t += y[1]
    end
    t
end
println(sorting(x, k, [3, -1, 4, 1]))

function inplace(n)
    v = Float64[]
    w = Int[]
    for i in 1:n
        push!(v, i * 0.5)
        push!(w, i * i)
        push!(v, i)
    end
    append!(v, [1.5, 2.5])
    append!(w, [7, 8])
    sort!(w)
    reverse!(v)
    u = zeros(3)
    fill!(u, 2.5)
    println(v)
    println(w)
    println(u)
    length(v) + length(w)
end
println(inplace(4))

function scalars(n)
    s = 0.0
    for i in 1:n
        x = i * 0.7 - 2.0
        s += min(x, 1.0) + max(i, 3) + min(2, i) + round(x) + floor(x) + ceil(x) + trunc(x) + hypot(x, 2.0) + atan(x, 1.5) + abs2(x) + abs2(i)
        if isnan(x) || isinf(x) || !isfinite(x)
            s = -1.0
        end
    end
    s
end
println(scalars(9))

function broadcasts(x, k, m, col)
    t = 0.0
    for r in 1:1
        a = x .* 2.0 .+ 1.0
        b = k .+ 1
        c = k .* 0.5
        d = sin.(x)
        e = x .^ 2
        f = abs.(k)
        g = x .- 3
        println(a)
        println(b)
        println(c)
        println(d)
        println(e)
        println(f)
        println(g)
        println(m .* 2.0)
        println(m .+ col)
        t += sum(a) + 2.0 .* 3.0
    end
    t
end
println(broadcasts(x, k, [1.0 2.0; 3.0 4.0], [10.0, 20.0]))

sq(v) = v * v + 1.0
half(i) = i ÷ 2
ispos(v) = v > 0.0
function functional(x, k, x3)
    t = 0.0
    for r in 1:1
        t += sum(abs2, x) + sum(sq, x) + sum(abs, k) + prod(sq, x3) + maximum(sq, x) + minimum(abs, x) + mean(sq, x)
        println(map(sq, x))
        println(map(half, k))
        println(sq.(x))
        println(count(ispos, x), " ", any(ispos, x), " ", all(ispos, x))
        println(sum(half, k))
    end
    t
end
println(functional(x, k, x3))

function printing(n)
    for i in 1:n
        println("i = ", i, " ", i * 0.5, " ", i > 1)
        print(i)
        print(" ")
    end
    println()
    n
end
println(printing(3))
