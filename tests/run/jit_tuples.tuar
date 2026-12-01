# Tuples, Vector{Bool}, keyword defaults, type arguments and array arithmetic in compiled code.

function swap_loop(n)
    a, b = 1.0, 2.0
    for i in 1:n
        a, b = b, a + b * 1e-3
    end
    a + b
end
println(swap_loop(10))

function stats(x)
    s = 0.0
    for v in x
        s += v
    end
    return s / length(x), length(x), x
end
m, n, y = stats([1.0, 2.0, 3.0])
println(m, " ", n, " ", y)
t = stats([4.0, 5.0])
println(t)
println(t[1], " ", t[3])

second(t) = t[2] + t[1][1]
println(second(([1.5], 2.5)))

function dims(A, v)
    n, p = size(A)
    lo, hi = extrema(v)
    w, i = findmax(v)
    n == 3 && p == 2 ? n * p + lo + hi + w + i : -1.0
end
println(dims([1.0 2.0; 3.0 4.0; 5.0 6.0], [1.0, 5.0, 2.0]))

function bools(y, x)
    s = 0
    for i in eachindex(y)
        if y[i]
            s += 1
        end
    end
    z = y .- x
    m = x .> 0.5
    m[1] = true
    s, sum(y), sum(m), z, m
end
println(bools([true, false, true], [0.25, 0.75, 1.0]))

function weighted(x; scale = 2.0, k = length(x))
    s = 0.0
    for i in 1:k
        s += scale * x[i]
    end
    s
end
println(weighted([1.0, 2.0, 3.0]))
println(weighted([1.0, 2.0, 3.0]; k = 2))

function ints(x)
    a = floor(Int, x)
    b = ceil(Int, x)
    c = round(Int, x)
    d = trunc(Int, -x)
    a + b + c + d + round(Int, 2.5) + round(Int, 3.5) + round(Int, -2.5)
end
println(ints(2.7))
try
    ints(Inf)
catch e
    println("caught an error")
end

function first_above(x, lim)
    i = 0
    while true
        i += 1
        if x[i] > lim
            return i
        end
    end
end
println(first_above([1.0, 3.0, 7.0], 2.0))

function check_pos(x)
    s = 0.0
    for v in x
        v < 0 && error("negative value")
        s += v
    end
    s
end
println(check_pos([1.0, 2.0]))
try
    check_pos([1.0, -2.0])
catch e
    println("caught an error")
end

function newton(X, y, iters)
    β = zeros(size(X, 2))
    for k in 1:iters
        r = y - X * β
        β = β + 0.1 * (X' * r)
    end
    β, X' * X, sum(abs2, y - X * β)
end
X = [1.0 0.5; 1.0 1.5; 1.0 2.5; 1.0 3.0]
yv = [1.0, 2.0, 2.5, 3.5]
β, XtX, rss = newton(X, yv, 50)
println(round.(β; digits = 6), " ", XtX, " ", round(rss; digits = 6))
