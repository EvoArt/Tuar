# Counted loops the T1 JIT versions (a guard proves the indices in bounds, the fast copy runs
# unchecked and unrolled) and the cases it must not: remainders, offsets, 2-d indexing, guard
# failures (the error comes from the same iteration, with the same partial updates), loops
# that reassign the loop variable or the array, break/continue/return.

function mydot(x, y)
    s = 0.0
    for i in eachindex(x)
        s += x[i] * y[i]
    end
    s
end
for n in 0:9
    x = [i * 0.5 for i in 1:n]
    y = [1.0 / i for i in 1:n]
    print(mydot(x, y), " ")
end
println()
println(try mydot([1.0, 2.0, 3.0], [1.0, 2.0]) catch e; "BoundsError" end)

function axpy!(y, a, x)
    for i in eachindex(x)
        y[i] = a * x[i] + y[i]
    end
    y
end
for n in [0, 1, 3, 4, 5, 8, 11]
    println(axpy!(ones(n), 2.0, [Float64(i) for i in 1:n]))
end
y = ones(3)
r = try axpy!(y, 2.0, [1.0, 2.0, 3.0, 4.0, 5.0]) catch e; "BoundsError" end
println(r, " ", y)
y = [1.0, 2.0, 3.0, 4.0, 5.0]
println(axpy!(y, 0.5, y), " ", y)

function diffs!(d, x)
    for i in 2:length(x)
        d[i - 1] = x[i] - x[i - 1]
    end
    d
end
println(diffs!(zeros(6), [1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0]))
d = zeros(3)
r = try diffs!(d, [1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0]) catch e; "BoundsError" end
println(r, " ", d)

function smooth(x)
    s = 0.0
    for i in 1:length(x) - 1
        s += (x[i] + x[i + 1]) / 2
    end
    s
end
println(smooth([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]), " ", smooth([1.0]), " ", smooth(Float64[]))

function lookahead(x)
    s = 0.0
    for i in eachindex(x)
        s += x[i + 1]
    end
    s
end
println(try lookahead([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) catch e; "BoundsError" end)

function window(x, a, b)
    s = 0.0
    for i in a:b
        s += x[i] * i
    end
    s
end
v = [Float64(i) for i in 1:10]
println(window(v, 1, 10), " ", window(v, 3, 9), " ", window(v, 5, 4), " ", window(v, 7, 7))
println(try window(v, 0, 5) catch e; "BoundsError" end, " ", try window(v, 8, 12) catch e; "BoundsError" end)

function weighted(x, w, k)
    s = 0.0
    for i in eachindex(x)
        s += x[i] * w[k]
    end
    s
end
println(weighted([1.0, 2.0, 3.0], [10.0, 20.0], 2), " ", try weighted([1.0, 2.0], [10.0], 3) catch e; "BoundsError" end)

function colsums(A)
    s = zeros(size(A, 2))
    for j in 1:size(A, 2)
        t = 0.0
        for i in 1:size(A, 1)
            t += A[i, j] * i
        end
        s[j] = t
    end
    s
end
A = zeros(5, 3)
for j in 1:3
    for i in 1:5
        A[i, j] = i + 10j
    end
end
println(colsums(A))

function fillmat!(A, m)
    for j in 1:size(A, 2)
        for i in 1:m
            A[i, j] = i * j
        end
    end
    A
end
println(fillmat!(zeros(3, 2), 3))
B = zeros(3, 2)
r = try fillmat!(B, 4) catch e; "BoundsError" end
println(r, " ", B)

function linear(A)
    s = 0.0
    for i in eachindex(A)
        s += A[i] * i
    end
    s
end
println(linear(A))

function elements(x)
    s = 0
    for v in x
        s += v * v
    end
    s
end
println([elements(collect(1:n)) for n in 0:6])

function firstabove(x, t)
    for i in eachindex(x)
        x[i] > t && return i
    end
    0
end
println(firstabove([1.0, 3.0, 5.0, 7.0, 9.0, 11.0], 6.0), " ", firstabove([1.0, 2.0], 6.0))

function skipping(x)
    s = 0.0
    for i in eachindex(x)
        x[i] < 0 && continue
        x[i] > 100 && break
        s += x[i]
    end
    s
end
println(skipping([1.0, -2.0, 3.0, -4.0, 5.0, 200.0, 7.0]))

function branches(x)
    s = 0.0
    for i in eachindex(x)
        if x[i] > 2
            s += x[i]
        else
            s -= 1.0
        end
    end
    s
end
println(branches([1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 9.0]))

function reassign_var(x)
    s = 0.0
    for i in 1:3
        j = i
        i = 2 * i
        s += x[i] + x[j]
    end
    s
end
println(reassign_var([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
println(try reassign_var([1.0, 2.0, 3.0, 4.0, 5.0]) catch e; "BoundsError" end)

function reassign_array(x, y)
    s = 0.0
    for i in eachindex(x)
        s += x[i]
        x = y
    end
    s
end
println(reassign_array([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]))
println(try reassign_array([1.0, 2.0, 3.0], [10.0, 20.0]) catch e; "BoundsError" end)

function grow(x)
    v = Float64[]
    s = 0.0
    for i in eachindex(x)
        push!(v, x[i])
        s += v[i] * length(v)
    end
    s
end
println(grow([1.0, 2.0, 3.0, 4.0, 5.0]))

function ints(n)
    v = [i * i for i in 1:n]
    t = 0
    for i in eachindex(v)
        v[i] = v[i] - i
        t += v[i]
    end
    t
end
function ints_v(n)
    v = [i * i for i in 1:n]
    for i in eachindex(v)
        v[i] = v[i] - i
    end
    v
end
println(ints(0), " ", ints(5), " ", ints(9), " ", ints_v(1), " ", ints_v(6))

function grid(n)
    [i / n for i in 1:n]
end
for n in 1:7
    print(grid(n), " ")
end
println()

function scaled(x, a)
    [a * x[i] + 1.0 for i in 2:length(x)]
end
println(scaled([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.5), " ", scaled([1.0, 2.0], 0.5))

function mapsq(x)
    sum(abs2, x)
end
println(mapsq([1.0, 2.0, 3.0, 4.0, 5.0]))

function prefix!(x)
    for i in 2:length(x)
        x[i] = x[i] + x[i - 1]
    end
    x
end
println(prefix!([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))

function shiftdown!(x)
    for i in 1:length(x) - 1
        x[i] = x[i + 1]
    end
    x
end
println(shiftdown!([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))

function negs(x)
    y = zeros(length(x))
    for i in eachindex(x)
        y[i] = -x[i] * 2.0 - 1.0 / x[i]
    end
    y
end
println(negs([1.0, 2.0, 4.0, 8.0, 0.5]))
