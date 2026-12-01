# Loops whose unrolled copies the T1 JIT pairs into two-lane SIMD code, and loops it must keep
# scalar (a value carried between iterations, an array read at another index than it is
# written). Lengths around the unroll factor exercise the scalar remainder.

function affine!(y, x, a, b)
    for i in eachindex(x)
        y[i] = a * x[i] + b
    end
    y
end
for n in [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 23]
    x = [i * 0.25 - 1.0 for i in 1:n]
    println(affine!(zeros(n), x, 3.0, -0.5))
end

function ramp!(y)
    for i in eachindex(y)
        y[i] = i * 0.5 - 2
    end
    y
end
println(ramp!(zeros(13)))

function offsets(x)
    [x[i] + i for i in 2:length(x)]
end
println(offsets([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5]))

function forward!(d, x)
    for i in 1:length(x) - 1
        d[i] = x[i + 1] - x[i]
    end
    d
end
println(forward!(zeros(11), [Float64(i * i) for i in 1:12]))

function twice!(y)
    for i in eachindex(y)
        y[i] = y[i] * 2.0 + 1.0
    end
    y
end
println(twice!([Float64(i) for i in 1:19]))

function carry!(x)
    for i in 2:length(x)
        x[i] = x[i - 1] * 0.5 + x[i]
    end
    x
end
println(carry!([Float64(i) for i in 1:17]))

function shift!(x)
    for i in 1:length(x) - 1
        x[i] = x[i + 1] * 2.0
    end
    x
end
println(shift!([Float64(i) for i in 1:17]))

function running!(y, x)
    s = 0.0
    for i in eachindex(x)
        s += x[i]
        y[i] = s
    end
    y
end
println(running!(zeros(18), [Float64(i) for i in 1:18]))

function shapes!(y, x)
    for i in eachindex(x)
        y[i] = abs(x[i]) + abs2(x[i]) - x[i]^2 + x[i]^3 / (1.0 + x[i] * x[i]) - (-x[i])
    end
    y
end
println(shapes!(zeros(17), [(i - 9) * 0.75 for i in 1:17]))

function negate!(y, x)
    for i in eachindex(x)
        y[i] = -x[i]
    end
    y
end
println(negate!(zeros(9), [0.0, -0.0, 1.0, -1.0, 2.5, 0.0, -3.0, 0.0, 4.0]))

function divs!(y, x)
    for i in eachindex(x)
        y[i] = 1.0 / x[i]
    end
    y
end
println(divs!(zeros(10), [1.0, 2.0, 0.0, -0.0, 4.0, 8.0, -2.0, 0.5, 3.0, 10.0]))

function mscale!(A, c)
    for i in eachindex(A)
        A[i] = c * A[i]
    end
    A
end
M = zeros(3, 5)
for j in 1:5
    for i in 1:3
        M[i, j] = i + 0.5j
    end
end
println(mscale!(M, 2.0))

function iscale!(v)
    for i in eachindex(v)
        v[i] = v[i] * 3 + i
    end
    v
end
println(iscale!(collect(1:19)))

function weighted!(y, x, w, k)
    for i in eachindex(x)
        y[i] = x[i] * w[k] + w[1]
    end
    y
end
println(weighted!(zeros(11), [Float64(i) for i in 1:11], [0.5, 2.0, 4.0], 3))

function mixed!(y, x, n)
    for i in eachindex(x)
        y[i] = x[i] / n + i
    end
    y
end
println(mixed!(zeros(14), [Float64(i) for i in 1:14], 4))

function fill_from!(y, x, a)
    for i in eachindex(y)
        y[i] = a + x[i] * x[i]
    end
    y
end
y = zeros(12)
r = try fill_from!(y, [Float64(i) for i in 1:9], 1.0) catch e; "BoundsError" end
println(r, " ", y)
