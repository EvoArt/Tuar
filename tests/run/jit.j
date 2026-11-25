# Kernels the T1 JIT compiles (scalars, loops, recursion, Float64/Int64 arrays). Run with the JIT
# off and forced on (crates/j-jit/tests); both must print exactly what Julia prints.

fib(n) = n < 2 ? n : fib(n - 1) + fib(n - 2)
println(fib(20))

function collatz(n)
    steps = 0
    while n != 1
        n = iseven(n) ? n ÷ 2 : 3n + 1
        steps += 1
    end
    steps
end
println(collatz(27), " ", collatz(97))

function sumsteps(a, b, s)
    t = 0
    for i in a:s:b
        t += i
    end
    t
end
println(sumsteps(1, 10, 3), " ", sumsteps(10, 1, -2), " ", sumsteps(5, 1, 1))

function breaks(n)
    s = 0
    for i in 1:n
        i % 3 == 0 && continue
        i > 20 && break
        s += i
    end
    k = 0
    while true
        k += 1
        k >= 7 && break
    end
    s * 100 + k
end
println(breaks(100))

function mixed(x, n)
    a = x / n
    b = n / 2
    c = x^2 + x^3 - 2.0^-1 + n^2 + x^0.5
    d = x > n ? 1 : 0
    e = 7 % 3 + (-7) % 3 + 7 ÷ 2 + (-7) ÷ 2
    f = 5.5 % 2.0 + 7.5 ÷ 2.0
    g = abs(-3) + abs(-2.5) + float(n) + Float64(3)
    h = (1 == 1.0) && !(2 === 2.0) || false ? 1.0 : 0.0
    a + b + c + d + e + f + g + h + sin(x) + cos(x) + exp(x / 10) + log(x) + sqrt(x) + atan(x) + tanh(x)
end
println(mixed(2.5, 4))
println(mixed(4.0, 2))

function powers(n)
    s = 0
    for k in 0:n
        s += 2^k + k^2
    end
    s + (-1)^n + 1^(-n)
end
println(powers(10))

function wraps(n)
    x = 9223372036854775807
    x + n
end
println(wraps(1))

function earlyret(x)
    if x > 10
        return x * 2
    elseif x > 5
        return x + 1
    end
    for i in 1:x
        if i * i > x
            return i
        end
    end
    -1
end
println(earlyret(20), " ", earlyret(7), " ", earlyret(3), " ", earlyret(0))

function mydot(x, y)
    s = 0.0
    for i in eachindex(x)
        s += x[i] * y[i]
    end
    s
end
function total(v)
    t = 0
    for x in v
        t += x
    end
    t
end
function lastplus(v)
    v[end] + v[1] + length(v)
end
function msum(A)
    s = 0.0
    for j in 1:size(A, 2)
        for i in 1:size(A, 1)
            s += A[i, j] * i + A[(j - 1) * size(A, 1) + i]
        end
    end
    s
end
x = [1.0, 2.0, 3.0]
y = [4.0, 5.0, 6.0]
println(mydot(x, y), " ", total([1, 2, 3, 4]), " ", total(x), " ", lastplus(x), " ", lastplus([5, 6, 7]))
A = [1.0 2.0; 3.0 4.0; 5.0 6.0]
println(msum(A))

function fill_squares!(v)
    for i in eachindex(v)
        v[i] = i * i
    end
    v
end
z = zeros(5)
fill_squares!(z)
println(z)

function safe_get(v, i)
    v[i]
end
r = try
    safe_get([1.0, 2.0], 3)
catch
    "bounds"
end
println(r)
r = try
    sqrt(-2.0 + 0.0 * safe_get([1.0], 1))
catch
    "domain"
end
println(r)
function divides(a, b)
    a % b
end
r = try
    divides(7, 0)
catch
    "divide"
end
println(r)

# A variable may change type between assignments (typed SSA: one type per value, not per variable).
function retype(n)
    x = n
    y = x * 2
    x = 1.5
    x + y
end
println(retype(3))

# In-place updates of a parameter through another variable, and through a loop-carried value.
function prefix_sums!(v)
    w = v
    for i in 2:length(w)
        w[i] = w[i] + w[i - 1]
    end
    w
end
println(prefix_sums!([1.0, 2.0, 3.0, 4.0]), " ", prefix_sums!([1, 2, 3]))
function pick_second(c, x, y)
    z = c ? x : y
    z[1] = 0.0
    z[2]
end
println(pick_second(true, [1.0, 2.0], [3.0, 4.0]), " ", pick_second(false, [1.0, 2.0], [3.0, 4.0]))
