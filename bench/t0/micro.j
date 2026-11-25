# Interpreter (T0) micro-benchmarks: ns per loop iteration, minimum over samples.
# Run with the JIT off:  J_JIT=off j bench/t0/micro.j   (also runs in Julia, for reference)
using BenchmarkTools
struct P
    x::Float64
    y::Float64
end
g(x) = x * 2.0
function loop_int(n)
    s = 0
    for i in 1:n
        s += i
    end
    s
end
function loop_float(n)
    s = 0.0
    for i in 1:n
        s += i * 0.5
    end
    s
end
function call_builtin(n)
    s = 0.0
    for i in 1:n
        s += sin(i * 0.5)
    end
    s
end
function call_user(n)
    s = 0.0
    for i in 1:n
        s += g(i * 0.5)
    end
    s
end
function index_loop(a)
    s = 0.0
    for i in eachindex(a)
        s += a[i]
    end
    s
end
function while_loop(n)
    i = 0
    s = 0.0
    while i < n
        i += 1
        if i % 3 == 0
            s += 1.0
        end
    end
    s
end
function structs(n)
    s = 0.0
    for i in 1:n
        p = P(i * 1.0, 2.0)
        s += p.x * p.y
    end
    s
end
comp(n) = [sin(i * 0.001) * i for i in 1:n]
sumf(x) = sum(abs2, x)
n = 10_000
a = rand(n)
for (name, t) in (("loop_int", @belapsed loop_int($n)),
                  ("loop_float", @belapsed loop_float($n)),
                  ("call_builtin", @belapsed call_builtin($n)),
                  ("call_user", @belapsed call_user($n)),
                  ("index_loop", @belapsed index_loop($a)),
                  ("while_loop", @belapsed while_loop($n)),
                  ("structs", @belapsed structs($n)),
                  ("comprehension", @belapsed comp($n)),
                  ("sum_abs2", @belapsed sumf($a)))
    println(rpad(name, 14), " ", round(t / n * 1e9; digits = 1), " ns")
end
