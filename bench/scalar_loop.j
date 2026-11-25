# Tight scalar floating-point loop.
function f(n)
    s = 0.0
    for i in 1:n
        x = i * 1.0e-6
        s += sqrt(x) * sin(x) - x * x / (1.0 + x)
    end
    s
end
tf0 = time_ns()
f(10)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = f(2_000_000)
t1 = time_ns()
println("RESULT scalar_loop ", (t1 - t0) / 1e9, " ", r, " ", tf)
