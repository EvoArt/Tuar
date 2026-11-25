# Vectorised standard-library calls (J: Rust builtins; Julia: compiled Base/Statistics).
using Statistics
function kernel(n)
    x = [sin(i * 0.001) * i for i in 1:n]
    y = x .* 2.0 .+ 1.0
    m = mean(y)
    s = std(y)
    q = median(x)
    z = sort(x)
    return m + s + q + z[div(n, 3)] + sum(abs2, x) / n
end
tf0 = time_ns()
kernel(10)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = kernel(1_000_000)
t1 = time_ns()
println("RESULT stats_builtins ", (t1 - t0) / 1e9, " ", r, " ", tf)
