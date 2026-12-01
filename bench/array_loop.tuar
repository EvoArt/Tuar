# Indexing in loops over Float64 vectors.
function mydot(x, y)
    s = 0.0
    for i in eachindex(x)
        s += x[i] * y[i]
    end
    s
end
function scale!(y, x, a)
    for i in eachindex(x)
        y[i] = a * x[i] + 1.0
    end
    y
end
function kernel(n, reps)
    x = [i / n for i in 1:n]
    y = zeros(n)
    s = 0.0
    for r in 1:reps
        y = scale!(y, x, r * 0.5)
        s += mydot(x, y)
    end
    s
end
tf0 = time_ns()
kernel(10, 2)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = kernel(100_000, 10)
t1 = time_ns()
println("RESULT array_loop ", (t1 - t0) / 1e9, " ", r, " ", tf)
