# Random-walk Metropolis on a 2-d correlated normal, with a portable Park-Miller RNG so both
# languages produce the same chain.
next_state(s) = (s * 48271) % 2147483647
uniform(s) = s / 2147483647

function logdens(x, y)
    rho = 0.8
    return -(x * x - 2 * rho * x * y + y * y) / (2 * (1 - rho * rho))
end

function rwmh(n)
    s = 12345
    x = 0.0
    y = 0.0
    lp = logdens(x, y)
    acc = 0
    sx = 0.0
    for i in 1:n
        s = next_state(s)
        px = x + 0.8 * (2 * uniform(s) - 1)
        s = next_state(s)
        py = y + 0.8 * (2 * uniform(s) - 1)
        lq = logdens(px, py)
        s = next_state(s)
        if log(uniform(s)) < lq - lp
            x = px
            y = py
            lp = lq
            acc += 1
        end
        sx += x
    end
    return sx / n + acc
end
tf0 = time_ns()
rwmh(10)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = rwmh(500_000)
t1 = time_ns()
println("RESULT rwmh ", (t1 - t0) / 1e9, " ", r, " ", tf)
