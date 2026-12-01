# Reverse mode through loops of every shape: counted loops (whose counter the reverse sweep
# recomputes instead of taping), and loops it falls back to the tape for. Each gradient is
# compared with forward mode, which shares none of that code; values in comments are by hand.

function fwdgrad(f, x, data...)
    g = zeros(length(x))
    for k in eachindex(x)
        e = zeros(length(x))
        e[k] = 1.0
        g[k] = jvp(f, x, e, data...)[2]
    end
    g
end
check(name, f, x, data...) = println(name, " ", gradient(f, x, data...) ≈ fwdgrad(f, x, data...))

x = [0.5, -1.0, 2.0, 1.5, -0.25, 3.0, 0.75]

# a range running backwards: Σ i xᵢ², gradient 2 i xᵢ
function backwards(x)
    s = 0.0
    for i in length(x):-1:1
        s += i * x[i]^2
    end
    s
end
println(gradient(backwards, [1.0, 2.0, 3.0]))   # [2.0, 8.0, 18.0]
check("backwards", backwards, x)

# step 2: Σ over odd i of xᵢ³
function odd_cubes(x)
    s = 0.0
    for i in 1:2:length(x)
        s += x[i]^3
    end
    s
end
println(gradient(odd_cubes, [1.0, 2.0, 3.0]))   # [3.0, 0.0, 27.0]
check("odd_cubes", odd_cubes, x)

# triangular loops, the inner one starting at the outer counter (and running zero times at the
# end): Σ_{i<j} xᵢ xⱼ, gradient Σ x - xₖ
function pairs(x)
    n = length(x)
    s = 0.0
    for i in 1:n
        for j in (i + 1):n
            s += x[i] * x[j]
        end
    end
    s
end
println(gradient(pairs, [1.0, 2.0, 3.0]))       # [5.0, 4.0, 3.0]
check("pairs", pairs, x)

# an inner loop starting at a value the reverse sweep cannot recompute (it is recorded)
function shifted(x)
    n = length(x)
    s = 0.0
    k = 1
    for i in 1:n
        for j in k:n
            s += x[j] * x[i]
        end
        k = k + (isodd(i) ? 1 : 0)
    end
    s
end
check("shifted", shifted, x)

# long enough inner loops to be unrolled, with a remainder loop
function rowdots(x, X)
    s = 0.0
    for i in 1:size(X, 1)
        m = 0.0
        for j in 1:size(X, 2)
            m += X[i, j] * x[j]
        end
        s += sin(m)
    end
    s
end
X = [Float64(i + 2j) / 10 for i in 1:3, j in 1:7]
check("rowdots", rowdots, x, X)

# a while loop with a counter used after the loop, and one counting down
function counted_while(x)
    i = 1
    s = 0.0
    while i <= length(x)
        s += x[i] * i
        i += 1
    end
    s * i
end
println(gradient(counted_while, [1.0, 1.0]))   # s (n+1) with n = 2: [3.0, 6.0]
check("counted_while", counted_while, x)
function countdown(x)
    i = length(x)
    s = 1.0
    while i >= 1
        s = s * x[i] + i
        i -= 1
    end
    s
end
check("countdown", countdown, x)

# loops left early (the exit joins another path), or returning from inside (taped as before)
function until(x, t)
    s = 0.0
    for i in eachindex(x)
        s += x[i]^2
        if s > t
            break
        end
    end
    s
end
println(gradient(until, [1.0, 2.0, 3.0], 4.0))  # stops after i = 2: [2.0, 4.0, 0.0]
check("until", until, x, 4.0)
function early(x, t)
    s = 0.0
    for i in eachindex(x)
        s += x[i]^2
        if s > t
            return 2s
        end
    end
    s
end
println(gradient(early, [1.0, 2.0, 3.0], 4.0))  # [4.0, 8.0, 0.0]
check("early", early, x, 4.0)
check("early_none", early, x, 1e9)

# zero iterations, and a loop inside a branch
println(gradient(backwards, Float64[]))
function branchy(x, flag)
    s = x[1]
    if flag
        for i in 2:length(x)
            s = s * x[i]
        end
    end
    s
end
println(gradient(branchy, [2.0, 3.0, 4.0], true), " ", gradient(branchy, [2.0, 3.0, 4.0], false))   # [12, 8, 6] [1, 0, 0]

# branches inside loops whose condition the reverse sweep recomputes (on x, the counter, Int
# data with a short-circuit), one it cannot (a loop-carried value: tagged), and a cheap value
# recomputed in another block (t)
function arms(x, c)
    s = 0.0
    for i in eachindex(x)
        t = 2.0 * x[i] + 1.0
        if x[i] > 0
            s += t * x[i]
        else
            s -= x[i]^2
        end
        if i <= 3
            s += t * t
        end
        if c[i] >= 0 && isodd(c[i])
            s += sin(x[i]) * t
        end
        if s > 2.0
            s *= 0.5
        end
    end
    s
end
check("arms", arms, x, [1, -2, 3, 4, -5, 7, 0])
println(gradient(arms, [1.0, -1.0], [1, 2]))  # [(5 + 12 + 3cos 1 + 2sin 1)/4, (2 - 4)/2] = [5.076.., -1.0]

# a scalar argument carried around nested loops
function powsum(t, n)
    s = 0.0
    for i in 1:n
        p = 1.0
        for j in 1:i
            p *= t
        end
        s += p
    end
    s
end
println(gradient(powsum, 2.0, 3))               # 1 + 2t + 3t² = 17.0
