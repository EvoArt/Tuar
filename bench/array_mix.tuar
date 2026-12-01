# Array loops of the kinds statistical code is made of: column sums over a matrix (2-d
# indexing), forward differences (offset indices), standardisation into a new vector, a
# comprehension, and a running sum (a dependence carried between iterations).
function colsums!(s, A)
    for j in 1:size(A, 2)
        t = 0.0
        for i in 1:size(A, 1)
            t += A[i, j]
        end
        s[j] = t
    end
    s
end
function diffs!(d, x)
    for i in 1:length(x) - 1
        d[i] = x[i + 1] - x[i]
    end
    d
end
function standardize!(z, x, m, s)
    for i in eachindex(x)
        z[i] = (x[i] - m) / s
    end
    z
end
function cumsum!(c, x)
    t = 0.0
    for i in eachindex(x)
        t += x[i]
        c[i] = t
    end
    c
end
function kernel(n, reps)
    A = zeros(n, n)
    for j in 1:n
        for i in 1:n
            A[i, j] = (i + 2j) / n
        end
    end
    x = [sqrt(i) / n for i in 1:n * n]
    s = zeros(n)
    d = zeros(n * n)
    z = zeros(n * n)
    c = zeros(n * n)
    acc = 0.0
    for r in 1:reps
        s = colsums!(s, A)
        d = diffs!(d, x)
        z = standardize!(z, x, 0.5, r * 1.0)
        c = cumsum!(c, z)
        acc += s[r] + d[r] + z[r] + c[n * n]
    end
    acc
end
tf0 = time_ns()
kernel(4, 2)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = kernel(300, 20)
t1 = time_ns()
println("RESULT array_mix ", (t1 - t0) / 1e9, " ", r, " ", tf)
