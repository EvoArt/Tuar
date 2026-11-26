# Dense linear algebra (J: faer, single-threaded; Julia: OpenBLAS/LAPACK, pinned to one thread by
# cluster.sbatch). Least squares two ways, matrix products, Cholesky, inverse, symmetric eigen.
using LinearAlgebra, Random
function kernel(n)
    Random.seed!(1)
    p = 20
    X = randn(n, p)
    y = X * collect(1.0:p) .+ randn(n)
    b1 = cholesky(X'X) \ (X'y)
    b2 = X \ y
    m = div(n, 100)
    A = randn(m, m)
    S = A'A + m * I
    s = 0.0
    for k in 1:5
        C = A * A
        s += sum(C) / m^2
        s += logdet(cholesky(S))
        s += sum(inv(S))
    end
    e = eigvals(Symmetric(S))
    return sum(b1) + sum(b2) + s + sum(e) / m^2
end
tf0 = time_ns()
kernel(500)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = kernel(40_000)
t1 = time_ns()
println("RESULT linalg ", (t1 - t0) / 1e9, " ", r, " ", tf)
