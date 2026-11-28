# The same kernels (examples/rpkg/jkernels/inst/j/kernels.j) run by J itself (JIT).
include("../../examples/rpkg/jkernels/inst/j/kernels.j")  # relative to this file, as in Julia
using Random
Random.seed!(1)
n = 100000; p = 10
X = hcat(ones(n), randn(n, p - 1))
beta = randn(p) ./ 5
y = Float64.(rand(n) .< 1 ./ (1 .+ exp.(-(X * beta))))
z = 3 .+ 2 .* randn(200)

function timeit(f, reps)
    f()
    t = @elapsed for i in 1:reps
        f()
    end
    t / reps
end
println("RESULT logistic_ll J ", timeit(() -> logistic_ll(y, X, beta), 50))
println("RESULT logistic_grad J ", timeit(() -> logistic_grad(y, X, beta), 50))
println("RESULT rwmh_20000 J ", timeit(() -> rwmh_normal(z, 20000, 0.3), 5))
