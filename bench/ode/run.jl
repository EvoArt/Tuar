# The same with OrdinaryDiffEq.jl, and ForwardDiff for the gradient (4 parameters: its best case).
using OrdinaryDiffEqTsit5, StaticArrays, ForwardDiff
states(s) = s
include("problems.tuar")
report_all("OrdinaryDiffEq")
lotka_gradient(p, _) = ForwardDiff.gradient(lotka_loss, p)[1]
report("OrdinaryDiffEq", "lotka_gradient", lotka_gradient, [0.55, 0.028, 0.024, 0.8], 0.0)
# the in-place form, which Julia users choose for larger systems
function lorenz96!(du, u, p, t)
    n = length(u)
    @inbounds for i in 1:n
        a = i == n ? 1 : i + 1; b = i == 1 ? n : i - 1; c = i <= 2 ? n + i - 2 : i - 2
        du[i] = (u[a] - u[c]) * u[b] - u[i] + p[1]
    end
end
inplace96(p, tol) = solve(ODEProblem(lorenz96!, start96(), (0.0, 5.0), p), Tsit5(); saveat = 0.5, reltol = tol, abstol = tol)[1, 11]
report("OrdinaryDiffEq in place", "lorenz96_40_1e-6", inplace96, [8.0], 1e-6)
