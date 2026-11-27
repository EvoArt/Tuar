# J side of the gradient benchmarks (see workloads.jl):  j bench/ad/run_j.j
const BACKEND = "j"
prepare_grad(f, x, data...) = () -> gradient(f, x, data...)
include("workloads.jl")
