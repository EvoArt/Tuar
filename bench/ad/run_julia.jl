# Julia side of the gradient benchmarks (see workloads.jl):
#     julia --project=<env with DifferentiationInterface, Enzyme, Mooncake, ForwardDiff,
#           Distributions, StatsFuns> bench/ad/run_julia.jl enzyme|mooncake|forwarddiff
using DifferentiationInterface
import Enzyme, Mooncake, ForwardDiff
const BACKEND = ARGS[1]
const AD = BACKEND == "enzyme" ? AutoEnzyme(; mode = Enzyme.Reverse) :
           BACKEND == "mooncake" ? AutoMooncake(; config = nothing) :
           BACKEND == "forwarddiff" ? AutoForwardDiff() : error("unknown backend $BACKEND")
function prepare_grad(f, x, data...)
    ctx = map(Constant, data)
    prep = prepare_gradient(f, AD, x, ctx...)
    () -> gradient(f, prep, AD, x, ctx...)
end
include("workloads.jl")
