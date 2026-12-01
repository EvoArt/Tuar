# something, @isdefined, @kwdef, Threads, showerror, InexactError.
println(something(nothing, 3), " ", something(1, 2))
try
    something(nothing)
catch e
    println(e)
end
a = 1
println(@isdefined(a), " ", @isdefined(no_such_name))
function loc(flag)
    if flag
        z = 1
    end
    @isdefined(z)
end
println(loc(true), " ", loc(false))
Base.@kwdef struct P
    a::Int = 1
    b::Float64
    "documented"
    c::Float64 = b + a
end
println(P(b = 2), " ", P(a = 3, b = 1.5, c = 0.5), " ", P(1, 2.0, 3.0))
@kwdef mutable struct Q
    n = 0
    tags::Vector{Int} = [1, 2]
end
q = Q()
q.n += 5
println(q.n, " ", q.tags, " ", Q(n = 2).n)
module Cfg
export Opts
Base.@kwdef struct Opts
    iters::Int = 10
end
end
using .Cfg
println(Opts().iters, " ", Opts(iters = 3).iters)
s = zeros(3)
Threads.@threads for i in 1:3
    s[i] = i^2
end
println(s, " ", Threads.nthreads() >= 1)
for f in (() -> Int(2.5), () -> Int(NaN), () -> (v = [1]; v[1] = -2.5), () -> error("plain"),
          () -> throw(ArgumentError("bad")))
    try
        f()
    catch e
        println(e isa InexactError, " ", e, " | ", sprint(showerror, e))
    end
end
println(length(ARGS))
