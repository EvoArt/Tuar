# J calling Julia (needs Julia: `julia` on the PATH or JULIA_BINDIR). Run by
# tests/interop/run.sh; expected output in julia_from_j.out.
using JuliaCall

println(julia_eval("1 + 2"))
println(julia_eval("sqrt(2.0)"))
println(julia_eval("[1.0, 2.0] .* 3"))
println(julia_eval("(a = 1, b = \"two\")"))
println(julia_eval("Int32[1, 2, 3]"))
println(julia_eval("reshape(1:6, 2, 3)"))
println(jl"uppercase(\"from a jl string\")")

# Julia's Main as an object
println(Julia.sum([1, 2, 3]))
println(Julia.Base.Math.sinpi(0.5))

# Julia objects stay in Julia
d = julia_eval("Dict(\"a\" => 1, \"b\" => 2)")
println(typeof(d))
println(d["b"])
println(length(d))
println(sort(collect(julia_call("keys", d))))
z = julia_eval("3 + 4im")
println(z)
println(julia_call("abs", z))

# calling and assigning
julia_assign("jx", [1.0, 4.0, 9.0])
println(julia_eval("sqrt.(jx)"))
julia_command("using Statistics")
println(julia_call("Statistics.median", [3.0, 1.0, 2.0]))
S = julia_import("Statistics")
println(S.var([1.0, 2.0, 3.0, 4.0]))
println(julia_exists("jx"), " ", julia_exists("nope_not_here"))

# J functions called by Julia
println(julia_call("map", x -> x^2, [1, 2, 3]))
f = julia_eval("g -> g(10) + 1")
println(f(x -> 2x))

# errors
try
    julia_eval("error(\"boom\")")
catch e
    println("caught: ", e)
end
println(julia_eval("\"still alive\""))

# display
julia_command("[1 2; 3 4]")
println(d isa Any)
