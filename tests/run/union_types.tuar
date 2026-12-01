# Union as a type value: isa, <:, printing, aliases, dispatch.
T = Union{Int, Float64}
println(T)
println("a" isa T, " ", 1 isa T, " ", 2.5 isa T, " ", true isa T)
println("a" isa Union{Int, Float64}, " ", isa(nothing, Union{Nothing, Int}))
println(Union{Int, Integer}, " ", Union{Nothing, Int, String, Float64}, " ", Union{Int, Int})
println(Union{Int, Float64} == Union{Float64, Int})
println(Union{Int, Union{Nothing, Float64}})
const NS = Union{Int, String}
f(::NS) = "int or string"
f(::Any) = "other"
println(f(1), " | ", f("x"), " | ", f(2.0))
g(x::Union{Nothing, Int} = nothing) = x === nothing ? "none" : "int"
println(g(), " ", g(3))
h(x::S) where {S <: Union{Int, Float64}} = x + 1
println(h(1), " ", h(1.5))
struct Opt
    x::Union{Nothing, Float64}
end
println(Opt(1.5).x, " ", Opt(nothing).x)
r(x)::Union{Int, Float64} = x
println(r(2), " ", r(2.5))
count_numeric(v) = count(x -> x isa Union{Int, Float64}, v)
println(count_numeric(Any[1, "a", 2.5, nothing, 'c']))
try
    (("a")::Union{Int, Float64})
catch e
    println("not a number")
end
