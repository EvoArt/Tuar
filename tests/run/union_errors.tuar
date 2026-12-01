# Union-typed parameters, typed exceptions from built-in errors, rethrow, and
# unary operators before parentheses (`-(x)^2` is `-(x^2)`).

abstract type Shape end
struct Sq <: Shape
    s::Float64
end
struct Ci <: Shape
    r::Float64
end
struct Tri <: Shape
    b::Float64
end
kind(::Union{Sq, Ci}) = "round-ish or square"
kind(::Shape) = "other shape"
kind(::Union{Int, String}) = "int or string"
println(kind(Sq(1.0)), " | ", kind(Ci(1.0)), " | ", kind(Tri(1.0)), " | ", kind(3), " | ", kind("x"))
area(s::Union{Sq, Tri}, k::Union{Int, Float64}) = k * s.s^0
println(area(Sq(2.0), 2), " ", area(Sq(2.0), 2.5))

for f in (() -> log(-1.0), () -> sqrt(-4.0),
          () -> throw(DomainError(2.5, "custom")), () -> throw(ArgumentError("bad")), () -> error("plain"))
    try
        f()
    catch e
        if e isa DomainError
            println("DomainError ", e.val, e.msg == "custom" ? " | custom" : "")
        elseif e isa ArgumentError
            println("ArgumentError ", e.msg)
        else
            println(typeof(e), " ", e.msg)
        end
    end
end

function safe_log(x)
    try
        return log(x)
    catch e
        e isa DomainError ? -Inf : rethrow(e)
    end
end
println(safe_log(2.0), " ", safe_log(-2.0))
r = try
    try
        error("inner")
    catch e
        rethrow(e)
    end
catch e2
    e2.msg
end
println(r)

x = 3.0
mu = 1.0
println(-(x)^2, " ", -(x - mu)^2 / 2, " ", -((x - mu) / 2.0)^2 / 2, " ", +(x)^2, " ", -(x)*2)
v = [1.0, 2.0]
println(-(v)[2], " ", -(x, mu)^2, " ", -(-x)^2, " ", -(x)^2^1)
println(exp(-(x - mu)^2 / (2 * 1.5^2)))
