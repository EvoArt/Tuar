# inner constructors, new, custom show, exceptions
abstract type Shape end
struct Circle <: Shape
    r::Float64
    function Circle(r::Real)
        r >= 0 || throw(DomainError(r, "radius must be non-negative"))
        new(r)
    end
end
Circle() = Circle(1.0)
area(c::Circle) = π * c.r^2
struct Interval
    lo::Float64
    hi::Float64
    Interval(lo, hi) = lo <= hi ? new(lo, hi) : new(hi, lo)
end
Base.show(io::IO, i::Interval) = print(io, "[", i.lo, ", ", i.hi, "]")
println(area(Circle(2)))
println(Circle())
println(Interval(3, 1))
println([Interval(0, 1), Interval(5, 2)])
try
    Circle(-1)
catch e
    println(e)
    println(e.val)
end
try
    throw(ArgumentError("bad"))
catch e
    println(e)
    println(e.msg)
end
function total_area(n)
    s = 0.0
    for i in 1:n
        s += area(Circle(i / n))
    end
    s
end
println(total_area(1000))
