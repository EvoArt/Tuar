# Modules: own names, exports, using/import, qualified access, submodules, extending Base.

module Shapes

export Circle, Square, area, describe

abstract type Shape end

struct Circle <: Shape
    r::Float64
end

struct Square <: Shape
    side::Float64
end

# forward reference: `describe` calls `area`, defined below, and `scale` (not exported)
describe(s::Shape) = string(nameof_shape(s), " with area ", round(area(s); digits = 3))

area(c::Circle) = pi * c.r^2
area(s::Square) = s.side^2

nameof_shape(::Circle) = "circle"
nameof_shape(::Square) = "square"

scale(c::Circle, k) = Circle(c.r * k)

const UNIT = Circle(1.0)

# a module's own `length` and `sum`: not Base's
length(s::Square) = 4 * s.side
sum(xs) = "Shapes.sum of $(Base.length(xs)) items"

Base.show(io::IO, c::Circle) = print(io, "Circle(r=", c.r, ")")

module Inner
    using ..Shapes: Circle
    twice(c::Circle) = Circle(2 * c.r)
end

end # module

using .Shapes

c = Circle(2.0)
println(area(c))
println(describe(Square(3.0)))
println(Shapes.scale(c, 0.5))
println(Shapes.UNIT)
println(Shapes.Inner.twice(c))
println(Shapes.length(Square(2.0)))
println(length([1, 2, 3]))
println(sum([1, 2, 3]))
println(Shapes.sum([1, 2, 3]))
println(c)
println(Shapes.area(Shapes.Square(1.5)))
s = Shapes.Square(2.0)
println(s isa Shapes.Shape)

module Counter
    export next!
    total = 0
    function next!()
        global total
        total += 1
        return total
    end
end

using .Counter
next!()
next!()
println(next!())
println(Counter.total)

module UsesImport
    import Base: +
    struct V
        x::Int
    end
    +(a::V, b::V) = V(a.x + b.x)
end

println((UsesImport.V(1) + UsesImport.V(2)).x)
println(1 + 2)

module Explicit
    using ..Shapes: area, Circle
    f() = area(Circle(1.0))
end
println(Explicit.f() == Float64(pi))
