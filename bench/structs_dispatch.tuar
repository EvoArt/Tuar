# User types and multiple dispatch in a loop.
abstract type Shape end
struct Circle <: Shape
    r::Float64
end
struct Rect <: Shape
    w::Float64
    h::Float64
end
area(c::Circle) = 3.141592653589793 * c.r * c.r
area(r::Rect) = r.w * r.h
function total(n)
    shapes = Shape[]
    for i in 1:n
        push!(shapes, iseven(i) ? Circle(i * 0.001) : Rect(i * 0.001, 2.0))
    end
    s = 0.0
    for k in 1:5
        for sh in shapes
            s += area(sh)
        end
    end
    s
end
tf0 = time_ns()
total(10)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = total(100_000)
t1 = time_ns()
println("RESULT structs_dispatch ", (t1 - t0) / 1e9, " ", r, " ", tf)
