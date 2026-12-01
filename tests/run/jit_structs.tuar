# Immutable structs of Float64 / Int64 / Bool fields in compiled code: construction (with
# conversion of Int arguments to Float64 fields), field access, passing, returning, dispatch.
struct Point
    x::Float64
    y::Float64
end
struct Particle
    pos::Float64
    n::Int64
    alive::Bool
end
struct Untyped
    a
    b
end

norm2(p::Point) = p.x * p.x + p.y * p.y
scale(p::Point, s) = Point(p.x * s, p.y * s)
step(q::Particle) = Particle(q.pos + 0.5, q.n + 1, q.n < 3)
area(p::Point) = p.x * p.y
area(q::Particle) = q.pos * 2.0

function walk(n)
    p = Point(1, 2.5)
    s = 0.0
    for i in 1:n
        p = scale(p, 0.5)
        s += norm2(p) + area(p)
    end
    s, p
end
println(walk(5))

function particles(n)
    q = Particle(0.0, 0, true)
    total = 0.0
    for i in 1:n
        q = step(q)
        if q.alive
            total += area(q)
        end
    end
    println(q)
    total
end
println(particles(6))

function untyped(n)
    u = Untyped(1, 2.0)
    s = 0.0
    for i in 1:n
        s += u.b
    end
    s
end
println(untyped(3))

function points(n)
    v = Float64[]
    for i in 1:n
        p = Point(i, i * 2)
        push!(v, p.x + p.y)
    end
    v
end
println(points(4))
