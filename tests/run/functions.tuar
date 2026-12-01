f(x) = x + 1
f(x::Int) = x + 100
f(x::Float64, y) = x * y
println(f(1), " ", f(1.5), " ", f(2.0, 3), " ", f("a" * "b" == "ab" ? 1 : 2))
function g(x, y=10; scale=2)
    return (x + y) * scale
end
println(g(1), " ", g(1, 2), " ", g(1; scale=3), " ", g(1, 2; scale=0))
h(xs...) = length(xs)
println(h(), " ", h(1, 2, 3), " ", h([1, 2]...))
compose(f, g) = x -> f(g(x))
inc = compose(x -> x + 1, x -> 2x)
println(inc(5))
function counter_sum(n)
    total = 0
    i = 0
    while true
        i += 1
        i > n && break
        iseven(i) && continue
        total += i
    end
    total
end
println(counter_sum(10))
fact(n) = n <= 1 ? 1 : n * fact(n - 1)
println(fact(20))
abstract type Shape end
struct Circle <: Shape
    r::Float64
end
struct Square <: Shape
    s::Float64
end
area(c::Circle) = pi * c.r^2
area(s::Square) = s.s^2
describe(s::Shape) = "shape with area $(round(area(s); digits=2))"
println(describe(Circle(1)), "; ", describe(Square(2)))
println(sum(area, [Circle(1), Square(3)]))
mutable struct Acc
    total::Float64
end
a = Acc(0)
for i in 1:4
    a.total += i
end
println(a.total, " ", a)
struct Pt
    x::Int
    y::Int
end
Base.show(io::IO, p::Pt) = print(io, "<", p.x, ",", p.y, ">")
println(Pt(1, 2), " ", [Pt(1, 2), Pt(3, 4)])
println(map((a, b) -> a + b, [1, 2], [10, 20]))
nt = (a = 1, b = "two")
println(nt, " ", nt.a, " ", nt.b)
t = (1, 2.5, "x")
println(t, " ", t[2], " ", length(t))
q, r = divrem_like = (17 ÷ 5, 17 % 5)
println(q, " ", r)
println(let y = 3
    y^2
end)
sq = [x^2 for x in 1:3]
println(sq)
x = 10
add_x(y) = x + y
println(add_x(5))
println(string(1, "a", 2.0), " ", repr("hi"), " ", uppercase("abc"), " ", join(["a", "b", "c"], "-"))
println(string.(split("a,b,c", ",")), " ", replace("hello", "l" => "L"), " ", startswith("julia", "ju"), " ", occursin("li", "julia"))
println(lpad(7, 3, "0"), " ", rpad("ab", 4, "."), " ", strip("  x  "), " ", length("héllo"), " ", "abc"[2])
println(parse(Int, "42") + 1, " ", parse(Float64, "2.5"))
@printf("%5.2f|%d|%s|%e\n", pi, 42, "str", 12345.678)
println(@sprintf("%.3f", 2 / 3))
