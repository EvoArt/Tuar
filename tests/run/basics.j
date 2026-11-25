f(x) = 2x + 1
println(f(3))
fib(n) = n < 2 ? n : fib(n - 1) + fib(n - 2)
println(fib(20))
function sumsq(xs)
    s = 0.0
    for x in xs
        s += x^2
    end
    s
end
println(sumsq([1.0, 2.0, 3.0]))
struct Point
    x::Float64
    y::Float64
end
p = Point(1, 2)
println(p, " ", p.x + p.y)
Base.:+(a::Point, b::Point) = Point(a.x + b.x, a.y + b.y)
println(p + p)
v = [1, 2, 3]
push!(v, 4)
println(v, " ", length(v))
A = [1.0 2.0; 3.0 4.0]
display(A)
println(A * [1.0, 1.0])
println([x^2 for x in 1:5])
println(sum(x for x in 1:10 if iseven(x)))
println("pi is about $(round(pi; digits=3)) and 1/3 is $(1/3)")
println(mean([1, 2, 3, 4]), " ", std([1.0, 2.0, 3.0, 4.0]), " ", median([3, 1, 2]))
g = x -> x * 10
println(map(g, 1:3))
println(sqrt.([1.0, 4.0, 9.0]) .+ 1)
println(typeof(1.0), " ", typeof([1, 2]), " ", typeof(A))
println(1e6, " ", 0.1 + 0.2, " ", 2^10, " ", 7 ÷ 2, " ", 7 / 2)
s = 0
for i in 1:10
    global s += i
end
println(s)
println(sort([3, 1, 2]; rev=true), " ", reverse("abc"))
@show 1 + 2
try
    error("boom")
catch e
    println("caught: ", e)
end
println('b' - 'a', " ", 'z' - 'a')
