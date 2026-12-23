1
#---
-1
#---
1.5
#---
1e3
#---
2.5e-3
#---
0x1f
#---
1_000_000
#---
"hello"
#---
"a\tb\n"
#---
'c'
#---
x
#---
true
#---
nothing
#---
1 + 2
#---
a + b + c
#---
a + b - c
#---
a * b * c
#---
a - b - c
#---
a + b * c
#---
(a + b) * c
#---
a ^ b ^ c
#---
-x
#---
-x^2
#---
-2^2
#---
2x
#---
2x^2
#---
-2x
#---
2(x + 1)
#---
!a
#---
!a && b
#---
a || b && c
#---
a < b
#---
a < b <= c
#---
a == b
#---
a != b
#---
a === b
#---
x in xs
#---
x isa Int
#---
x .+ y
#---
x .* y .+ 1
#---
f.(x)
#---
f.(x, y)
#---
x .= y
#---
a ? b : c
#---
a ? b : c ? d : e
#---
a:b
#---
a:s:b
#---
1:n-1
#---
x -> x + 1
#---
(x, y) -> x * y
#---
a => b
#---
x |> f
#---
a // b
#---
a << 2
#---
a % b
#---
a ÷ b
#---
x ≤ y
#---
x'
#---
A' * B
#---
x::Int
#---
f(x)
#---
f()
#---
f(x, y)
#---
f(x; k = 1)
#---
f(x, k = 1)
#---
f(xs...)
#---
a[1]
#---
a[i, j]
#---
a[end]
#---
a[2:end]
#---
a.b
#---
a.b.c
#---
a.b(c)
#---
Vector{Float64}
#---
Float64[]
#---
Float64[1, 2]
#---
()
#---
(1,)
#---
(1, 2)
#---
(a = 1, b = 2)
#---
[]
#---
[1, 2, 3]
#---
[1 2 3]
#---
[1 2; 3 4]
#---
[1; 2; 3]
#---
[a -b]
#---
[a - b]
#---
[x^2 for x in xs]
#---
[x for x in xs if x > 0]
#---
[i + j for i in 1:3, j in 1:4]
#---
sum(x^2 for x in xs)
#---
x = 1
#---
x += 1
#---
x *= 2
#---
a, b = 1, 2
#---
a[i] = v
#---
p.x = 3
#---
f(x) = 2x + 1
#---
f(x::Float64, y::Int) = x * y
#---
f(x::T) where T = x
#---
y ~ x + z
#---
function f(x)
    return x + 1
end
#---
function f(x, y)
    z = x + y
    z * 2
end
#---
function f(x::Vector{Float64})::Float64
    s = 0.0
    for v in x
        s += v
    end
    s
end
#---
function g end
#---
if a
    b
end
#---
if a
    b
else
    c
end
#---
if a
    b
elseif c
    d
else
    e
end
#---
while i < n
    i += 1
end
#---
for i in 1:10
    println(i)
end
#---
for i = 1:10
    s += i
end
#---
for i in 1:3, j in 1:3
    s += i * j
end
#---
for x ∈ xs
    s += x
end
#---
begin
    a
    b
end
#---
let x = 1
    x + 1
end
#---
let x = 1, y = 2
    x + y
end
#---
return
#---
return x
#---
break
#---
continue
#---
struct Point
    x::Float64
    y::Float64
end
#---
mutable struct Counter
    n::Int
end
#---
struct Wrapper{T}
    value::T
end
#---
const N = 10
#---
local x = 1
#---
global y
#---
a; b
#---
x = [1, 2]; y = 2
#---
"x = $x"
#---
"sum is $(a + b)!"
#---
@time f(x)
#---
@assert x > 0
#---
@time(f(x))
#---
:sym
#---
f(x) do y
    y + 1
end
#---
try
    f()
catch e
    println(e)
end
#---
x::Float64 = 1.0
#---
a.b[i] = 2
#---
f(x)(y)
#---
xs[i][j]
#---
x -> begin
    y = x
    y
end
#---
map(x -> x^2, xs)
#---
1 +
    2
#---
f(a,
  b)
#---
[1 2
 3 4]
#---
# a comment
x = 1 # trailing
#---
#= block
comment =# y = 2
#---
(a + b)
#---
(a; b)
#---
√x
#---
x .^ 2
#---
-x'
#---
a.b'
#---
x = y = 0
#---
n -> n <= 1 ? n : fib(n - 1) + fib(n - 2)
#---
1.0:0.5:3.0
#---
a[i] += 1
#---
module M
x = 1
end
#---
using Statistics
#---
import Base: show
#---
abstract type Shape end
#---
struct Circle <: Shape
    r::Float64
end
#---
"""
docstring
"""
f(x) = x
#---
x.^2 .+ 1
#---
(-1)^n
#---
a[1, :]
#---
A[:, j]
#---
begin
    "doc"
    f(x) = x
end
#---
function g()
    "doc"
    x
end
#---
r = try
    "no"
catch
    "yes"
end
#---
[f(x,y) for y in b for x in a]
#---
[x for y in b for x in y if x > 0]
#---
import Printf as P
#---
using Base.Threads: @spawn, fetch
#---
`ls -l`
#---
Base.:(==)(a, b) = 1
#---
f(::Int) = 1
#---
Float64[x for x in xs]
#---
T[a b]
#---
T[a; b]
#---
r"\d+\("
#---
raw"a\b"
#---
x̄ = 1
#---
∏ = 2
#---
x[f(end)]
#---
export a, @m
#---
f(x) where
{T} = x
#---
using ..Foo
#---
import Base.+
#---
r"a"i
#---
s"\$x"
#---
X'X
#---
X'y
#---
a'b'c
#---
2X'X
#---
X'X^2
#---
-X'X
#---
X'X'
#---
x'y*z
#---
f(x)'y
#---
inv(X'X) * X'y
#---
(a - b)x
#---
f(x)y
#---
(a)x^2
#---
2(a)x
#---
(a)[1]x
#---
x(a)y
#---
(a)x(b)
#---
-(14.4 - (8.2 - 1.9x)x)x
#---
(a)(b)
#---
for (i)in 1:2
end
#---
f(x)where T
#---
x = :1
#---
a +₁ b
#---
x .+₁ y
#---
a ==′ b * c
#---
const ∗ₚ = 1
#---
x = ∗
#---
export f, ∗, ∗ₚ
#---
d = Dict(
    :1 => a,
    :2.5 => b)
#---
-(x)^2
#---
-(x)[1]
#---
-(x).a
#---
-(x)'
#---
-(x)(y)
#---
-(x, y)^2
#---
!(x)^2
#---
sqrt(-(x - mu)^2 / 2)
#---
-(x)::T
#---
-(x...)^2
#---
+(x)^2
#---
-(x)^2^3
#---
-(x)*2
#---
a -(x)^2
#---
-(x)x
#---
-(-x)^2
#---
.-(x)^2
#---
-((x))^2
#---
-(x=1)^2
#---
-(2.0)^2
#---
-()
#---
-(x)
#---
export
    a,
    b
#---
module M
export
    f, g,
    h
end
#---
quote Base.$f(x) end
#---
quote Base.$(f)[1] end
#---
quote f(::$T, x::$S) = 1 end
#---
Λ▔ = [1]
#---
a█b = ─ + 1
#---
Meta.isexpr(sig, :(::), 2)
#---
:(+)
#---
[1:3;]
#---
[a b;]
#---
[x;
]
#---
[1, 2
]
#---
quote $f(x) end
#---
:(f($(xs...)))
#---
@eval $op(a) = 1
#---
:($(esc(x)) = $a.b + $c[1])
#---
var"#self#"
#---
x = :var"#self#"
#---
:(Distributed.var"@distributed")
#---
var"x y" + 1
#---
primitive type P8 8 end
#---
primitive type P16 <: Integer 16 end
#---
quote
    primitive type $(T) <: Enum{$(baseT)} $(sizeof(baseT) * 8) end
end
#---
quote
    Base.empty(d::$D{K,V}) where {K,V} = $D{K,V}(d.d.default)
end
#---
(f::NoInverse)(x) = 1
#---
GC.@preserve t unsafe_load(p, i)
#---
@inline products(a, b) = a * b, a * a, b * b
#---
@inbounds x = 1, 2
#---
@m a, b
#---
@m a b, c
#---
@m begin end, 3
#---
f(@m a, b)
#---
[@m a, b]
#---
@m a = b, c d
#---
0x001
#---
0b101
#---
0o17
#---
-0x01
#---
0xffffffffffffffff
#---
0x12345 + 0b111111111
#---
9223372036854775808
#---
-9223372036854775809
#---
-9223372036854775808
#---
0x1ffffffffffffffff
#---
0x00000000000000001
#---
170141183460469231731687303715884105728
#---
x = 2 * 9223372036854775808
#---
0x1ffffffffffffffffffffffffffffffff
#---
function (x)
    x + 1
end
#---
function (x::Int)
    x
end
#---
function (xs...)
    xs
end
#---
function (a, b)
    a
end
#---
@test a ≈ b +
    c atol = 1e-10
#---
@test a ≈ b +
    c
#---
x = [@m f(t) for t in ts]
#---
x = [@m f(t) for t in ts if t > 1]
#---
x = [@m(a) b]
#---
f(-5::Int, -x::Int)
#---
[-1::T]
#---
-2.5::T + 1
#---
@ccall lib.f(-5::Cint, x::Ptr{Cdouble}; 1::Cint)::Cint
#---
(start = 1, var"end" = 2)
#---
x.var"end" + var"if"
#---
var"end" = var"in"'
#---
s = """
    é $x
      ü $(f("a)", b))
    """
#---
α = "naïve $β" * 'é' # ünï
#---
x |> p -> p + 1
#---
x |> p -> f(p) |> q -> g(q)
#---
y = x |>
    p -> f(p; k = 1) |>
    (p, q) -> p
#---
a + b -> c
#---
f(x |> p -> p, 2)
#---
a ? b : c -> d
#---
!x -> y
#---
-x -> y
#---
2x -> y
#---
a |> x::Int -> x + 1
#---
a <| b -> c |> d
#---
a => b -> c
#---
a in b -> c
#---
a:b -> c
#---
a^b -> c
#---
[x |> p -> p for x in y]
#---
(x::Int)::Float64 -> x
#---
map(x -> -x, v)
#---
[x -> x + 1, y -> y]
#---
g = () -> nothing
#---
a .=> b
#---
Dict(ks .=> 1:3)
#---
[:a, :b] .=> x -> x + 1
#---
a >> 7 & b
#---
a & b >> 7
#---
a >> 7 * b
#---
a * b << 2
#---
a << 2 + 1
#---
a // b >> 2
#---
a >> 2 // b
#---
-a >> 2
#---
a^2 >> 1
#---
a >> b^2
#---
a >> 1 >> 2
#---
a & b & c
#---
2a >> 1
#---
a >> 2b
#---
a >> -1
#---
a << 1 | b
#---
a >>> 1 % 3
#---
a + b >> 1
#---
"a\`b"
#---
[1;;]
#---
[1;;2]
#---
[1;2;;3;4]
#---
[1;;;]
#---
Int[1;;2]
#---
[1;;2;;]
#---
[1;2;;]
#---
[1;;2;3;;4]
#---
[a;b;;c;d]
#---
[1;;
2]
#---
[a;b;;c;;;d;;e]
