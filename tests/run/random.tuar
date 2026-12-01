# Random streams must match Julia's exactly for the same seed.
function total(x)
    s = 0.0
    for v in x
        s += v
    end
    s
end

Random.seed!(42)
println(rand())
println(rand())
println(randn())
println(randexp())
println(rand(Bool))
println(rand(1:6))
println(rand(Int))

# bulk generation (8 forked lanes from 8 elements on)
Random.seed!(1)
println(rand(3))
println(rand(8))
println(rand(13))
println(rand(2, 3))
println(randn(5))
println(randn(7))
println(randn(20))
println(randexp(9))

# many draws: exercises the ziggurat's rare branches
Random.seed!(2024)
println(total(randn(100000)))
println(total(randexp(100000)))
s = 0.0
for i in 1:100000
    global s += randn()
end
println(s)
s = 0.0
for i in 1:100000
    global s += randexp()
end
println(s)

# integer ranges and collections
Random.seed!(7)
println(rand(1:10, 12))
println(rand(-5:5, 4))
println(rand(0:2:20, 5))
println(rand([10, 20, 30], 6))
println(rand((:a, :b, :c)))
println(rand("hello"))
println(rand(1:1_000_000_000_000))
println(rand(Bool, 10))
println(rand(Bool, 1000) |> count)
println(rand(Float64, 2))

# permutations
Random.seed!(3)
println(randperm(10))
println(shuffle(1:12))
println(shuffle([1.5, 2.5, 3.5, 4.5]))
v = collect(1:9)
shuffle!(v)
println(v)
println(randperm(1))
println(randperm(0))

# explicit generators
rng = Xoshiro(123)
println(rand(rng))
println(rand(rng, 3))
println(randn(rng, 2))
println(rand(rng, 1:100))
r2 = copy(rng)
println(rand(rng) == rand(r2))
Random.seed!(rng, 5)
println(rand(rng))
println(rand(Xoshiro(5)))
println(rand(Xoshiro(-1)))
println(rand(Xoshiro(2^40)))
Random.seed!(99)
a = rand(Random.default_rng())
Random.seed!(99)
println(a == rand())

# in place
Random.seed!(11)
x = zeros(10)
rand!(x)
println(x)
randn!(x)
println(x)
