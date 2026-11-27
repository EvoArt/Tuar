# Fused broadcasts and reductions in compiled code (crates/j-jit/src/fuse.rs): each function
# loops, so the JIT compiles it in auto mode too. Sums use exactly representable values (J's
# summation order differs from Julia's in the last bits otherwise).
using LinearAlgebra

function chain(a, b, c)
    t = 0.0
    for r in 1:1
        d = a .* b .+ c
        e = 2.0 .* d .- a ./ 4
        println(d)
        println(e)
        println(length(a .+ b), " ", sum(a .* b .- c), " ", sum(e))
        t += sum(e)
    end
    t
end
a = [1.0, 2.5, -3.0, 4.0, 0.5]
b = [2.0, -1.0, 0.25, 3.0, 8.0]
c = [0.5, 0.5, 1.5, -2.0, 1.0]
println(chain(a, b, c))
# length-1 vectors broadcast (the runtime's path)
println(chain(a, [2.0], c))
println(chain([1.0], b, c))
println(chain(Float64[], Float64[], Float64[]))

function ints(k, m)
    s = 0
    for r in 1:1
        println(k .+ m .* 2)
        println(k .* 3 .- 1)
        println(k .> m)
        println(k .== 1)
        println(sum(k .* m), " ", sum(k .> 0), " ", dot(k, m), " ", sum(k))
        println(k ./ 2)
        println(k .+ 0.5)
        s += sum(k .+ m)
    end
    s
end
println(ints([3, -1, 4, 1, 5], [2, 7, 1, 8, 2]))

function mats(A, B)
    for r in 1:1
        C = A .* B .+ 1.0
        println(C)
        println(sum(A .- B), " ", sum(abs2, A), " ", sum(A), " ", dot(A, B))
        println(A + B - 2.0 * A)
        println(A ./ 2 .+ B)
        println(size(A .* B))
    end
end
A = [1.0 2.0 3.0; 4.0 5.0 6.0]
B = [0.5 0.25 2.0; -1.0 3.0 0.125]
mats(A, B)

function rowbcast(A, r)
    for k in 1:1
        println(A .* r .+ 1.0)
        println(sum(A .- r))
    end
end
rowbcast(A, [2.0 3.0 4.0])
rowbcast(A, [2.0 3.0 4.0; 1.0 1.0 1.0])

function bigsum(x, y)
    s = 0.0
    for r in 1:1
        s = sum(x .* y) + sum(x) + sum(abs2, x) + sum(x .+ y .* 0.5) + dot(x, y) + sum(y .* 2.0 .- x)
    end
    s
end
for n in (0, 1, 3, 4, 7, 1023, 1024, 1025, 3001)
    x = [0.5 * i for i in 1:n]
    y = [0.25 * (i % 7) for i in 1:n]
    println(n, " ", bigsum(x, y))
end

sq(x) = x * x + 1.0
isbig(x) = x > 2.0
function userf(x)
    t = 0.0
    for r in 1:1
        println(sq.(x) .+ x)
        t = sum(sq, x) + sum(sq.(x) .* 2.0)
    end
    t
end
println(userf([1.0, 2.5, -3.0, 0.5]))
# (a user function's Bool broadcast is not compiled yet)
function userb(x)
    for r in 1:1
        println(isbig.(x))
        println(sum(isbig.(x)), " ", sum(isbig, x), " ", count(isbig, x))
    end
end
userb([1.0, 2.5, -3.0, 0.5])

function elementary(x)
    for r in 1:1
        println(exp.(x .- 1.0))
        println(log.(x .+ 4.0))
        println(sqrt.(abs.(x)) .* 2.0)
        println(x .^ 2 .+ x .^ 3)
        println(max.(x, 0.0) .+ min.(x, 1.0))
        println(round.(x .* 3.0))
    end
end
elementary([1.0, 2.5, -3.0, 0.5, 0.0])

# the temporary's length is needed after the loop that computes it
function lens(a, b)
    t = a .* b .+ 1.0
    u = 0.0
    if a[1] > 0.0
        u = length(t) * 1.0
    end
    s = 0.0
    for i in eachindex(a)
        s += a[i]
    end
    s + u + sum(t)
end
println(lens(a, b))
println(lens([1.0], b))

# zeros as operands (the derivative code's shadows)
function shadows(x, g)
    s = zeros(length(x))
    for r in 1:1
        s = s .+ g .* x
        s = s .+ zeros(length(x)) .* 3.0 .+ fill(0.5, length(x))
    end
    s
end
println(shadows([1.0, 2.0, 3.0], 2.0))

# an in-out function whose fused loop runs between updates of its argument
function fill2!(v, w)
    for i in 1:1
        v[1] = sum(w .* 2.0)
        v[2] = dot(w, w .+ 1.0)
    end
    v
end
v = zeros(3)
fill2!(v, [1.0, 2.0])
println(v)
