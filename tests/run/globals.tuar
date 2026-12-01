# Writes into a global from inside a function, as in Julia: no `global` needed.
g = zeros(3)
set1() = (g[1] = 1.0)
set1(); println(g)
setr(r) = (g[r] .= 2.0; nothing)
setr(2:3); println(g)
fillall(x) = (g .= x; nothing)
fillall(4.0); println(g)
addall(x) = (g .+= x; nothing)
addall(0.5); println(g)
v = [3, 1]
more(x) = push!(v, x)
more(2); println(v)
sorted() = sort!(v)
sorted(); println(v)
const C = zeros(2)
setc() = (C[2] = 5.0; C .+= 1.0; nothing)
setc(); println(C)
const L = Int[]
addl(x) = (push!(L, x); length(L))
println(addl(7), " ", addl(8), " ", L)
mutable struct Counter
    n::Int
end
c = Counter(0)
tick() = (c.n += 1)
tick(); tick(); println(c.n)
# closures at top level write the global
foreach(i -> g[i] = 10.0 * i, 1:3)
println(g)
foreach(1:3) do i
    g[i] += 1
end
println(g)
# nested functions
function outer()
    inner(k) = (g[k] = -1.0)
    inner(2)
    nothing
end
outer(); println(g)
# a local of the same name is not the global
function locals()
    g = [0.0]
    g[1] = 9.0
    g .= 8.0
    push!(g, 1.0)
    g
end
println(locals(), " ", g)
function param(g)
    g .= 7.0
    sum(g)
end
println(param([1.0, 2.0]), " ", g)
# hot enough to be compiled
function bump(n)
    for i in 1:n
        g[1] += 1.0
    end
    g[1]
end
println(bump(1000), " ", bump(1000))
