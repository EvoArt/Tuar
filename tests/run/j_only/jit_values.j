# Value semantics hold in compiled code too (functions with loops are compiled on first call).
function bumped(v)
    for i in eachindex(v)
        v[i] += 100
    end
    v
end
w = [1, 2, 3]
w2 = bumped(w)
println(w, " ", w2)           # [1, 2, 3] [101, 102, 103]
function scale!(y, a)
    for i in eachindex(y)
        y[i] = a * y[i]
    end
    y
end
x = [1.0, 2.0]
alias = x
scale!(x, 3.0)
println(x, " ", alias)        # [3.0, 6.0] [1.0, 2.0]
for k in 1:3
    scale!(x, 2.0)
end
println(x)                    # [24.0, 48.0]
function setlast!(m, v)
    for j in 1:size(m, 2)
        m[end, j] = v
    end
end
M = [1.0 2.0; 3.0 4.0]
M0 = M
setlast!(M, 0.0)
println(M, " ", M0)           # [1.0 2.0; 0.0 0.0] [1.0 2.0; 3.0 4.0]
# The old version of an array stays visible after an in-place update of a copy of it (compiled
# code must not update the shared buffer; the JIT leaves these in T0 until it can copy).
function alias_read(v)
    w = v
    w[1] = 10.0
    v[1] + w[1]
end
a = [1.0, 2.0]
println(alias_read(a), " ", a) # 11.0 [1.0, 2.0]
function iter_write(v)
    s = 0.0
    for x in v
        v[1] = x + 1.0
        s += x
    end
    s
end
println(iter_write([1.0, 2.0, 3.0])) # 6.0
# An error part-way through a `!` function: the caller keeps the partially updated array.
function fill_until!(v, n)
    for i in 1:n
        v[i] = 1.0
    end
    v
end
b = zeros(3)
r = try
    fill_until!(b, 5)
catch
    "bounds"
end
println(r, " ", b)            # bounds [1.0, 1.0, 1.0]
