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
# Compiled code with owned arrays: updates never leak into other variables.
function sq!(v)
    for i in eachindex(v)
        v[i] = v[i] * v[i]
    end
    v
end
function sq_twice!(v)
    sq!(v)
    sq!(v)
    v
end
x = [1.0, 2.0, 3.0]
y = x
sq_twice!(x)
println(x, " ", y)             # [1.0, 16.0, 81.0] [1.0, 2.0, 3.0]
function keep_old(n)
    a = zeros(n)
    b = a
    a[1] = 5.0
    sq!(a)
    a[1] + b[1]
end
println(keep_old(3))           # 25.0
same(v) = v
function write_returned(v)
    w = same(v)
    w[1] = -1.0
    v[1] + w[1]
end
println(write_returned([7.0, 8.0])) # 6.0
# T0 makes an empty comprehension a Vector{Any} (Julia infers Int64[]); compiled code agrees with T0
function doubled_loop(n)
    c = [i * 2 for i in 1:n]
    for i in 1:0
    end
    c
end
println(doubled_loop(0), " ", doubled_loop(3))
