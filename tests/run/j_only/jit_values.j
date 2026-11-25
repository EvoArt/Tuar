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
