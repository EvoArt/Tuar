# J-only semantics (PLAN.md decision 4): every value is a value; `!` functions are in-out.
# Expected output is hand-checked (tests/run/j_only/value_semantics.out), not produced by Julia.
v = [1, 2, 3]
w = v
w[1] = 100
println(v, " ", w)            # [1, 2, 3] [100, 2, 3]   (Julia: both [100, 2, 3])
function bump!(x)
    x[1] += 1
end
bump!(v)
println(v)                    # [2, 2, 3]: in-out first argument
function no_bump(x)
    x[1] += 1
    x
end
y = no_bump(v)
println(v, " ", y)            # [2, 2, 3] [3, 2, 3]: plain functions cannot mutate their arguments
u = [1.0]
println(u, " ", pop!(u), " ", u)   # [1.0] 1.0 Float64[]: arguments are values at call time
