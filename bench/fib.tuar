# Recursive calls: dispatch + call overhead.
fib(n) = n < 2 ? n : fib(n - 1) + fib(n - 2)
tf0 = time_ns()
fib(10)
tf = (time_ns() - tf0) / 1e9
t0 = time_ns()
r = fib(27)
t1 = time_ns()
println("RESULT fib ", (t1 - t0) / 1e9, " ", r, " ", tf)
