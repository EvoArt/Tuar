# Float64 powers, copysign/ifelse/nextfloat & co: must match Julia bit for bit
println(floor(Int, 3.7), " ", ceil(Int, 2.1), " ", round(Int, 2.5), " ", copysign(2.0, -1.0), " ", abs2(3.0), " ", isinteger(3.0), " ", iszero(0.0), " ", isone(1.0))
println(ifelse(true, 1, 2), " ", float(3), " ", oftype(1.0, 2), " ", sign(-2.0), " ", nextfloat(1.0), " ", floatmin(Float64), " ", eps(1.0))
s = 0.0
for k in 1:200
    x = 1.0 + k / 37
    global s += x^3 + x^7 + x^-2 + x^0.5 + x^(1/3) + 7.3^k / factorial(min(k, 20))
end
println(s)
println(1.3^10, " ", 2.7^-3, " ", 6.5^9 / factorial(9), " ", 0.3^(1/0.7), " ", 1.0000001^1e7)
f(x; a = 1) = x + a
println(f(1), f(1; a = 2))
t = (1.0, 2.0)
a, b = t
println(a + b, " ", max(0, -1.5), " ", min(1, 2.0), " ", clamp(1.5, 0, 1))
println(typemax(Int), " ", Inf > 1, " ", -Inf, " ", 0.0 * -1)
function powsum(n)
    s = 0.0
    for k in 1:n
        x = 0.5 + k / 997
        s += x^(k / 13) + x^-k + (1 / x)^7 + x^1.5 + 2.0^(-k / 3) + x^-2
    end
    s
end
println(powsum(3000))
println(1e-310^0.5, " ", 2.0^0.5, " ", 10.0^-300.5, " ", 0.99^1e5, " ", 1.0000001^1e7, " ", 3.0^-1, " ", 7.0^-2)
