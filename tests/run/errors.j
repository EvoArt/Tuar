try
    error("boom")
catch e
    println("caught: ", e)
end
r = try
    [1, 2, 3][5]
    "no"
catch
    "bounds"
end
println(r)
try
    sqrt(-1.0)
catch
    println("domain")
end
function safe_div(a, b)
    b == 0 && throw(ErrorException("division by zero"))
    a / b
end
try
    safe_div(1, 0)
catch e
    println(e)
end
x = try
    parse(Int, "x")
catch
    -1
finally
    println("finally runs")
end
println(x)
