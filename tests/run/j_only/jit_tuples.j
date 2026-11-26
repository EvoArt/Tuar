# Tuples holding arrays in compiled code, with J's value semantics: a tuple, a destructured
# value and the caller's array are independent copies (Julia shares one array among them).
function stats(x)
    s = 0.0
    for v in x
        s += v
    end
    return s / length(x), length(x), x
end

function use_stats(x)
    m, n, y = stats(x)
    y[1] = 100.0
    y[1] + m + n
end
x = [1.0, 2.0, 3.0]
println(use_stats(x), " ", x)

# a tuple keeps its own copy of an array updated afterwards
function keep(n)
    v = zeros(n)
    t = (v, n)
    v[1] = 5.0
    t[1][1] + v[1]
end
println(keep(3))

function mk(n)
    x = zeros(n)
    x[1] = 1.0
    return x, (x, n), 2.0
end
function churn(k)
    s = 0.0
    for i in 1:k
        a, t, c = mk(10)
        b, n = t
        b[2] = 3.0
        s += a[1] + a[2] + b[2] + n + c + t[1][2]
    end
    s
end
println(churn(100))

