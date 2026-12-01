# Reverse mode (gradient, value_and_gradient): control flow, loops, arrays, closures, errors.
# Expected output checked by hand against the analytic derivatives in the comments.

f(x) = x * x + exp(x)
println(value_and_gradient(f, 1.5))            # (x² + eˣ, 2x + eˣ)
println((1.5^2 + exp(1.5), 2 * 1.5 + exp(1.5)))

# the executed branch is differentiated
g(x) = x > 0 ? sin(x) : x^3
println(gradient(g, 2.0) == cos(2.0), " ", gradient(g, -2.0))   # true 12.0

# a loop: d/dx Σ xⁱ/i = Σ xⁱ⁻¹
function h(x, n)
    s = 0.0
    for i in 1:n
        s += x^i / i
    end
    s
end
println(gradient(h, 0.5, 4), " ", 1 + 0.5 + 0.25 + 0.125)
println(gradient(h, 0.5, 0))                    # zero iterations: 0.0

# branches that change per iteration, an early return
function piecewise(x, n)
    s = 0.0
    for i in 1:n
        if isodd(i)
            s += x * i
        else
            s += x^2
        end
    end
    if s > 100.0
        return log(s)
    end
    s * x
end
println(gradient(piecewise, 1.5, 4))           # s = 4x + 2x², s x: 8x + 6x² = 25.5
println(gradient(piecewise, 30.0, 4) ≈ (4 + 4 * 30.0) / (4 * 30.0 + 2 * 30.0^2))

# while loop with a data-dependent trip count: y = x⁵ at x = 3
function wl(x)
    k = 0
    y = x
    while y < 100.0
        y = y * x
        k += 1
    end
    y + k
end
println(gradient(wl, 3.0), " ", 5 * 3.0^4)

# user functions are inlined, including methods of the standard library
sq(x) = x * x
k(x) = sq(x) + sq(2x)
println(gradient(k, 3.0))                       # 2x + 8x = 30.0

# vectors: reads, an array updated in place in a loop, comprehensions, reductions
v(θ) = θ[1]^2 + 3 * θ[2] * θ[1]
println(gradient(v, [1.0, 2.0]))                # [2θ₁ + 3θ₂, 3θ₁] = [8.0, 3.0]
function cumul(θ)
    w = zeros(length(θ))
    acc = 0.0
    for i in eachindex(θ)
        acc += θ[i]^2
        w[i] = acc
    end
    sum(w)
end
println(gradient(cumul, [1.0, 2.0, 3.0]))       # [6, 8, 6]
squares(t) = [ti^2 for ti in t]
println(gradient(t -> sum(squares(t)), [1.0, -2.0]), " ", gradient(t -> sum(abs2, t), [1.0, -2.0]))
userf(x) = x + x^2
println(gradient(t -> sum(userf.(t)), [1.0, 2.0]))   # 1 + 2t = [3.0, 5.0]
println(gradient(t -> sum(t .* t) + sum(exp.(t)), [0.0, 1.0]))   # 2t + eᵗ
println(gradient(A -> sum(A .* A), [1.0 2.0; 3.0 4.0]))

# an old binding and the updated array both contribute; the caller's array is unchanged
function overwrite_score(x)
    old = x
    x[1] = x[1] * x[2]
    old[1] + x[1]
end
z = [2.0, 3.0]
println(value_and_gradient(overwrite_score, z), " ", z)   # (8.0, [4.0, 2.0]) [2.0, 3.0]
println(value_and_gradient(overwrite_score, [2.0, 3.0]))

# closures: captured variables and globals are data
a = 3.0
println(gradient(t -> a * t^2, 2.0))            # 2at = 12.0
function make(c)
    t -> c * sin(t)
end
println(gradient(make(2.0), 0.0))              # 2 cos(0) = 2.0

# data arguments of other types
mix(x, k) = x * k + k / 2
println(gradient(mix, 2.0, 3))                  # 3.0

# kinks: abs is 0 at 0; min/max/clamp take the branch that is selected
println(gradient(abs, 0.0), " ", gradient(x -> max(x, 1.0) + min(x, 1.0), 2.0), " ", gradient(x -> clamp(x, 0.0, 1.0), 0.5))

# the same specialisation is reused; redefining a function changes its gradient
c(x) = sin(x) * cos(x)
for x in (0.1, 0.2)
    println(gradient(c, x) ≈ cos(2x))
end
c(x) = x^3
println(gradient(c, 2.0))                       # 12.0

# errors
report(f) = try f() catch e println(e) end
report(() -> gradient(c, 1))
report(() -> gradient(t -> log(t[1]) * t[2], [-1.0, 2.0]))
println(gradient(t -> log(t[1]) * t[2], [1.0, 2.0]))   # after an error: [2.0, 0.0]
mutating!(w) = (w[1] = 2.0; w)
report(() -> gradient(mutating!, [1.0]))
report(() -> gradient(x -> [x, x], 1.0))
report(() -> gradient(x -> x, "x"))
