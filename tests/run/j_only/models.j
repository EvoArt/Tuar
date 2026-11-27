# lm with formulas, and J's own display of model results (deliberately not GLM.jl's text).
# Run with plain output: no colour, unlimited width (stdout is not a terminal).

df = DataFrame(
    dose   = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    age    = [23, 35, 41, 29, 52, 47, 38, 60, 33, 45],
    weight = [60.1, 66.3, 70.2, 66.8, 78.0, 77.5, 75.1, 86.2, 74.0, 81.9],
)

# --- examples/lm.j
m = lm(@formula(weight ~ age + dose), df)
display(m)
println()
println("coefficients: ", coef(m))
println("R²: ", r2(m))
println("prediction for dose 2.2, age 40: ", predict(m, DataFrame(dose = [2.2], age = [40])))

# --- the accessors
println(formula(m))
println(nobs(m), " ", dof_residual(m), " ", deviance(m))
println(stderror(m))
println(round.(vcov(m); digits = 8))
println(round.(confint(m); digits = 6))
println(round(adjr2(m); digits = 10), " ", round(loglikelihood(m); digits = 8), " ", round(aic(m); digits = 8), " ", round(bic(m); digits = 8))
println(round.(residuals(m); digits = 8))
println(round.(fitted(m) + residuals(m) - df.weight; digits = 10))
println(coefnames(formula(m)))

# --- a bare `y ~ x` (R style) is a formula too
m1 = lm(weight ~ dose, df)
println(formula(m1), " ", coef(m1))

# --- an interaction, with effects that are null, positive and negative
n = 24
x1 = [Float64(i) for i in 1:n]
x2 = [Float64((7 * i) % 11) for i in 1:n]
x3 = [sin(1.3 * i) for i in 1:n]
noise = [0.8 * sin(2.7 * i + 0.4) for i in 1:n]
y = 3.0 .+ 0.5 .* x1 .- 0.9 .* x2 .+ 0.0 .* x3 .+ 0.04 .* x1 .* x2 .+ noise
d2 = DataFrame(y = y, x1 = x1, x2 = x2, x3 = x3)
m2 = lm(@formula(y ~ x1 * x2 + x3), d2)
println(formula(m2))
display(m2)
println()

# the coefficient table alone, and the plain text of `show`/`print`
display(coeftable(m2))
println()
println(m)
println()

# --- no intercept
m3 = lm(@formula(y ~ 0 + x1 + x2), d2)
display(m3)
println()

# --- a column name two terminal columns wide per character: the table still lines up
d3 = DataFrame(体重 = df.weight, 年齢 = df.age)
display(lm(@formula(体重 ~ 年齢), d3))
println()
