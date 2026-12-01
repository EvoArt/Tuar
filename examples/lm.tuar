# Linear regression with a formula, as in GLM.jl (valid Julia with CSV, DataFrames and GLM installed).
using DataFrames, GLM

df = DataFrame(
    dose   = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    age    = [23, 35, 41, 29, 52, 47, 38, 60, 33, 45],
    weight = [60.1, 66.3, 70.2, 66.8, 78.0, 77.5, 75.1, 86.2, 74.0, 81.9],
)

m = lm(@formula(weight ~ age + dose), df)
display(m)
println()
println("coefficients: ", coef(m))
println("R²: ", r2(m))
println("prediction for dose 2.2, age 40: ", predict(m, DataFrame(dose = [2.2], age = [40])))
