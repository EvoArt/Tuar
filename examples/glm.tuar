# Logistic and Poisson regression with formulas, as in GLM.jl (valid Julia with DataFrames and GLM
# installed). `group` is a string column: it is dummy coded against its first level, "a".
using DataFrames, GLM

n = 40
dose = [(i % 5) * 0.5 for i in 1:n]
age = [20 + (i * 7) % 43 for i in 1:n]
group = [("a", "b", "c")[(i % 3) + 1] for i in 1:n]
eta = [-2.0 + 0.8 * dose[i] + 0.03 * age[i] + 0.6 * sin(1.7i) + (group[i] == "b" ? 0.5 : 0.0) for i in 1:n]
df = DataFrame(dose = dose, age = age, group = group,
               cured = [e > 0.2 ? 1 : 0 for e in eta],
               relapses = [round(Int, exp(0.2 + 0.3 * dose[i] + 0.4 * cos(2.3i))) for i in 1:n])

# logistic regression: the probability of a cure by dose, age and group
g = glm(@formula(cured ~ dose + age + group), df, Binomial())
display(g)
println()
println("odds ratio per unit of dose: ", round(exp(coef(g)[2]); digits = 3))
new = DataFrame(dose = [0.5, 2.0], age = [40, 40], group = ["a", "a"])
println("P(cure) at dose 0.5 and 2.0, age 40, group a: ", round.(predict(g, new); digits = 3))

# Poisson regression: the number of relapses, with a function term
p = glm(@formula(relapses ~ log(age) + dose), df, Poisson())
display(p)
println()
println("deviance ", round(deviance(p); digits = 4), " on ", n - length(coef(p)), " df; AIC ", round(aic(p); digits = 2))
