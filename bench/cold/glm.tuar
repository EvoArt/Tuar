# Cold start of a first GLM: build a data frame, fit a logistic regression with a categorical
# term, print the summary. Timed as a whole process (PLAN.md target: < 50 ms). Valid Julia with
# DataFrames and GLM.
using DataFrames, GLM

n = 500
dose = [(i % 5) * 0.5 for i in 1:n]
age = [20 + (i * 7) % 43 for i in 1:n]
group = [("a", "b", "c")[(i % 3) + 1] for i in 1:n]
eta = [-2.0 + 0.8 * dose[i] + 0.03 * age[i] + 1.5 * sin(1.7i) + (group[i] == "b" ? 0.5 : 0.0) for i in 1:n]
df = DataFrame(dose = dose, age = age, group = group, y = [e > 0.2 ? 1 : 0 for e in eta])
g = glm(@formula(y ~ dose + age + group), df, Binomial())
display(g)
println()
println(round.(coef(g); digits = 6))
