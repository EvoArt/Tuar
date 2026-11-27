# glm (GLM.jl's IRLS), categorical and function terms, weights, offsets, collinear columns,
# negbin, prediction, and J's display of GLM results. Numbers were checked against GLM.jl 1.9.5
# (StatsModels 0.7.4) on the same data: they agree to 9 significant digits (printed rounded so
# the last bits of the two linear-algebra libraries don't matter).

n = 40
dose = [(i % 5) * 0.5 for i in 1:n]
age = [20 + (i * 7) % 43 for i in 1:n]
group = [("a", "b", "c")[(i % 3) + 1] for i in 1:n]
eta = [-2.0 + 0.8 * dose[i] + 0.03 * age[i] + 0.6 * sin(1.7i) + (group[i] == "b" ? 0.5 : 0.0) for i in 1:n]
y = [e > 0.2 ? 1 : 0 for e in eta]
count = [round(Int, exp(0.2 + 0.3 * dose[i] + 0.4 * cos(2.3i))) for i in 1:n]
weight = [round(50 + 0.4 * age[i] + 3 * dose[i] + 2 * sin(3.1i), digits = 3) for i in 1:n]
df = DataFrame(id = collect(1:n), dose = dose, age = age, group = group, y = y, count = count, weight = weight)
df.pos = df.weight ./ 60 .+ df.dose ./ 10
df.trials = [3 + (i % 4) for i in 1:n]
df.succ = [min(df.trials[i], (i * 5) % 7) for i in 1:n]
df.prop = df.succ ./ df.trials
df.expo = [1.0 + (i % 3) for i in 1:n]
df.dose2 = 2 .* df.dose
df.cnt2 = [df.count[i] * (1 + (i * 7) % 5) for i in 1:n]

r9(x) = round.(x; sigdigits = 9)
function show_model(name, m)
    println(name)
    println("  names ", coefnames(m))
    println("  coef  ", r9(coef(m)))
    println("  se    ", r9(stderror(m)))
    println("  dev   ", r9(deviance(m)), " null ", r9(nulldeviance(m)), " ll ", r9(loglikelihood(m)), " ll0 ", r9(nullloglikelihood(m)))
    println("  dof   ", dof(m), " ", dof_residual(m), " nobs ", nobs(m), " aic ", r9(aic(m)), " aicc ", r9(aicc(m)), " bic ", r9(bic(m)))
end

# --- families and links
g = glm(@formula(y ~ dose + age + group), df, Binomial(), LogitLink())
show_model("logit", g)
show_model("probit", glm(@formula(y ~ dose + age), df, Binomial(), ProbitLink()))
show_model("cloglog", glm(@formula(y ~ dose + age), df, Binomial(), CloglogLink()))
show_model("cauchit", glm(@formula(y ~ dose + age), df, Bernoulli(), CauchitLink()))
show_model("gamma-inverse", glm(@formula(pos ~ dose + age), df, Gamma()))
show_model("gamma-log", glm(@formula(pos ~ dose + age), df, Gamma(), LogLink()))
show_model("invgauss", glm(@formula(pos ~ dose + age), df, InverseGaussian()))
show_model("normal-log", glm(@formula(weight ~ dose + age), df, Normal(), LogLink()))
show_model("normal-identity", glm(@formula(weight ~ dose + age), df, Normal()))
p = glm(@formula(count ~ dose), df, Poisson())
show_model("poisson", p)
show_model("poisson-sqrt", glm(@formula(count ~ dose), df, Poisson(), SqrtLink()))
show_model("poisson-identity", glm(@formula(count ~ dose), df, Poisson(), IdentityLink()))
show_model("negbin-fixed", glm(@formula(cnt2 ~ dose + group), df, NegativeBinomial(2.0), LogLink()))
show_model("negbin-canonical", glm(@formula(cnt2 ~ dose), df, NegativeBinomial(2.0)))
nb = negbin(@formula(cnt2 ~ dose + group), df, LogLink())
show_model("negbin-estimated", nb)

# --- weights, offsets, collinear columns
show_model("binomial-weights", glm(@formula(prop ~ dose + age), df, Binomial(); wts = Float64.(df.trials)))
show_model("poisson-offset", glm(@formula(count ~ dose), df, Poisson(); offset = log.(df.expo)))
show_model("poisson-offset-wts", glm(@formula(count ~ dose + group), df, Poisson(); offset = log.(df.expo), wts = df.expo))
show_model("lm-weights", lm(@formula(weight ~ age + dose), df; wts = df.expo))
show_model("lm-collinear", lm(@formula(weight ~ dose + age + dose2), df))
show_model("glm-collinear", glm(@formula(count ~ dose + dose2 + age), df, Poisson()))

# --- categorical coding (StatsModels' full-rank rules), interactions, function terms
show_model("no-intercept-group", lm(@formula(weight ~ 0 + group + dose), df))
show_model("group-interaction", lm(@formula(weight ~ dose + dose & group), df))
show_model("group-star", lm(@formula(weight ~ dose * group), df))
show_model("log-lhs", lm(@formula(log(weight) ~ age + abs(dose - 1) + dose ^ 2), df))
show_model("triple", lm(@formula(weight ~ dose * age * id), df))
println(formula(lm(@formula(log(weight) ~ age + abs(dose - 1) + dose ^ 2 + log(age) & group), df)))

# --- accessors and prediction
new = DataFrame(dose = [0.5, 1.5, 2.0], age = [30, 40, 50], group = ["c", "a", "b"])
println(r9(predict(g, new)))
println(r9(dispersion(glm(@formula(pos ~ dose + age), df, Gamma()))), " ", r9(dispersion(g)))
println(r9(predict(lm(@formula(weight ~ dose + group), df), new)))
pp = glm(@formula(count ~ dose), df, Poisson(); offset = log.(df.expo))
println(r9(predict(pp, DataFrame(dose = [1.0, 2.0]); offset = [0.0, log(2.0)])))
println(r9(vcov(lm(@formula(weight ~ dose + age + dose2), df))))
println(r9(confint(p)))
pr = predict(g, new; interval = :confidence)
println(r9(pr.prediction), " ", r9(pr.lower), " ", r9(pr.upper))
println(r9(residuals(g)[1:4]), " ", r9(residuals(g; type = :pearson)[1:4]), " ", r9(residuals(g; type = :response)[1:4]))
println(r9(r2(g)), " ", r9(r2(g, :Nagelkerke)), " ", r9(fitted(p)[1:3]))
println(canonicallink(Poisson()), " ", canonicallink(Gamma()), " ", canonicallink(NegativeBinomial(3.0)))
println(r9(glm(hcat(ones(n), df.dose), Float64.(df.count), Poisson()) |> coef))

# --- display: header, coefficient table with a forest plot, deviance and information criteria
display(g)
println()
display(p)
println()
display(nb)
println()
display(lm(@formula(weight ~ dose + age + dose2), df))
println()
display(glm(@formula(pos ~ dose + age), df, Gamma(), LogLink()))
println()
