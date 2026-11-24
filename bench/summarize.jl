# Summarise a bench results CSV: median per (bench, lang), and J/Julia ratios.
#     julia bench/summarize.jl bench/results/<file>.csv
using Statistics
rows = [split(l, ',') for l in readlines(ARGS[1])[2:end]]
benches = unique(r[1] for r in rows)
med(b, l, col) = (v = [tryparse(Float64, r[col]) for r in rows if r[1] == b && r[2] == l]; v = filter(!isnothing, v); isempty(v) ? NaN : median(v))
res(b, l) = first([r[6] for r in rows if r[1] == b && r[2] == l])
println(rpad("bench", 18), lpad("J cold", 9), lpad("Jl cold", 9), lpad("ratio", 8), "   ", lpad("J kern", 9), lpad("Jl kern", 9), lpad("ratio", 9), "   result match")
for b in benches
    jc, lc = med(b, "j", 4), med(b, "julia", 4)
    jk, lk = med(b, "j", 5), med(b, "julia", 5)
    rj, rl = res(b, "j"), res(b, "julia")
    m = rj == rl ? "exact" : (tryparse(Float64, rj) !== nothing && tryparse(Float64, rl) !== nothing && isapprox(parse(Float64, rj), parse(Float64, rl); rtol = 1e-9)) ? "≈" : "DIFF $rj vs $rl"
    f(x) = isnan(x) ? lpad("-", 9) : lpad(string(round(x; sigdigits = 3)), 9)
    println(rpad(b, 18), f(jc), f(lc), lpad(string(round(jc / lc; sigdigits = 2)), 8), "   ", f(jk), f(lk), lpad(isnan(jk) ? "-" : string(round(jk / lk; sigdigits = 2)), 9), "   ", b == "startup" ? "" : m)
end
