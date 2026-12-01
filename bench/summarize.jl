# Summarise a bench results CSV: medians per (bench, lang) and Tuar/Julia ratios.
#     julia bench/summarize.jl bench/results/<file>.csv
# Columns are looked up by header name, so older result files (without j_t0, first_s or
# peak_kb) are summarised too; missing values print as "-".
using Statistics
lines = readlines(ARGS[1])
hdr = split(lines[1], ',')
col(name) = findfirst(==(name), hdr)
rows = [split(l, ',') for l in lines[2:end]]
benches = unique(r[1] for r in rows)
function med(b, l, name)
    c = col(name)
    c === nothing && return NaN
    v = filter(!isnothing, [tryparse(Float64, r[c]) for r in rows if r[1] == b && r[2] == l])
    isempty(v) ? NaN : median(v)
end
res(b, l) = (v = [r[col("result")] for r in rows if r[1] == b && r[2] == l]; isempty(v) ? "" : first(v))
f(x) = isnan(x) ? lpad("-", 9) : lpad(string(round(x; sigdigits = 3)), 9)
ratio(a, b) = isnan(a) || isnan(b) ? lpad("-", 7) : lpad(string(round(a / b; sigdigits = 2)), 7)
function match(b)
    b == "startup" && return ""
    rj, rl = res(b, "j"), res(b, "julia")
    pj, pl = tryparse(Float64, rj), tryparse(Float64, rl)
    rj == rl ? "exact" : (pj !== nothing && pl !== nothing && isapprox(pj, pl; rtol = 1e-9)) ? "≈" : "DIFF $rj vs $rl"
end
println("kernel time (s, median) and ratio to Julia; T0 = Tuar with the JIT off")
println(rpad("bench", 18), lpad("Tuar", 9), lpad("Tuar T0", 9), lpad("Julia", 9), lpad("Tuar/Jl", 7), lpad("T0/Jl", 7), "   result")
for b in benches
    b == "startup" && continue
    jk, tk, lk = med(b, "j", "kernel_s"), med(b, "j_t0", "kernel_s"), med(b, "julia", "kernel_s")
    println(rpad(b, 18), f(jk), f(tk), f(lk), ratio(jk, lk), ratio(tk, lk), "   ", match(b))
end
println()
println("cold process wall time (s), first call of the kernel on a small input (s, incl. compilation), peak memory (MB)")
println(rpad("bench", 18), lpad("Tuar cold", 9), lpad("Jl cold", 9), lpad("Tuar 1st", 9), lpad("Jl 1st", 9), lpad("Tuar MB", 9), lpad("Jl MB", 9))
for b in benches
    mb(l) = med(b, l, "peak_kb") / 1024
    println(rpad(b, 18), f(med(b, "j", "cold_wall_s")), f(med(b, "julia", "cold_wall_s")), f(med(b, "j", "first_s")), f(med(b, "julia", "first_s")), f(mb("j")), f(mb("julia")))
end
