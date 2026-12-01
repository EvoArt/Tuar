# Compare two bench results CSVs (e.g. before and after a change):
#     julia bench/compare.jl bench/results/<old>.csv bench/results/<new>.csv
# Compares Tuar/Julia kernel ratios (robust to the two runs landing on different nodes) and flags
# changes beyond 10%. Absolute Tuar kernel times are shown too.
using Statistics
function load(path)
    lines = readlines(path)
    hdr = split(lines[1], ',')
    rows = [split(l, ',') for l in lines[2:end]]
    c(name) = findfirst(==(name), hdr)
    function med(b, l, name)
        k = c(name)
        k === nothing && return NaN
        v = filter(!isnothing, [tryparse(Float64, r[k]) for r in rows if r[1] == b && r[2] == l])
        isempty(v) ? NaN : median(v)
    end
    benches = unique(r[1] for r in rows if r[1] != "startup")
    Dict(b => (j = med(b, "j", "kernel_s"), t0 = med(b, "j_t0", "kernel_s"), jl = med(b, "julia", "kernel_s"), first = med(b, "j", "first_s")) for b in benches)
end
old, new = load(ARGS[1]), load(ARGS[2])
f(x) = isnan(x) ? lpad("-", 9) : lpad(string(round(x; sigdigits = 3)), 9)
println(rpad("bench", 18), lpad("old Tuar/Jl", 9), lpad("new Tuar/Jl", 9), lpad("change", 9), lpad("old Tuar s", 9), lpad("new Tuar s", 9), lpad("old T0 s", 9), lpad("new T0 s", 9), "  flag")
for b in sort(collect(union(keys(old), keys(new))))
    o = get(old, b, (j = NaN, t0 = NaN, jl = NaN, first = NaN))
    n = get(new, b, (j = NaN, t0 = NaN, jl = NaN, first = NaN))
    ro, rn = o.j / o.jl, n.j / n.jl
    ch = rn / ro
    flag = isnan(ch) ? "" : ch > 1.1 ? "SLOWER" : ch < 1 / 1.1 ? "faster" : ""
    println(rpad(b, 18), f(ro), f(rn), f(ch), f(o.j), f(n.j), f(o.t0), f(n.t0), "  ", flag)
end
