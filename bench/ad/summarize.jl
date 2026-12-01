# Summarise a gradient-benchmark CSV (bench/ad/cluster.sbatch): per workload, the median warm
# gradient time of each backend, gradient/primal and gradient/hand-written-score ratios, Tuar's
# time relative to the faster of Enzyme and Mooncake, and the first-gradient latency.
#     julia bench/ad/summarize.jl bench/results/<rev>-ad-<job>.csv
using Printf
rows = [split(l, ',') for l in readlines(ARGS[1])[2:end]]
med(v) = (s = sort(v); n = length(s); n == 0 ? NaN : isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)
get(b, w, n, p, m) = med([parse(Float64, r[6]) for r in rows if r[1] == b && r[2] == w && r[3] == n && r[4] == p && r[5] == m])
keys_ = unique([(r[2], r[3], r[4]) for r in rows])
backends = ["j", "enzyme", "mooncake", "forwarddiff"]
@printf("%-9s %6s %4s | %-31s | %-27s | %-14s | %s\n", "workload", "n", "p", "grad µs (j enz moon fd)", "grad/primal (j enz moon)", "j/best(e,m)", "first grad s (j enz moon)")
for (w, n, p) in keys_
    g = [get(b, w, n, p, "grad") * 1e6 for b in backends]
    pr = [get(b, w, n, p, "primal") * 1e6 for b in backends]
    f = [get(b, w, n, p, "first") for b in backends]
    best = minimum(filter(!isnan, g[2:3]); init = Inf)
    @printf("%-9s %6s %4s | %7.1f %7.1f %7.1f %7.1f | %8.2f %8.2f %8.2f | %14.2f | %.3f %.2f %.2f\n", w, n, p, g..., g[1] / pr[1], g[2] / pr[2], g[3] / pr[3], g[1] / best, f[1], f[2], f[3])
end
if any(r -> r[1] == "j_a", rows)
    # A/B run (tools/cluster/run_ad_ab.sh): Tuar at revision A (`j_a`) against revision B (`tuar`)
    println("\nJ at revision A (j_a) -> revision B (j), same job and node:")
    @printf("%-9s %6s %4s | %-29s | %-29s | %s\n", "workload", "n", "p", "primal µs (A  B  B/A)", "grad µs (A  B  B/A)", "j/best(e,m) A -> B")
    for (w, n, p) in keys_
        pa, pb = get("j_a", w, n, p, "primal") * 1e6, get("j", w, n, p, "primal") * 1e6
        ga, gb = get("j_a", w, n, p, "grad") * 1e6, get("j", w, n, p, "grad") * 1e6
        best = minimum(filter(!isnan, [get(b, w, n, p, "grad") * 1e6 for b in ("enzyme", "mooncake")]); init = Inf)
        @printf("%-9s %6s %4s | %8.1f %8.1f %6.2f   | %8.1f %8.1f %6.2f   | %.2f -> %.2f\n", w, n, p, pa, pb, pb / pa, ga, gb, gb / ga, ga / best, gb / best)
    end
end
mism = [r for r in rows if r[5] == "mismatch"]
isempty(mism) || println("gradient differs from the hand-written score: ", unique([(r[1], r[2], r[3], r[4]) for r in mism]))
