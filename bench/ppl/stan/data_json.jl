# Write the benchmark data (models.jl) as JSON for CmdStan: julia data_json.jl <out dir>
include(joinpath(@__DIR__, "..", "models.jl"))
out = ARGS[1]
js(v::AbstractVector) = "[" * join(string.(v), ",") * "]"
function write_json(file, pairs)
    open(joinpath(out, file), "w") do io
        println(io, "{", join(["\"$k\": " * (v isa AbstractVector ? js(v) : string(v)) for (k, v) in pairs], ", "), "}")
    end
end
cafe, afternoon, wait = cafe_data()
write_json("cafes.json", [("N", length(cafe)), ("C", maximum(cafe)), ("cafe", cafe), ("afternoon", afternoon), ("wait", wait)])
actor, block, treatment, pulled = chimp_data()
write_json("chimps.json", [("N", length(actor)), ("actor", actor), ("block", block), ("treatment", treatment), ("pulled", pulled)])
g, x, y = glmm_data()
write_json("glmm.json", [("N", length(g)), ("G", maximum(g)), ("g", g), ("x", x), ("y", y)])
