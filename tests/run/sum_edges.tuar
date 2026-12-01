# Signed zeros and empty collections in sum.
println(sum([-0.0]), " ", sum([-0.0, -0.0]), " ", sum(fill(-0.0, 7)), " ", sum(fill(-0.0, 2000)), " ", sum([-0.0, 0.0]))
println(sum(Float64[]), " ", sum(Int[]))
println(sum(abs2, Float64[]), " ", sum(abs2, Int[]), " ", sum(identity, Float64[]), " ", sum(abs, Float64[]))
println(sum(x -> -x, [0.0]), " ", sum(sqrt, [4.0, 9.0]), " ", sum(sqrt, [-0.0]))
println(sum(sqrt, Float64[]; init = 0.0))
function tryit(f)
    try
        f()
    catch e
        println(typeof(e), ": ", e.msg)
    end
end
tryit(() -> sum(sqrt, Float64[]))
tryit(() -> sum(x -> x + 1, Float64[]))
# compiled
sq(v) = sum(sqrt, v)
s2(v) = sum(abs2, v)
tot(v) = sum(v)
bc(v, w) = sum(v .* w)
ap(f, v) = sum(f, v)
for k in 1:200
    sq([1.0, 4.0]); s2([1.0]); tot([1.0]); bc([1.0], [2.0]); ap(sqrt, [1.0])
end
println(sq([1.0, 4.0]), " ", s2(Float64[]), " ", tot([-0.0]), " ", tot(Float64[]), " ", bc([-0.0], [1.0]), " ", bc(Float64[], Float64[]), " ", ap(sqrt, [4.0]))
tryit(() -> sq(Float64[]))
tryit(() -> ap(sqrt, Float64[]))
