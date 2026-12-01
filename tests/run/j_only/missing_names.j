# `missing` is `nothing` until J has a real missing value.
println(ismissing(missing), " ", ismissing(1), " ", ismissing([missing, 2][1]))
