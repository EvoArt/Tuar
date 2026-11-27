# DataFrame and CSV (first cut). Displays follow DataFrames.jl's text/plain layout; differences
# from DataFrames.jl/CSV.jl are pinned here (string columns print as `String`, not `DataStri…`).

df = DataFrame(x = [1, 2, 3], y = [1.5, -2.25, 1.0e10], name = ["a", "bb", "ccc"], k = [true, false, true])
display(df)
println()
println(df)
println(size(df), " ", nrow(df), " ", ncol(df), " ", names(df), " ", propertynames(df))
println(df.x, " ", df[!, :y], " ", df[:, :name], " ", df[2, :name])
display(df[:, [:x, :k]])
println()
display(df[2:3, :])
println()

# adding and replacing columns
df.z = df.x .* 2
df[!, :y] = [0.5, 0.25, 0.125]
display(df)
println()
println(hasproperty(df, :z), " ", hasproperty(df, :w), " ", columnindex(df, :name))
display(first(df, 2))
println()
display(last(df, 1))
println()

# floats align on their decimal points; no rows
display(DataFrame(a = [1.0, 22.5, -333.25, 0.001], b = [10, 200, 3, 4]))
println()
display(DataFrame(a = Int[], b = Float64[]))
println()

# CSV from a buffer, with missing cells
csv = "id,score,group\n1,2.5,a\n2,,b\n3,4.0,\n4,1.5,a\n"
t = CSV.read(IOBuffer(csv), DataFrame)
display(t)
println()
println(size(t), " ", names(t))
# `missing` aligns as an integer part in number columns, left in text columns
display(CSV.read(IOBuffer("a,b,c\n1,,x\n2,3.5,\n,4.0,z\n"), DataFrame))
println()
display(CSV.read(IOBuffer("big,f\n123456789,1.25\n,\n7,-10.5\n"), DataFrame))
println()
println(completecases(t))
display(dropmissing(t))
println()
display(dropmissing(t, :score))
println()

# write and read back
path = tempname() * ".csv"
CSV.write(path, DataFrame(a = [1, 2], b = ["x", "y,z"], c = [0.5, 1.0e-8]))
println(read(path, String))
display(CSV.read(path, DataFrame))
println()
rm(path)
