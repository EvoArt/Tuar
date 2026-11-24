# Parse every case in tests/syntax/cases.jl with Julia and write the expected S-expressions.
#
#     julia --startup-file=no tools/syntax/gen_expected.jl
#
# Output format (tests/syntax/expected.txt): one line per case, `<name>\t<sexpr>`.
include("sexpr.jl")

root = normpath(joinpath(@__DIR__, "..", ".."))
cases = read_cases(joinpath(root, "tests", "syntax", "cases.jl"))
open(joinpath(root, "tests", "syntax", "expected.txt"), "w") do io
    for (name, src) in cases
        println(io, name, '\t', julia_sexpr(src))
    end
end
println("wrote ", length(cases), " expected parses (Julia ", VERSION, ")")
