# Run every tests/run/*.tuar program with Julia and record its stdout as tests/run/*.out.
#
#     julia --startup-file=no tools/run/gen_expected.jl
#
# The programs must be valid Julia *and* valid Tuar. Tuar's standard library is built in, so Julia
# gets a prelude loading the corresponding stdlibs. Programs relying on Tuar-only semantics
# (value semantics, in-out `!` functions) don't belong here; see tests/run/tuar_only/.
# Record with Julia 1.11 (the version Tuar is benchmarked against on the cluster): random streams
# (shuffle!, randn's tail) and `show` of functions differ in 1.10.
VERSION >= v"1.11" || error("record expected output with Julia 1.11 or later (this is $VERSION)")
const PRELUDE = "using Statistics, LinearAlgebra, Printf, Random\n"
root = normpath(joinpath(@__DIR__, "..", ".."))
dir = joinpath(root, "tests", "run")
n = 0
for f in sort(readdir(dir))
    endswith(f, ".tuar") || continue
    src = read(joinpath(dir, f), String)
    tmp = tempname() * ".jl"
    write(tmp, PRELUDE * src)
    errbuf = IOBuffer()
    proc = run(pipeline(ignorestatus(`$(Base.julia_cmd()) --startup-file=no $tmp`); stdout = (outbuf = IOBuffer()), stderr = errbuf))
    out = String(take!(outbuf))
    if !success(proc)
        println("FAILED in Julia: ", f, "
", String(take!(errbuf)))
        rm(tmp)
        continue
    end
    write(joinpath(dir, replace(f, ".tuar" => ".out")), out)
    rm(tmp)
    global n += 1
end
println("recorded Julia output for $n programs")
