# Build a syntax-coverage corpus from real Julia code and score Tuar's parser against it.
#
#     julia --startup-file=no tools/syntax/corpus.jl ~/.julia/dev/SomePkg/src [more dirs...]
#
# Every top-level statement of every .jl file becomes one case. Writes
# tests/syntax/corpus/{cases.jl,expected.txt} (untracked), then runs
# `tuar parse-check` on them if a Tuar binary is found, printing the % parsed identically.
include("sexpr.jl")

root = normpath(joinpath(@__DIR__, "..", ".."))
dirs = isempty(ARGS) ? [joinpath(homedir(), ".julia", "dev")] : ARGS
outdir = joinpath(root, "tests", "syntax", "corpus")
mkpath(outdir)

files = String[]
for d in dirs
    for (dir, _, fs) in walkdir(expanduser(d)), f in fs
        endswith(f, ".jl") && push!(files, joinpath(dir, f))
    end
end

ncase = 0
open(joinpath(outdir, "cases.jl"), "w") do cio
    open(joinpath(outdir, "expected.txt"), "w") do eio
        for file in files
            src = try read(file, String) catch; continue end
            pos = 1
            while pos <= ncodeunits(src)
                # parse one top-level statement, recover its source text
                ex, next = try
                    Meta.parse(src, pos; raise = false)
                catch
                    break
                end
                next <= pos && break
                text = strip(src[pos:prevind(src, next)])
                pos = next
                (ex === nothing || isempty(text)) && continue
                ex isa Expr && ex.head in (:error, :incomplete) && break
                # skip statements whose text contains our separator
                occursin("#---", text) && continue
                global ncase += 1
                println(cio, text)
                println(cio, "#---")
                println(eio, "case", ncase, '\t', julia_sexpr(text))
            end
        end
    end
end
println(ncase, " top-level statements from ", length(files), " files → ", outdir)

exe = joinpath(root, "target", "release", Sys.iswindows() ? "tuar.exe" : "tuar")
if isfile(exe)
    run(ignorestatus(`$exe parse-check $(joinpath(outdir, "cases.jl")) $(joinpath(outdir, "expected.txt")) --summary`))
else
    println("build Tuar (cargo build --release) and run:\n  tuar parse-check tests/syntax/corpus/cases.jl tests/syntax/corpus/expected.txt --summary")
end
