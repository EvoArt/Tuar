# Basic file I/O: tempname, write, read, readlines, isfile, rm
p = tempname()
println(isfile(p), " ", startswith(p, tempdir()), " ", tempname() != p)
n = write(p, "first line\nsecond, with ünïcode\n\nlast")
println(n, " ", isfile(p))
s = read(p, String)
println(length(s), " ", ncodeunits(s), " ", repr(s))
println(readlines(p))
println(rm(p) === nothing, " ", isfile(p))
