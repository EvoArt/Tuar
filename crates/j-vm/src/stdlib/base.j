# Small Base functions, loaded when used.

# `missing` is `nothing` until J has a real `missing` value
ismissing(x) = x === nothing

function something(args...)
    for x in args
        x === nothing || return x
    end
    throw(ArgumentError("No value arguments present"))
end

# J runs on one thread (`Threads.@threads` is a plain loop)
nthreads() = 1
threadid() = 1

showerror(io::IO, e) = print(io, _error_text(e))
