"""
    TuarCall

Call Tuar from Julia. Tuar runs in this process (the `tuarembed` library); values are converted both
ways (numbers, strings, symbols, arrays, tuples, named tuples, data frames), everything else is
passed by reference as a [`TuarObject`](@ref) (Tuar side) or a Julia object handle (Julia side, e.g.
a Julia function passed to Tuar and called from Tuar code).

```julia
using TuarCall
Tuar.mean([1.0, 2.0, 4.0])          # 2.3333333333333335
tuareval("x = 1:10; sum(x .^ 2)")   # 385
fit = tuar"lm(@formula(y ~ x), (x = [1.0, 2, 3, 4], y = [2.1, 3.9, 6.2, 7.8]))"
fit.coef                         # converted to a Vector{Float64}
tuarassign(:f, x -> 2x)             # a Julia function, callable from Tuar
tuareval("f(21)")                   # 42
```
"""
module TuarCall

using Libdl

include("bridge.jl")
using .TuarCallBridge: TuarObject, TuarError, request, encode, encode_args, wstr, w8, OP_EVAL, OP_CALL, OP_ASSIGN, OP_GETPROP,
    F_HANDLE, F_DISPLAY

export Tuar, TuarObject, TuarError, tuareval, tuarcall, tuarassign, tuarget, tuarinclude, tuarconvert, tuarsetup, @tuar_str

const TUAREMBED_REQUEST = Cint(0)
const TUAREMBED_REPLY = Cint(1)
const TUAREMBED_TIMEOUT = Cint(0)
const TUAREMBED_DONE = Cint(1)
const TUAREMBED_OUTPUT = Cint(2)
const TUAREMBED_CALLBACK = Cint(3)

mutable struct Lib
    handle::Ptr{Cvoid}
    path::String
    send::Ptr{Cvoid}
    recv::Ptr{Cvoid}
    free::Ptr{Cvoid}
    interrupt::Ptr{Cvoid}
end

const LIB = Ref{Union{Nothing,Lib}}(nothing)
const LOCK = ReentrantLock()

libname() = Sys.iswindows() ? "tuarembed.dll" : Sys.isapple() ? "libtuarembed.dylib" : "libtuarembed.so"

"""
Where to find the Tuar library, in order: `ENV["TUARCALL_LIB"]` (the library file); the directory of
the `tuar` executable on the `PATH` (the build it tracks, for a development install); a Tuar checkout
this package sits in (`../../target/release`).
"""
function find_lib()
    p = get(ENV, "TUARCALL_LIB", "")
    isempty(p) || return p
    cands = String[]
    j = Sys.which(Sys.iswindows() ? "tuar.exe" : "tuar")
    if j !== nothing
        j = realpath(j)
        src = joinpath(dirname(j), "tuar.source")
        if isfile(src)
            push!(cands, joinpath(dirname(strip(read(src, String), ['﻿', ' ', '\n', '\r'])), libname()))
        end
        push!(cands, joinpath(dirname(j), libname()))
    end
    push!(cands, normpath(joinpath(@__DIR__, "..", "..", "..", "target", "release", libname())))
    for c in cands
        isfile(c) && return c
    end
    error("cannot find the Tuar library ($(libname())); build Tuar (`cargo build --release`) or set ENV[\"TUARCALL_LIB\"]. Looked in:\n  " * join(cands, "\n  "))
end

# Windows locks a loaded DLL: load a copy, so `cargo build` can still replace the build.
function shadow_copy(path::String)
    Sys.iswindows() || return path
    st = stat(path)
    dir = joinpath(tempdir(), "jcall")
    mkpath(dir)
    dst = joinpath(dir, "tuarembed-$(round(Int, st.mtime))-$(st.size).dll")
    isfile(dst) || cp(path, dst; force = true)
    return dst
end

"""
    tuarsetup(; lib = nothing, color = get(stdout, :color, false))

Start Tuar (done automatically on first use). `lib`: path of the Tuar library (see `find_lib`).
"""
function tuarsetup(; lib::Union{Nothing,AbstractString} = nothing, color::Bool = get(stdout, :color, false), width::Integer = displaysize(stdout)[2])
    LIB[] === nothing || return LIB[]
    path = lib === nothing ? find_lib() : String(lib)
    h = Libdl.dlopen(shadow_copy(path))
    sym(n) = Libdl.dlsym(h, n)
    err = Ref{Ptr{UInt8}}(C_NULL)
    opts = "host=julia;color=$(color ? 1 : 0);width=$width"
    rc = ccall(sym(:tuarembed_init), Cint, (Cstring, Ref{Ptr{UInt8}}), opts, err)
    if rc != 0
        msg = err[] == C_NULL ? "unknown error" : unsafe_string(err[])
        err[] == C_NULL || ccall(sym(:tuarembed_free_str), Cvoid, (Ptr{UInt8},), err[])
        error("Tuar failed to start: $msg")
    end
    v = ccall(sym(:tuarembed_wire_version), UInt32, ())
    v == TuarCallBridge.WIRE_VERSION || error("Tuar library $path speaks wire format $v, TuarCall.jl speaks $(TuarCallBridge.WIRE_VERSION); update one of them")
    LIB[] = Lib(h, path, sym(:tuarembed_send), sym(:tuarembed_recv), sym(:tuarembed_free), sym(:tuarembed_interrupt))
    TuarCallBridge.PEER[] = host_request
    return LIB[]
end

ensure() = LIB[] === nothing ? tuarsetup() : LIB[]

# Send a request to Tuar and run the event loop until its reply: print Tuar's output, serve Tuar's
# callbacks (Tuar calling Julia). Waits in short slices so Julia's GC and Ctrl-C keep working.
function host_request(msg::Vector{UInt8})::Vector{UInt8}
    lib = ensure()
    lock(LOCK) do
        ccall(lib.send, Cint, (Ptr{UInt8}, Csize_t, Cint), msg, length(msg), TUAREMBED_REQUEST)
        buf = Ref{Ptr{UInt8}}(C_NULL)
        len = Ref{Csize_t}(0)
        interrupted = false
        while true
            kind = ccall(lib.recv, Cint, (Cint, Ref{Ptr{UInt8}}, Ref{Csize_t}), 5, buf, len)
            if kind == TUAREMBED_TIMEOUT
                try
                    GC.safepoint()
                    yield()
                catch e
                    e isa InterruptException || rethrow()
                    ccall(lib.interrupt, Cvoid, ())
                    interrupted = true
                end
                continue
            end
            kind < 0 && error("Tuar stopped responding")
            data = copy(unsafe_wrap(Vector{UInt8}, buf[], len[]))
            ccall(lib.free, Cvoid, (Ptr{UInt8}, Csize_t), buf[], len[])
            if kind == TUAREMBED_DONE
                interrupted && throw(InterruptException())
                return data
            elseif kind == TUAREMBED_OUTPUT
                write(stdout, data)
            elseif kind == TUAREMBED_CALLBACK
                reply = TuarCallBridge.handle_request(data)
                ccall(lib.send, Cint, (Ptr{UInt8}, Csize_t, Cint), reply, length(reply), TUAREMBED_REPLY)
            end
        end
    end
end

function eval_flags(code::AbstractString, flags::UInt8)
    ensure()
    request(io -> wstr(io, code), OP_EVAL, flags)
end

"""
    tuareval(code; handle = false)

Run Tuar code; returns the value of the last expression, converted to Julia (with `handle =
true`, or when it has no Julia counterpart, as a [`TuarObject`](@ref)).
"""
tuareval(code::AbstractString; handle::Bool = false) = eval_flags(code, handle ? F_HANDLE : 0x00)

"""
    tuarcall(f, args...; kw...)

Call Tuar function `f` (a name such as `:mean` or `"Statistics.mean"`, or a `TuarObject`).
"""
function tuarcall(f::Union{AbstractString,Symbol,TuarObject}, args...; kw...)
    ensure()
    request(OP_CALL) do io
        f isa TuarObject ? encode(io, f) : encode(io, String(f))
        encode_args(io, args, kw)
    end
end

"""
    tuarassign(name, value)

Set Tuar global `name` to `value` (converted; a Julia function stays a Julia function, callable
from Tuar).
"""
function tuarassign(name::Union{AbstractString,Symbol}, value)
    ensure()
    request(io -> (wstr(io, String(name)); encode(io, value)), OP_ASSIGN)
    return nothing
end

"""
    tuarget(name)

The value of Tuar global (or function) `name`.
"""
function tuarget(name::Union{AbstractString,Symbol})
    s = String(name)
    Base.isidentifier(s) || all(c -> isletter(c) || isdigit(c) || c in "_.!", s) || throw(ArgumentError("`$s` is not a Tuar name"))
    tuareval(s)
end

"""
    tuarinclude(path)

Run a Tuar source file.
"""
tuarinclude(path::AbstractString) = tuareval(read(path, String))

"""
    tuarconvert(x::TuarObject)

A Tuar struct as a `NamedTuple` of its (converted) properties; anything else unchanged.
"""
function tuarconvert(x::TuarObject)
    ks = propertynames(x)
    NamedTuple{Tuple(ks)}(Tuple(getproperty(x, k) for k in ks))
end
tuarconvert(x) = x

"""
    Tuar

Tuar's global namespace: `Tuar.mean(x)`, `Tuar.pi`, `Tuar.lm(...)`.
"""
struct TuarNamespace end
const Tuar = TuarNamespace()
Base.getproperty(::TuarNamespace, s::Symbol) = tuarget(s)
Base.show(io::IO, ::TuarNamespace) = print(io, "Tuar")

"""
    tuar"code"

Tuar code, evaluated in Tuar: `tuar"mean([1, 2, 3])"`. `\$x` and `\$(expr)` interpolate Julia values.
"""
macro tuar_str(s)
    code, exprs = interpolations(s)
    isempty(exprs) && return :(tuareval($code))
    names = ["_jcall_$i" for i in eachindex(exprs)]
    assigns = [:(tuarassign($(names[i]), $(esc(exprs[i])))) for i in eachindex(exprs)]
    return quote
        $(assigns...)
        tuareval($code)
    end
end

# `$name` / `$(expr)` in a tuar"..." string -> (code with `_jcall_i` placeholders, exprs)
function interpolations(s::String)
    out = IOBuffer()
    exprs = Any[]
    i = firstindex(s)
    while i <= ncodeunits(s)
        c = s[i]
        if c == '\\' && nextind(s, i) <= ncodeunits(s) && s[nextind(s, i)] == '$'
            print(out, '$')
            i = nextind(s, nextind(s, i))
        elseif c == '$' && nextind(s, i) <= ncodeunits(s)
            j = nextind(s, i)
            if s[j] == '('
                ex, k = Meta.parse(s, j; greedy = false)
                push!(exprs, ex)
                i = k
            else
                k = j
                while k <= ncodeunits(s) && (isletter(s[k]) || isdigit(s[k]) || s[k] == '_' || s[k] == '!')
                    k = nextind(s, k)
                end
                k == j && (print(out, c); i = j; continue)
                push!(exprs, Symbol(s[j:prevind(s, k)]))
                i = k
            end
            print(out, "_jcall_", length(exprs))
        else
            print(out, c)
            i = nextind(s, i)
        end
    end
    return String(take!(out)), exprs
end

# Precompile the bridge: TuarCall.jl's own calls, and Tuar calling Julia (Tuar uses this copy of the
# bridge when TuarCall is installed).
let
    for x in (1, 2.0, "s", :s, 'c', true, nothing, missing, [1.0, 2.0], [1, 2], [true], ["a"], [1.0 2.0; 3.0 4.0],
              (1, "a"), (a = 1, b = 2.0), 1:3, 1:2:5, Any[1, "a"], Union{Missing,Float64}[1.0, missing], Int32[1], Float32[1])
        io = IOBuffer()
        TuarCallBridge.encode(io, x)
        TuarCallBridge.decode(TuarCallBridge.Reader(take!(io)))
    end
    precompile(TuarCallBridge.handle_request, (Vector{UInt8},))
    precompile(TuarCallBridge.c_request, (Ptr{UInt8}, Csize_t, Ptr{Csize_t}))
    precompile(TuarCallBridge.c_peer, (Vector{UInt8},))
    precompile(TuarCallBridge.show_text, (Any, Bool))
    precompile(host_request, (Vector{UInt8},))
    precompile(tuareval, (String,))
    precompile(Base.include_string, (Module, String, String))
end

end # module TuarCall
