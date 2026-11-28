"""
    JCall

Call J from Julia. J runs in this process (the `jembed` library); values are converted both
ways (numbers, strings, symbols, arrays, tuples, named tuples, data frames), everything else is
passed by reference as a [`JObject`](@ref) (J side) or a Julia object handle (Julia side, e.g.
a Julia function passed to J and called from J code).

```julia
using JCall
J.mean([1.0, 2.0, 4.0])          # 2.3333333333333335
jeval("x = 1:10; sum(x .^ 2)")   # 385
fit = j"lm(@formula(y ~ x), (x = [1.0, 2, 3, 4], y = [2.1, 3.9, 6.2, 7.8]))"
fit.coef                         # converted to a Vector{Float64}
jassign(:f, x -> 2x)             # a Julia function, callable from J
jeval("f(21)")                   # 42
```
"""
module JCall

using Libdl

include("bridge.jl")
using .JCallBridge: JObject, JError, request, encode, encode_args, wstr, w8, OP_EVAL, OP_CALL, OP_ASSIGN, OP_GETPROP,
    F_HANDLE, F_DISPLAY

export J, JObject, JError, jeval, jcall, jassign, jget, jinclude, jconvert, jsetup, @j_str

const JEMBED_REQUEST = Cint(0)
const JEMBED_REPLY = Cint(1)
const JEMBED_TIMEOUT = Cint(0)
const JEMBED_DONE = Cint(1)
const JEMBED_OUTPUT = Cint(2)
const JEMBED_CALLBACK = Cint(3)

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

libname() = Sys.iswindows() ? "jembed.dll" : Sys.isapple() ? "libjembed.dylib" : "libjembed.so"

"""
Where to find the J library, in order: `ENV["JCALL_LIB"]` (the library file); the directory of
the `j` executable on the `PATH` (the build it tracks, for a development install); a J checkout
this package sits in (`../../target/release`).
"""
function find_lib()
    p = get(ENV, "JCALL_LIB", "")
    isempty(p) || return p
    cands = String[]
    j = Sys.which(Sys.iswindows() ? "j.exe" : "j")
    if j !== nothing
        j = realpath(j)
        src = joinpath(dirname(j), "j.source")
        if isfile(src)
            push!(cands, joinpath(dirname(strip(read(src, String), ['﻿', ' ', '\n', '\r'])), libname()))
        end
        push!(cands, joinpath(dirname(j), libname()))
    end
    push!(cands, normpath(joinpath(@__DIR__, "..", "..", "..", "target", "release", libname())))
    for c in cands
        isfile(c) && return c
    end
    error("cannot find the J library ($(libname())); build J (`cargo build --release`) or set ENV[\"JCALL_LIB\"]. Looked in:\n  " * join(cands, "\n  "))
end

# Windows locks a loaded DLL: load a copy, so `cargo build` can still replace the build.
function shadow_copy(path::String)
    Sys.iswindows() || return path
    st = stat(path)
    dir = joinpath(tempdir(), "jcall")
    mkpath(dir)
    dst = joinpath(dir, "jembed-$(round(Int, st.mtime))-$(st.size).dll")
    isfile(dst) || cp(path, dst; force = true)
    return dst
end

"""
    jsetup(; lib = nothing, color = get(stdout, :color, false))

Start J (done automatically on first use). `lib`: path of the J library (see `find_lib`).
"""
function jsetup(; lib::Union{Nothing,AbstractString} = nothing, color::Bool = get(stdout, :color, false), width::Integer = displaysize(stdout)[2])
    LIB[] === nothing || return LIB[]
    path = lib === nothing ? find_lib() : String(lib)
    h = Libdl.dlopen(shadow_copy(path))
    sym(n) = Libdl.dlsym(h, n)
    err = Ref{Ptr{UInt8}}(C_NULL)
    opts = "host=julia;color=$(color ? 1 : 0);width=$width"
    rc = ccall(sym(:jembed_init), Cint, (Cstring, Ref{Ptr{UInt8}}), opts, err)
    if rc != 0
        msg = err[] == C_NULL ? "unknown error" : unsafe_string(err[])
        err[] == C_NULL || ccall(sym(:jembed_free_str), Cvoid, (Ptr{UInt8},), err[])
        error("J failed to start: $msg")
    end
    v = ccall(sym(:jembed_wire_version), UInt32, ())
    v == JCallBridge.WIRE_VERSION || error("J library $path speaks wire format $v, JCall.jl speaks $(JCallBridge.WIRE_VERSION); update one of them")
    LIB[] = Lib(h, path, sym(:jembed_send), sym(:jembed_recv), sym(:jembed_free), sym(:jembed_interrupt))
    JCallBridge.PEER[] = host_request
    return LIB[]
end

ensure() = LIB[] === nothing ? jsetup() : LIB[]

# Send a request to J and run the event loop until its reply: print J's output, serve J's
# callbacks (J calling Julia). Waits in short slices so Julia's GC and Ctrl-C keep working.
function host_request(msg::Vector{UInt8})::Vector{UInt8}
    lib = ensure()
    lock(LOCK) do
        ccall(lib.send, Cint, (Ptr{UInt8}, Csize_t, Cint), msg, length(msg), JEMBED_REQUEST)
        buf = Ref{Ptr{UInt8}}(C_NULL)
        len = Ref{Csize_t}(0)
        interrupted = false
        while true
            kind = ccall(lib.recv, Cint, (Cint, Ref{Ptr{UInt8}}, Ref{Csize_t}), 5, buf, len)
            if kind == JEMBED_TIMEOUT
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
            kind < 0 && error("J stopped responding")
            data = copy(unsafe_wrap(Vector{UInt8}, buf[], len[]))
            ccall(lib.free, Cvoid, (Ptr{UInt8}, Csize_t), buf[], len[])
            if kind == JEMBED_DONE
                interrupted && throw(InterruptException())
                return data
            elseif kind == JEMBED_OUTPUT
                write(stdout, data)
            elseif kind == JEMBED_CALLBACK
                reply = JCallBridge.handle_request(data)
                ccall(lib.send, Cint, (Ptr{UInt8}, Csize_t, Cint), reply, length(reply), JEMBED_REPLY)
            end
        end
    end
end

function eval_flags(code::AbstractString, flags::UInt8)
    ensure()
    request(io -> wstr(io, code), OP_EVAL, flags)
end

"""
    jeval(code; handle = false)

Run J code; returns the value of the last expression, converted to Julia (with `handle =
true`, or when it has no Julia counterpart, as a [`JObject`](@ref)).
"""
jeval(code::AbstractString; handle::Bool = false) = eval_flags(code, handle ? F_HANDLE : 0x00)

"""
    jcall(f, args...; kw...)

Call J function `f` (a name such as `:mean` or `"Statistics.mean"`, or a `JObject`).
"""
function jcall(f::Union{AbstractString,Symbol,JObject}, args...; kw...)
    ensure()
    request(OP_CALL) do io
        f isa JObject ? encode(io, f) : encode(io, String(f))
        encode_args(io, args, kw)
    end
end

"""
    jassign(name, value)

Set J global `name` to `value` (converted; a Julia function stays a Julia function, callable
from J).
"""
function jassign(name::Union{AbstractString,Symbol}, value)
    ensure()
    request(io -> (wstr(io, String(name)); encode(io, value)), OP_ASSIGN)
    return nothing
end

"""
    jget(name)

The value of J global (or function) `name`.
"""
function jget(name::Union{AbstractString,Symbol})
    s = String(name)
    Base.isidentifier(s) || all(c -> isletter(c) || isdigit(c) || c in "_.!", s) || throw(ArgumentError("`$s` is not a J name"))
    jeval(s)
end

"""
    jinclude(path)

Run a J source file.
"""
jinclude(path::AbstractString) = jeval(read(path, String))

"""
    jconvert(x::JObject)

A J struct as a `NamedTuple` of its (converted) properties; anything else unchanged.
"""
function jconvert(x::JObject)
    ks = propertynames(x)
    NamedTuple{Tuple(ks)}(Tuple(getproperty(x, k) for k in ks))
end
jconvert(x) = x

"""
    J

J's global namespace: `J.mean(x)`, `J.pi`, `J.lm(...)`.
"""
struct JNamespace end
const J = JNamespace()
Base.getproperty(::JNamespace, s::Symbol) = jget(s)
Base.show(io::IO, ::JNamespace) = print(io, "J")

"""
    j"code"

J code, evaluated in J: `j"mean([1, 2, 3])"`. `\$x` and `\$(expr)` interpolate Julia values.
"""
macro j_str(s)
    code, exprs = interpolations(s)
    isempty(exprs) && return :(jeval($code))
    names = ["_jcall_$i" for i in eachindex(exprs)]
    assigns = [:(jassign($(names[i]), $(esc(exprs[i])))) for i in eachindex(exprs)]
    return quote
        $(assigns...)
        jeval($code)
    end
end

# `$name` / `$(expr)` in a j"..." string -> (code with `_jcall_i` placeholders, exprs)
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

# Precompile the bridge: JCall.jl's own calls, and J calling Julia (J uses this copy of the
# bridge when JCall is installed).
let
    for x in (1, 2.0, "s", :s, 'c', true, nothing, missing, [1.0, 2.0], [1, 2], [true], ["a"], [1.0 2.0; 3.0 4.0],
              (1, "a"), (a = 1, b = 2.0), 1:3, 1:2:5, Any[1, "a"], Union{Missing,Float64}[1.0, missing], Int32[1], Float32[1])
        io = IOBuffer()
        JCallBridge.encode(io, x)
        JCallBridge.decode(JCallBridge.Reader(take!(io)))
    end
    precompile(JCallBridge.handle_request, (Vector{UInt8},))
    precompile(JCallBridge.c_request, (Ptr{UInt8}, Csize_t, Ptr{Csize_t}))
    precompile(JCallBridge.c_peer, (Vector{UInt8},))
    precompile(JCallBridge.show_text, (Any, Bool))
    precompile(host_request, (Vector{UInt8},))
    precompile(jeval, (String,))
    precompile(Base.include_string, (Module, String, String))
end

end # module JCall
