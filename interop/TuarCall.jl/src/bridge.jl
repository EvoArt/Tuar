# Julia's half of the Tuar bridge, shared by both directions:
#  - TuarCall.jl (Julia calling Tuar) includes this file;
#  - Tuar calling Julia (`julia_eval` in Tuar) evaluates this file in an embedded Julia
#    (crates/tuar-interop/src/julia.rs) and calls `c_request` through a C function pointer.
# The wire format and the operations are specified in docs/interop.md. Keep this file
# self-contained (no `include`, no package dependencies).
module TuarCallBridge

export TuarObject

# ------------------------------------------------------------------------------ constants

const WIRE_VERSION = 1

const T_NOTHING = 0x00
const T_BOOL = 0x01
const T_INT = 0x02
const T_FLOAT = 0x03
const T_STRING = 0x04
const T_SYMBOL = 0x05
const T_CHAR = 0x06
const T_ARRAY = 0x07
const T_TUPLE = 0x08
const T_NAMEDTUPLE = 0x09
const T_HANDLE = 0x0a
const T_DATAFRAME = 0x0b
const T_RANGE = 0x0c
const T_MISSING = 0x0d

const E_ANY = 0x00
const E_BOOL = 0x01
const E_INT = 0x02
const E_FLOAT = 0x03
const E_STRING = 0x04

const OP_EVAL = 0x01
const OP_CALL = 0x02
const OP_GETPROP = 0x03
const OP_SHOW = 0x04
const OP_RELEASE = 0x05
const OP_ASSIGN = 0x06
const OP_PROPNAMES = 0x07
const F_HANDLE = 0x01
const F_DISPLAY = 0x02

const OK = 0x00
const ERR = 0x01

const RT_J = 0x00
const RT_JULIA = 0x01
const RT_R = 0x02

const H_CALLABLE = 0x01

# ------------------------------------------------------------------- Julia objects held by Tuar

# id => object, with a count of the handles Tuar holds; id 0 is `Main`, never released.
const OBJECTS = Dict{UInt64,Any}()
const COUNTS = Dict{UInt64,Int}()
const IDS = IdDict{Any,UInt64}()
const NEXT_ID = Ref{UInt64}(1)

function register(x)::UInt64
    x === Main && return UInt64(0)
    id = get(IDS, x, UInt64(0))
    if id == 0
        id = NEXT_ID[]
        NEXT_ID[] += 1
        OBJECTS[id] = x
        IDS[x] = id
        COUNTS[id] = 0
    end
    COUNTS[id] += 1
    return id
end

function lookup(id::UInt64)
    id == 0 && return Main
    haskey(OBJECTS, id) || error("Julia object #$id was already released")
    return OBJECTS[id]
end

function release(id::UInt64)
    id == 0 && return
    c = get(COUNTS, id, 0) - 1
    if c <= 0
        x = pop!(OBJECTS, id, nothing)
        delete!(COUNTS, id)
        haskey(IDS, x) && delete!(IDS, x)
    else
        COUNTS[id] = c
    end
    return
end

live_objects() = length(OBJECTS)

# ---------------------------------------------------------------- proxies for Tuar's objects

"""
    TuarObject

A Tuar value with no Julia counterpart (a fitted model, a Tuar function, a struct), held by handle.
Call it, read its properties (`fit.coef`), index it, and display it as Tuar does.
"""
mutable struct TuarObject
    id::UInt64
    owner::UInt8
    typename::String
    callable::Bool
    function TuarObject(id::UInt64, owner::UInt8, typename::String, callable::Bool)
        o = new(id, owner, typename, callable)
        finalizer(o) do o
            push!(PENDING, getfield(o, :id))
        end
        return o
    end
end

# handles of collected proxies, released at the next request
const PENDING = UInt64[]

# the connection to Tuar: a function taking a request and returning the reply bytes
const PEER = Ref{Any}(nothing)

# ------------------------------------------------------------------------------- writing

@inline w8(io::IO, x) = write(io, UInt8(x))
@inline w64(io::IO, x) = write(io, UInt64(x))
@inline wi64(io::IO, x) = write(io, Int64(x))
@inline wf64(io::IO, x) = write(io, Float64(x))
function wstr(io::IO, s::AbstractString)
    s = String(s)
    w64(io, sizeof(s))
    write(io, s)
end

whandle(io::IO, owner::UInt8, id::UInt64, callable::Bool, tname::AbstractString) =
    (w8(io, T_HANDLE); w8(io, owner); w64(io, id); w8(io, callable ? H_CALLABLE : 0x00); wstr(io, tname))

encode_handle(io::IO, x::TuarObject) = whandle(io, getfield(x, :owner), getfield(x, :id), getfield(x, :callable), getfield(x, :typename))
encode_handle(io::IO, x) = whandle(io, RT_JULIA, register(x), x isa Function || x isa Type, string(typeof(x)))

fits_int64(x::Integer) = typemin(Int64) <= x <= typemax(Int64)

encode(io::IO, ::Nothing) = w8(io, T_NOTHING)
encode(io::IO, ::Missing) = w8(io, T_MISSING)
encode(io::IO, x::Bool) = (w8(io, T_BOOL); w8(io, x))
function encode(io::IO, x::Integer)
    if x isa Base.BitInteger && fits_int64(x)
        w8(io, T_INT)
        wi64(io, x)
    else
        encode_handle(io, x)
    end
end
encode(io::IO, x::Union{Float64,Float32,Float16}) = (w8(io, T_FLOAT); wf64(io, x))
encode(io::IO, x::Irrational) = (w8(io, T_FLOAT); wf64(io, x))
encode(io::IO, x::AbstractString) = (w8(io, T_STRING); wstr(io, x))
encode(io::IO, x::Symbol) = (w8(io, T_SYMBOL); wstr(io, String(x)))
encode(io::IO, x::AbstractChar) = (w8(io, T_CHAR); write(io, UInt32(Char(x))))
encode(io::IO, x::TuarObject) = encode_handle(io, x)
function encode(io::IO, x::Tuple)
    w8(io, T_TUPLE)
    w64(io, length(x))
    for v in x
        encode(io, v)
    end
end
function encode(io::IO, x::NamedTuple)
    w8(io, T_NAMEDTUPLE)
    w64(io, length(x))
    for k in keys(x)
        wstr(io, String(k))
    end
    for v in values(x)
        encode(io, v)
    end
end
function encode(io::IO, x::OrdinalRange{<:Integer,<:Integer})
    if isempty(x) || (fits_int64(first(x)) && fits_int64(last(x)) && fits_int64(step(x)))
        w8(io, T_RANGE)
        wi64(io, first(x))
        wi64(io, step(x))
        wi64(io, isempty(x) ? first(x) - step(x) : last(x))
    else
        encode_handle(io, x)
    end
end
encode(io::IO, x::AbstractArray) = encode_array(io, x)
encode(io::IO, x) = is_dataframe(x) ? encode_dataframe(io, x) : encode_handle(io, x)

function array_header(io::IO, e::UInt8, x::AbstractArray)
    w8(io, T_ARRAY)
    w8(io, e)
    w64(io, ndims(x))
    for d in size(x)
        w64(io, d)
    end
end

function encode_array(io::IO, x::AbstractArray)
    T = eltype(x)
    if T === Bool
        array_header(io, E_BOOL, x)
        for v in x
            w8(io, v)
        end
    elseif T <: Base.BitInteger && T !== Bool && all(fits_int64, x)
        array_header(io, E_INT, x)
        if x isa Array{Int64}
            write(io, x)
        else
            for v in x
                wi64(io, v)
            end
        end
    elseif T <: Union{Float64,Float32,Float16}
        array_header(io, E_FLOAT, x)
        if x isa Array{Float64}
            write(io, x)
        else
            for v in x
                wf64(io, v)
            end
        end
    elseif T <: AbstractString
        array_header(io, E_STRING, x)
        for v in x
            wstr(io, v)
        end
    else
        array_header(io, E_ANY, x)
        for v in x
            encode(io, v)
        end
    end
end

# DataFrames.jl without depending on it
is_dataframe(x) = nameof(typeof(x)) === :DataFrame && nameof(parentmodule(typeof(x))) === :DataFrames

function encode_dataframe(io::IO, df)
    ns = Base.invokelatest(names, df)
    cols = [Base.invokelatest(getproperty, df, Symbol(n)) for n in ns]
    nrow = isempty(cols) ? 0 : length(cols[1])
    w8(io, T_DATAFRAME)
    w64(io, length(cols))
    w64(io, nrow)
    for (n, c) in zip(ns, cols)
        wstr(io, string(n))
        encode_column(io, c)
    end
end

function encode_column(io::IO, c)
    # CategoricalArrays: their levels as strings
    if occursin("Categorical", string(nameof(typeof(c))))
        c = [ismissing(v) ? missing : string(v) for v in c]
    end
    T = eltype(c)
    S = nonmissingtype(T)
    if S !== T && S !== Union{} && (S === Bool || S <: Base.BitInteger || S <: Union{Float64,Float32,Float16} || S <: AbstractString)
        mask = Bool[ismissing(v) for v in c]
        fillv = S <: AbstractString ? "" : zero(S)
        encode_array(io, S[ismissing(v) ? fillv : v for v in c])
        w8(io, 0x01)
        for m in mask
            w8(io, m)
        end
    else
        encode_array(io, collect(c))
        w8(io, 0x00)
    end
end

# ------------------------------------------------------------------------------- reading

mutable struct Reader
    data::Vector{UInt8}
    pos::Int
end
Reader(data::Vector{UInt8}) = Reader(data, 1)

function need(r::Reader, n::Integer)
    r.pos + n - 1 <= length(r.data) || error("Tuar bridge: truncated message")
end

function r8(r::Reader)
    need(r, 1)
    x = r.data[r.pos]
    r.pos += 1
    return x
end

function rbits(r::Reader, ::Type{T}) where {T}
    n = sizeof(T)
    need(r, n)
    x = zero(UInt64)
    for i in 0:n-1
        x |= UInt64(r.data[r.pos+i]) << (8i)
    end
    r.pos += n
    return reinterpret(T, n == 8 ? x : UInt32(x))
end
r64(r::Reader) = rbits(r, UInt64)
ri64(r::Reader) = rbits(r, Int64)
rf64(r::Reader) = rbits(r, Float64)
r32(r::Reader) = rbits(r, UInt32)

function rstr(r::Reader)
    n = Int(r64(r))
    need(r, n)
    s = String(r.data[r.pos:r.pos+n-1])
    r.pos += n
    return s
end

function rblock!(r::Reader, out::Array{T}) where {T}
    n = sizeof(out)
    need(r, n)
    GC.@preserve out r unsafe_copyto!(Ptr{UInt8}(pointer(out)), pointer(r.data, r.pos), n)
    r.pos += n
    return out
end

function decode(r::Reader)
    t = r8(r)
    if t == T_NOTHING
        return nothing
    elseif t == T_MISSING
        return missing
    elseif t == T_BOOL
        return r8(r) != 0
    elseif t == T_INT
        return ri64(r)
    elseif t == T_FLOAT
        return rf64(r)
    elseif t == T_STRING
        return rstr(r)
    elseif t == T_SYMBOL
        return Symbol(rstr(r))
    elseif t == T_CHAR
        return Char(r32(r))
    elseif t == T_ARRAY
        return decode_array(r)
    elseif t == T_TUPLE
        n = Int(r64(r))
        return Tuple(decode(r) for _ in 1:n)
    elseif t == T_NAMEDTUPLE
        n = Int(r64(r))
        ks = [Symbol(rstr(r)) for _ in 1:n]
        vs = [decode(r) for _ in 1:n]
        return NamedTuple{Tuple(ks)}(Tuple(vs))
    elseif t == T_HANDLE
        owner = r8(r)
        id = r64(r)
        flags = r8(r)
        tname = rstr(r)
        owner == RT_JULIA && return lookup(id)
        return TuarObject(id, owner, tname, flags & H_CALLABLE != 0)
    elseif t == T_DATAFRAME
        return decode_dataframe(r)
    elseif t == T_RANGE
        a, s, b = ri64(r), ri64(r), ri64(r)
        return s == 1 ? (a:b) : (a:s:b)
    else
        error("Tuar bridge: unknown value tag $t")
    end
end

function decode_array(r::Reader)
    e = r8(r)
    nd = Int(r64(r))
    dims = ntuple(_ -> Int(r64(r)), nd)
    n = prod(dims; init = 1)
    if e == E_BOOL
        need(r, n)
        a = Array{Bool}(undef, dims)
        for i in 1:n
            a[i] = r.data[r.pos+i-1] != 0
        end
        r.pos += n
        return a
    elseif e == E_INT
        return rblock!(r, Array{Int64}(undef, dims))
    elseif e == E_FLOAT
        return rblock!(r, Array{Float64}(undef, dims))
    elseif e == E_STRING
        a = Array{String}(undef, dims)
        for i in 1:n
            a[i] = rstr(r)
        end
        return a
    elseif e == E_ANY
        a = Array{Any}(undef, dims)
        for i in 1:n
            a[i] = decode(r)
        end
        # the narrowest element type, as a literal would have
        return isempty(a) ? a : map(identity, a)
    else
        error("Tuar bridge: unknown array element type $e")
    end
end

function decode_dataframe(r::Reader)
    ncol = Int(r64(r))
    nrow = Int(r64(r))
    names = Symbol[]
    cols = Any[]
    for _ in 1:ncol
        push!(names, Symbol(rstr(r)))
        c = decode(r)
        c isa AbstractVector || (c = fill(c, nrow))
        if r8(r) != 0
            need(r, nrow)
            m = [r.data[r.pos+i-1] != 0 for i in 1:nrow]
            r.pos += nrow
            if any(m)
                c = Union{Missing,eltype(c)}[m[i] ? missing : c[i] for i in 1:nrow]
            end
        end
        push!(cols, c)
    end
    if isdefined(Main, :DataFrames)
        return Base.invokelatest(Main.DataFrames.DataFrame, cols, names)
    end
    # a Tables.jl column table
    return NamedTuple{Tuple(names)}(Tuple(cols))
end

# ------------------------------------------------------------------ requests to Julia

function resolve(name::AbstractString)
    x = Main
    for part in split(name, '.')
        x = getproperty(x, Symbol(part))
    end
    return x
end

function show_text(x, multiline::Bool)
    io = IOBuffer()
    ctx = IOContext(io, :limit => true, :displaysize => (24, 80))
    multiline ? show(ctx, MIME"text/plain"(), x) : show(ctx, x)
    return String(take!(io))
end

"""
    handle_request(msg) -> reply

Serve one request from Tuar (docs/interop.md). Never throws: errors become error replies.
"""
function handle_request(msg::AbstractVector{UInt8})::Vector{UInt8}
    out = IOBuffer()
    try
        r = Reader(Vector{UInt8}(msg))
        op = r8(r)
        flags = r8(r)
        result = if op == OP_EVAL
            code = rstr(r)
            v = Base.include_string(Main, code, "julia_eval")
            if flags & F_DISPLAY != 0
                if v !== nothing && !endswith(rstrip(code), ';')
                    Base.invokelatest(display, v)
                end
                nothing
            else
                v
            end
        elseif op == OP_CALL
            f = decode(r)
            args = decode(r)
            kw = decode(r)
            f isa AbstractString && (f = resolve(f))
            Base.invokelatest(f, args...; pairs(kw)...)
        elseif op == OP_GETPROP
            o = decode(r)
            Base.invokelatest(getproperty, o, Symbol(rstr(r)))
        elseif op == OP_SHOW
            o = decode(r)
            Base.invokelatest(show_text, o, r8(r) != 0)
        elseif op == OP_RELEASE
            n = Int(r64(r))
            for _ in 1:n
                release(r64(r))
            end
            nothing
        elseif op == OP_ASSIGN
            name = Symbol(rstr(r))
            v = decode(r)
            Core.eval(Main, Expr(:(=), name, QuoteNode(v)))
            nothing
        elseif op == OP_PROPNAMES
            o = decode(r)
            String[string(s) for s in Base.invokelatest(propertynames, o)]
        else
            error("Tuar bridge: unknown operation $op")
        end
        w8(out, OK)
        flags & F_HANDLE != 0 ? encode_handle(out, result) : encode(out, result)
    catch e
        while e isa LoadError
            e = e.error
        end
        out = IOBuffer()
        w8(out, ERR)
        encode(out, sprint(showerror, e))
    end
    flush(stdout)
    flush(stderr)
    return take!(out)
end

# Tuar embedding Julia: C entry points (crates/tuar-interop/src/julia.rs)
function c_request(p::Ptr{UInt8}, n::Csize_t, outlen::Ptr{Csize_t})::Ptr{UInt8}
    msg = copy(unsafe_wrap(Vector{UInt8}, p, n))
    reply = handle_request(msg)
    out = Ptr{UInt8}(Libc.malloc(max(length(reply), 1)))
    GC.@preserve reply unsafe_copyto!(out, pointer(reply), length(reply))
    unsafe_store!(outlen, length(reply))
    return out
end
c_free(p::Ptr{UInt8}) = (Libc.free(p); nothing)
c_request_ptr() = @cfunction(c_request, Ptr{UInt8}, (Ptr{UInt8}, Csize_t, Ptr{Csize_t}))
c_free_ptr() = @cfunction(c_free, Cvoid, (Ptr{UInt8},))

const C_PEER = Ref{Ptr{Cvoid}}(C_NULL)
const C_PEER_FREE = Ref{Ptr{Cvoid}}(C_NULL)

function c_peer(msg::Vector{UInt8})::Vector{UInt8}
    f = C_PEER[]
    fr = C_PEER_FREE[]
    n = Ref{Csize_t}(0)
    p = ccall(f, Ptr{UInt8}, (Ptr{UInt8}, Csize_t, Ref{Csize_t}), msg, length(msg), n)
    reply = copy(unsafe_wrap(Vector{UInt8}, p, n[]))
    ccall(fr, Cvoid, (Ptr{UInt8},), p)
    return reply
end

function set_c_peer(req::Ptr{Cvoid}, fr::Ptr{Cvoid})
    C_PEER[] = req
    C_PEER_FREE[] = fr
    PEER[] = c_peer
    return nothing
end

# ---------------------------------------------------------------------- requests to Tuar

struct TuarError <: Exception
    msg::String
end
Base.showerror(io::IO, e::TuarError) = print(io, "TuarError: ", e.msg)

function flush_pending()
    isempty(PENDING) && return
    GC.enable_finalizers(false)
    ids = copy(PENDING)
    empty!(PENDING)
    GC.enable_finalizers(true)
    io = IOBuffer()
    w8(io, OP_RELEASE)
    w8(io, 0x00)
    w64(io, length(ids))
    for id in ids
        w64(io, id)
    end
    PEER[](take!(io))
    return
end

"""
    request(op, flags) do io ... end

Send a request to Tuar (the body writes its payload) and decode the reply; Tuar errors are thrown
as `TuarError`.
"""
function request(body::Function, op::UInt8, flags::UInt8 = 0x00)
    p = PEER[]
    p === nothing && error("Tuar is not running")
    flush_pending()
    io = IOBuffer()
    w8(io, op)
    w8(io, flags)
    body(io)
    reply = p(take!(io))
    r = Reader(reply)
    status = r8(r)
    v = decode(r)
    status == OK || throw(TuarError(v isa AbstractString ? v : string(v)))
    return v
end

encode_args(io::IO, args::Tuple, kw) = (encode(io, args); encode(io, NamedTuple(kw)))

function (o::TuarObject)(args...; kw...)
    request(OP_CALL) do io
        encode(io, o)
        encode_args(io, args, kw)
    end
end

Base.getproperty(o::TuarObject, s::Symbol) = request(io -> (encode(io, o); wstr(io, String(s))), OP_GETPROP)
Base.propertynames(o::TuarObject) = Symbol.(request(io -> encode(io, o), OP_PROPNAMES))
function jshow(o::TuarObject, multiline::Bool)
    PEER[] === nothing && return "<Tuar object of type $(getfield(o, :typename))>"
    request(io -> (encode(io, o); w8(io, multiline)), OP_SHOW)
end
Base.show(io::IO, o::TuarObject) = print(io, jshow(o, false))
Base.show(io::IO, ::MIME"text/plain", o::TuarObject) = print(io, jshow(o, true))

callname(name::AbstractString, args...; kw...) = request(OP_CALL) do io
    encode(io, name)
    encode_args(io, args, kw)
end

Base.getindex(o::TuarObject, i...) = callname("getindex", o, i...)
Base.length(o::TuarObject) = callname("length", o)
Base.size(o::TuarObject) = callname("size", o)
Base.collect(o::TuarObject) = callname("collect", o)
Base.iterate(o::TuarObject, st...) = iterate(collect(o), st...)

end # module TuarCallBridge
