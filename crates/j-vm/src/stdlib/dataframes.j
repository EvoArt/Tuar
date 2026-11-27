# DataFrames.jl and CSV.jl, the parts used day to day: a column table, reading and writing CSV.
#
# A DataFrame holds column names, columns (plain vectors) and, per column, `nothing` or a
# missing mask (`Vector{Bool}`, true where the value is missing), as Arrow keeps a validity
# bitmap next to the values. A DataFrame is a value like any other in J: `df.z = v` and
# `df[!, :z] = v` rebind `df` to the updated table (in `f!(df, ...)` the caller's variable too).
#
# Deviations: J has no `missing` of its own yet (`missing === nothing`), so a column with
# missing values reads as a `Vector{Any}`; CSV string columns are `String` (CSV.jl: DataString).

struct DataFrame
    _names
    _cols
    _miss
end

# Normalise a column value to a vector of `n` rows (`n < 0`: any length).
function _df_column(v, n)
    if v isa AbstractVector
        c = collect(v)
        n >= 0 && length(c) != n && throw(DimensionMismatch("column has $(length(c)) rows, but the data frame has $n"))
        return c
    end
    v isa AbstractArray && throw(ArgumentError("columns must be vectors"))
    fill(v, max(n, 1))
end

function DataFrame(; kwargs...)
    ns = Any[]
    cs = Any[]
    ms = Any[]
    n = -1
    ks = keys(kwargs)
    vs = values(kwargs)
    for j in 1:length(ks)
        k = ks[j]
        v = vs[j]
        if v isa AbstractVector
            c = _df_column(v, n)
            n = length(c)
        else
            c = v
        end
        push!(ns, k)
        push!(cs, c)
        push!(ms, nothing)
    end
    n = max(n, 1)
    for i in eachindex(cs)
        if !(cs[i] isa AbstractVector)
            cs[i] = fill(cs[i], n)
        end
    end
    DataFrame(ns, cs, ms)
end

# `DataFrame(columns, names)`
function DataFrame(columns::AbstractVector, cnames::AbstractVector)
    length(columns) == length(cnames) || throw(DimensionMismatch("$(length(columns)) columns but $(length(cnames)) names"))
    ns = Any[]
    cs = Any[]
    ms = Any[]
    n = -1
    for i in eachindex(columns)
        c = _df_column(columns[i], n)
        n = length(c)
        push!(ns, Symbol(cnames[i]))
        push!(cs, c)
        push!(ms, nothing)
    end
    DataFrame(ns, cs, ms)
end

DataFrame(df::DataFrame) = df

nrow(df::DataFrame) = length(df._cols) == 0 ? 0 : length(df._cols[1])
ncol(df::DataFrame) = length(df._names)
size(df::DataFrame) = (nrow(df), ncol(df))
size(df::DataFrame, d::Integer) = d == 1 ? nrow(df) : d == 2 ? ncol(df) : 1
length(df::DataFrame) = ncol(df)
names(df::DataFrame) = String[string(n) for n in df._names]
propertynames(df::DataFrame) = Symbol[n for n in df._names]
columnindex(df::DataFrame, s::Symbol) = _df_find(df, s)
hasproperty(df::DataFrame, s::Symbol) = _df_find(df, s) > 0

function _df_find(df::DataFrame, s::Symbol)
    ns = df._names
    for i in eachindex(ns)
        ns[i] === s && return i
    end
    0
end

function _df_index(df::DataFrame, s)
    i = _df_find(df, Symbol(s))
    i == 0 && throw(ArgumentError("column name :$(Symbol(s)) not found in the data frame"))
    i
end

# Column `i` as a vector (`missing` where masked).
function _df_col(df::DataFrame, i)
    m = df._miss[i]
    c = df._cols[i]
    m === nothing && return c
    out = Any[]
    for k in eachindex(c)
        push!(out, m[k] ? missing : c[k])
    end
    out
end

getproperty(df::DataFrame, s::Symbol) = _df_col(df, _df_index(df, s))

# The table with column `s` set to `v` (added at the end if new).
function _df_setcol(df::DataFrame, s::Symbol, v)
    c = _df_column(v, ncol(df) == 0 ? -1 : nrow(df))
    ns = df._names
    cs = df._cols
    ms = df._miss
    i = _df_find(df, s)
    if i == 0
        push!(ns, s)
        push!(cs, c)
        push!(ms, nothing)
    else
        cs[i] = c
        ms[i] = nothing
    end
    DataFrame(ns, cs, ms)
end

function setproperty!(df::DataFrame, s::Symbol, v)
    df = _df_setcol(df, s, v)
end

_df_allrows(r) = r isa Function || r === Symbol(":")
_df_onecol(c) = (c isa Symbol && c !== Symbol(":")) || c isa AbstractString

# Rows `r` of every column `idx` as a new table.
function _df_take(df::DataFrame, r, idx)
    ns = Any[]
    cs = Any[]
    ms = Any[]
    for i in idx
        push!(ns, df._names[i])
        push!(cs, _df_allrows(r) ? df._cols[i] : df._cols[i][r])
        m = df._miss[i]
        push!(ms, m === nothing ? nothing : _df_allrows(r) ? m : m[r])
    end
    DataFrame(ns, cs, ms)
end

function getindex(df::DataFrame, r, c)
    if _df_onecol(c)
        i = _df_index(df, c)
        if r isa Integer
            m = df._miss[i]
            return m !== nothing && m[r] ? missing : df._cols[i][r]
        end
        col = _df_col(df, i)
        return _df_allrows(r) ? col : col[r]
    end
    idx = c === Symbol(":") ? collect(1:ncol(df)) : [_df_index(df, x) for x in c]
    r isa Integer && throw(ArgumentError("df[i, cols] (a DataFrameRow) is not supported yet; use df[i:i, cols]"))
    _df_take(df, r, idx)
end

function setindex!(df::DataFrame, v, r, c)
    _df_onecol(c) || throw(ArgumentError("only one column can be assigned at a time"))
    if _df_allrows(r)
        df = _df_setcol(df, Symbol(c), v)
    else
        i = _df_index(df, c)
        cs = df._cols
        col = cs[i]
        col[r] = v
        cs[i] = col
        ms = df._miss
        if ms[i] !== nothing
            m = ms[i]
            m[r] = false
            ms[i] = m
        end
        df = DataFrame(df._names, cs, ms)
    end
end

first(df::DataFrame, n::Integer) = _df_take(df, 1:min(n, nrow(df)), 1:ncol(df))
last(df::DataFrame, n::Integer) = _df_take(df, max(1, nrow(df) - n + 1):nrow(df), 1:ncol(df))
copy(df::DataFrame) = df
eachcol(df::DataFrame) = Any[_df_col(df, i) for i in 1:ncol(df)]

# column indices of `cols`: all columns, one name, or a vector of names
_df_indices(df::DataFrame, cols) = cols === nothing ? (1:ncol(df)) : _df_onecol(cols) ? [_df_index(df, cols)] : [_df_index(df, c) for c in cols]

# Rows without a missing value in columns `cols` (all columns by default).
function completecases(df::DataFrame, cols = nothing)
    idx = _df_indices(df, cols)
    keep = fill(true, nrow(df))
    for i in idx
        m = df._miss[i]
        if m !== nothing
            for k in eachindex(keep)
                keep[k] = keep[k] && !m[k]
            end
        end
    end
    keep
end

function dropmissing(df::DataFrame, cols = nothing)
    keep = completecases(df, cols)
    out = _df_take(df, keep, 1:ncol(df))
    idx = _df_indices(df, cols)
    ms = out._miss
    for i in idx
        ms[i] = nothing
    end
    DataFrame(out._names, out._cols, ms)
end

Base.show(io::IO, df::DataFrame) = print(io, _df_show(df._names, df._cols, df._miss))
_show_plain(io, df::DataFrame) = print(io, _df_show(df._names, df._cols, df._miss))

# --------------------------------------------------------------------------- CSV

# `CSV.read(source, DataFrame; delim = ',', missingstring = "", header = true)`
function _CSV_read(src, sink; kwargs...)
    sink === DataFrame || throw(ArgumentError("CSV.read: only DataFrame is supported as a sink"))
    t = _csv_read(src; kwargs...)
    DataFrame(t[1], t[2], t[3])
end

_CSV_File(src; kwargs...) = _CSV_read(src, DataFrame; kwargs...)

# `CSV.write(path, df; delim = ',')`
_CSV_write(path, df::DataFrame; kwargs...) = _csv_write(path, df._names, df._cols, df._miss; kwargs...)
