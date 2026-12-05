# Normalised S-expression form of Julia `Expr` trees. Tuar's parser prints the same format
# (crates/tuar-syntax/src/sexpr.rs), so parses can be compared textually.
#
#   Expr(head, args...)  -> (head arg ...)        LineNumberNodes dropped
#   Symbol               -> name
#   QuoteNode(x)         -> (inert x)
#   Integer              -> decimal Int64; UInt8 ... UInt64 as Julia shows them (0x1f)
#   AbstractFloat        -> Julia repr of the Float64 value
#   String / Char        -> Julia repr
#   Bool / nothing       -> true / false / nothing
sx(x::Expr) = "(" * join(vcat(sexpr_head(x.head), [sx(a) for a in x.args if !(a isa LineNumberNode)]), " ") * ")"
sexpr_head(h::Symbol) = string(h)
sx(x::Symbol) = string(x)
sx(x::QuoteNode) = "(inert " * sx(x.value) * ")"
sx(x::Bool) = string(x)
sx(x::Integer) = typemin(Int64) <= x <= typemax(UInt64) ? string(x % Int64) : "(bigint)"
sx(x::Union{UInt8, UInt16, UInt32, UInt64}) = repr(x)
sx(x::AbstractFloat) = repr(Float64(x))
sx(x::AbstractString) = repr(String(x))
sx(x::Char) = repr(x)
sx(::Nothing) = "nothing"
sx(x::LineNumberNode) = ""
sx(x::GlobalRef) = string(x.mod, ".", x.name)
sx(x) = "(unknown " * repr(typeof(x)) * ")"

"Split a cases file on lines that are exactly `#---`. Returns (name, source) pairs."
function read_cases(path)
    cases = Tuple{String,String}[]
    buf = String[]
    n = 0
    flush!() = (src = strip(join(buf, "\n")); isempty(src) || push!(cases, ("case" * string(n += 1), src)); empty!(buf))
    for line in eachline(path)
        if rstrip(line) == "#---"
            flush!()
        else
            push!(buf, line)
        end
    end
    flush!()
    return cases
end

function julia_sexpr(src)
    ex = try
        Meta.parseall(src)
    catch
        return "ERROR"
    end
    s = sx(ex)
    return occursin("(error", s) || occursin("(incomplete", s) ? "ERROR" : s
end
