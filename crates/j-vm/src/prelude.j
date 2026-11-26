# J standard library: the parts written in J itself. Loaded at start-up (it is tiny, so parsing
# it costs microseconds). Definitions here may extend standard-library functions; user code may not.

# partial application, as in Julia: findfirst(==(3), xs), filter(>(0), xs)
==(x) = y -> y == x
!=(x) = y -> y != x
≠(x) = y -> y != x
<(x) = y -> y < x
<=(x) = y -> y <= x
≤(x) = y -> y <= x
>(x) = y -> y > x
>=(x) = y -> y >= x
≥(x) = y -> y >= x
isequal(x) = y -> isequal(y, x)
in(xs) = y -> y in xs
!(f::Function) = (args...) -> !f(args...)
|>(x, f) = f(x)
∘(f, g) = (args...) -> f(g(args...))

# random number generators (state lives in Rust; see stats.rs)
copy(r::Xoshiro) = _copy_rng(r)
copy(r::TaskLocalRNG) = _copy_rng(r)

# exceptions
struct DomainError
    val
    msg
end
DomainError(val) = DomainError(val, "")
struct ArgumentError
    msg::String
end

# linear algebra exceptions (raised by the kernels in linalg.rs)
struct SingularException
    info::Int
end
struct PosDefException
    info::Int
end
struct DimensionMismatch
    msg::String
end
