# Linear algebra: Julia's LinearAlgebra API on top of the faer kernels in linalg.rs (`*`, `\`,
# `/`, det, inv, logdet, tr, diag, ... are builtins; this file has the factorization objects and
# what is built on them). Field names, properties, destructuring and printing follow Julia.
#
# Deviations (J has no wrapper matrix types yet): Symmetric/Hermitian, UpperTriangular,
# LowerTriangular and Diagonal return plain matrices; qr(A).Q is the thin Q as a plain matrix.

abstract type Factorization end

# ------------------------------------------------------------------------------- UniformScaling

struct UniformScaling
    λ
end
const I = UniformScaling(true)
Base.show(io::IO, J::UniformScaling) = print(io, "UniformScaling{", typeof(J.λ), "}(", J.λ, ")")
_show_plain(io, J::UniformScaling) = print(io, "UniformScaling{", typeof(J.λ), "}\n", J.λ, "*I")
getindex(J::UniformScaling, i::Integer, j::Integer) = i == j ? J.λ : zero(J.λ)

*(x::Number, J::UniformScaling) = UniformScaling(x * J.λ)
*(J::UniformScaling, x::Number) = UniformScaling(J.λ * x)
*(J::UniformScaling, K::UniformScaling) = UniformScaling(J.λ * K.λ)
*(J::UniformScaling, A::AbstractArray) = J.λ * A
*(A::AbstractArray, J::UniformScaling) = A * J.λ
/(J::UniformScaling, x::Number) = UniformScaling(J.λ / x)
-(J::UniformScaling) = UniformScaling(-J.λ)
+(J::UniformScaling, K::UniformScaling) = UniformScaling(J.λ + K.λ)
-(J::UniformScaling, K::UniformScaling) = UniformScaling(J.λ - K.λ)
function _addI(A::AbstractMatrix, λ)
    m, n = size(A)
    m == n || throw(DimensionMismatch(string("matrix is not square: dimensions are (", m, ", ", n, ")")))
    B = A .+ zero(λ)
    for i in 1:n
        B[i, i] += λ
    end
    B
end
+(A::AbstractMatrix, J::UniformScaling) = _addI(A, J.λ)
+(J::UniformScaling, A::AbstractMatrix) = _addI(A, J.λ)
-(A::AbstractMatrix, J::UniformScaling) = _addI(A, -J.λ)
-(J::UniformScaling, A::AbstractMatrix) = _addI(-A, J.λ)
\(J::UniformScaling, x::AbstractArray) = x / J.λ

# ------------------------------------------------------------------------------------ Cholesky

struct Cholesky <: Factorization
    factors::Matrix{Float64}
    uplo::Char
    info::Int
end
function cholesky(A::AbstractMatrix)
    U, L = _chol(A)
    # stored as Julia stores it: U in the upper triangle, A's strict lower triangle below
    Cholesky(triu(U) + tril(float(A), -1), 'U', 0)
end
cholesky(C::Cholesky) = C
function getproperty(C::Cholesky, d::Symbol)
    if d === :U || d === :UL
        triu(C.factors)
    elseif d === :L
        permutedims(triu(C.factors))
    else
        getfield(C, d)
    end
end
propertynames(C::Cholesky) = (:U, :L, :UL)
Base.show(io::IO, C::Cholesky) = (print(io, "Cholesky{Float64, Matrix{Float64}}("); show(io, C.factors); print(io, ", "); show(io, C.uplo); print(io, ", ", C.info, ")"))
_show_plain(io, C::Cholesky) = print(io, "Cholesky{Float64, Matrix{Float64}}\nU factor:\n", _display_tri(C.factors, true))
size(C::Cholesky) = size(C.factors)
size(C::Cholesky, k::Integer) = size(C.factors, k)
function \(C::Cholesky, b::AbstractArray)
    U = C.U
    U \ (permutedims(U) \ b)
end
det(C::Cholesky) = prod(diag(C.factors))^2
logdet(C::Cholesky) = 2 * sum(log.(diag(C.factors)))
function inv(C::Cholesky)
    Ui = inv(C.U)
    Ui * permutedims(Ui)
end
isposdef(C::Cholesky) = C.info == 0

# ------------------------------------------------------------------------------------------- LU

struct LU <: Factorization
    factors::Matrix{Float64}
    ipiv::Vector{Int}
    info::Int
end
function lu(A::AbstractMatrix; check::Bool = true)
    L, U, p = _lu(A, check)
    n = length(p)
    # LAPACK's pivot sequence from the permutation
    ipiv = zeros(Int, n)
    cur = collect(1:n)
    for k in 1:n
        j = findfirst(==(p[k]), cur)
        t = cur[k]
        cur[k] = cur[j]
        cur[j] = t
        ipiv[k] = j
    end
    info = 0
    for k in 1:n
        if U[k, k] == 0
            info = k
            break
        end
    end
    LU(tril(L, -1) + triu(U), ipiv, info)
end
lu(F::LU) = F
function _lu_perm(F::LU)
    n = length(F.ipiv)
    p = collect(1:n)
    for k in 1:n
        j = F.ipiv[k]
        t = p[k]
        p[k] = p[j]
        p[j] = t
    end
    p
end
function getproperty(F::LU, d::Symbol)
    if d === :L
        tril(F.factors, -1) + I
    elseif d === :U
        triu(F.factors)
    elseif d === :p
        _lu_perm(F)
    elseif d === :P
        n = length(F.ipiv)
        P = zeros(n, n)
        p = _lu_perm(F)
        for i in 1:n
            P[i, p[i]] = 1.0
        end
        P
    else
        getfield(F, d)
    end
end
propertynames(F::LU) = (:L, :U, :p, :P)
_components(F::LU) = (F.L, F.U, F.p)
Base.show(io::IO, F::LU) = (print(io, "LU{Float64, Matrix{Float64}, Vector{Int64}}("); show(io, F.factors); print(io, ", "); show(io, F.ipiv); print(io, ", ", F.info, ")"))
_show_plain(io, F::LU) = print(io, "LU{Float64, Matrix{Float64}, Vector{Int64}}\nL factor:\n", _display_string(F.L), "\nU factor:\n", _display_string(F.U))
size(F::LU) = size(F.factors)
function \(F::LU, b::AbstractArray)
    F.info == 0 || throw(SingularException(F.info))
    p = F.p
    pb = ndims(b) == 1 ? b[p] : b[p, :]
    F.U \ (F.L \ pb)
end
function det(F::LU)
    d = prod(diag(F.factors))
    for k in 1:length(F.ipiv)
        if F.ipiv[k] != k
            d = -d
        end
    end
    d
end
function logabsdet(F::LU)
    d = diag(F.factors)
    s = 1.0
    for k in 1:length(d)
        if F.ipiv[k] != k
            s = -s
        end
        if d[k] < 0
            s = -s
        end
    end
    (sum(log.(abs.(d))), s)
end
inv(F::LU) = F \ diagm(ones(size(F.factors, 1)))

# ------------------------------------------------------------------------------------------- QR

struct QR <: Factorization
    Q::Matrix{Float64}
    R::Matrix{Float64}
end
function qr(A::AbstractMatrix)
    Q, R = _qr(A)
    QR(Q, R)
end
qr(F::QR) = F
propertynames(F::QR) = (:R, :Q)
_components(F::QR) = (F.Q, F.R)
Base.show(io::IO, F::QR) = (print(io, "QR(Q = "); show(io, F.Q); print(io, ", R = "); show(io, F.R); print(io, ")"))
_show_plain(io, F::QR) = print(io, "LinearAlgebra.QRCompactWY{Float64, Matrix{Float64}, Matrix{Float64}}\nQ factor: ", size(F.Q, 1), "×", size(F.Q, 2), " Matrix{Float64} (thin Q)\nR factor:\n", _display_string(F.R))
function \(F::QR, b::AbstractArray)
    size(F.Q, 1) >= size(F.R, 2) || throw(ArgumentError("QR \\: underdetermined systems are not supported"))
    F.R \ (permutedims(F.Q) * b)
end

# ---------------------------------------------------------------------------------------- Eigen

struct Eigen <: Factorization
    values::Vector{Float64}
    vectors::Matrix{Float64}
end
function eigen(A::AbstractMatrix)
    v, V = _eigen(A, true)
    Eigen(v, V)
end
eigen(A::Number) = Eigen([float(A)], ones(1, 1))
eigvals(A::AbstractMatrix) = _eigen(A, false)[1]
eigvals(F::Eigen) = F.values
eigvecs(A::AbstractMatrix) = eigen(A).vectors
eigvecs(F::Eigen) = F.vectors
eigmax(A::AbstractMatrix) = maximum(eigvals(A))
eigmin(A::AbstractMatrix) = minimum(eigvals(A))
_components(F::Eigen) = (F.values, F.vectors)
Base.show(io::IO, F::Eigen) = (print(io, "Eigen{Float64, Float64, Matrix{Float64}, Vector{Float64}}("); show(io, F.values); print(io, ", "); show(io, F.vectors); print(io, ")"))
_show_plain(io, F::Eigen) = print(io, "Eigen{Float64, Float64, Matrix{Float64}, Vector{Float64}}\nvalues:\n", _display_string(F.values), "\nvectors:\n", _display_string(F.vectors))
det(F::Eigen) = prod(F.values)
inv(F::Eigen) = F.vectors * diagm(1 ./ F.values) * permutedims(F.vectors)

# ------------------------------------------------------------------------------------------ SVD

struct SVD <: Factorization
    U::Matrix{Float64}
    S::Vector{Float64}
    Vt::Matrix{Float64}
end
function svd(A::AbstractMatrix)
    U, S, V = _svd(A)
    SVD(U, S, permutedims(V))
end
getproperty(F::SVD, d::Symbol) = d === :V ? permutedims(F.Vt) : getfield(F, d)
propertynames(F::SVD) = (:U, :S, :V, :Vt)
_components(F::SVD) = (F.U, F.S, F.V)
Base.show(io::IO, F::SVD) = (print(io, "SVD{Float64, Float64, Matrix{Float64}, Vector{Float64}}("); show(io, F.U); print(io, ", "); show(io, F.S); print(io, ", "); show(io, F.Vt); print(io, ")"))
_show_plain(io, F::SVD) = print(io, "SVD{Float64, Float64, Matrix{Float64}, Vector{Float64}}\nU factor:\n", _display_string(F.U), "\nsingular values:\n", _display_string(F.S), "\nVt factor:\n", _display_string(F.Vt))
size(F::SVD) = (size(F.U, 1), size(F.Vt, 2))
function \(F::SVD, b::AbstractArray)
    s = F.S
    tol = eps(Float64) * max(size(F)...) * (isempty(s) ? 0.0 : s[1])
    sinv = [x > tol ? 1 / x : 0.0 for x in s]
    F.V * (sinv .* (permutedims(F.U) * b))
end

# ---------------------------------------------------------------------------- derived functions

function rank(A::AbstractMatrix; atol::Real = 0.0, rtol::Real = (min(size(A)...) * eps(Float64)) * iszero(atol))
    isempty(A) && return 0
    s = svdvals(A)
    tol = max(atol, rtol * s[1])
    count(x -> x > tol, s)
end
function pinv(A::AbstractMatrix; atol::Real = 0.0, rtol::Real = (eps(Float64) * min(size(A)...)) * iszero(atol))
    U, S, V = svd(A)
    tol = max(atol, rtol * (isempty(S) ? 0.0 : maximum(S)))
    Sinv = [s > tol ? 1 / s : 0.0 for s in S]
    V * (Sinv .* permutedims(U))
end
function cond(A::AbstractMatrix)
    s = svdvals(A)
    s[1] / s[end]
end
function nullspace(A::AbstractMatrix)
    m, n = size(A)
    U, S, V = _svd_full(A)
    tol = min(m, n) * eps(Float64) * (isempty(S) ? 0.0 : S[1])
    r = count(x -> x > tol, S)
    V[:, (r + 1):n]
end
# full V for nullspace: pad the thin SVD of [A; 0] when m < n
function _svd_full(A)
    m, n = size(A)
    m >= n && return _svd(A)
    _svd(vcat(A, zeros(n - m, n)))
end
function normalize(v::AbstractVector)
    nrm = norm(v)
    nrm >= floatmin(Float64) ? v * inv(nrm) : v ./ nrm
end
cross(a::AbstractVector, b::AbstractVector) = [a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1]]
istriu(A::AbstractMatrix) = A == triu(A)
istril(A::AbstractMatrix) = A == tril(A)
isdiag(A::AbstractMatrix) = istriu(A) && istril(A)
ishermitian(A::AbstractMatrix) = issymmetric(A)
Symmetric(A::AbstractMatrix) = _symmetric(A, true)
Symmetric(A::AbstractMatrix, uplo::Symbol) = _symmetric(A, uplo === :U)
Hermitian(A::AbstractMatrix) = _symmetric(A, true)
Hermitian(A::AbstractMatrix, uplo::Symbol) = _symmetric(A, uplo === :U)
UpperTriangular(A::AbstractMatrix) = triu(A)
LowerTriangular(A::AbstractMatrix) = tril(A)
Diagonal(v::AbstractVector) = diagm(v)
