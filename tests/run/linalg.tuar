# Linear algebra. Values from faer and LAPACK agree to rounding, not bit for bit, so results are
# rounded; eigen/singular vectors (sign conventions differ) are checked by reconstruction.
using LinearAlgebra
r(x) = round.(x; digits = 10)
A = [4.0 2; 2 3]
B = [1.0 2; 3 4]
X = [ones(6) collect(1.0:6.0) [0.5, -1.0, 2.0, 0.0, 1.5, -0.5]]
y = [1.1, 1.9, 3.2, 3.9, 5.1, 6.2]

# products and solves
println([1 2; 3 4] * [1, 1], " ", [1 2; 3 4] * [1 0; 0 1], " ", B * B, " ", r(B \ [1.0, 2]), " ", r(B / A))
println(r(X \ y), " ", r(X'X \ (X'y)), " ", r(inv(X'X) * X'y))
println(det([1 2; 3 4]), " ", r(det(X'X)), " ", r(logdet(A)), " ", r.(logabsdet(B)), " ", r(inv(A)), " ", tr(A), " ", tr([1 2; 3 4]))

# Cholesky
C = cholesky(A)
display(C)
println(r(C.U), " ", r(C.L), " ", r(C.U'C.U), " ", r(C \ [1.0, 2]), " ", r(det(C)), " ", r(logdet(C)), " ", r(inv(C)))
println(isposdef(A), " ", isposdef(B), " ", issymmetric(A), " ", issymmetric(B))

# LU
F = lu(B)
display(F)
println(F.p, " ", F.P, " ", r(F.L * F.U), " ", r(F \ [1.0, 2]), " ", det(F), " ", r.(logabsdet(F)))
L, U, p = lu([2.0 1 1; 4 3 3; 8 7 9])
println(p, " ", r(L * U), " ", r(L))

# QR (least squares)
Q, R = qr(X)
println(r(Q * R) == r(X), " ", size(R), " ", r(abs.(Matrix(Q)' * Matrix(Q))), " ", r(qr(X) \ y))

# eigen and SVD
E = eigen(A)
println(r(E.values), " ", r(E.vectors * diagm(E.values) * E.vectors'), " ", r(eigvals([2.0 1; 0 3])), " ", r(eigvals(B)))
vals, vecs = eigen([2.0 0 0; 0 3 4; 0 4 9])
println(r(vals), " ", r(abs.(vecs' * vecs)))
S = svd(X)
println(r(S.S), " ", r(S.U * diagm(S.S) * S.Vt) == r(X), " ", r(svdvals(B)), " ", r(S \ y))
U, s, V = svd(B)
println(r(U * diagm(s) * V'))
println(rank([1.0 2; 2 4]), " ", rank(X), " ", r(cond(B)), " ", r(pinv([1.0 2; 2 4])), " ", r(opnorm(B)), " ", opnorm(B, 1), " ", opnorm(B, Inf))

# I and helpers
println(A + I, " ", A - 2I, " ", I * [1, 2], " ", [1 2; 3 4] + I, " ", (2I)[1, 1], " ", 3I)
println(diag(B), " ", diag(B, 1), " ", diagm([1, 2]), " ", diagm([1.5, 2.0]), " ", triu(B), " ", tril(B, -1), " ", kron([1.0 2], [1.0; 1.0]))
println(Symmetric([1.0 2; 3 4]), " ", Diagonal([1.0, 2]), " ", UpperTriangular(B), " ", normalize([3.0, 4.0]), " ", cross([1.0, 0, 0], [0.0, 1, 0]))
println(dot([1.0, 2], [3.0, 4]), " ", norm([3.0, 4]), " ", r(norm(B)))

# errors
for f in (() -> cholesky([1.0 2; 2 1]), () -> cholesky(B), () -> inv([1.0 2; 2 4]), () -> [1.0 2; 2 4] \ [1.0, 2], () -> lu([1.0 2; 2 4]))
    try
        f()
    catch e
        println(e)
    end
end

# transposed products (x'y and x'A*x are scalars; Int stays Int)
x = [1.0, 2]; v = [3.0, 4]; M = [1 2; 3 4]; z = [1, 2]
println(x'v, " ", x' * v, " ", M'M, " ", B' * [1.0, 1], " ", x' * B, " ", x'A*x, " ", x'A, " ", z'z, " ", z'M, " ", z'M*z, " ", x' * A * A * x, " ", B'B*[1.0, 0])
