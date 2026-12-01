v = [3, 1, 2]
println(v, " ", sort(v), " ", sum(v), " ", prod(v), " ", maximum(v), " ", minimum(v))
println(argmax(v), " ", argmin(v), " ", findmax(v), " ", extrema(v))
x = [1.5, 2.5, 3.5]
println(x .* 2, " ", x .+ x, " ", x ./ 2, " ", x .^ 2, " ", -x)
println(cumsum([1, 2, 3, 4]), " ", cumsum([0.5, 0.25]))
A = [1 2 3; 4 5 6]
println(A, " ", size(A), " ", size(A, 1), " ", length(A), " ", ndims(A))
println(A[2, 3], " ", A[1, :], " ", A[:, 2], " ", A[end, end], " ", A[end])
println(A')
display(A)
B = zeros(2, 3)
B[1, 2] = 5
B[2, :] = [1.0, 2.0, 3.0]
display(B)
println(ones(3), " ", fill(7, 2), " ", zeros(Int, 3))
println([1, 2] == [1, 2], " ", [1, 2] == [1.0, 2.0], " ", 2 in [1, 2, 3], " ", 5 ∈ 1:3)
w = Float64[]
for i in 1:5
    push!(w, i / 2)
end
println(w, " ", length(w))
last_w = pop!(w)
println(last_w, " ", w)
println(filter(isodd, 1:10), " ", map(x -> x^2, [1, 2, 3]), " ", reduce(+, 1:100))
println(count(iseven, 1:10), " ", any(x -> x > 3, [1, 2, 5]), " ", all(x -> x > 0, [1, 2]))
println(findfirst(==(3), [1, 3, 5]), " ", findall(isodd, [1, 2, 3, 5]))
println(reverse([1, 2, 3]), " ", unique([1, 2, 2, 3, 1]), " ", vcat([1, 2], [3]), " ", hcat([1, 2], [3, 4]))
M = [i * j for i in 1:3, j in 1:4]
display(M)
println([x for x in 1:10 if x % 3 == 0])
println(enumerate([10, 20])...)
for (i, s) in enumerate(["a", "b"])
    println(i, s)
end
for (a, b) in zip(1:3, [4, 5, 6])
    print(a * b, " ")
end
println()
println(first([4, 5, 6]), " ", last([4, 5, 6]), " ", isempty([]), " ", eltype([1.0]))
C = [1.0 2.0; 3.0 4.0]
println(C * C, " ", C * [1.0, 0.0], " ", round.(inv(C); digits=12))
println(reshape(1:6, 2, 3), " ", vec([1 2; 3 4]))
println(dot([1, 2, 3], [4, 5, 6]), " ", norm([3.0, 4.0]))
display([1.5, -2.25, 100.0])
display(["a", "bb"])
println(sortperm([3, 1, 2]), " ", sort(["b", "a", "c"]), " ", sort([3, 1, 2]; rev=true))
