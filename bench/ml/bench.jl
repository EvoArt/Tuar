# The same network with SimpleChains (Float64 as in Tuar, and its usual Float32), on one thread.
using SimpleChains, DelimitedFiles, Random, Statistics
dir = ARGS[1]
rd(f) = Float64.(readdlm(joinpath(dir, f), ','; skipstart = 1)[:, 1:21])
A, B = rd("train.csv"), rd("test.csv")
mx, sx = mean(A[:, 1:20]; dims = 1), std(A[:, 1:20]; dims = 1)
my, sy = mean(A[:, 21]), std(A[:, 21])
function run(T, X, y, seed)
    net = SimpleChain(static(20), TurboDense{true}(relu, 64), TurboDense{true}(relu, 32), TurboDense{true}(identity, 1))
    Random.seed!(seed)
    p = SimpleChains.init_params(net, T)
    loss = SimpleChains.add_loss(net, SquaredLoss(y))
    G = SimpleChains.alloc_threaded_grad(net, T)
    SimpleChains.train_batched!(G, p, loss, X, SimpleChains.ADAM(T(0.001)), 20; batchsize = 32)
    net, p
end
for T in (Float64, Float32)
    X = T.(permutedims((A[:, 1:20] .- mx) ./ sx)); y = T.(reshape((A[:, 21] .- my) ./ sy, 1, :))
    t = zeros(4); r = nothing
    for i in 1:4
        t[i] = @elapsed r = run(T, X, y, i)
    end
    net, p = r
    f = vec(net(T.(permutedims((B[:, 1:20] .- mx) ./ sx)), p)) .* sy .+ my
    println(join(["SimpleChains $T", "network_reg", round(t[1]; digits = 4), round(minimum(t[2:4]); digits = 4), round(sqrt(mean(abs2, f .- B[:, 21])); digits = 4)], ","))
end
