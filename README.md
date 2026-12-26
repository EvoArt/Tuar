<p align="center"><img src="assets/logo.svg" width="252" alt="Tuar logo with a double-crest blue wave"></p>

# Tuar

*Tuar* (Irish): an omen, a sign of what is to come.

Tuar is a programming language for statistics. It uses Julia's syntax, starts quickly like R, and
compiles your functions to native code as they run. Distributions, linear algebra, data frames,
regression models and Bayesian sampling are built in. It is written in Rust, with a
[Cranelift](https://cranelift.dev/) JIT.

**Status: experimental.** The language and its library are incomplete and will change.

```julia
using DataFrames, GLM

df = DataFrame(x = [1.0, 2, 3, 4, 5], y = [2.1, 3.9, 6.2, 7.8, 10.1])
fit = lm(@formula(y ~ x), df)
println(round.(coef(fit), digits = 3))      # [0.05, 1.99]

# functions are compiled when called; gradients come from the compiler
loss(b, x, y) = sum((y .- b[1] .- b[2] .* x) .^ 2)
println(round.(gradient(loss, [0.0, 1.0], df.x, df.y), digits = 3))      # [-30.2, -110.4]
```

## Install

You need a recent Rust toolchain (edition 2024).

```sh
cargo build --release
./target/release/tuar                       # REPL
./target/release/tuar file.tuar             # run a script
./target/release/tuar -e 'println(1 + 1)'   # run code
```

The build also compiles the common parts of the standard library, so they run natively from the
first call. `TUAR_NO_AOT=1 cargo build --release` skips that and builds faster.

`plot(Normal())` draws a Unicode plot in a plain interactive terminal. The VS Code terminal
opens a browser preview by default, and redirected output uses a text summary. Set `TUAR_DISPLAY`
or pass `--display=unicode|browser|svg|tikz|cetz|text` to select an output format for plot results
and `display(p)`. `--display=auto` selects the environment default.

## Packages

```sh
tuar add PlotPhyloTree                         # from Julia's General registry
tuar add https://github.com/EvoArt/OrdinaryDiffEqTuar
tuar status
```

or `using Pkg; Pkg.add("...")` in code. Tuar downloads packages itself, compiled libraries
included, into `~/.tuar`. It reads and writes the same `Project.toml` and `Manifest.toml` as
Julia, but does not need Julia. Packages written for Julia load if they keep to what Tuar has:
many do not.

## Notebooks

```sh
tuar notebook analysis.tuar                    # in the browser
tuar export analysis.tuar -o pages             # as a web page
```

A notebook is a plain text file, and changing a cell reruns the cells that depend on it. There are
notebooks for [Statistical Rethinking](https://evoart.github.io/statistical-rethinking-tuar/) and
[Bayesian Data Analysis](https://evoart.github.io/bda-tuar/).

## What is in it

- **Models:** `lm` and `glm` with formulas, and `brm` (Bayesian regression in the style of brms,
  sampled with NUTS). `@model` and `sample`, as in Turing.jl, for any other Bayesian model, with
  `loo`, `waic` and `hpdi`.
- **Distributions and random numbers** following Distributions.jl and Julia's generators.
- **Automatic differentiation:** `gradient`, `jacobian`, `hessian`, `jvp`, `vjp`.
- **Data frames, CSV and plots** for the terminal and the browser, saved as SVG, PDF, PNG, TikZ or
  CeTZ.
- **PracticalProbability:** symbolic probability, causal graphs, discrete Bayesian networks,
  information measures and finite Markov chains. Load it with `using PracticalProbability`.
- **Machine learning:** trees, forests, boosting, BART, Gaussian processes, neural networks, elastic
  net and nearest neighbours, all with the same `fit`, `predict` and `evaluate`. Also k-means, principal
  components, prediction intervals (`Conformal`) and SHAP values.
- **C libraries:** `ccall`, `@ccall` and Julia's `_jll` packages. [Plotato](https://github.com/cvanelteren/plotato)
  runs from its Julia source.
- **Interop:** `interop/TuarCall.jl` (call Tuar from Julia), `interop/R/TuarCall` (call Tuar from
  R), and `jl"..."` (call Julia from Tuar).
- **R packages:** `tuar build --r` compiles Tuar code to portable C that an R package builds with
  no Tuar or Julia needed to install it (`examples/rpkg/tuarkernels`).
- **WebAssembly:** the interpreter builds for browsers and as a Typst plugin. `bash tools/wasm/test.sh` builds
  both and runs the test programs in them (needs Node 22). To run a notebook in the browser itself:
  `tuar notebook file.tuar --wasm target/wasm32-wasip1/release/tuar_wasm.wasm`.

There are complete scripts in `examples/`.

## Arrays on the GPU

`gpu(x)` copies an array to an NVIDIA GPU and `cpu(x)` brings it back. Whole-array code in between is
unchanged, and so are its gradients. For a Bayesian model, pass the data with `gpu`:

```julia
@model function logreg(X, y)
    b ~ filldist(Normal(0, 1), size(X, 2))
    y .~ BernoulliLogit.(X * b)
end

X = randn(50_000, 10)
y = rand(50_000) .< 0.5
chain = sample(logreg(gpu(X), gpu(y)), NUTS(), 1000)
```

`brm`, `NeuralNet` and `GP` take `gpu = true` instead. Times in ms on a V100, against two threads of a
Xeon Gold 6130 (`bench/results/gpu`):

| | rows | CPU | GPU |
|---|---|---|---|
| gradient, logistic regression with 10 predictors | 1,000 | 0.04 | 0.07 |
| | 1,000,000 | 59 | 0.44 |
| gradient, `brm` Poisson model with two group terms | 1,000,000 | 22 | 1.4 |
| whole fit, `GP` with 5 predictors | 3,000 | 18,300 | 1,180 |

Small regressions are faster on the CPU, as the first row shows.

This needs the NVIDIA driver and a CUDA toolkit no newer than the driver supports, but nothing extra
when building Tuar. Set `TUAR_CUDA` to the toolkit's folder if it is not found (before version 11, also add its
`lib64` to `LD_LIBRARY_PATH`). So far it has been run only on Linux, on a V100 with CUDA 10.0. Reading
single elements of a GPU array (`x[i]`) is an error, and trees do not train there.

## PracticalProbability

```julia
using PracticalProbability

@rv X Y
query = P(X | Y)
println(bayes(query))

bn = BayesNet(X => [0.6, 0.4], (Y | X) => [0.9 0.2; 0.1 0.8])
println(compute(P(X(1) | Y(1)), bn))  # ≈ 0.871

savefig("graph.svg", dagplot(dag(bn)))
```

The module is bundled with Tuar and runs without Julia or a package environment. It uses
`Float64` probability tables and Tuar plots. The Julia package's exact rational arithmetic,
model-reading and plotting backend extensions, and APIs for transformations, Gaussian models,
counterfactuals and transportability remain unported.

## How it differs from Julia

- **Arrays are values.** `y = x` is an independent copy (made lazily). A function whose name ends
  in `!` writes every argument it changes in place back to the caller's variables. Other functions
  change only their own copy.
- **Closures capture by value.** A closure cannot assign to a variable outside it, or change an array
  it captured: use a `Ref`, or return the new value.
- **Closed dispatch.** You can add methods to standard-library functions only for your own types.
- **Not there yet:** views that share memory with their array, `Float32` and complex numbers.

## Tests

```sh
cargo build --release && cargo test --release
```

Programs in `tests/run` must print exactly what Julia 1.11 prints.

## Licence

[MIT](LICENSE). Tuar includes code ported from other projects: see
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
