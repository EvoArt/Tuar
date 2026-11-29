# Deterministic plotting examples. Run: j examples/plotting.j
# Run from the repository root; the files are written to docs/assets/plotting/.

p = scatter([1.0, 2, 3, 4, 5], [1.3, 2.1, 1.7, 3.5, 4.2];
            title = "A small dataset", xlabel = "Time", ylabel = "Response")
p = lines(p, [1.0, 5.0], [1.0, 4.0]; color = "#D55E00")
savefig("docs/assets/plotting/scatter.svg", p)

X = [1.0 1; 1 2; 1 3; 1 4; 1 5; 1 6; 1 7; 1 8]
y = [1.1, 1.9, 3.4, 3.8, 5.5, 5.7, 7.1, 8.2]
m = lm(X, y)
savefig("docs/assets/plotting/model.svg", plot(m))

df = DataFrame(x = [1.0, 2, 3, 4, 5, 6], y = [1, 1, 2, 3, 5, 8])
g = glm(@formula(y ~ x), df, Poisson())
savefig("docs/assets/plotting/glm.svg", plot(g))

# Synthetic chains keep this example quick and reproducible.
draws = [0.1 1.2; 0.3 1.1; 0.2 1.3; 0.4 1.2; 0.25 1.25; 0.35 1.15;
         0.2 1.1; 0.15 1.25; 0.3 1.2; 0.25 1.15; 0.4 1.3; 0.35 1.2]
c = NutsChains(["slope", "scale"], draws, zeros(12, 7), 2, zeros(2, 2))
savefig("docs/assets/plotting/trace.svg", traceplot(c; parameter = "slope"))

yrep = [1.0 2.0 3.0 4.0; 1.2 2.1 2.8 4.1; 0.9 1.8 3.1 3.9;
        1.1 2.2 3.2 4.2; 0.8 2.0 3.0 4.0]
savefig("docs/assets/plotting/ppcheck.svg", ppcheck([1.0, 2.0, 3.0, 4.0], yrep))

# 3D: a surface coloured by height, a wireframe, and a point cloud seen from two angles.
xs = range(-2, 2; length = 25)
s = surface(xs, xs, (x, y) -> exp(-(x^2 + y^2)) * cos(2x); title = "A damped ripple")
savefig("docs/assets/plotting/surface.svg", s)
savefig("docs/assets/plotting/wireframe.svg",
        wireframe(xs, xs, (x, y) -> x * y * exp(-(x^2 + y^2) / 2); title = "Wireframe", azimuth = 30))
t = range(0, 6pi; length = 200)
h = lines3(cos.(t), sin.(t), t; title = "Helix", label = "path")
h = scatter3(h, cos.(t[1:20:end]), sin.(t[1:20:end]), t[1:20:end]; label = "samples")
savefig("docs/assets/plotting/helix.svg", camera(h; azimuth = 60, elevation = 20))
