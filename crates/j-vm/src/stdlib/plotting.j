# Small immutable plot descriptions. The SVG backend is _plot_svg in Rust.
# API and statistical plot shapes are adapted from PracticalBayesPlot.jl (MIT).

struct PlotSeries
    x::Vector{Float64}
    y::Vector{Float64}
    kind::Symbol
    color::String
    label::String
end

struct Plot
    series
    title::String
    xlabel::String
    ylabel::String
    width::Int
    height::Int
end

struct PlotFigure
    panels
    cols::Int
    width::Int
    height::Int
    title::String
end

# 3D: x, y, z are coordinates; a surface stores z column-major over length(x) × length(y)
# (z[i, j] at x[i], y[j]) with nx = length(x), point and line series have nx = 0.
struct PlotSeries3
    x::Vector{Float64}
    y::Vector{Float64}
    z::Vector{Float64}
    nx::Int
    kind::Symbol
    color::String
    label::String
end

struct Plot3
    series
    title::String
    xlabel::String
    ylabel::String
    zlabel::String
    azimuth::Float64
    elevation::Float64
    width::Int
    height::Int
end

_plot_color(c) = string(c)
_plot_xy(x, y) = (xx = Float64.(x); yy = Float64.(y); length(xx) == length(yy) || throw(DimensionMismatch("plot x and y must have the same length")); (xx, yy))

function scatter(x, y; color = "#0072B2", label = "", title = "", xlabel = "", ylabel = "", width = 640, height = 400)
    xx, yy = _plot_xy(x, y)
    Plot(Any[PlotSeries(xx, yy, :scatter, _plot_color(color), string(label))], string(title), string(xlabel), string(ylabel), Int(width), Int(height))
end

function lines(x, y; color = "#0072B2", label = "", title = "", xlabel = "", ylabel = "", width = 640, height = 400)
    xx, yy = _plot_xy(x, y)
    Plot(Any[PlotSeries(xx, yy, :lines, _plot_color(color), string(label))], string(title), string(xlabel), string(ylabel), Int(width), Int(height))
end

lines(y; kwargs...) = lines(1:length(y), y; kwargs...)

function scatter(p::Plot, x, y; color = "#D55E00", label = "")
    xx, yy = _plot_xy(x, y)
    s = copy(p.series)
    push!(s, PlotSeries(xx, yy, :scatter, _plot_color(color), string(label)))
    Plot(s, p.title, p.xlabel, p.ylabel, p.width, p.height)
end

function lines(p::Plot, x, y; color = "#D55E00", label = "")
    xx, yy = _plot_xy(x, y)
    s = copy(p.series)
    push!(s, PlotSeries(xx, yy, :lines, _plot_color(color), string(label)))
    Plot(s, p.title, p.xlabel, p.ylabel, p.width, p.height)
end

# plot draws lines, as Plots.jl does; scatter is explicit.
plot(x, y; kwargs...) = lines(x, y; kwargs...)

plot(y; kwargs...) = lines(y; kwargs...)

function _plot3_points(x, y, z)
    xx, yy = _plot_xy(x, y)
    zz = Float64.(z)
    length(zz) == length(xx) || throw(DimensionMismatch("plot x, y and z must have the same length"))
    (xx, yy, zz)
end

function _plot3_grid(x, y, z)
    xx = Float64.(x)
    yy = Float64.(y)
    zz = z isa Function ? [Float64(z(a, b)) for a in xx, b in yy] : Float64.(z)
    size(zz) == (length(xx), length(yy)) || throw(DimensionMismatch("surface z must be length(x) × length(y)"))
    length(xx) >= 2 && length(yy) >= 2 || throw(ArgumentError("surface needs at least a 2 × 2 grid"))
    (xx, yy, vec(zz))
end

_plot3(s, title, xlabel, ylabel, zlabel, azimuth, elevation, width, height) =
    Plot3(Any[s], string(title), string(xlabel), string(ylabel), string(zlabel), Float64(azimuth), Float64(elevation), Int(width), Int(height))

_plot3_add(p::Plot3, s) = (v = copy(p.series); push!(v, s); Plot3(v, p.title, p.xlabel, p.ylabel, p.zlabel, p.azimuth, p.elevation, p.width, p.height))

function scatter3(x, y, z; color = "#0072B2", label = "", title = "", xlabel = "x", ylabel = "y", zlabel = "z", azimuth = -37.5, elevation = 30, width = 640, height = 520)
    xx, yy, zz = _plot3_points(x, y, z)
    _plot3(PlotSeries3(xx, yy, zz, 0, :scatter, _plot_color(color), string(label)), title, xlabel, ylabel, zlabel, azimuth, elevation, width, height)
end

function lines3(x, y, z; color = "#0072B2", label = "", title = "", xlabel = "x", ylabel = "y", zlabel = "z", azimuth = -37.5, elevation = 30, width = 640, height = 520)
    xx, yy, zz = _plot3_points(x, y, z)
    _plot3(PlotSeries3(xx, yy, zz, 0, :lines, _plot_color(color), string(label)), title, xlabel, ylabel, zlabel, azimuth, elevation, width, height)
end

# color = "viridis" colours each face by height; a #RRGGBB or name gives one fill colour.
function surface(x, y, z; color = "viridis", label = "", title = "", xlabel = "x", ylabel = "y", zlabel = "z", azimuth = -37.5, elevation = 30, width = 640, height = 520)
    xx, yy, zz = _plot3_grid(x, y, z)
    _plot3(PlotSeries3(xx, yy, zz, length(xx), :surface, _plot_color(color), string(label)), title, xlabel, ylabel, zlabel, azimuth, elevation, width, height)
end

function wireframe(x, y, z; color = "#0072B2", label = "", title = "", xlabel = "x", ylabel = "y", zlabel = "z", azimuth = -37.5, elevation = 30, width = 640, height = 520)
    xx, yy, zz = _plot3_grid(x, y, z)
    _plot3(PlotSeries3(xx, yy, zz, length(xx), :wireframe, _plot_color(color), string(label)), title, xlabel, ylabel, zlabel, azimuth, elevation, width, height)
end

scatter3(p::Plot3, x, y, z; color = "#D55E00", label = "") = (c = _plot3_points(x, y, z); _plot3_add(p, PlotSeries3(c[1], c[2], c[3], 0, :scatter, _plot_color(color), string(label))))
lines3(p::Plot3, x, y, z; color = "#D55E00", label = "") = (c = _plot3_points(x, y, z); _plot3_add(p, PlotSeries3(c[1], c[2], c[3], 0, :lines, _plot_color(color), string(label))))
surface(p::Plot3, x, y, z; color = "viridis", label = "") = (c = _plot3_grid(x, y, z); _plot3_add(p, PlotSeries3(c[1], c[2], c[3], length(c[1]), :surface, _plot_color(color), string(label))))
wireframe(p::Plot3, x, y, z; color = "#D55E00", label = "") = (c = _plot3_grid(x, y, z); _plot3_add(p, PlotSeries3(c[1], c[2], c[3], length(c[1]), :wireframe, _plot_color(color), string(label))))

# The same plot seen from another angle (degrees; azimuth turns about z, elevation tilts up).
camera(p::Plot3; azimuth = p.azimuth, elevation = p.elevation) =
    Plot3(p.series, p.title, p.xlabel, p.ylabel, p.zlabel, Float64(azimuth), Float64(elevation), p.width, p.height)

svg(p::Union{Plot, Plot3, PlotFigure}) = _plot_svg(p)
savefig(path::String, p::Union{Plot, Plot3, PlotFigure}) = (write(path, svg(p)); path)
savefig(p::Union{Plot, Plot3, PlotFigure}, path::String) = savefig(path, p)

Base.show(io::IO, p::Plot) = print(io, "Plot(", length(p.series), " series, ", p.width, "×", p.height, ")")
Base.show(io::IO, p::Plot3) = print(io, "Plot3(", length(p.series), " series, ", p.width, "×", p.height, ")")
Base.show(io::IO, p::PlotFigure) = print(io, "PlotFigure(", length(p.panels), " panels, ", p.width, "×", p.height, ")")

function plot(m::LinearModel; width = 960, height = 420)
    f = Float64.(fitted(m))
    r = Float64.(residuals(m))
    p1 = scatter(f, r; title = "Residuals vs fitted", xlabel = "Fitted", ylabel = "Residual")
    n = length(r)
    q = [quantile(Normal(), (i - 0.5) / n) for i in 1:n]
    p2 = scatter(q, sort(r); title = "Normal Q-Q", xlabel = "Normal quantile", ylabel = "Residual quantile")
    slope = (quantile(r, 0.75) - quantile(r, 0.25)) / (quantile(Normal(), 0.75) - quantile(Normal(), 0.25))
    center = quantile(r, 0.5)
    p2 = lines(p2, [minimum(q), maximum(q)], [center + slope * minimum(q), center + slope * maximum(q)]; color = "#7A8790")
    PlotFigure(Any[p1, p2], 2, Int(width), Int(height), "Linear model diagnostics")
end

function plot(m::GeneralizedLinearModel; width = 960, height = 420)
    f = Float64.(fitted(m))
    r = Float64.(residuals(m))
    p1 = scatter(f, r; title = "Deviance residuals vs fitted", xlabel = "Fitted", ylabel = "Deviance residual")
    p2 = scatter(1:length(r), r; title = "Deviance residuals by observation", xlabel = "Observation", ylabel = "Deviance residual")
    PlotFigure(Any[p1, p2], 2, Int(width), Int(height), "GLM diagnostics")
end

_plot_palette(c) = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"][(c - 1) % 4 + 1]

function traceplot(fit::Union{BrmsFit, NutsChains}; parameter = 1, width = 800, height = 420)
    j = parameter isa String ? findfirst(x -> x == parameter, fit.names) : Int(parameter)
    j === nothing && throw(ArgumentError("unknown parameter: $parameter"))
    1 <= j <= length(fit.names) || throw(ArgumentError("parameter index out of range"))
    size(fit.draws, 1) % fit.chains == 0 || throw(ArgumentError("traceplot: draws are not divisible by chains"))
    n = size(fit.draws, 1) ÷ fit.chains
    p = lines(1:n, fit.draws[1:n, j]; color = _plot_palette(1), label = "Chain 1", title = "Trace: " * fit.names[j], xlabel = "Post-warm-up iteration", ylabel = fit.names[j], width = width, height = height)
    for c in 2:fit.chains
        p = lines(p, 1:n, fit.draws[((c - 1) * n + 1):(c * n), j]; color = _plot_palette(c), label = "Chain $c")
    end
    p
end

# A first posterior predictive check: the observed mean against the distribution
# of replicated means. A density overlay and discrete-count check follow later.
function ppcheck(y::AbstractVector, yrep::AbstractMatrix; width = 720, height = 400)
    size(yrep, 2) == length(y) || throw(DimensionMismatch("yrep needs one column per observation"))
    nr = size(yrep, 1)
    nr > 0 || throw(ArgumentError("yrep has no draws"))
    means = [sum(yrep[i, :]) / length(y) for i in 1:nr]
    obs = sum(y) / length(y)
    p = scatter(1:nr, means; title = "Posterior predictive check: mean", xlabel = "Draw", ylabel = "Mean response", color = "#0072B2", label = "Replicated", width = width, height = height)
    lines(p, [1, nr], [obs, obs]; color = "#D55E00", label = "Observed")
end

ppcheck(fit::BrmsFit; width = 720, height = 400) = ppcheck(fit.model.y, posterior_predict(fit); width = width, height = height)
