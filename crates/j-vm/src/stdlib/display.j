# Rich display of statistical results (models, tests): rounded tables, a forest plot of intervals,
# and colour that carries meaning. In the style of PracticalBayesianRegression's fit summaries.
#
# Colour is never only decoration:
#  - an effect estimate and its interval glyph are blue when the interval lies above zero, orange
#    when below, grey when it covers zero;
#  - elsewhere only problems are lit, so they stand out.
# The interval column draws the rows of a table on one shared axis with a zero tick (a forest
# plot, so effects compare at a glance). When the rows' scales are too different for that (slopes
# of predictors in different units), each row gets its own axis and the caption says so.
#
# Escape codes are written only by `display` on a colour terminal (`_display_color()`, set by the
# CLI); `show`, `print`, `string` and redirected output get plain text. Columns are dropped (the
# interval picture first) when a table would be wider than the terminal (`_display_width()`).

# xterm-256 indices: they look the same in every modern terminal, whereas the 16 named colours are
# re-themed per terminal (plain "blue" is unreadable on many dark themes)
const _UI_POS = 75
const _UI_NEG = 209
const _UI_NULL = 246
const _UI_HEAD = 117
const _UI_KEY = 245
const _UI_RULE = 240
const _UI_GOOD = 114
const _UI_WARN = 221

struct _UI
    color::Bool
    width::Int
end
_ui_plain() = _UI(false, 1 << 40)
_ui_display() = _UI(_display_color(), _display_width())

# `s` in an xterm-256 colour (0: the default) and/or bold, or plain `s` without colour
function _sty(ui::_UI, s; color = 0, bold = false)
    ui.color || return string(s)
    pre = (bold ? "\e[1m" : "") * (color == 0 ? "" : "\e[38;5;" * string(color) * "m")
    return isempty(pre) ? string(s) : string(pre, s, "\e[0m")
end

# visible width in terminal columns: escape sequences take no room, wide (CJK) characters two
function _vlen(s)
    n = 0
    esc = false
    for c in s
        if esc
            c == 'm' && (esc = false)
        elseif c == '\e'
            esc = true
        else
            n += textwidth(c)
        end
    end
    return n
end
_vlpad(s, w) = repeat(" ", max(0, w - _vlen(s))) * s
_vrpad(s, w) = s * repeat(" ", max(0, w - _vlen(s)))

# glyphs, each with its own colour (0: default), written as runs of one colour
function _glyphs(ui::_UI, g, c)
    b = IOBuffer()
    n = length(g)
    k = 1
    while k <= n
        j = k
        while j < n && c[j + 1] == c[k]
            j += 1
        end
        s = String(g[k:j])
        print(b, c[k] == 0 ? s : _sty(ui, s; color = c[k]))
        k = j + 1
    end
    return String(take!(b))
end

# ------------------------------------------------------------------------------------ numbers

_fixed(x, d) = isfinite(x) ? @sprintf("%.*f", d, x) : string(x)

# decimals that show `x` to `n` significant digits, 0 to 6
function _digits_for(x, n)
    (isfinite(x) && x != 0) || return 2
    return clamp(n - 1 - floor(Int, log10(abs(x))), 0, 6)
end

# `x` to `n` significant digits (all of its integer digits), scientific when very large or small
function _sig(x, n)
    isfinite(x) || return string(x)
    x != 0 && (abs(x) >= 1e7 || abs(x) < 1e-5) && return @sprintf("%.*e", n - 1, x)
    return _fixed(x, _digits_for(x, n))
end

# p-values: three decimals, then "<0.001", "<1e-4", ... (as R and StatsBase)
function _pval(p)
    isnan(p) && return "NaN"
    p >= 1e-3 && return @sprintf("%.3f", p)
    p < 1e-300 && return "<1e-300"
    k = floor(Int, -log10(p))
    return k <= 3 ? "<0.001" : "<1e-" * string(k)
end

# Numbers aligned on their decimal points: `plain` are the numbers' text (one column), `shown`
# the same text, possibly styled. Text without a point aligns at its end.
function _dalign(plain, shown)
    ip = Int[]
    for s in plain
        k = findfirst('.', s)
        push!(ip, k === nothing ? length(s) : k - 1)
    end
    fp = [length(plain[i]) - ip[i] for i in 1:length(plain)]
    wi = maximum(ip; init = 0)
    wf = maximum(fp; init = 0)
    return [repeat(" ", wi - ip[i]) * shown[i] * repeat(" ", wf - fp[i]) for i in 1:length(plain)]
end

# ------------------------------------------------------------------------------------- forest

const _FOREST_W = 17

# rows whose intervals would be shorter than this on a shared axis get their own axes
const _MIN_INTERVAL_CHARS = 2

_axpos(v, ax, W) = clamp(1 + round(Int, (v - ax[1]) / (ax[2] - ax[1]) * (W - 1)), 1, W)

# the axis shared by a table's rows, from their intervals `q = (lo, lo50, mid, hi50, hi)`; zero is
# always on it
function _axis(qs)
    lo = min(0.0, minimum(q -> q[1], qs))
    hi = max(0.0, maximum(q -> q[5], qs))
    return hi > lo ? (lo, hi) : (lo - 1.0, hi + 1.0)
end

# a row's own axis: its interval, plus zero when zero is near enough to show without squashing
# the interval (otherwise an arrow at the edge points to it)
function _row_axis(q)
    lo = q[1]
    hi = q[5]
    w = hi - lo
    w > 0 || return (lo - 1.0, hi + 1.0)
    lo - 2w <= 0 && 0 <= hi + 2w && return (min(lo, 0.0) - 0.05w, max(hi, 0.0) + 0.05w)
    return (lo - 0.1w, hi + 0.1w)
end

# true when every interval spans enough characters on the shared axis `ax`
function _shared_axis_ok(qs, ax)
    for q in qs
        (q[5] - q[1]) / (ax[2] - ax[1]) * (_FOREST_W - 1) >= _MIN_INTERVAL_CHARS || return false
    end
    return true
end

# ──━━━●━━── : thin the wide interval, thick the 50% interval, dot the estimate; ┊ marks zero
function _forest(ui::_UI, q, ax, col)
    W = _FOREST_W
    g = fill(' ', W)
    c = zeros(Int, W)
    for k in _axpos(q[1], ax, W):_axpos(q[5], ax, W)
        g[k] = '─'
        c[k] = col
    end
    for k in _axpos(q[2], ax, W):_axpos(q[4], ax, W)
        g[k] = '━'
        c[k] = col
    end
    if ax[1] <= 0 && 0 <= ax[2]
        z = _axpos(0.0, ax, W)
        g[z] = g[z] == '─' ? '┼' : g[z] == '━' ? '╋' : '┊'
        g[z] == '┊' && (c[z] = _UI_RULE)
    end
    if ax[1] > 0 && g[1] == ' '          # zero is off to the left
        g[1] = '◂'
        c[1] = _UI_RULE
    end
    if ax[2] < 0 && g[W] == ' '          # ... or to the right
        g[W] = '▸'
        c[W] = _UI_RULE
    end
    m = _axpos(q[3], ax, W)
    g[m] = '●'
    c[m] = col
    return _glyphs(ui, g, c)
end

function _short(x)
    r = round(x; sigdigits = 2)
    return isinteger(r) && abs(r) < 1e6 ? string(Int(r)) : string(r)
end

# the shared axis, under the interval column's label: low end, 0, high end
function _axis_caption(ax)
    W = _FOREST_W
    g = fill(' ', W)
    # an end within half a glyph of zero is drawn at zero, so it is labelled 0
    half = (ax[2] - ax[1]) / (W - 1) / 2
    a = abs(ax[1]) < half ? "0" : _short(ax[1])
    b = abs(ax[2]) < half ? "0" : _short(ax[2])
    _put!(g, a, 1)
    _put!(g, b, W - length(b) + 1)
    if ax[1] < 0 && 0 < ax[2]
        z = _axpos(0.0, ax, W)
        length(a) + 1 < z && z < W - length(b) && _put!(g, "0", z)
    end
    return String(g)
end

# write the characters of `s` into `g` from index `at`, clipped to `g`
function _put!(g, s, at)
    k = 0
    for ch in s
        1 <= at + k && at + k <= length(g) && (g[at + k] = ch)
        k += 1
    end
    return g
end

# ------------------------------------------------------------------------------------- layout

# A rounded table: row labels, then data columns (`cols[j]`: the cells of column j, plain or
# styled) under header rows (`heads[r][j]`); `align[j]` is :l or :r.
function _table(ui::_UI, labels, heads, cols, align)
    lw = maximum(_vlen, labels; init = 0)
    nc = length(cols)
    ws = [max(maximum(_vlen, cols[j]; init = 0), maximum(h -> _vlen(h[j]), heads; init = 0)) for j in 1:nc]
    dw = sum(ws) + 2 * (nc - 1)
    rule = s -> _sty(ui, s; color = _UI_RULE)
    pad = (s, j) -> align[j] == :l ? _vrpad(s, ws[j]) : _vlpad(s, ws[j])
    bar = rule("│")
    line = (lab, cells) -> bar * " " * _vrpad(lab, lw) * " " * bar * " " * join([pad(cells[j], j) for j in 1:nc], "  ") * " " * bar
    hr = (l, m, r) -> rule(l * repeat("─", lw + 2) * m * repeat("─", dw + 2) * r)
    b = IOBuffer()
    println(b, hr("╭", "┬", "╮"))
    for h in heads
        println(b, line("", h))
    end
    println(b, hr("├", "┼", "┤"))
    for i in 1:length(labels)
        println(b, line(labels[i], [cols[j][i] for j in 1:nc]))
    end
    print(b, hr("╰", "┴", "╯"))
    return String(take!(b))
end

_table_width(t) = _vlen(first(split(t, '\n')))

# "── Title ─────" across `width`
function _section(ui::_UI, title, width)
    t = " " * title * " "
    return _sty(ui, "──"; color = _UI_RULE) * _sty(ui, t; color = _UI_HEAD, bold = true) *
           _sty(ui, repeat("─", max(2, width - 2 - textwidth(t))); color = _UI_RULE)
end

# a key of the header block, right-aligned in a fixed column
_ui_key(ui::_UI, k) = _sty(ui, lpad(k, 8) * "  "; color = _UI_KEY)

# `items` (already styled) joined with " · ", wrapped into lines of at most `width`
function _ui_items(ui::_UI, items, width)
    sep = _sty(ui, " · "; color = _UI_RULE)
    lines = String[]
    cur = ""
    for s in items
        if cur == ""
            cur = " " * s
        elseif _vlen(cur) + 3 + _vlen(s) <= width
            cur = cur * sep * s
        else
            push!(lines, cur)
            cur = " " * s
        end
    end
    cur == "" || push!(lines, cur)
    return join(lines, "\n")
end
