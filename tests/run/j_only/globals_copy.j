# An earlier copy of a global does not see a later write (J arrays are values).
g = [1.0, 2.0]
y = g
setg() = (g[1] = 5.0; nothing)
setg()
println(g, " ", y)
