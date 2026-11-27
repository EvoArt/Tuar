# String(::Vector{Char}), textwidth, and findfirst/findlast/findall over strings (byte indices)
s = String(['a', 'b', 'c'])
println(s, " ", typeof(s), " ", length(s))
println(String(Char[]) == "", " ", String(:sym), " ", String("x"))
println(String(collect("héllo")))
println(String(fill('─', 4)))

for c in ['a', 'é', '●', '━', '┊', '中', '가', 'Ａ', '😀', '́', '​', '\n', '\t', '­', 'α', 'ж']
    print(textwidth(c), " ")
end
println()
println(textwidth(""), " ", textwidth("hello"), " ", textwidth("áb中"), " ", textwidth("年齢 age"), " ", textwidth("──●━─"))

h = "héllo wörld"
println(findfirst('l', h), " ", findlast('l', h), " ", findfirst('z', h) === nothing, " ", findlast('z', h) === nothing)
println(findfirst('ö', h), " ", h[findfirst('ö', h)], " ", findall('l', h), " ", findall(isequal('o'), h))
println(findfirst(c -> c == 'w', h), " ", findlast(isspace, h), " ", findfirst(==('h'), h))
println(findfirst("ll", "hello"), " ", findfirst("ö", h), " ", findlast("l", h), " ", findfirst("xyz", h) === nothing)
println(findfirst("wö", h), " ", findlast("o", "foo boo"), " ", findfirst("", "abc"))
println(findfirst('.', "12.5"), " ", findfirst('.', "125") === nothing, " ", findfirst([false, true, true]), " ", findlast(>(2), [1, 3, 5, 0]))
println(findall(iseven, [1, 2, 4, 5]), " ", findall([true, false, true]))
