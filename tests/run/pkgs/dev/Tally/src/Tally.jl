module Tally

using Greet
import Greet: greet

export Counts, count_words, mean

struct Counts
    words::Vector{String}
    n::Vector{Int}
end

function count_words(text::String)
    words = String[]
    n = Int[]
    for w in split(text)
        w = lowercase(String(w))
        i = findfirst(==(w), words)
        if i === nothing
            push!(words, w)
            push!(n, 1)
        else
            n[i] += 1
        end
    end
    return Counts(words, n)
end

# extends Greet's function (imported above) for this package's type
greet(c::Counts) = "Hello, $(length(c.words)) distinct words!"

# a package function with a standard-library name: exported, it wins over Statistics' in Main
mean(c::Counts) = sum(c.n) / length(c.n)

Base.show(io::IO, c::Counts) = print(io, "Counts(", length(c.words), " words)")

welcome(name) = greet(Person(name))

end
