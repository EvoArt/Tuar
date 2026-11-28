# included from Greet.jl: not exported, reached as Greet.shout
shout(p::Person) = uppercase(greet(p))
