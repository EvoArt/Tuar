# Packages found through this directory's Project.toml / Manifest.toml (dev/Greet, dev/Tally).
# Julia: julia --project=tests/run/pkgs tests/run/pkgs/using_packages.j

using Tally
import Greet

c = count_words("the cat and the hat and the bat")
println(c)
println(c.words)
println(c.n)
println(mean(c))
println(Greet.greet(c))
println(Greet.greet(Greet.Person("Ada")))
println(Greet.shout(Greet.Person("Ada")))
println(Tally.welcome("Grace"))
println(Greet.initialized)

using Greet: Person
println(Person("Lin") isa Greet.Person)
