"""
A tiny package: a type, exported and unexported functions, an included file, `__init__`.
"""
module Greet

export Person, greet

struct Person
    name::String
end

"""
    greet(p)

Say hello.
"""
greet(p::Person) = "Hello, $(p.name)!"

include("loud.jl")

initialized = false

function __init__()
    global initialized = true
end

end # module Greet
