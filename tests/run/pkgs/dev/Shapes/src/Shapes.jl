"""
A package with no dependencies: the trigger of Greet's extension.
"""
module Shapes

struct Square
    side::Float64
end

area(s::Square) = s.side^2

end # module Shapes
