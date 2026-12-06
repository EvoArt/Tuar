# Loaded when Greet and Shapes are both loaded (Greet's `[extensions]`).
module GreetShapesExt

using Greet
using Shapes

Greet.greet(s::Shapes.Square) = "Hello, square of area $(Shapes.area(s))!"

end # module GreetShapesExt
