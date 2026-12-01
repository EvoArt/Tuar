using TuarCall
using Test

@testset "TuarCall" begin
    @testset "values both ways" begin
        @test tuareval("1 + 2") === 3
        @test tuareval("1.5 * 2") === 3.0
        @test tuareval("\"hé\" * \"llo\"") == "héllo"
        @test tuareval(":sym") === :sym
        @test tuareval("'x'") === 'x'
        @test tuareval("nothing") === nothing
        @test tuareval("true") === true
        @test tuareval("[1.0, 2.0, 3.0]") == [1.0, 2.0, 3.0]
        @test tuareval("[1.0, 2.0, 3.0]") isa Vector{Float64}
        @test tuareval("[1, 2, 3]") isa Vector{Int64}
        @test tuareval("[true, false]") == [true, false]
        @test tuareval("[1 2; 3 4]") == [1 2; 3 4]
        @test tuareval("[\"a\", \"b\"]") == ["a", "b"]
        @test tuareval("(1, \"a\", 2.5)") == (1, "a", 2.5)
        @test tuareval("(a = 1, b = [1.0, 2.0])") == (a = 1, b = [1.0, 2.0])
        @test tuareval("1:5") === 1:5
        @test tuareval("1:2:9") === 1:2:9
        @test tuarcall(:sum, [1.0, 2.0, 3.5]) == 6.5
        @test tuarcall("maximum", [3, 9, 2]) == 9
        @test tuarcall(:round, 2.567; digits = 1) == 2.6
        x = randn(100)
        @test tuarcall(:sum, x) ≈ sum(x)
        @test Tuar.mean([1.0, 2.0, 4.0]) ≈ 7 / 3
        @test tuarcall(:identity, Float32[1, 2]) == [1.0, 2.0]
        @test tuarcall(:identity, Int32[1, 2]) == [1, 2]
        @test tuarcall(:identity, [1.0 2.0; 3.0 4.0]) == [1.0 2.0; 3.0 4.0]
        @test tuarcall(:identity, (x = 1, y = "s")) == (x = 1, y = "s")
        @test tuarcall(:length, [missing, 1.0]) == 2
    end

    @testset "globals and string macro" begin
        tuarassign(:jcall_test_x, [1.0, 2.0, 3.0])
        @test tuareval("sum(jcall_test_x)") == 6.0
        @test tuarget(:jcall_test_x) == [1.0, 2.0, 3.0]
        @test tuar"2 ^ 10" == 1024
        v = [1.0, 2.0]
        @test tuar"sum($v) + $(3 * 2)" == 9.0
    end

    @testset "Tuar objects" begin
        fit = tuar"lm(@formula(y ~ x), DataFrame(x = [1.0, 2.0, 3.0, 4.0], y = [2.1, 3.9, 6.2, 7.8]))"
        @test fit isa TuarObject
        c = tuarcall(:coef, fit)
        @test length(c) == 2
        @test c[2] ≈ 1.94 atol = 1e-8
        @test occursin("x", sprint(show, MIME"text/plain"(), fit))
        f = tuareval("x -> 3x")
        @test f(2) == 6
        @test tuarcall(:map, f, [1, 2]) == [3, 6]
        nt = tuar"struct TuarCallPt; a; b; end; TuarCallPt(1, [2.0])"
        @test nt.a == 1
        @test tuarconvert(nt) == (a = 1, b = [2.0])
        @test :a in propertynames(nt)
    end

    @testset "Julia objects in Tuar (callbacks)" begin
        tuarassign(:jl_double, x -> 2x)
        @test tuareval("jl_double(21)") == 42
        @test tuareval("map(jl_double, [1, 2, 3])") == [2, 4, 6]
        tuarassign(:jl_dict, Dict("a" => 1))
        @test tuareval("jl_dict[\"a\"]") == 1
        @test tuareval("length(jl_dict)") == 1
        # Tuar calls Julia, which calls Tuar again
        tuarassign(:jl_twice, f -> f(f(1)))
        @test tuareval("jl_twice(x -> x + 10)") == 21
        # julia_eval from Tuar, when Tuar is running inside Julia, goes to this Julia
        @test tuareval("julia_eval(\"1 + 1\")") == 2
        @test tuareval("Julia.sum([1, 2, 3])") == 6
    end

    @testset "data frames" begin
        df = tuareval("DataFrame(a = [1, 2, 3], b = [\"x\", \"y\", \"z\"])")
        # without DataFrames.jl loaded: a column table
        @test df == (a = [1, 2, 3], b = ["x", "y", "z"])
    end

    @testset "errors" begin
        @test_throws TuarError tuareval("error(\"boom\")")
        e = try
            tuareval("undefined_thing_xyz + 1")
        catch e
            e
        end
        @test e isa TuarError && occursin("undefined_thing_xyz", e.msg)
        @test tuareval("1 + 1") == 2   # still works after an error
        @test_throws TuarError tuareval("jl_fail()") # undefined
        tuarassign(:jl_throws, () -> error("from Julia"))
        e2 = try
            tuareval("jl_throws()")
        catch e
            e
        end
        @test e2 isa TuarError && occursin("from Julia", e2.msg)
    end

    @testset "output" begin
        # Tuar's println reaches Julia's stdout
        out = mktemp() do path, io
            redirect_stdout(io) do
                tuareval("println(\"hello from Tuar\")")
            end
            close(io)
            read(path, String)
        end
        @test occursin("hello from Tuar", out)
    end

    @testset "handles are released" begin
        GC.gc()
        tuareval("nothing")
        n0 = tuareval("_interop_live()")
        for i in 1:50
            tuareval("x -> x + $i")
        end
        GC.gc(); GC.gc()
        tuareval("nothing")
        @test tuareval("_interop_live()") <= n0 + 2
    end
end
