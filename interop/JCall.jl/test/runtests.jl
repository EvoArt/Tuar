using JCall
using Test

@testset "JCall" begin
    @testset "values both ways" begin
        @test jeval("1 + 2") === 3
        @test jeval("1.5 * 2") === 3.0
        @test jeval("\"hé\" * \"llo\"") == "héllo"
        @test jeval(":sym") === :sym
        @test jeval("'x'") === 'x'
        @test jeval("nothing") === nothing
        @test jeval("true") === true
        @test jeval("[1.0, 2.0, 3.0]") == [1.0, 2.0, 3.0]
        @test jeval("[1.0, 2.0, 3.0]") isa Vector{Float64}
        @test jeval("[1, 2, 3]") isa Vector{Int64}
        @test jeval("[true, false]") == [true, false]
        @test jeval("[1 2; 3 4]") == [1 2; 3 4]
        @test jeval("[\"a\", \"b\"]") == ["a", "b"]
        @test jeval("(1, \"a\", 2.5)") == (1, "a", 2.5)
        @test jeval("(a = 1, b = [1.0, 2.0])") == (a = 1, b = [1.0, 2.0])
        @test jeval("1:5") === 1:5
        @test jeval("1:2:9") === 1:2:9
        @test jcall(:sum, [1.0, 2.0, 3.5]) == 6.5
        @test jcall("maximum", [3, 9, 2]) == 9
        @test jcall(:round, 2.567; digits = 1) == 2.6
        x = randn(100)
        @test jcall(:sum, x) ≈ sum(x)
        @test J.mean([1.0, 2.0, 4.0]) ≈ 7 / 3
        @test jcall(:identity, Float32[1, 2]) == [1.0, 2.0]
        @test jcall(:identity, Int32[1, 2]) == [1, 2]
        @test jcall(:identity, [1.0 2.0; 3.0 4.0]) == [1.0 2.0; 3.0 4.0]
        @test jcall(:identity, (x = 1, y = "s")) == (x = 1, y = "s")
        @test jcall(:length, [missing, 1.0]) == 2
    end

    @testset "globals and string macro" begin
        jassign(:jcall_test_x, [1.0, 2.0, 3.0])
        @test jeval("sum(jcall_test_x)") == 6.0
        @test jget(:jcall_test_x) == [1.0, 2.0, 3.0]
        @test j"2 ^ 10" == 1024
        v = [1.0, 2.0]
        @test j"sum($v) + $(3 * 2)" == 9.0
    end

    @testset "J objects" begin
        fit = j"lm(@formula(y ~ x), DataFrame(x = [1.0, 2.0, 3.0, 4.0], y = [2.1, 3.9, 6.2, 7.8]))"
        @test fit isa JObject
        c = jcall(:coef, fit)
        @test length(c) == 2
        @test c[2] ≈ 1.94 atol = 1e-8
        @test occursin("x", sprint(show, MIME"text/plain"(), fit))
        f = jeval("x -> 3x")
        @test f(2) == 6
        @test jcall(:map, f, [1, 2]) == [3, 6]
        nt = j"struct JCallPt; a; b; end; JCallPt(1, [2.0])"
        @test nt.a == 1
        @test jconvert(nt) == (a = 1, b = [2.0])
        @test :a in propertynames(nt)
    end

    @testset "Julia objects in J (callbacks)" begin
        jassign(:jl_double, x -> 2x)
        @test jeval("jl_double(21)") == 42
        @test jeval("map(jl_double, [1, 2, 3])") == [2, 4, 6]
        jassign(:jl_dict, Dict("a" => 1))
        @test jeval("jl_dict[\"a\"]") == 1
        @test jeval("length(jl_dict)") == 1
        # J calls Julia, which calls J again
        jassign(:jl_twice, f -> f(f(1)))
        @test jeval("jl_twice(x -> x + 10)") == 21
        # julia_eval from J, when J is running inside Julia, goes to this Julia
        @test jeval("julia_eval(\"1 + 1\")") == 2
        @test jeval("Julia.sum([1, 2, 3])") == 6
    end

    @testset "data frames" begin
        df = jeval("DataFrame(a = [1, 2, 3], b = [\"x\", \"y\", \"z\"])")
        # without DataFrames.jl loaded: a column table
        @test df == (a = [1, 2, 3], b = ["x", "y", "z"])
    end

    @testset "errors" begin
        @test_throws JError jeval("error(\"boom\")")
        e = try
            jeval("undefined_thing_xyz + 1")
        catch e
            e
        end
        @test e isa JError && occursin("undefined_thing_xyz", e.msg)
        @test jeval("1 + 1") == 2   # still works after an error
        @test_throws JError jeval("jl_fail()") # undefined
        jassign(:jl_throws, () -> error("from Julia"))
        e2 = try
            jeval("jl_throws()")
        catch e
            e
        end
        @test e2 isa JError && occursin("from Julia", e2.msg)
    end

    @testset "output" begin
        # J's println reaches Julia's stdout
        out = mktemp() do path, io
            redirect_stdout(io) do
                jeval("println(\"hello from J\")")
            end
            close(io)
            read(path, String)
        end
        @test occursin("hello from J", out)
    end

    @testset "handles are released" begin
        GC.gc()
        jeval("nothing")
        n0 = jeval("_interop_live()")
        for i in 1:50
            jeval("x -> x + $i")
        end
        GC.gc(); GC.gc()
        jeval("nothing")
        @test jeval("_interop_live()") <= n0 + 2
    end
end
