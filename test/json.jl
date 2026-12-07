@testset "JSON reader" begin
    parse = GWBayes.parse_json

    @testset "values" begin
        @test parse("null") === nothing
        @test parse("true") === true && parse(" false\n") === false
        @test parse("3") === 3 && parse("-0") === 0 && parse("-12") === -12
        @test parse("3.0") === 3.0 && parse("1e3") === 1000.0 && parse("-2.5E-2") === -0.025
        @test parse("0.1") === 0.1 && parse("1.7976931348623157e308") === floatmax(Float64)
        @test parse("5e-324") === 5.0e-324
        # Integers keep their type, and those beyond 64 bits stay exact.
        @test parse("9223372036854775807") === typemax(Int64)
        @test parse("9223372036854775808") == big(2)^63 && parse("9223372036854775808") isa BigInt
        @test parse("-183971261666130660771596095421684613388") == -big"183971261666130660771596095421684613388"
        # Python writes these literals, which standard JSON has not.
        @test parse("NaN") === NaN && parse("Infinity") === Inf && parse("-Infinity") === -Inf
        @test isequal(parse("[NaN, Infinity, -Infinity, 1]"), Any[NaN, Inf, -Inf, 1])
        @test parse("\"\"") == "" && parse("\"abc\"") == "abc" && parse("\"abc\"") isa String
        @test parse("[]") == Any[] && parse("{}") == Dict{String, Any}() && parse("{}") isa Dict{String, Any}
        @test parse("[1, 2.5, \"x\", null, [true], {\"a\": []}]") ==
            Any[1, 2.5, "x", nothing, Any[true], Dict{String, Any}("a" => Any[])]
        nested = parse(" {\"a\" : {\"b\" : [1 , 2] , \"c\" : null} ,\r\n\t\"d\" : -1.5 } ")
        @test nested == Dict{String, Any}("a" => Dict{String, Any}("b" => Any[1, 2], "c" => nothing), "d" => -1.5)
        @test nested["a"] isa Dict{String, Any} && nested["a"]["b"] isa Vector{Any}
        # The last of two equal keys holds, as in Python.
        @test parse("{\"a\": 1, \"a\": 2}") == Dict{String, Any}("a" => 2)
        @test parse(SubString("[1, 2] tail", 1, 6)) == Any[1, 2]
        @test parse("[" ^ 500 * "]" ^ 500) isa Vector{Any}
    end

    @testset "strings" begin
        @test parse("\"a\\\"b\\\\c\\/d\\be\\ff\\ng\\rh\\ti\"") == "a\"b\\c/d\be\ff\ng\rh\ti"
        @test parse("\"\\u00e9\\u00E9 \\u20ac\"") == "éé €"
        @test parse("\"\\ud83d\\ude00\"") == "😀"
        @test parse("\"é €😀 \$m\$\"") == "é €😀 \$m\$"
        @test parse("{\"é\": \"\\u0041\"}") == Dict{String, Any}("é" => "A")
        @test parse("\"a\\u0000b\"") == "a\0b"
        long = repeat("xy\\n", 1_000)
        @test parse("\"$long\"") == repeat("xy\n", 1_000)
    end

    @testset "invalid text" begin
        failure(text) = try
            parse(text; source = "result.json")
            ""
        catch error
            error isa ArgumentError || rethrow()
            error.msg
        end
        @test failure("{\"a\": 1,") == "invalid JSON in result.json at byte 9: expected a key in quotes"
        @test failure("[1 2]") == "invalid JSON in result.json at byte 4: expected a comma or the end of the array"
        @test failure("{\"a\": 1 \"b\": 2}") == "invalid JSON in result.json at byte 9: expected a comma or the end of the object"
        @test failure("{\"a\" 1}") == "invalid JSON in result.json at byte 6: expected a colon after the key \"a\""
        @test failure("{a: 1}") == "invalid JSON in result.json at byte 2: expected a key in quotes"
        @test failure("") == "invalid JSON in result.json at byte 1: the text ends where a value is expected"
        @test failure("[1, ") == "invalid JSON in result.json at byte 5: the text ends where a value is expected"
        @test failure("[1, 2] x") == "invalid JSON in result.json at byte 8: unexpected text after the value"
        @test failure("\"abc") == "invalid JSON in result.json at byte 5: the text ends inside a string"
        @test failure("\"a\nb\"") == "invalid JSON in result.json at byte 3: a control character inside a string"
        @test failure("\"a\\qb\"") == "invalid JSON in result.json at byte 4: unknown escape in a string"
        @test failure("\"\\u12g4\"") == "invalid JSON in result.json at byte 4: expected four hexadecimal digits"
        @test failure("\"\\ud83d\"") == "invalid JSON in result.json at byte 8: half of a surrogate pair"
        @test failure("\"\\ude00\"") == "invalid JSON in result.json at byte 8: half of a surrogate pair"
        @test failure("\"\\ud83d\\u0041\"") == "invalid JSON in result.json at byte 14: half of a surrogate pair"
        @test failure("tru") == "invalid JSON in result.json at byte 1: expected true"
        @test failure("nul") == "invalid JSON in result.json at byte 1: expected null"
        @test failure("Nan") == "invalid JSON in result.json at byte 1: expected NaN"
        @test failure("-Inf") == "invalid JSON in result.json at byte 1: expected -Infinity"
        @test failure("-") == "invalid JSON in result.json at byte 1: invalid number \"-\""
        @test failure("1.2.3") == "invalid JSON in result.json at byte 1: invalid number \"1.2.3\""
        @test failure("[1e]") == "invalid JSON in result.json at byte 2: invalid number \"1e\""
        @test failure("'a'") == "invalid JSON in result.json at byte 1: unexpected character '\\''"
        # A number beyond the range of Float64 is not rounded to infinity.
        @test failure("1e400") == "invalid JSON in result.json at byte 1: invalid number \"1e400\""
        @test failure("[1, ]") == "invalid JSON in result.json at byte 5: unexpected character ']'"
        @test failure("\"\xff\"") == "invalid JSON in result.json at byte 2: a string that is not valid UTF-8"
        @test failure("[" ^ 600) == "invalid JSON in result.json at byte 514: nesting deeper than 512 levels"
        @test_throws "invalid JSON in the text at byte 1" parse("?")
    end
end
