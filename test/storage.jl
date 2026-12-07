include("result_helpers.jl")

@testset "Portable results" begin
    @testset "values of settings and metadata" begin
        back(value; lenient = false) =
            GWBayes._decode_value(scrambled(GWBayes._encode_value(value, "metadata", lenient)), "metadata")
        same(a, b) = isequal(a, b) && typeof(a) == typeof(b)

        scalars = (
            true, false, Int8(-3), Int16(7), Int32(-9), 7, typemin(Int64), UInt8(200), UInt16(1), UInt32(2),
            typemax(UInt64), Float32(1.5), 2.5, -0.0, Inf, -Inf, NaN, floatmax(), 5.0e-324, ComplexF32(1, -2),
            ComplexF64(0.5, Inf), "text", "", "é €😀", :symbol, nothing, missing, v"1.2.3-rc1+build",
            big"183971261666130660771596095421684613388", -big(2)^70, GWBayes.Opaque("Main.F", "f"),
        )
        for value in scalars
            @test same(back(value), value)
        end
        arrays = (
            [1.0, 2.0], Float64[], Int32[1 2 3; 4 5 6], reshape(collect(1:24), 2, 3, 4), Bool[true, false],
            ComplexF64[1 + 2im, 3 - 4im], ["a", "é"], ["a" "b" "c"; "d" "e" "f"], UInt8[0x00, 0xff], zeros(0, 3),
        )
        for value in arrays
            @test same(back(value), value)
        end
        # Arrays are stored with the row axis first, as a reader in C order sees them.
        @test GWBayes._encode_value([1 2 3; 4 5 6], "metadata", false).value == [1 4; 2 5; 3 6]
        @test same(back(view([1.0, 2.0, 3.0], 2:3)), [2.0, 3.0])
        @test same(back(SubString("abcdef", 2, 4)), "bcd")

        @test same(back((1, "a", :b, [1.0])), (1, "a", :b, [1.0]))
        @test same(back(()), ())
        @test same(back((b = 1, a = (c = "x", d = (2.5, nothing)))), (b = 1, a = (c = "x", d = (2.5, nothing))))
        @test same(back((;)), (;))
        # Dictionaries load with text keys, and lists that are not arrays of one stored type load as `Any[]`.
        @test same(back(Dict(:b => 1, :a => "x")), Dict{String, Any}("a" => "x", "b" => 1))
        @test same(back(Dict("k" => Dict("inner" => [1, 2]))), Dict{String, Any}("k" => Dict{String, Any}("inner" => [1, 2])))
        @test same(back(Any[1, "a", [1.0], nothing]), Any[1, "a", [1.0], nothing])
        @test same(back([[1.0], [2.0, 3.0]]), Any[[1.0], [2.0, 3.0]])
        @test same(back([:a, :b]), Any[:a, :b])
        @test same(back(Any[]), Any[])

        # Settings that are not plain data are described. Metadata must be plain data.
        @test back(sin; lenient = true) === GWBayes.Opaque("typeof(sin)", "sin")
        @test back((a = (b = Any[sin, 1],),); lenient = true) == (a = (b = Any[GWBayes.Opaque("typeof(sin)", "sin"), 1],),)
        @test back(Dict(1 => 2); lenient = true) isa GWBayes.Opaque
        @test back(Any[1 2; 3 4]; lenient = true) isa GWBayes.Opaque
        @test length(back(collect(1:10_000) .=> 1; lenient = true)) == 10_000
        @test length(back(Ref(rand(100, 100)); lenient = true).text) <= 2_000
        @test sprint(show, GWBayes.Opaque("Main.F", "f")) == "Opaque(Main.F: f)"
        @test_throws "metadata.callback holds a value of type typeof(sin), which a result file cannot store" GWBayes._encode_value(
            (callback = sin,), "metadata", false,
        )
        @test_throws "metadata.a[2] holds a value of type Base.RefValue{Int64}" GWBayes._encode_value(
            (a = Any[1, Ref(1)],), "metadata", false,
        )
        @test_throws "metadata holds a value of type Dict{Int64, Int64}" GWBayes._encode_value(Dict(1 => 2), "metadata", false)
        @test_throws "the name \"a/b\" in metadata cannot be stored" GWBayes._encode_value(
            NamedTuple{(Symbol("a/b"),)}((1,)), "metadata", false,
        )
        @test_throws "the name \"\" in metadata cannot be stored" GWBayes._encode_value(Dict("" => 1), "metadata", false)
        @test_throws "the name \"..\" in metadata.k cannot be stored" GWBayes._encode_value(
            (k = Dict(".." => 1),), "metadata", false,
        )
        @test_throws "metadata has keys that are equal as text" GWBayes._encode_value(Dict{Any, Any}("a" => 1, :a => 2), "metadata", false)

        # Stored values that this version cannot interpret.
        data(value, attributes...) = GWBayes.StoredData(value, attributes...)
        @test_throws "metadata has no attribute kind" GWBayes._decode_value(data(1), "metadata")
        @test_throws "metadata has the unknown kind \"mystery\" for a value of type Int64" GWBayes._decode_value(
            data(1, "kind" => "mystery"), "metadata",
        )
        @test_throws "metadata has the unknown kind \"symbol\" for a value of type Int64" GWBayes._decode_value(
            data(1, "kind" => "symbol"), "metadata",
        )
        @test_throws "metadata has the unknown kind \"integer\" for a value of type String" GWBayes._decode_value(
            data("12x", "kind" => "integer"), "metadata",
        )
        @test_throws "the attribute kind of metadata has type Int64, expected String" GWBayes._decode_value(
            data(1, "kind" => 1), "metadata",
        )
        @test_throws "metadata has the unknown kind \"set\" for a group" GWBayes._decode_value(
            GWBayes.StoredGroup("kind" => "set"), "metadata",
        )
        @test_throws "metadata has no entry 2" GWBayes._decode_value(
            set_child!(GWBayes.StoredGroup("kind" => "list", "length" => 2), "1", data(1, "kind" => "value")), "metadata",
        )
        @test_throws "metadata has no entry b" GWBayes._decode_value(
            set_child!(GWBayes.StoredGroup("kind" => "dict", "keys" => ["a", "b"]), "a", data(1, "kind" => "value")), "metadata",
        )
    end

    @testset "round trip" begin
        result = storage_result()
        loaded = stored_copy(result)
        @test same_result(result, loaded; settings = false)
        @test loaded.native === nothing
        @test loaded.provenance.settings ==
            (draws = 4, tolerance = 1.0e-3, method = :fast, callback = GWBayes.Opaque("typeof(sin)", "sin"), nested = (depth = 1,))
        # A loaded result stores to the same document, described settings included.
        @test same_result(loaded, stored_copy(loaded))
        @test GWBayes._document_checksum(GWBayes._result_document(loaded)) ==
            GWBayes._document_checksum(GWBayes._result_document(result))

        # Columns keep their type, array columns their shape, and fixed parameters are stored once.
        @test loaded.posterior.parameters.count == [3, 1, 4, 1, 5] && loaded.posterior.parameters.count isa Vector{Int}
        @test loaded.posterior.parameters.grid[2] == reshape(collect(1.0:6.0) .+ 20, 2, 3)
        @test loaded.posterior.parameters.template == fill(:fast, 5)
        @test loaded.posterior.parameters.none == fill(nothing, 5)
        @test loaded.weighted.parameters.anchor[5] == [1.0 2.0; 3.0 4.0]
        @test loaded.posterior[3] == result.posterior[3]
        document = GWBayes._result_document(result)
        columns = entry(document, "posterior", "columns")
        @test entry(columns, "scale").value === 2.5
        @test entry(columns, "name").value == "line"
        @test entry(columns, "anchor").value == [1.0 3.0; 2.0 4.0]
        # An array column is stored with one row of the file per sample.
        @test size(entry(columns, "grid").value) == (3, 2, 5)
        @test entry(columns, "grid").value[:, :, 2] == permutedims(result.posterior.parameters.grid[2])
        @test size(entry(columns, "offsets").value) == (2, 5)
        @test parameter_names(loaded.weighted) == parameter_names(result)[1:(end - 1)]
        @test derived_names(loaded) == (:total,)

        # Weights are kept as stored, without a second normalization.
        @test same_bits(loaded.weighted.log_weight, result.weighted.log_weight)
        @test loaded.weighted.log_weight[2] == -Inf
        @test loaded.posterior.log_likelihood == [-1.0, -Inf, 1.0e300, -1.0e300, 0.0]

        # The generator state repeats the stream of the run.
        @test loaded.provenance.initial_rng == Xoshiro(20261401)
        @test rand(copy(loaded.provenance.initial_rng), 3) == rand(Xoshiro(20261401), 3)
        @test loaded.provenance.julia_version == v"1.10.4" && loaded.provenance.gwbayes_version == v"0.0.9-dev"

        minimal = SamplingResult(;
            posterior = Samples((x = [1.0, 2.0],)), sampled_names = [:x], provenance = GWBayes.Provenance(sampler = "reader"),
        )
        loaded = stored_copy(minimal)
        @test same_result(minimal, loaded)
        @test loaded.weighted === nothing && loaded.provenance.initial_rng === nothing
        @test all(ismissing, (loaded.evidence.log_evidence, loaded.evidence.log_evidence_err))
        @test all(ismissing, (loaded.provenance.seed, loaded.provenance.rng_type, loaded.provenance.sampling_time))
        @test loaded.posterior.log_likelihood === nothing && loaded.posterior.chain === nothing
        @test isempty(entry(GWBayes._result_document(minimal), "evidence").attributes)

        for evidence in (
                Evidence(),
                Evidence(log_evidence = -5.0),
                Evidence(log_evidence = -5.0, log_evidence_err = 0.0),
                Evidence(log_bayes_factor = 3.0, log_evidence_err = 0.2),
                Evidence(log_noise_evidence = -8.0),
                Evidence(log_evidence = -Inf, log_noise_evidence = -8.0),
                Evidence(log_evidence = -3.0, log_noise_evidence = -Inf, log_evidence_err = 0.1),
                Evidence(log_evidence = 1.0e300, log_noise_evidence = -1.0e300),
                Evidence(log_evidence = -1.0e308, log_evidence_err = 1.0e-300),
            )
            @test stored_copy(storage_result(; evidence)).evidence === evidence
        end

        for seed in (missing, 0, -1, typemax(Int64), UInt64(20261401), Int32(7))
            loaded = stored_copy(storage_result(; seed))
            @test isequal(loaded.provenance.seed, seed) && typeof(loaded.provenance.seed) == typeof(seed)
        end
    end

    @testset "deterministic documents" begin
        result = storage_result()
        checksum(value) = GWBayes._document_checksum(GWBayes._result_document(value))
        @test checksum(result) == checksum(storage_result())
        @test occursin(r"\Asha256:[0-9a-f]{64}\z", checksum(result))
        @test GWBayes._attribute(GWBayes._result_document(result), "checksum", String, "memory") == checksum(result)

        # Metadata dictionaries are stored by key, whatever their order and key type.
        forward = Dict{String, Any}()
        backward = Dict{Symbol, Any}()
        for key in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
            forward[key] = length(key)
        end
        for key in reverse(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"])
            backward[Symbol(key)] = length(key)
        end
        @test checksum(storage_result(metadata = (parameters = forward,))) ==
            checksum(storage_result(metadata = (parameters = backward,)))
        @test checksum(storage_result(metadata = (parameters = forward,))) != checksum(result)
        # The order of named tuple keys is part of the data.
        @test checksum(storage_result(metadata = (a = 1, b = 2))) != checksum(storage_result(metadata = (b = 2, a = 1)))

        # The checksum covers names, types, shapes and bytes, and not the order in the file.
        base = GWBayes._result_document(result)
        @test GWBayes._document_checksum(scrambled(base)) == checksum(result)
        changed(edit!) = (document = GWBayes._result_document(result); edit!(document); GWBayes._document_checksum(document))
        column(document, name) = entry(document, "posterior", "columns", name)
        @test changed(document -> column(document, "slope").value[1] = nextfloat(0.5)) != checksum(result)
        @test changed(document -> column(document, "slope").value[4] = 0.0) != checksum(result)
        @test changed(document -> set_child!(entry(document, "posterior", "columns"), "count", GWBayes.StoredData(Int32[3, 1, 4, 1, 5], "layout" => "scalar"))) != checksum(result)
        @test changed(document -> set_child!(entry(document, "posterior", "columns"), "offsets", GWBayes.StoredData(reshape(column(document, "offsets").value, 5, 2), "layout" => "array", "value_size" => [2]))) != checksum(result)
        @test changed(document -> set_attribute!(column(document, "scale"), "layout", "scalar")) != checksum(result)
        @test changed(document -> set_attribute!(entry(document, "posterior"), "note", 1)) != checksum(result)
        @test changed(document -> set_child!(document, "extra", GWBayes.StoredGroup())) != checksum(result)
        @test changed(document -> set_child!(document, "weighted", nothing)) != checksum(result)
        @test changed(document -> set_attribute!(document, "schema_version", Int32(1))) != checksum(result)
        @test changed(document -> set_attribute!(document, "checksum", "sha256:0")) == checksum(result)
        renamed(document) = (columns = entry(document, "posterior", "columns"); data = entry(columns, "slope"); set_child!(columns, "slope", nothing); set_child!(columns, "slopf", data))
        @test changed(renamed) != checksum(result)
    end

    @testset "documents that cannot be read" begin
        result = storage_result()
        function failure(edit!; resign = true)
            document = GWBayes._result_document(result)
            edit!(document)
            resign && resign!(document)
            return try
                GWBayes._document_result(scrambled(document), "run.h5")
                ""
            catch error
                error isa Union{ArgumentError, DimensionMismatch} || rethrow()
                error.msg
            end
        end
        columns(document) = entry(document, "posterior", "columns")
        @test failure(identity) == ""

        # Format, schema version and checksum
        @test failure(document -> set_attribute!(document, "format", nothing)) ==
            "run.h5 is not a file of the format gwbayes.jl/result. A result that Python Bilby saved is read with read_python_result"
        @test failure(document -> set_attribute!(document, "format", "gwbayes.jl/checkpoint")) ==
            "run.h5 is not a file of the format gwbayes.jl/result, but of gwbayes.jl/checkpoint"
        @test failure(document -> set_attribute!(document, "schema_version", 2)) ==
            "run.h5 has schema version 2, and this version of GWBayes reads versions 1 to 1"
        @test failure(document -> set_attribute!(document, "schema_version", 0)) ==
            "run.h5 has schema version 0, and this version of GWBayes reads versions 1 to 1"
        @test failure(document -> set_attribute!(document, "schema_version", "1")) ==
            "the attribute schema_version of run.h5 has type String, expected Integer"
        @test failure(document -> set_attribute!(document, "schema_version", nothing)) == "run.h5 has no attribute schema_version"
        @test failure(document -> set_attribute!(document, "checksum", nothing); resign = false) == "run.h5 has no attribute checksum"
        mismatch = "the contents of run.h5 do not match its checksum. The file is corrupted or was changed after it was written"
        @test failure(document -> entry(columns(document), "slope").value[2] = -1.5; resign = false) == mismatch
        @test failure(document -> entry(document, "weighted", "log_weight").value[1] = -0.31; resign = false) == mismatch
        @test failure(document -> set_attribute!(entry(document, "evidence"), "log_evidence", -4.0); resign = false) == mismatch
        @test failure(document -> set_attribute!(entry(document, "provenance"), "label", "run 2"); resign = false) == mismatch
        @test failure(document -> set_child!(document, "weighted", nothing); resign = false) == mismatch
        @test failure(document -> set_attribute!(document, "checksum", "sha256:"); resign = false) == mismatch

        # Entries that are missing or of another shape than the schema gives them
        @test failure(document -> set_child!(document, "posterior", nothing)) == "run.h5 has no entry posterior"
        @test failure(document -> set_child!(document, "posterior", GWBayes.StoredData(1.0))) ==
            "the entry posterior of run.h5 is a value, expected a group"
        @test failure(document -> set_child!(document, "weighted", GWBayes.StoredData(1.0))) ==
            "the weighted samples of run.h5 are not a group"
        @test failure(document -> set_child!(document, "parameters", nothing)) == "run.h5 has no entry parameters"
        @test failure(document -> set_child!(document, "evidence", nothing)) == "run.h5 has no entry evidence"
        @test failure(document -> set_child!(document, "provenance", nothing)) == "run.h5 has no entry provenance"
        @test failure(document -> set_child!(columns(document), "slope", nothing)) == "the posterior columns has no entry slope"
        @test failure(document -> set_child!(columns(document), "slope", GWBayes.StoredGroup())) ==
            "the entry slope of the posterior columns is a group, expected a value"
        @test failure(document -> set_attribute!(entry(document, "posterior"), "rows", 4)) ==
            "the posterior column slope has 5 rows, expected 4"
        @test failure(document -> set_attribute!(entry(document, "posterior"), "rows", nothing)) ==
            "the posterior samples has no attribute rows"
        @test failure(document -> set_child!(columns(document), "slope", GWBayes.StoredData([1.0, 2.0], "layout" => "scalar"))) ==
            "the posterior column slope has 2 rows, expected 5"
        @test failure(document -> set_child!(columns(document), "slope", GWBayes.StoredData("text", "layout" => "scalar"))) ==
            "the posterior column slope is not a vector of numbers"
        @test failure(document -> set_attribute!(entry(columns(document), "slope"), "layout", "sparse")) ==
            "the posterior column slope has the unknown layout \"sparse\""
        @test failure(document -> set_attribute!(entry(columns(document), "slope"), "layout", nothing)) ==
            "the posterior column slope has no attribute layout"
        @test failure(document -> set_attribute!(entry(columns(document), "grid"), "value_size", [3, 2])) ==
            "the posterior column grid should hold 5 rows of arrays of size (3, 2), found a stored size of (3, 2, 5)"
        @test failure(document -> set_attribute!(entry(columns(document), "scale"), "value_type", "tensor")) ==
            "the posterior column scale has the unknown constant kind \"tensor\" for a value of type Float64"
        @test failure(document -> set_child!(entry(document, "posterior"), "log_prior", GWBayes.StoredData(["a"]))) ==
            "the entry log_prior of the posterior samples is not a vector of numbers"
        @test failure(document -> set_child!(entry(document, "posterior"), "log_prior", GWBayes.StoredData([1.0]))) ==
            "column log_prior has 1 rows, expected 5"
        @test failure(document -> set_attribute!(entry(document, "posterior"), "columns", ["slope"])) ==
            "the posterior columns of run.h5 differ from its parameter names"
        @test occursin(
            "must partition the parameter columns",
            failure(document -> set_attribute!(entry(document, "parameters"), "fixed", String[])),
        )
        @test failure(document -> set_attribute!(entry(document, "parameters"), "sampled", nothing)) ==
            "the parameters has no attribute sampled"
        @test failure(document -> set_attribute!(entry(document, "parameters"), "sampled", "slope")) ==
            "the attribute sampled of the parameters has type String, expected Vector{String}"
        @test occursin("weighted samples must have the parameter columns", failure() do document
            set_attribute!(entry(document, "weighted"), "columns", ["offsets", "slope", "grid", "count", "scale", "template", "name", "none", "anchor"])
        end)
        @test failure(document -> set_child!(entry(document, "weighted"), "log_weight", nothing)) ==
            "weighted samples need a log_weight column"
        @test failure(document -> set_attribute!(entry(document, "evidence"), "log_evidence", "low")) ==
            "the attribute log_evidence of the evidence has type String, expected Real"
        @test occursin("inconsistent evidence", failure(document -> set_attribute!(entry(document, "evidence"), "log_evidence", -4.0)))
        @test failure(document -> set_attribute!(entry(document, "provenance"), "sampler", nothing)) ==
            "the provenance has no attribute sampler"
        @test failure(document -> set_attribute!(entry(document, "provenance"), "likelihood_ratio", 1)) ==
            "the attribute likelihood_ratio of the provenance has type Int64, expected Bool"
        @test failure(document -> set_child!(entry(document, "provenance"), "settings", nothing)) ==
            "the provenance has no entry settings"
        @test failure(document -> set_child!(entry(document, "provenance"), "metadata", GWBayes._encode_value(Dict("a" => 1), "metadata", false))) ==
            "the settings and metadata of the provenance must be named tuples"
        @test failure(document -> set_child!(entry(document, "provenance"), "seed", GWBayes.StoredData("seven"))) ==
            "the seed of the provenance is not an integer"
        # A generator state that this Julia version cannot rebuild is dropped, and the result still loads.
        dropped = GWBayes._result_document(result)
        set_child!(entry(dropped, "provenance"), "rng_state", GWBayes.StoredData(UInt64[1, 2, 3]))
        @test GWBayes._document_result(resign!(dropped), "run.h5").provenance.initial_rng === nothing
    end

    @testset "results that cannot be stored" begin
        provenance = GWBayes.Provenance(sampler = "reader")
        result(columns; fixed = (), kwargs...) = SamplingResult(;
            posterior = Samples(columns), provenance,
            sampled_names = filter(!in(fixed), keys(columns)), fixed_names = fixed, kwargs...,
        )
        document(args...; kwargs...) = GWBayes._result_document(result(args...; kwargs...))
        @test_throws "the posterior column x holds values of type String, which a result file cannot store" document((x = ["a", "b"],))
        @test_throws "the posterior column x holds values of type Any" document((x = Any[1, "b"],))
        @test_throws "the posterior column x holds values of type Symbol" document((x = [:a, :b],))
        @test_throws "the posterior column x holds values of type Vector{String}" document((x = [["a"], ["b"]],))
        @test_throws DimensionMismatch("the posterior column x holds arrays of sizes (1,) and (2,); a column needs one size") document(
            (x = [[1.0], [2.0, 3.0]],),
        )
        @test_throws "the posterior column y belongs to a fixed parameter, but its values vary across rows" document(
            (x = [1.0, 2.0], y = [1.0, 2.0]); fixed = (:y,),
        )
        @test_throws "the posterior column y is fixed to a value of type Dict{String, Int64}" document(
            (x = [1.0, 2.0], y = fill(Dict("a" => 1), 2)); fixed = (:y,),
        )
        @test_throws "the posterior column y is fixed to a value of type Vector{String}" document(
            (x = [1.0, 2.0], y = fill(["a"], 2)); fixed = (:y,),
        )
        @test_throws "the name \"a/b\" in the posterior columns cannot be stored" document(
            NamedTuple{(Symbol("a/b"),)}(([1.0, 2.0],)),
        )
        @test_throws "the posterior samples have no rows to store" document((x = Float64[],))
        # A column whose element type is abstract is stored when its values have one type.
        @test stored_copy(result((x = Real[1.0, 2.0],))).posterior.parameters.x isa Vector{Float64}
        @test stored_copy(result((x = Any[[1, 2], [3, 4]],))).posterior.parameters.x == [[1, 2], [3, 4]]

        with(; kwargs...) = SamplingResult(;
            posterior = Samples((x = [1.0, 2.0],)), sampled_names = [:x],
            provenance = GWBayes.Provenance(; sampler = "reader", kwargs...),
        )
        @test_throws "metadata.callback holds a value of type typeof(sin), which a result file cannot store" GWBayes._result_document(
            with(metadata = (callback = sin,)),
        )
        @test_throws "the seed has type BigInt, which a result file cannot store" GWBayes._result_document(with(seed = big(2)^80))
        @test GWBayes._result_document(with(settings = (callback = sin,))) isa GWBayes.StoredGroup
    end

    @testset "files" begin
        result = storage_result()
        @test_throws "cannot tell the format of run.txt from its name. A result file ends in .h5 or .hdf5" save_result("run.txt", result)
        @test_throws "cannot tell the format of run from its name" load_result("run")
        @test GWBayes._storage_format("a.b/RUN.HDF5") === Val(:hdf5) && GWBayes._storage_format("run.h5") === Val(:hdf5)
        if Base.get_extension(GWBayes, :GWBayesHDF5Ext) === nothing
            @test_throws "reading and writing run.h5 needs the HDF5 package. Load it with `using HDF5`" save_result("run.h5", result)
            @test_throws "reading and writing run.hdf5 needs the HDF5 package" load_result("run.hdf5")
        end

        mktempdir() do directory
            path = joinpath(directory, "run.h5")
            @test GWBayes._check_target(path, false) === nothing
            @test_throws "$directory is a directory" GWBayes._check_target(directory, true)
            @test_throws "the directory of $(joinpath(directory, "missing", "run.h5")) does not exist" GWBayes._check_target(
                joinpath(directory, "missing", "run.h5"), false,
            )

            # A write goes to a temporary file that is moved into place.
            seen = Ref("")
            @test GWBayes._write_atomically(path) do temporary
                seen[] = temporary
                write(temporary, "first")
            end == path
            @test dirname(seen[]) == directory && seen[] != path && !ispath(seen[])
            @test read(path, String) == "first" && readdir(directory) == ["run.h5"]
            @test_throws "$path already exists. Pass overwrite = true to replace it" GWBayes._check_target(path, false)
            @test GWBayes._check_target(path, true) === nothing

            # A write that fails part of the way leaves the existing file and no temporary file.
            @test_throws ErrorException("disk full") GWBayes._write_atomically(path) do temporary
                write(temporary, "partial")
                error("disk full")
            end
            @test read(path, String) == "first" && readdir(directory) == ["run.h5"]
            GWBayes._write_atomically(temporary -> write(temporary, "second"), path)
            @test read(path, String) == "second" && readdir(directory) == ["run.h5"]
            # A relative path is written in its own directory.
            cd(directory) do
                GWBayes._write_atomically(temporary -> write(temporary, "third"), "relative.h5")
            end
            @test read(joinpath(directory, "relative.h5"), String) == "third"
            @test sort(readdir(directory)) == ["relative.h5", "run.h5"]
        end
    end
end
