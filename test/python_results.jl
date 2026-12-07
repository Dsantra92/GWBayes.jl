# The contents of a Python Bilby result file as the JSON reader returns them.
function python_document(pairs::Pair...)
    document = Dict{String, Any}(
        "label" => "run",
        "sampler" => "emcee",
        "search_parameter_keys" => Any["a", "b"],
        "fixed_parameter_keys" => Any["c"],
        "constraint_parameter_keys" => Any[],
        "posterior" => Dict{String, Any}(
            "__dataframe__" => true,
            "content" => Dict{String, Any}(
                "b" => Any[1.0, 2.0, 3.0],
                "a" => Any[0.5, 0.25, 0.125],
                "c" => Any[2, 2, 2],
                "z" => Any[0.0, NaN, Inf],
                "d" => Any[1, 2.5, -1],
                "log_likelihood" => Any[-1.0, -2.0, -3.0],
                "log_prior" => Any[-0.5, -0.5, -0.5],
            ),
        ),
        "log_evidence" => NaN,
        "log_evidence_err" => NaN,
        "log_noise_evidence" => NaN,
        "log_bayes_factor" => NaN,
        "use_ratio" => false,
    )
    for (key, value) in pairs
        value === :absent ? delete!(document, key) : (document[key] = value)
    end
    return document
end

python_table(columns::Pair...) = Dict{String, Any}("__dataframe__" => true, "content" => Dict{String, Any}(columns...))

@testset "Python Bilby results" begin
    read(pairs::Pair...) = GWBayes._python_result(python_document(pairs...), "run.json")

    @testset "reference files" begin
        for profile in ("stable", "main")
            @testset "$profile" begin
                directory = joinpath(PYTHON_REFERENCE_ROOT, profile)
                fixture = read_python_reference_profile(directory, profile)[RESULT_REFERENCE_CASE]
                result = read_python_result(reference_attachment(directory, fixture, "json"))
                check_python_result(result, fixture)
                @test result.native === nothing
                # The data converts to a portable result as it was read.
                @test same_result(result, stored_copy(result))
            end
        end
    end

    @testset "parameters and columns" begin
        result = read()
        @test sampled_names(result) == (:a, :b) && fixed_names(result) == (:c,)
        # Columns that are neither sampled nor fixed are derived, in alphabetical order.
        @test derived_names(result) == (:d, :z)
        @test parameter_names(result) == (:a, :b, :c, :d, :z)
        @test coordinate_names(result) == ["a", "b"]
        @test result.posterior.parameters.a == [0.5, 0.25, 0.125] && result.posterior.parameters.a isa Vector{Float64}
        @test result.posterior.parameters.c == [2, 2, 2] && result.posterior.parameters.c isa Vector{Int64}
        @test result.posterior.parameters.d == [1.0, 2.5, -1.0] && result.posterior.parameters.d isa Vector{Float64}
        @test isequal(result.posterior.parameters.z, [0.0, NaN, Inf])
        @test result.posterior.log_likelihood == [-1.0, -2.0, -3.0]
        @test result.posterior.log_prior == [-0.5, -0.5, -0.5]
        @test result.posterior.chain === nothing && result.posterior.log_weight === nothing
        @test result.weighted === nothing

        # A file read from HDF5 holds typed columns and no table marker.
        typed = read(
            "posterior" => Dict{String, Any}("a" => [0.5, 0.25], "b" => Int64[1, 2], "flag" => Bool[true, false]),
            "search_parameter_keys" => ["a", "b"], "fixed_parameter_keys" => Float64[],
        )
        @test parameter_names(typed) == (:a, :b, :flag) && fixed_names(typed) == () && derived_names(typed) == (:flag,)
        @test typed.posterior.parameters.b isa Vector{Int64} && typed.posterior.parameters.flag == [true, false]
        @test typed.posterior.log_likelihood === nothing && typed.posterior.log_prior === nothing

        # A fixed parameter without a posterior column is not a column of the result.
        @test fixed_names(read("fixed_parameter_keys" => Any["c", "absent"])) == (:c,)
        @test fixed_names(read("fixed_parameter_keys" => nothing)) == ()
        @test derived_names(read("fixed_parameter_keys" => :absent)) == (:c, :d, :z)

        @test_throws "run.json has no posterior samples" read("posterior" => :absent)
        @test_throws "run.json has no posterior samples" read("posterior" => nothing)
        @test_throws "run.json has no posterior samples" read("posterior" => "__none__")
        @test_throws "the posterior of run.json is not a table of columns" read("posterior" => Any[1, 2])
        @test_throws "the posterior column a of run.json is not a column of numbers" read(
            "posterior" => python_table("a" => Any["x", "y"], "b" => Any[1.0, 2.0]),
        )
        @test_throws "the posterior column a of run.json is not a column of numbers" read(
            "posterior" => python_table("a" => Any[1.0, nothing], "b" => Any[1.0, 2.0]),
        )
        @test_throws "the posterior column a of run.json is not a column of numbers" read(
            "posterior" => python_table("a" => 1.0, "b" => Any[1.0, 2.0]),
        )
        @test_throws "the posterior of run.json has no column for the sampled parameter b" read(
            "posterior" => python_table("a" => Any[1.0, 2.0]),
        )
        @test_throws "run.json names no sampled parameters in search_parameter_keys" read("search_parameter_keys" => Any[])
        @test_throws "run.json names no sampled parameters in search_parameter_keys" read("search_parameter_keys" => :absent)
        @test_throws "the search_parameter_keys of run.json are not a list of names" read("search_parameter_keys" => Any[1, 2])
        @test_throws "the fixed_parameter_keys of run.json are not a list of names" read("fixed_parameter_keys" => Any["c", 1])
        @test_throws DimensionMismatch("column b has 3 rows, expected 2") read(
            "posterior" => python_table("a" => Any[1.0, 2.0], "b" => Any[1.0, 2.0, 3.0]),
        )
        @test_throws "column log_likelihood must not contain NaN" read(
            "posterior" => python_table("a" => Any[1.0], "b" => Any[1.0], "log_likelihood" => Any[NaN]),
        )
        @test_throws "parameter name chain is reserved for a result column" read(
            "posterior" => python_table("a" => Any[1.0], "b" => Any[1.0], "chain" => Any[1]),
        )
    end

    @testset "evidence and likelihood ratios" begin
        evidence = read().evidence
        @test all(ismissing, (
            evidence.log_evidence, evidence.log_evidence_err, evidence.log_noise_evidence, evidence.log_bayes_factor,
        ))
        for unavailable in (NaN, nothing, "__none__", :absent)
            evidence = read("log_evidence" => unavailable, "log_evidence_err" => unavailable).evidence
            @test ismissing(evidence.log_evidence) && ismissing(evidence.log_evidence_err)
        end
        absolute = read("log_evidence" => -5.0, "log_evidence_err" => 0.25).evidence
        @test absolute === Evidence(log_evidence = -5.0, log_evidence_err = 0.25)
        full = read("log_evidence" => -5.0, "log_noise_evidence" => -8.0, "log_bayes_factor" => 3.0, "log_evidence_err" => 0).evidence
        @test full === Evidence(log_evidence = -5.0, log_noise_evidence = -8.0, log_bayes_factor = 3.0, log_evidence_err = 0.0)
        @test read("log_bayes_factor" => 3, "log_evidence_err" => 0.5).evidence ===
            Evidence(log_bayes_factor = 3.0, log_evidence_err = 0.5)
        # An error without an evidence estimate says nothing and is left out.
        @test read("log_evidence_err" => 0.5).evidence === Evidence()
        @test read("log_noise_evidence" => -8.0).evidence === Evidence(log_noise_evidence = -8.0)
        @test read("log_evidence" => -Inf, "log_noise_evidence" => -8.0, "log_bayes_factor" => -Inf).evidence.log_bayes_factor == -Inf
        @test_throws r"inconsistent evidence" read("log_evidence" => -5.0, "log_noise_evidence" => -8.0, "log_bayes_factor" => 2.0)

        # With use_ratio the file holds log likelihood ratios, which the noise evidence makes absolute.
        ratio = read("use_ratio" => true, "log_noise_evidence" => -8.0, "log_evidence" => -5.0)
        @test ratio.posterior.log_likelihood == [-9.0, -10.0, -11.0]
        @test ratio.provenance.likelihood_ratio === true
        @test ratio.evidence.log_bayes_factor === 3.0
        @test read("log_noise_evidence" => -8.0).posterior.log_likelihood == [-1.0, -2.0, -3.0]
        @test read().provenance.likelihood_ratio === false
        @test read("use_ratio" => :absent).provenance.likelihood_ratio === false
        @test_throws "run.json stores log likelihood ratios without the noise evidence that makes them absolute" read(
            "use_ratio" => true,
        )
        # Without a log likelihood column there is nothing to convert.
        bare = read("use_ratio" => true, "posterior" => python_table("a" => Any[1.0], "b" => Any[2.0]))
        @test bare.posterior.log_likelihood === nothing && bare.provenance.likelihood_ratio
    end

    @testset "nested samples" begin
        nested = python_table(
            "a" => Any[0.1, 0.2, 0.3, 0.4], "b" => Any[1.0, 2.0, 3.0, 4.0],
            "weights" => Any[0.0, 0.125, 0.25, 0.625], "log_likelihood" => Any[-9.0, -3.0, -2.0, -1.0],
        )
        result = read("nested_samples" => nested, "log_evidence" => -5.0)
        weighted = result.weighted
        # Fixed parameters are filled in, and derived columns are absent.
        @test parameter_names(weighted) == (:a, :b, :c)
        @test weighted.parameters.a == [0.1, 0.2, 0.3, 0.4]
        @test weighted.parameters.c == [2, 2, 2, 2] && weighted.parameters.c isa Vector{Int64}
        @test weighted.log_weight[2:4] ≈ log.([0.125, 0.25, 0.625]) && weighted.log_weight[1] == -Inf
        @test weighted.log_likelihood == [-9.0, -3.0, -2.0, -1.0]
        @test weighted.log_prior === nothing
        # Weights that do not sum to one are normalized.
        doubled = python_table("a" => Any[0.1, 0.2], "b" => Any[1.0, 2.0], "weights" => Any[0.5, 1.5])
        @test read("nested_samples" => doubled).weighted.log_weight ≈ log.([0.25, 0.75])
        @test read("nested_samples" => doubled).weighted.log_likelihood === nothing

        shifted = read("nested_samples" => nested, "use_ratio" => true, "log_noise_evidence" => -8.0)
        @test shifted.weighted.log_likelihood == [-17.0, -11.0, -10.0, -9.0]

        # A derived column that the nested samples hold is kept.
        derived = python_table("a" => Any[0.1], "b" => Any[1.0], "weights" => Any[1.0], "z" => Any[7.0])
        @test parameter_names(read("nested_samples" => derived).weighted) == (:a, :b, :c, :z)

        # Samples without weights or without a sampled parameter are not weighted samples.
        @test read("nested_samples" => python_table("a" => Any[0.1], "b" => Any[1.0])).weighted === nothing
        @test read("nested_samples" => python_table("a" => Any[0.1], "weights" => Any[1.0])).weighted === nothing
        @test read("nested_samples" => nothing).weighted === nothing
        @test read("nested_samples" => "__none__").weighted === nothing
        @test_throws "the nested samples of run.json have negative or NaN weights" read(
            "nested_samples" => python_table("a" => Any[0.1, 0.2], "b" => Any[1.0, 2.0], "weights" => Any[1.5, -0.5]),
        )
        @test_throws "the nested samples of run.json have negative or NaN weights" read(
            "nested_samples" => python_table("a" => Any[0.1, 0.2], "b" => Any[1.0, 2.0], "weights" => Any[1.0, NaN]),
        )
        @test_throws "the weights must have a finite, nonzero sum" read(
            "nested_samples" => python_table("a" => Any[0.1, 0.2], "b" => Any[1.0, 2.0], "weights" => Any[0.0, 0.0]),
        )
        @test_throws "the nested_samples column weights of run.json is not a column of numbers" read(
            "nested_samples" => python_table("a" => Any[0.1], "b" => Any[1.0], "weights" => Any["heavy"]),
        )
        @test_throws "the nested_samples of run.json is not a table of columns" read("nested_samples" => 3)
    end

    @testset "provenance and metadata" begin
        provenance = read().provenance
        @test provenance.sampler == "emcee" && provenance.label == "run"
        @test provenance.settings === (;)
        @test ismissing(provenance.likelihood_evaluations) && ismissing(provenance.sampling_time)
        @test ismissing(provenance.seed) && ismissing(provenance.rng_type) && provenance.initial_rng === nothing
        @test provenance.julia_version == VERSION && provenance.gwbayes_version == GWBayes.GWBAYES_VERSION
        @test provenance.metadata == (
            source = "Python Bilby", version = nothing, outdir = nothing, parameter_labels = nothing,
            information_gain = nothing, injection_parameters = nothing, priors = nothing, meta_data = nothing,
        )
        unnamed = read("sampler" => nothing, "label" => :absent).provenance
        @test unnamed.sampler == "unknown" && unnamed.label == ""

        result = read(
            "num_likelihood_evaluations" => 1_200,
            "sampling_time" => Dict{String, Any}("__timedelta__" => true, "__total_seconds__" => 12.5),
            "version" => "bilby=2.8.3",
            "outdir" => "outdir",
            "parameter_labels" => Any["\$a\$", "\$b\$"],
            "information_gain" => NaN,
            "injection_parameters" => Dict{String, Any}("a" => 0.5, "b" => nothing),
            "priors" => "{\"a\": {\"__prior__\": true, \"kwargs\": {\"minimum\": -Infinity, \"maximum\": 1}}}",
            "sampler_kwargs" => Dict{String, Any}(
                "nwalkers" => 20, "a" => 2.0, "pool" => nothing, "moves" => "__none__",
                "pos0" => Dict{String, Any}("__array__" => true, "content" => Any[Any[1.0, 2.0, 3.0], Any[4.0, 5.0, 6.0]]),
            ),
            "meta_data" => Dict{String, Any}(
                "list" => Any[1, 2, 3],
                "mixed" => Any[1, "two", nothing, Any[3.5]],
                "empty" => Any[],
                "flags" => Any[true, false],
                "names" => Any["x", "y"],
                "ragged" => Dict{String, Any}("__array__" => true, "content" => Any[Any[1.0], Any[2.0, 3.0]]),
                "cube" => Dict{String, Any}(
                    "__array__" => true, "content" => Any[Any[Any[1, 2], Any[3, 4]], Any[Any[5, 6], Any[7, 8]]],
                ),
                "scalar" => Dict{String, Any}("__array__" => true, "content" => 2.5),
                "amplitude" => Dict{String, Any}("__complex__" => true, "real" => 1.5, "imag" => -2),
                "table" => python_table("name" => Any["numpy"], "version" => Any["2.3.5"]),
                "state" => 183971261666130660771596095421684613388,
                "nested" => Dict{String, Any}("none" => "__none__", "deep" => Dict{String, Any}("x" => Any[1.5])),
                "from_hdf5" => [1.0 2.0 3.0; 4.0 5.0 6.0],
            ),
        )
        provenance = result.provenance
        @test provenance.likelihood_evaluations === 1_200
        @test provenance.sampling_time === 12.5
        # The sampler settings are a named tuple in alphabetical order.
        @test keys(provenance.settings) == (:a, :moves, :nwalkers, :pool, :pos0)
        @test provenance.settings.nwalkers === 20 && provenance.settings.a === 2.0
        @test provenance.settings.pool === nothing && provenance.settings.moves === nothing
        # A marked array is stacked with its outer list as the first axis.
        @test provenance.settings.pos0 == [1.0 2.0 3.0; 4.0 5.0 6.0] && provenance.settings.pos0 isa Matrix{Float64}
        metadata = provenance.metadata
        @test metadata.version == "bilby=2.8.3" && metadata.outdir == "outdir"
        @test metadata.parameter_labels == ["\$a\$", "\$b\$"] && metadata.parameter_labels isa Vector{String}
        @test metadata.information_gain === NaN
        @test metadata.injection_parameters == Dict{String, Any}("a" => 0.5, "b" => nothing)
        # Priors that HDF5 files hold as JSON text are parsed like those of JSON files.
        @test metadata.priors == Dict{String, Any}(
            "a" => Dict{String, Any}("__prior__" => true, "kwargs" => Dict{String, Any}("minimum" => -Inf, "maximum" => 1)),
        )
        data = metadata.meta_data
        @test data["list"] == [1, 2, 3] && data["list"] isa Vector{Int64}
        @test data["mixed"] == Any[1, "two", nothing, [3.5]] && data["mixed"] isa Vector{Any}
        @test data["empty"] == Any[] && data["flags"] isa Vector{Bool} && data["names"] isa Vector{String}
        @test data["ragged"] == Any[[1.0], [2.0, 3.0]]
        @test data["cube"] == cat([1 2; 3 4], [5 6; 7 8]; dims = 3) |> cube -> permutedims(cube, (3, 1, 2))
        @test data["cube"][2, 1, 2] == 6 && data["cube"] isa Array{Int64, 3}
        @test data["scalar"] === 2.5
        @test data["amplitude"] === ComplexF64(1.5, -2.0)
        @test data["table"] == Dict{String, Any}("name" => ["numpy"], "version" => ["2.3.5"])
        @test data["state"] == big"183971261666130660771596095421684613388"
        @test data["nested"] == Dict{String, Any}("none" => nothing, "deep" => Dict{String, Any}("x" => [1.5]))
        # An array from an HDF5 file arrives with its axes reversed and is turned to the order of the file.
        @test data["from_hdf5"] == [1.0 4.0; 2.0 5.0; 3.0 6.0]

        # Everything that was read converts to a portable result.
        @test same_result(result, stored_copy(result))
        @test read("priors" => "not JSON").provenance.metadata.priors == "not JSON"
        @test read("sampler_kwargs" => "__none__").provenance.settings === (;)
        @test read("num_likelihood_evaluations" => NaN).provenance.likelihood_evaluations === missing
        @test read("num_likelihood_evaluations" => 12.0).provenance.likelihood_evaluations === 12
        @test read("sampling_time" => NaN).provenance.sampling_time === missing
        @test read("sampling_time" => 3).provenance.sampling_time === 3.0
    end

    @testset "files" begin
        @test_throws "run.json.gz is compressed. Decompress it to a .json file first" read_python_result("run.json.gz")
        @test_throws "run.pkl is a pickle file, which can run code when it is loaded and is not read" read_python_result("run.pkl")
        @test_throws "outdir/run.pickle is a pickle file" read_python_result("outdir/run.pickle")
        @test_throws "cannot tell the format of run.txt from its name. A Python Bilby result file ends in .json, .h5 or .hdf5" read_python_result(
            "run.txt",
        )
        if Base.get_extension(GWBayes, :GWBayesHDF5Ext) === nothing
            @test_throws "reading and writing run.hdf5 needs the HDF5 package. Load it with `using HDF5`" read_python_result("run.hdf5")
        end
        mktempdir() do directory
            path = joinpath(directory, "run_result.JSON")
            @test_throws "there is no file at $path" read_python_result(path)
            write(path, """
                {"label": "run", "sampler": "dynesty", "search_parameter_keys": ["a"], "fixed_parameter_keys": [],
                 "posterior": {"__dataframe__": true, "content": {"a": [1.5, -Infinity], "log_likelihood": [-1, -2.5]}},
                 "nested_samples": {"__dataframe__": true, "content": {"a": [0.5, 1.5, 2.5], "weights": [0.25, 0.25, 0.5]}},
                 "log_evidence": -3.5, "log_evidence_err": NaN, "log_noise_evidence": NaN, "log_bayes_factor": NaN,
                 "use_ratio": false, "num_likelihood_evaluations": 310, "sampling_time": 1.25,
                 "sampler_kwargs": {"nlive": 50}, "version": "bilby=2.8.3"}
                """)
            result = read_python_result(path)
            @test result.posterior.parameters.a == [1.5, -Inf] && result.posterior.log_likelihood == [-1.0, -2.5]
            @test result.weighted.log_weight == log.([0.25, 0.25, 0.5])
            @test result.evidence === Evidence(log_evidence = -3.5)
            @test result.provenance.sampler == "dynesty" && result.provenance.settings === (nlive = 50,)
            @test result.provenance.likelihood_evaluations === 310 && result.provenance.sampling_time === 1.25

            # A file that was cut short, and files that hold something else.
            text = Base.read(path, String)
            write(path, first(text, length(text) ÷ 2))
            @test_throws "invalid JSON in $path at byte" read_python_result(path)
            write(path, "")
            @test_throws "invalid JSON in $path at byte 1: the text ends where a value is expected" read_python_result(path)
            write(path, "[1, 2, 3]")
            @test_throws "$path does not hold a Python Bilby result" read_python_result(path)
            write(path, "{}")
            @test_throws "$path has no posterior samples" read_python_result(path)
            reference = joinpath(PYTHON_REFERENCE_ROOT, "stable", "$RESULT_REFERENCE_CASE.json")
            write(path, first(Base.read(reference, String), 20_000))
            @test_throws "invalid JSON in $path at byte 20001: the text ends" read_python_result(path)
        end
    end
end
