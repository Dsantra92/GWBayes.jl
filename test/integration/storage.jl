# Result files: the portable schema in HDF5, result files of Python Bilby, and
# the errors of damaged and foreign files.

using HDF5: HDF5, attributes, h5open
using NestedSamplers: Nested

# A Markov chain backend that numbers its draws by chain and iteration.
struct StoredWalk end
GWBayes.capabilities(::StoredWalk) = SamplerCapabilities()
function GWBayes.run_backend(rng, problem::BayesianProblem, ::StoredWalk; draws = 6, chains = 2)
    points = [rand(rng, problem.prior) for _ in 1:(draws * chains)]
    return GWBayes.SamplerOutput(;
        draws = points,
        log_likelihood = [log_likelihood(problem, point) for point in points],
        chain = repeat(1:chains; inner = draws),
        iteration = repeat(1:draws; outer = chains),
    )
end

# A backend that exports its state and records the checkpoint plan it is given.
struct PlanRecorder
    plans::Vector{Any}
end
GWBayes.capabilities(::PlanRecorder) = SamplerCapabilities(; state_export = true)
function GWBayes.run_backend(rng, problem::BayesianProblem, sampler::PlanRecorder; checkpoint = nothing, draws = 3)
    push!(sampler.plans, checkpoint)
    return GWBayes.SamplerOutput(; draws = [rand(rng, problem.prior) for _ in 1:draws], earlier_sampling_time = 100.0)
end

# Read a file as a document, change it, and write it with a valid checksum.
function rewrite_document(edit!, source, target)
    document = GWBayes.read_document(Val(:hdf5), source)
    edit!(document)
    GWBayes.write_document(Val(:hdf5), target, resign!(document))
    return target
end

function failure_message(f)
    return try
        f()
        ""
    catch error
        error isa Union{ArgumentError, DimensionMismatch} || rethrow()
        error.msg
    end
end

@testset "Result files ($SUITE)" begin
    extension = Base.get_extension(GWBayes, :GWBayesHDF5Ext)
    @test extension isa Module
    @test isempty(Test.detect_ambiguities(GWBayes, extension))
    data = regression_fixture()
    problem = fixed_noise_problem(data)

    mktempdir() do directory
        @testset "round trip" begin
            result = storage_result()
            path = joinpath(directory, "full.h5")
            @test save_result(path, result) == path
            loaded = load_result(path)
            @test same_result(result, loaded; settings = false)
            @test loaded.provenance.settings.callback === GWBayes.Opaque("typeof(sin)", "sin")
            @test loaded.native === nothing
            # A loaded result is written to an equal document.
            second = save_result(joinpath(directory, "second.HDF5"), loaded)
            @test same_result(loaded, load_result(second))
            checksum(file) = h5open(io -> read(attributes(io)["checksum"]), file, "r")
            @test checksum(path) == checksum(second) == GWBayes._document_checksum(GWBayes._result_document(result))

            # The file as any HDF5 reader sees it.
            h5open(path, "r") do file
                @test read(attributes(file)["format"]) == "gwbayes.jl/result"
                @test read(attributes(file)["schema_version"]) == 1
                @test sort(keys(file)) == ["evidence", "parameters", "posterior", "provenance", "weighted"]
                @test read(attributes(file["parameters"])["sampled"]) == ["slope", "offsets", "grid", "count"]
                @test read(attributes(file["parameters"])["derived"]) == ["total"]
                @test read(file["posterior/columns/slope"]) == result.posterior.parameters.slope
                @test read(file["posterior/columns/count"]) == [3, 1, 4, 1, 5]
                @test read(file["posterior/columns/scale"]) === 2.5
                @test read(file["posterior/columns/name"]) == "line"
                # HDF5.jl reverses the axes of the file, in which each sample is a row.
                @test size(file["posterior/columns/grid"]) == (3, 2, 5)
                @test size(file["posterior/columns/offsets"]) == (2, 5)
                @test read(file["weighted/log_weight"]) == result.weighted.log_weight
                @test read(file["posterior/chain"]) == [1, 1, 1, 2, 2]
                @test !haskey(file["posterior"], "log_weight") && !haskey(file["weighted"], "chain")
                @test read(attributes(file["evidence"])["log_evidence"]) == -5.0
                @test read(attributes(file["provenance"])["sampler"]) == "test sampler"
                @test read(file["provenance/seed"]) == 20261401
                @test read(file["provenance/rng_state"]) isa Vector{UInt64}
            end

            # Empty and absent fields
            minimal = SamplingResult(;
                posterior = Samples((x = [1.0, 2.0],)), sampled_names = [:x],
                provenance = GWBayes.Provenance(sampler = "reader"),
            )
            loaded = load_result(save_result(joinpath(directory, "minimal.h5"), minimal))
            @test same_result(minimal, loaded)
            @test loaded.weighted === nothing && fixed_names(loaded) == () && derived_names(loaded) == ()
            @test loaded.provenance.label == "" && loaded.provenance.settings === (;) && loaded.provenance.metadata === (;)
            @test loaded.evidence === Evidence()

            for (index, evidence) in enumerate((
                    Evidence(),
                    Evidence(log_evidence = -5.0),
                    Evidence(log_bayes_factor = 3.0, log_evidence_err = 0.2),
                    Evidence(log_noise_evidence = -8.0),
                    Evidence(log_evidence = -Inf, log_noise_evidence = -8.0),
                    Evidence(log_evidence = -3.0, log_noise_evidence = -Inf, log_evidence_err = 0.1),
                    Evidence(log_evidence = 1.0e300, log_noise_evidence = -1.0e300, log_evidence_err = 0.0),
                ))
                file = save_result(joinpath(directory, "evidence$index.h5"), storage_result(; evidence))
                @test load_result(file).evidence === evidence
            end

            # Values of settings and metadata of every kind
            metadata = (
                numbers = (true, Int8(-3), UInt64(7), Float32(1.5), -Inf, NaN, 1.0e300, ComplexF64(1, -2)),
                texts = ("", "é €😀", :symbol, v"1.2.3", nothing, missing, big(2)^80),
                arrays = (Float64[], zeros(0, 3), Int32[1 2 3; 4 5 6], ["a" "b"; "c" "d"], String[], Bool[true]),
                nested = Dict{String, Any}("list" => Any[1, "two", Any[]], "table" => Dict{String, Any}("k" => (a = 1,))),
            )
            file = save_result(joinpath(directory, "metadata.h5"), storage_result(; metadata))
            @test isequal(load_result(file).provenance.metadata, metadata)
            @test typeof(load_result(file).provenance.metadata) == typeof(metadata)
        end

        @testset "sampler results" begin
            nested = run_sampler(
                problem; sampler = Nested(2, 100), seed = 20261601, dlogz = 0.5,
                label = "nested", metadata = (data = "regression",),
            )
            walk = run_sampler(problem; sampler = StoredWalk(), seed = 20261602, draws = 6)
            derived = add_derived(nested; total = θ -> θ.slope + θ.intercept, pair = θ -> [θ.slope, θ.intercept])
            vector = run_sampler(
                correlated_problem(data, [1.5625 0.6; 0.6 0.5625]); sampler = Nested(2, 100), seed = 20261603, dlogz = 0.5,
            )
            for (name, result) in (("nested", nested), ("walk", walk), ("derived", derived), ("vector", vector))
                loaded = load_result(save_result(joinpath(directory, "$name.h5"), result))
                @test same_result(result, loaded)
                @test loaded.posterior[1] == result.posterior[1]
            end
            loaded = load_result(joinpath(directory, "nested.h5"))
            @test loaded.evidence.log_evidence === nested.evidence.log_evidence
            @test loaded.provenance.seed === 20261601 && loaded.provenance.settings === (dlogz = 0.5,)
            @test loaded.provenance.label == "nested" && loaded.provenance.metadata === (data = "regression",)
            @test loaded.provenance.sampler == "NestedSamplers.Nested" && loaded.provenance.rng_type == "Random.Xoshiro"
            @test fixed_names(loaded) == (:sigma,) && all(==(data.sigma), loaded.weighted.parameters.sigma)
            # The stored generator state repeats the run.
            again = run_sampler(problem; sampler = Nested(2, 100), rng = copy(loaded.provenance.initial_rng), dlogz = 0.5)
            @test same_samples(again.weighted, nested.weighted) && same_samples(again.posterior, nested.posterior)

            loaded = load_result(joinpath(directory, "walk.h5"))
            @test loaded.posterior.chain == repeat(1:2; inner = 6) && loaded.posterior.iteration == repeat(1:6; outer = 2)
            @test loaded.weighted === nothing && loaded.evidence === Evidence()
            loaded = load_result(joinpath(directory, "derived.h5"))
            @test derived_names(loaded) == (:total, :pair)
            @test loaded.weighted.parameters.pair == derived.weighted.parameters.pair
            loaded = load_result(joinpath(directory, "vector.h5"))
            @test loaded.posterior.parameters.coefficients isa Vector{Vector{Float64}}
            @test coordinate_names(loaded) == ["coefficients[1]", "coefficients[2]"]
        end

        @testset "replacing a file" begin
            path = joinpath(directory, "kept.h5")
            save_result(path, storage_result())
            bytes = read(path)
            @test_throws "$path already exists. Pass overwrite = true to replace it" save_result(path, storage_result(seed = 7))
            @test read(path) == bytes
            # A result that cannot be stored leaves the file as it was.
            @test_throws "metadata.callback holds a value of type typeof(sin)" save_result(
                path, storage_result(metadata = (callback = sin,)); overwrite = true,
            )
            @test read(path) == bytes
            save_result(path, storage_result(seed = 7); overwrite = true)
            @test load_result(path).provenance.seed === 7
            folder = mkdir(joinpath(directory, "folder.h5"))
            @test_throws "$folder is a directory" save_result(folder, storage_result(); overwrite = true)
            @test_throws "cannot tell the format of" save_result(joinpath(directory, "kept.txt"), storage_result())
            missing_directory = joinpath(directory, "missing", "run.h5")
            @test_throws "the directory of $missing_directory does not exist" save_result(missing_directory, storage_result())
            @test_throws "there is no file at $missing_directory" load_result(missing_directory)
            @test !any(endswith(".tmp"), readdir(directory))
        end

        @testset "damaged and foreign files" begin
            good = save_result(joinpath(directory, "good.h5"), storage_result())
            bytes = read(good)
            path = joinpath(directory, "damaged.h5")

            # Files that were cut short
            for kept in (0, 7, 100, length(bytes) ÷ 2, length(bytes) - 1)
                write(path, bytes[1:kept])
                message = failure_message(() -> load_result(path))
                @test occursin(path, message)
                @test occursin(r"is not an HDF5 file|cannot be read as an HDF5 file. It may be truncated or corrupted", message)
            end
            write(path, "not an HDF5 file")
            @test_throws "$path is not an HDF5 file" load_result(path)

            # A changed value: the bytes of the first slope, 0.5, become those of 0.75.
            needle = collect(reinterpret(UInt8, [0.5, -1.25, floatmax()]))
            offsets = findall(index -> view(bytes, index:(index + length(needle) - 1)) == needle, 1:(length(bytes) - length(needle)))
            @test !isempty(offsets)
            changed = copy(bytes)
            for offset in offsets
                changed[offset:(offset + 7)] = reinterpret(UInt8, [0.75])
            end
            write(path, changed)
            @test_throws "the contents of $path do not match its checksum. The file is corrupted or was changed after it was written" load_result(path)

            # Another schema version or format
            cp(good, path; force = true)
            h5open(path, "r+") do file
                HDF5.delete_attribute(file, "schema_version")
                attributes(file)["schema_version"] = 2
            end
            @test_throws "$path has schema version 2, and this version of GWBayes reads versions 1 to 1" load_result(path)
            cp(good, path; force = true)
            h5open(path, "r+") do file
                HDF5.delete_attribute(file, "format")
                attributes(file)["format"] = "gwbayes.jl/other"
            end
            @test_throws "$path is not a file of the format gwbayes.jl/result, but of gwbayes.jl/other" load_result(path)
            h5open(file -> (file["values"] = [1.0, 2.0]), path, "w")
            @test_throws "$path is not a file of the format gwbayes.jl/result. A result that Python Bilby saved is read with read_python_result" load_result(path)
            h5open(file -> (file["values"] = [(a = 1, b = 2.0)]), path, "w")
            @test_throws r"the entry /values of .* has the type Vector\{.*NamedTuple.*\}, which a GWBayes document does not hold" load_result(path)

            # Shapes that disagree with the schema, in files with a valid checksum
            columns(document) = entry(document, "posterior", "columns")
            rewrite_document(good, path) do document
                set_child!(columns(document), "slope", GWBayes.StoredData([1.0, 2.0], "layout" => "scalar"))
            end
            @test_throws DimensionMismatch("the posterior column slope has 2 rows, expected 5") load_result(path)
            rewrite_document(good, path) do document
                set_child!(entry(document, "weighted"), "log_weight", GWBayes.StoredData([0.0, -1.0]))
            end
            @test_throws DimensionMismatch("column log_weight has 2 rows, expected 5") load_result(path)
            rewrite_document(document -> set_child!(columns(document), "grid", nothing), good, path)
            @test_throws "the posterior columns has no entry grid" load_result(path)
            rewrite_document(document -> set_attribute!(entry(document, "parameters"), "names", ["slope"]), good, path)
            @test_throws "the posterior columns of $path differ from its parameter names" load_result(path)
            rewrite_document(identity, good, path)
            @test same_result(load_result(good), load_result(path))
        end

        @testset "Python Bilby files" begin
            for profile in ("stable", "main")
                root = joinpath(PYTHON_REFERENCE_ROOT, profile)
                fixture = read_python_reference_profile(root, profile)[RESULT_REFERENCE_CASE]
                hdf5_file = reference_attachment(root, fixture, "hdf5")
                from_hdf5 = read_python_result(hdf5_file)
                from_json = read_python_result(reference_attachment(root, fixture, "json"))
                @testset "$profile" begin
                    check_python_result(from_hdf5, fixture)
                    # Both files of a result hold the same samples, evidence and metadata.
                    @test same_samples(from_hdf5.posterior, from_json.posterior)
                    @test same_samples(from_hdf5.weighted, from_json.weighted)
                    @test from_hdf5.evidence === from_json.evidence
                    @test isequal(from_hdf5.provenance.metadata, from_json.provenance.metadata)
                    @test keys(from_hdf5.provenance.settings) == keys(from_json.provenance.settings)
                    for name in keys(from_json.provenance.settings)
                        # Python Bilby writes a list of arrays to HDF5 as a group with numbered entries.
                        name === :live_points && continue
                        @test isequal(from_hdf5.provenance.settings[name], from_json.provenance.settings[name])
                    end
                    # The data converts to a portable result file.
                    for (kind, result) in (("hdf5", from_hdf5), ("json", from_json))
                        converted = save_result(joinpath(directory, "$profile-$kind.h5"), result)
                        @test same_result(result, load_result(converted))
                    end
                    @test_throws "$hdf5_file is not a file of the format gwbayes.jl/result. A result that Python Bilby saved is read with read_python_result" load_result(
                        hdf5_file,
                    )
                end
            end

            good = joinpath(directory, "good.h5")
            @test_throws "$good is a file of the format gwbayes.jl/result and not a Python Bilby result. A result that GWBayes.jl saved is read with load_result" read_python_result(
                good,
            )
            path = joinpath(directory, "python.hdf5")
            bytes = read(joinpath(PYTHON_REFERENCE_ROOT, "stable", "$RESULT_REFERENCE_CASE.hdf5"))
            for kept in (0, 100, length(bytes) ÷ 2)
                write(path, bytes[1:kept])
                message = failure_message(() -> read_python_result(path))
                @test occursin(r"is not an HDF5 file|cannot be read as an HDF5 file. It may be truncated or corrupted", message)
            end
            h5open(file -> (file["values"] = [1.0, 2.0]), path, "w")
            @test_throws "$path has no posterior samples" read_python_result(path)
            @test_throws "there is no file at $(joinpath(directory, "absent.hdf5"))" read_python_result(joinpath(directory, "absent.hdf5"))
        end

        @testset "checkpoint plans" begin
            recorder = PlanRecorder(Any[])
            path = joinpath(directory, "plan.h5")
            result = run_sampler(problem; sampler = recorder, seed = 1, checkpoint = path, draws = 4)
            @test only(recorder.plans) isa GWBayes.CheckpointPlan && only(recorder.plans).path == path
            # The checkpoint is not a setting of the run, and the time before a resume counts.
            @test result.provenance.settings === (draws = 4,)
            @test result.provenance.sampling_time >= 100.0
            plan = GWBayes.CheckpointPlan(path; iterations = 10, resume = false)
            run_sampler(problem; sampler = recorder, seed = 1, checkpoint = plan)
            @test recorder.plans[2] === plan
            run_sampler(problem; sampler = recorder, seed = 1)
            @test recorder.plans[3] === nothing

            @test_throws CapabilityError run_sampler(problem; sampler = StoredWalk(), checkpoint = path)
            @test_throws "Main.StoredWalk cannot write a checkpoint, because it does not export its state" run_sampler(
                problem; sampler = StoredWalk(), checkpoint = path,
            )
            @test_throws "cannot tell the format of run.txt from its name. A checkpoint file ends in .h5 or .hdf5" run_sampler(
                problem; sampler = recorder, checkpoint = "run.txt",
            )
            absent = joinpath(directory, "absent", "run.h5")
            @test_throws "the directory of $absent does not exist" run_sampler(problem; sampler = recorder, checkpoint = absent)
            @test_throws "checkpoint must be a path or a GWBayes.CheckpointPlan, found Int64" run_sampler(
                problem; sampler = recorder, checkpoint = 5,
            )
            @test length(recorder.plans) == 3 && !ispath(path)
        end
    end
end
