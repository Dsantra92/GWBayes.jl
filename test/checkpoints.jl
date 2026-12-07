using Distributions
using LinearAlgebra: I
using Random: Random, Xoshiro

function checkpoint_problem(; y = [0.3, 1.1, 2.4], slope = Normal(0, 2), sigma = 0.5, noise = nothing)
    x = [0.0, 1.0, 2.0]
    line(θ) = MvNormal(θ.slope .* x .+ θ.intercept, θ.sigma^2 * I)
    prior = (slope = slope, intercept = Normal(0.5, 1.0), sigma = sigma)
    return BayesianProblem(ObservationLikelihood(line, y; noise), prior)
end

# A backend that exports its state, which the core must give the checkpoint plan.
struct ExportingWalk end
GWBayes.capabilities(::ExportingWalk) = SamplerCapabilities(; state_export = true)
function GWBayes.run_backend(rng, problem, ::ExportingWalk; checkpoint = nothing)
    return GWBayes.SamplerOutput(; draws = [rand(rng, problem.prior)])
end

@testset "Checkpoints" begin
    problem = checkpoint_problem()
    sampler = (ndims = 2, nactive = 50, bounds = "MultiEllipsoid", proposal = sin, tuning = (walks = 25,))
    state = GWBayes.StoredGroup("it" => 120, "logz" => -3.5)
    push!(state.children, "live" => GWBayes.StoredData(rand(Xoshiro(1), 2, 5)))
    push!(state.children, "bound" => GWBayes.StoredGroup("type" => "none"))
    initial = Xoshiro(20261501)
    current = copy(initial)
    rand(current, 10)
    checkpoint = GWBayes.Checkpoint(;
        backend = "Test.Backend", backend_version = v"1.2.3",
        problem = GWBayes.problem_fingerprint(problem), sampler,
        initial_rng = initial, rng = current,
        iteration = 120, likelihood_evaluations = 480, sampling_time = 1.5, state,
    )

    @testset "plans" begin
        plan = GWBayes.CheckpointPlan("run.h5")
        @test (plan.path, plan.seconds, plan.iterations, plan.resume, plan.keep, plan.callback) ==
            ("run.h5", 600.0, nothing, true, false, nothing)
        custom = GWBayes.CheckpointPlan(SubString("run.h5x", 1, 6); seconds = 30, iterations = 100, resume = false, keep = true, callback = sin)
        @test (custom.path, custom.seconds, custom.iterations, custom.resume, custom.keep, custom.callback) ===
            ("run.h5", 30.0, 100, false, true, sin)
        @test GWBayes._checkpoint_plan(nothing) === nothing
        @test GWBayes._checkpoint_plan(plan) === plan
        @test GWBayes._checkpoint_plan("run.h5").path == "run.h5"
        @test_throws "checkpoint must be a path or a GWBayes.CheckpointPlan, found Int64" GWBayes._checkpoint_plan(1)
        @test_throws "seconds must not be negative, found -1" GWBayes.CheckpointPlan("run.h5"; seconds = -1)
        @test_throws "iterations must be at least 1, found 0" GWBayes.CheckpointPlan("run.h5"; iterations = 0)

        # A checkpoint is due by time, and by iterations when those are set.
        @test !GWBayes.checkpoint_due(plan, 1_000_000, 599.9)
        @test GWBayes.checkpoint_due(plan, 0, 600.0)
        @test !GWBayes.checkpoint_due(custom, 99, 29.9)
        @test GWBayes.checkpoint_due(custom, 100, 0.0) && GWBayes.checkpoint_due(custom, 1, 30.0)
        never = GWBayes.CheckpointPlan("run.h5"; seconds = Inf)
        @test !GWBayes.checkpoint_due(never, typemax(Int), 1.0e12)
        @test GWBayes.checkpoint_due(GWBayes.CheckpointPlan("run.h5"; seconds = 0), 0, 0.0)
    end

    @testset "documents" begin
        document = GWBayes._checkpoint_document(checkpoint)
        loaded = GWBayes._document_checkpoint(scrambled(document), "run.h5")
        @test loaded.backend == "Test.Backend" && loaded.backend_version == v"1.2.3"
        @test loaded.julia_version == VERSION && loaded.gwbayes_version == GWBayes.GWBAYES_VERSION
        @test (loaded.iteration, loaded.likelihood_evaluations, loaded.sampling_time) === (120, 480, 1.5)
        @test loaded.initial_rng == initial && loaded.rng == current && loaded.rng != loaded.initial_rng
        # The stored generator continues the stream of the run.
        @test rand(copy(loaded.rng), 5) == rand(copy(current), 5)
        # A sampler setting that is not plain data is recorded by its description.
        @test loaded.sampler ==
            (ndims = 2, nactive = 50, bounds = "MultiEllipsoid", proposal = GWBayes.Opaque("typeof(sin)", "sin"), tuning = (walks = 25,))
        @test GWBayes._document_checksum(loaded.state) == GWBayes._document_checksum(state)
        @test GWBayes._document_checksum(loaded.problem) == GWBayes._document_checksum(checkpoint.problem)
        @test GWBayes._document_checksum(GWBayes._checkpoint_document(loaded)) == GWBayes._document_checksum(document)
        @test GWBayes._attribute(document, "format", String, "run.h5") == "gwbayes.jl/checkpoint"
        @test GWBayes._attribute(document, "schema_version", Integer, "run.h5") == 1

        function failure(edit!; resign = true)
            changed = GWBayes._checkpoint_document(checkpoint)
            edit!(changed)
            resign && resign!(changed)
            return try
                GWBayes._document_checkpoint(scrambled(changed), "run.h5")
                ""
            catch error
                error isa Union{ArgumentError, DimensionMismatch} || rethrow()
                error.msg
            end
        end
        @test failure(identity) == ""
        @test failure(changed -> set_attribute!(changed, "format", nothing)) == "run.h5 is not a file of the format gwbayes.jl/checkpoint"
        @test failure(changed -> set_attribute!(changed, "format", "gwbayes.jl/result")) ==
            "run.h5 is not a file of the format gwbayes.jl/checkpoint, but of gwbayes.jl/result"
        @test failure(changed -> set_attribute!(changed, "schema_version", 2)) ==
            "run.h5 has schema version 2, and this version of GWBayes reads versions 1 to 1"
        mismatch = "the contents of run.h5 do not match its checksum. The file is corrupted or was changed after it was written"
        @test failure(changed -> entry(changed, "state", "live").value[1] += 1.0e-9; resign = false) == mismatch
        @test failure(changed -> entry(changed, "rng", "current").value[1] += 1; resign = false) == mismatch
        @test failure(changed -> set_attribute!(changed, "iteration", 121); resign = false) == mismatch
        @test failure(changed -> set_attribute!(entry(changed, "state"), "logz", -3.4); resign = false) == mismatch
        @test failure(changed -> set_child!(changed, "state", nothing)) == "run.h5 has no entry state"
        @test failure(changed -> set_child!(changed, "problem", GWBayes.StoredData(1.0))) ==
            "the entry problem of run.h5 is a value, expected a group"
        @test failure(changed -> set_child!(changed, "rng", nothing)) == "run.h5 has no entry rng"
        @test failure(changed -> set_child!(entry(changed, "rng"), "initial", nothing)) == "the generator of run.h5 has no entry initial"
        @test failure(changed -> set_child!(entry(changed, "rng"), "current", GWBayes.StoredData(UInt64[1, 2]))) ==
            "the generator state of run.h5 cannot be restored by Julia $VERSION. Resume with Julia $VERSION, which wrote the checkpoint"
        @test failure(changed -> set_attribute!(entry(changed, "rng"), "type", "Random.MersenneTwister")) ==
            "run.h5 holds the state of a Random.MersenneTwister generator, which is not supported"
        @test failure(changed -> set_attribute!(changed, "iteration", nothing)) == "run.h5 has no attribute iteration"
        @test failure(changed -> set_attribute!(changed, "backend", 5)) == "the attribute backend of run.h5 has type Int64, expected String"
        @test failure(changed -> set_child!(changed, "sampler", GWBayes._encode_value([1, 2], "the sampler configuration", true))) ==
            "the entry sampler of run.h5 is a value, expected a group"
        @test failure(changed -> set_child!(changed, "sampler", GWBayes._encode_value(Dict("a" => 1), "the sampler configuration", true))) ==
            "the sampler configuration of run.h5 is not a named tuple"

        # A result is not a checkpoint, and a checkpoint is not a result.
        result = SamplingResult(;
            posterior = Samples((x = [1.0, 2.0],)), sampled_names = [:x], provenance = GWBayes.Provenance(sampler = "reader"),
        )
        @test_throws "run.h5 is not a file of the format gwbayes.jl/checkpoint, but of gwbayes.jl/result" GWBayes._document_checkpoint(
            GWBayes._result_document(result), "run.h5",
        )
        @test_throws "run.h5 is not a file of the format gwbayes.jl/result, but of gwbayes.jl/checkpoint" GWBayes._document_result(
            document, "run.h5",
        )
    end

    @testset "problem fingerprint" begin
        fingerprint = GWBayes.problem_fingerprint(problem)
        @test GWBayes._attribute(fingerprint, "names", Vector{String}, "the problem") == ["slope", "intercept", "sigma"]
        @test GWBayes._attribute(fingerprint, "sampled", Vector{String}, "the problem") == ["slope", "intercept"]
        @test GWBayes._attribute(fingerprint, "fixed", Vector{String}, "the problem") == ["sigma"]
        @test GWBayes._attribute(fingerprint, "coordinates", Vector{String}, "the problem") == ["slope", "intercept"]
        @test ismissing(GWBayes._optional_attribute(fingerprint, "noise_log_likelihood", Real, "the problem"))
        cube = entry(fingerprint, "cube").value
        @test size(cube) == (2, GWBayes.CHECKPOINT_PROBES) && all(u -> 0 < u < 1, cube)
        parameters = entry(fingerprint, "parameters").value
        likelihoods = entry(fingerprint, "log_likelihood").value
        for probe in 1:GWBayes.CHECKPOINT_PROBES
            point = from_unit_cube(problem.prior, cube[:, probe])
            @test parameters[:, probe] == [point.slope, point.intercept]
            @test likelihoods[probe] == log_likelihood(problem, point)
        end
        @test GWBayes._decode_value(entry(fingerprint, "fixed_values"), "the fixed parameters") === (sigma = 0.5,)
        # The fingerprint is the same for the same problem and does not use the generator of the run.
        Random.seed!(1)
        before = rand()
        Random.seed!(1)
        again = GWBayes.problem_fingerprint(checkpoint_problem())
        @test rand() == before
        @test GWBayes._document_checksum(again) == GWBayes._document_checksum(fingerprint)
        @test GWBayes._document_checksum(GWBayes.problem_fingerprint(checkpoint_problem(y = [0.3, 1.1, 2.5]))) !=
            GWBayes._document_checksum(fingerprint)
        noisy = GWBayes.problem_fingerprint(checkpoint_problem(noise = MvNormal(zeros(3), 0.25I)))
        @test GWBayes._attribute(noisy, "noise_log_likelihood", Float64, "the problem") ==
            noise_log_likelihood(checkpoint_problem(noise = MvNormal(zeros(3), 0.25I)))
        @test_throws "a checkpoint needs a BayesianProblem, found" GWBayes.problem_fingerprint((likelihood = sum,))
    end

    @testset "compatibility" begin
        function check(;
                problem = problem, backend = "Test.Backend", backend_version = v"1.2.3", sampler = sampler,
                rng = copy(initial), checkpoint = checkpoint,
            )
            return GWBayes.check_checkpoint(checkpoint, "run.h5"; problem, backend, backend_version, sampler, rng)
        end
        @test check() === nothing
        @test check(problem = checkpoint_problem()) === nothing
        # The checkpoint read back from a document is accepted like the one that was written.
        @test check(checkpoint = GWBayes._document_checkpoint(GWBayes._checkpoint_document(checkpoint), "run.h5")) === nothing

        # Data and model
        @test_throws "the likelihood differs from that of the checkpoint run.h5. Its log likelihood at a probe point is" check(
            problem = checkpoint_problem(y = [0.3, 1.1, 2.5]),
        )
        @test_throws "The data or the model differ from those of the interrupted run" check(
            problem = checkpoint_problem(y = [0.3, 1.1, 2.4 + 1.0e-6]),
        )
        @test check(problem = checkpoint_problem(y = [0.3, 1.1, 2.4 + 1.0e-15])) === nothing
        @test_throws "the noise log likelihood is" check(problem = checkpoint_problem(noise = MvNormal(zeros(3), 0.25I)))

        # Prior
        @test_throws "the prior differs from that of the checkpoint run.h5. It maps a probe point of the unit cube to slope =" check(
            problem = checkpoint_problem(slope = Normal(0, 2.1)),
        )
        @test_throws "the prior differs from that of the checkpoint run.h5. It maps a probe point of the unit cube to slope =" check(
            problem = checkpoint_problem(slope = Uniform(-4, 4)),
        )
        @test_throws "the fixed parameters differ from those of the checkpoint run.h5, which has (sigma = 0.5,)" check(
            problem = checkpoint_problem(sigma = 0.6),
        )
        @test_throws "the prior differs from that of the checkpoint run.h5. Its sampled parameters are slope, intercept, sigma, and the checkpoint has slope, intercept" check(
            problem = checkpoint_problem(sigma = Exponential(1.0)),
        )
        renamed = BayesianProblem(θ -> -θ.gradient^2, (gradient = Normal(0, 2), intercept = Normal(0.5, 1.0), sigma = 0.5))
        @test_throws "the prior differs from that of the checkpoint run.h5. Its parameters are gradient, intercept, sigma, and the checkpoint has slope, intercept, sigma" check(
            problem = renamed,
        )
        unfixed = BayesianProblem(θ -> -θ.slope^2, (slope = Normal(0, 2), intercept = Normal(0.5, 1.0)))
        @test_throws "Its parameters are slope, intercept, and the checkpoint has slope, intercept, sigma" check(problem = unfixed)
        vector = BayesianProblem(θ -> -sum(abs2, θ.slope), (slope = MvNormal(zeros(2), I), intercept = 0.5, sigma = 0.5))
        @test_throws "Its sampled parameters are slope, and the checkpoint has slope, intercept" check(problem = vector)
        @test_throws "a checkpoint needs a BayesianProblem, found" check(problem = (likelihood = sum,))

        # Sampler
        @test_throws "the sampler differs from that of the checkpoint run.h5. Its nactive is 60, and the checkpoint has 50" check(
            sampler = merge(sampler, (nactive = 60,)),
        )
        @test_throws "Its enlarge is 1.25, and the checkpoint has not set" check(sampler = merge(sampler, (enlarge = 1.25,)))
        @test_throws "Its bounds is not set, and the checkpoint has \"MultiEllipsoid\"" check(
            sampler = Base.structdiff(sampler, (bounds = 1,)),
        )
        @test_throws "Its proposal is Opaque(typeof(cos): cos), and the checkpoint has Opaque(typeof(sin): sin)" check(
            sampler = merge(sampler, (proposal = cos,)),
        )
        @test_throws "Its tuning is (walks = 30,), and the checkpoint has (walks = 25,)" check(
            sampler = merge(sampler, (tuning = (walks = 30,),)),
        )
        @test_throws "Its nactive is 50.5, and the checkpoint has 50" check(sampler = merge(sampler, (nactive = 50.5,)))

        # Backend and generator
        @test_throws "the checkpoint run.h5 was written by Test.Backend and cannot continue a run of Other.Backend" check(
            backend = "Other.Backend",
        )
        @test_throws "the checkpoint run.h5 holds the sampler state of version 1.2.3, and version 1.3.0 is loaded. Resume with the version that wrote the checkpoint" check(
            backend_version = v"1.3.0",
        )
        generator = "the run starts from another generator state than the run that wrote the checkpoint run.h5. " *
            "Pass the same seed, or start anew with resume = false"
        @test_throws generator check(rng = Xoshiro(1))
        @test_throws generator check(rng = copy(current))
        @test_throws generator check(rng = Random.MersenneTwister(20261501))
        @test_throws generator check(rng = Random.default_rng())

        # Another minor version of Julia is accepted with a warning, another patch version silently.
        fields = map(name -> getfield(checkpoint, name), NamedTuple{fieldnames(GWBayes.Checkpoint)}(fieldnames(GWBayes.Checkpoint)))
        older = GWBayes.Checkpoint(; fields..., julia_version = v"1.9.4")
        @test_logs (:warn, r"The checkpoint run.h5 was written with Julia 1.9.4") check(checkpoint = older)
        patch = GWBayes.Checkpoint(; fields..., julia_version = VersionNumber(VERSION.major, VERSION.minor, VERSION.patch + 1))
        @test_logs check(checkpoint = patch)
    end

    @testset "run_sampler" begin
        # A backend that does not export its state refuses a checkpoint before it samples.
        walk = PriorWalk()
        @test_throws CapabilityError run_sampler(problem; sampler = walk, checkpoint = "run.h5")
        @test_throws "Main.PriorWalk cannot write a checkpoint, because it does not export its state" run_sampler(
            problem; sampler = walk, checkpoint = GWBayes.CheckpointPlan("run.h5"),
        )
        @test walk.calls[] == 0
        @test_throws CapabilityError run_sampler(problem; sampler = walk, require = :state_export)
        @test_throws "checkpoint must be a path or a GWBayes.CheckpointPlan, found Int64" run_sampler(
            problem; sampler = ExportingWalk(), checkpoint = 1,
        )
        @test_throws "cannot tell the format of run.txt from its name. A checkpoint file ends in .h5 or .hdf5" run_sampler(
            problem; sampler = ExportingWalk(), checkpoint = "run.txt",
        )
        if Base.get_extension(GWBayes, :GWBayesHDF5Ext) === nothing
            @test_throws "reading and writing run.h5 needs the HDF5 package. Load it with `using HDF5`" run_sampler(
                problem; sampler = ExportingWalk(), checkpoint = "run.h5",
            )
            @test_throws "reading and writing run.h5 needs the HDF5 package" GWBayes.save_checkpoint("run.h5", checkpoint)
            @test_throws "reading and writing run.h5 needs the HDF5 package" GWBayes.load_checkpoint("run.h5")
        end
        @test_throws "cannot tell the format of run.txt from its name. A checkpoint file ends in .h5 or .hdf5" GWBayes.save_checkpoint(
            "run.txt", checkpoint,
        )
        @test run_sampler(problem; sampler = ExportingWalk(), require = :state_export, seed = 1) isa SamplingResult
        # The time that a run took before its checkpoint counts toward the sampling time.
        @test GWBayes.SamplerOutput(; draws = [1]).earlier_sampling_time === 0.0
    end
end
