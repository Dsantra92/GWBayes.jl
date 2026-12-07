# Checkpoints of the NestedSamplers backend: a run that is interrupted and
# continued, in one process and across two, against the uninterrupted run, and
# the checkpoints that a run must refuse.

using HDF5: HDF5, attributes, h5open
using NestedSamplers: NestedSamplers, Nested
using Random: Random

include("checkpoint_case.jl")

struct Interruption <: Exception end

# The weighted samples in order are the iterations of the run with their
# likelihood history. Together with the draws, the evidence and the likelihood
# count they decide whether two runs are the same.
function same_run(one, other)
    return same_samples(one.weighted, other.weighted) && same_samples(one.posterior, other.posterior) &&
        one.evidence === other.evidence &&
        one.provenance.likelihood_evaluations === other.provenance.likelihood_evaluations &&
        one.provenance.seed === other.provenance.seed && one.provenance.initial_rng == other.provenance.initial_rng &&
        one.provenance.settings === other.provenance.settings
end

sample_case(case; kwargs...) =
    run_sampler(case.problem; sampler = case.sampler(), seed = case.seed, case.settings..., kwargs...)

# Run the case until the first checkpoint from `stop` on, and leave that checkpoint in `path`.
function interrupt_case(case, path; stop = case.stop)
    callback = (file, iteration) -> iteration >= stop && throw(Interruption())
    plan = GWBayes.CheckpointPlan(path; iterations = case.interval, seconds = Inf, callback)
    @test_throws Interruption sample_case(case; checkpoint = plan)
    return path
end

# Read a checkpoint file as a document, change it, and write it with a valid checksum.
function rewrite_checkpoint(edit!, source, target)
    document = GWBayes.read_document(Val(:hdf5), source)
    edit!(document)
    GWBayes.write_document(Val(:hdf5), target, resign!(document))
    return target
end

function refusal_message(f)
    return try
        f()
        ""
    catch error
        error isa Union{ArgumentError, DimensionMismatch} || rethrow()
        error.msg
    end
end

state_entry(checkpoint, name) = GWBayes._optional_child(checkpoint.state, name)
state_attribute(checkpoint, name) = GWBayes._optional_attribute(checkpoint.state, name, Any, "the state")

@testset "Checkpoints ($SUITE)" begin
    @test capabilities(Nested(2, 50)).state_export
    case = checkpoint_case()
    baseline = sample_case(case)
    rows = length(baseline.weighted)
    @test rows - 200 > case.stop + case.interval

    mktempdir() do directory
        @testset "a run with checkpoints is the plain run" begin
            path = joinpath(directory, "whole.h5")
            written = Int[]
            plan = GWBayes.CheckpointPlan(
                path; iterations = case.interval, seconds = Inf,
                callback = (file, iteration) -> (@test file == path && isfile(file); push!(written, iteration)),
            )
            whole = sample_case(case; checkpoint = plan)
            @test same_run(whole, baseline)
            # The checkpoint is not a setting of the result, and it is removed when the run completes.
            @test whole.provenance.settings === (dlogz = 0.1,)
            @test written == collect((case.interval + 1):case.interval:(rows - 200))
            @test !ispath(path) && isempty(readdir(directory))

            kept = sample_case(case; checkpoint = GWBayes.CheckpointPlan(path; iterations = case.interval, seconds = Inf, keep = true))
            @test same_run(kept, baseline)
            @test readdir(directory) == ["whole.h5"]
            last_checkpoint = GWBayes.load_checkpoint(path)
            @test last_checkpoint.iteration == last(written)
            # A repeated run continues from the checkpoint that was kept and ends in the same result.
            evaluated = Ref(0)
            counted = merge(case, (problem = BayesianProblem(
                θ -> (evaluated[] += 1; log_likelihood(case.problem, θ)), case.problem.prior,
            ),))
            again = sample_case(counted; checkpoint = path)
            @test same_run(again, baseline)
            @test evaluated[] < 0.2 * baseline.provenance.likelihood_evaluations
            @test !ispath(path)

            # Checkpoints by time: with no waiting time, one after every iteration.
            written = Int[]
            every = GWBayes.CheckpointPlan(path; seconds = 0, callback = (file, iteration) -> push!(written, iteration))
            short = sample_case(case; checkpoint = every, maxiter = 40)
            @test written == collect(2:40) && length(short.weighted) == 240
            written = Int[]
            never = GWBayes.CheckpointPlan(path; seconds = Inf, callback = (file, iteration) -> push!(written, iteration))
            @test same_run(sample_case(case; checkpoint = never), baseline)
            @test isempty(written) && !ispath(path)
        end

        @testset "interrupted and continued" begin
            path = interrupt_case(case, joinpath(directory, "interrupted.h5"))
            @test readdir(directory) == ["interrupted.h5"]
            saved = GWBayes.load_checkpoint(path)
            @test saved.iteration == case.stop + 1 < rows - 200
            @test saved.backend == "NestedSamplers.Nested" && saved.backend_version == pkgversion(NestedSamplers)
            @test saved.julia_version == VERSION && saved.gwbayes_version == GWBayes.GWBAYES_VERSION
            @test saved.initial_rng == Random.Xoshiro(case.seed) && saved.rng != saved.initial_rng
            @test saved.sampler.nactive == 200 && saved.sampler.proposal == "NestedSamplers.Proposals.RWalk"
            @test saved.sampler.proposal_settings === (ratio = 0.5, walks = 25)
            @test 0 < saved.likelihood_evaluations < baseline.provenance.likelihood_evaluations
            @test saved.sampling_time > 0
            # The checkpoint holds the bounds and the adapted proposal scale of the run.
            @test GWBayes._attribute(state_entry(saved, "bound"), "type", String, "the bound") == "MultiEllipsoid"
            @test state_attribute(saved, "has_bounds") === true
            @test 0 < state_attribute(saved, "proposal_scale") < 1
            @test size(state_entry(saved, "live_u").value) == (2, 200)
            # Its history is that of the uninterrupted run up to the checkpoint.
            @test state_entry(saved, "dead_logl").value == baseline.weighted.log_likelihood[1:saved.iteration]
            @test permutedims(state_entry(saved, "dead_u").value) == baseline.native.cube[1:saved.iteration, :]

            bytes = read(path)
            resumed = sample_case(case; checkpoint = path)
            @test same_run(resumed, baseline)
            @test length(resumed.weighted) == rows && resumed.native.excluded == 0
            @test resumed.native.cube == baseline.native.cube
            @test resumed.provenance.sampling_time >= saved.sampling_time
            @test !ispath(path)

            # A run that is interrupted twice
            write(path, bytes)
            later = GWBayes.CheckpointPlan(
                path; iterations = 150, seconds = Inf,
                callback = (file, iteration) -> iteration >= 1200 && throw(Interruption()),
            )
            @test_throws Interruption sample_case(case; checkpoint = later)
            second = GWBayes.load_checkpoint(path)
            @test second.iteration == saved.iteration + 300 && second.initial_rng == saved.initial_rng
            @test second.sampling_time >= saved.sampling_time
            @test same_run(sample_case(case; checkpoint = path), baseline)

            # The stopping rule may change. The continued run then stops as an uninterrupted run with that rule.
            write(path, bytes)
            capped = sample_case(case; checkpoint = path, maxiter = saved.iteration + 50)
            @test length(capped.weighted) == saved.iteration + 50 + 200
            plain_capped = sample_case(case; maxiter = saved.iteration + 50)
            @test same_samples(capped.weighted, plain_capped.weighted) && capped.evidence === plain_capped.evidence

            # Without resume the run starts anew and replaces the checkpoint.
            write(path, bytes)
            fresh = Int[]
            anew = GWBayes.CheckpointPlan(
                path; iterations = case.interval, seconds = Inf, resume = false,
                callback = (file, iteration) -> push!(fresh, iteration),
            )
            @test same_run(sample_case(case; checkpoint = anew), baseline)
            @test first(fresh) == case.interval + 1 && !ispath(path)
            # A run that writes no checkpoint leaves a file at the path alone.
            write(path, bytes)
            untouched = GWBayes.CheckpointPlan(path; seconds = Inf, resume = false)
            @test same_run(sample_case(case; checkpoint = untouched), baseline)
            @test read(path) == bytes
            rm(path)
        end

        @testset "other bounds and proposals" begin
            mixture = let
                log_density(θ) = log(0.4 * pdf(MvNormal([-3.0, -2.0], 0.16I), [θ.x, θ.y]) + 0.6 * pdf(MvNormal([3.0, 2.5], 0.36I), [θ.x, θ.y]))
                BayesianProblem(log_density, (x = Uniform(-6, 6), y = Uniform(-6, 6)))
            end
            variants = (
                ("two modes", merge(case, (problem = mixture, sampler = () -> Nested(2, 300), stop = 1_500))),
                ("one ellipsoid and slices", checkpoint_case(;
                    sampler = () -> Nested(2, 200; bounds = NestedSamplers.Bounds.Ellipsoid, proposal = NestedSamplers.Proposals.Slice()),
                )),
                ("no bounds", merge(
                    checkpoint_case(; sampler = () -> Nested(2, 100; bounds = NestedSamplers.Bounds.NoBounds)), (stop = 400,),
                )),
                ("random stagger", checkpoint_case(; sampler = () -> Nested(2, 200; proposal = NestedSamplers.Proposals.RStagger()))),
            )
            for (name, variant) in variants
                expected = sample_case(variant)
                path = interrupt_case(variant, joinpath(directory, "variant.h5"))
                saved = GWBayes.load_checkpoint(path)
                bound = state_entry(saved, "bound")
                if name == "two modes"
                    # The live points of both modes are bounded by an ellipsoid each.
                    @test GWBayes._attribute(bound, "type", String, "the bound") == "MultiEllipsoid"
                    @test GWBayes._attribute(bound, "count", Integer, "the bound") >= 2
                elseif name == "one ellipsoid and slices"
                    @test GWBayes._attribute(bound, "type", String, "the bound") == "Ellipsoid"
                end
                @test same_run(sample_case(variant; checkpoint = path), expected)
                @test !ispath(path)
            end
        end

        @testset "interrupted in one process and continued in another" begin
            folder = mkdir(joinpath(directory, "processes"))
            path = joinpath(folder, "run.checkpoint.h5")
            output = joinpath(folder, "resumed.h5")
            script = joinpath(@__DIR__, "checkpoint_process.jl")
            function stage(mode)
                log = IOBuffer()
                command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $script $mode $path $output`
                process = run(pipeline(ignorestatus(command); stdout = log, stderr = log))
                return process, String(take!(log))
            end

            # The first process is killed right after a checkpoint is in place.
            interrupted, log = stage("interrupt")
            @test !success(interrupted)
            Sys.iswindows() || @test interrupted.termsignal == 9
            @test readdir(folder) == ["run.checkpoint.h5"]
            saved = GWBayes.load_checkpoint(path)
            @test saved.iteration == case.stop + 1
            @test saved.initial_rng == Random.Xoshiro(case.seed)
            @test state_entry(saved, "dead_logl").value == baseline.weighted.log_likelihood[1:saved.iteration]
            @test 0 < state_attribute(saved, "proposal_scale") < 1

            # A new process continues the run to the result of the uninterrupted one.
            continued, log = stage("resume")
            success(continued) || @info "the resuming process failed" log
            @test success(continued)
            @test readdir(folder) == ["resumed.h5"]
            resumed = load_result(output)
            @test same_samples(resumed.weighted, baseline.weighted)
            @test same_samples(resumed.posterior, baseline.posterior)
            @test resumed.posterior.iteration == baseline.posterior.iteration
            @test resumed.evidence === baseline.evidence
            @test resumed.provenance.likelihood_evaluations === baseline.provenance.likelihood_evaluations
            @test resumed.provenance.seed === case.seed && resumed.provenance.initial_rng == Random.Xoshiro(case.seed)
            @test resumed.provenance.settings === baseline.provenance.settings
            @test resumed.provenance.sampling_time >= saved.sampling_time
        end

        @testset "checkpoints that a run refuses" begin
            good = interrupt_case(case, joinpath(directory, "good.h5"))
            bytes = read(good)
            path = joinpath(directory, "refused.h5")
            # A refused checkpoint stays as it was.
            function refusal(variant = case; edit! = nothing, kwargs...)
                edit! === nothing ? write(path, bytes) : rewrite_checkpoint(edit!, good, path)
                before = read(path)
                message = refusal_message(() -> sample_case(variant; checkpoint = path, kwargs...))
                @test read(path) == before
                return message
            end

            # Data, prior and sampler
            @test occursin(
                "the likelihood differs from that of the checkpoint $path. Its log likelihood at a probe point is",
                refusal(checkpoint_case(y = [-1.625, -0.25, 1.875, 2.125, 3.626])),
            )
            @test occursin(
                "The data or the model differ from those of the interrupted run",
                refusal(checkpoint_case(y = [-1.625, -0.25, 1.875, 2.125, 3.626])),
            )
            @test occursin(
                "the prior differs from that of the checkpoint $path. It maps a probe point of the unit cube to slope =",
                refusal(checkpoint_case(slope = Normal(0.25, 1.26))),
            )
            @test refusal(checkpoint_case(sigma = 0.51)) ==
                "the fixed parameters differ from those of the checkpoint $path, which has (sigma = 0.5,)"
            @test refusal(checkpoint_case(sigma = Exponential(1.0), sampler = () -> Nested(3, 200))) ==
                "the prior differs from that of the checkpoint $path. Its sampled parameters are slope, intercept, sigma, " *
                "and the checkpoint has slope, intercept"
            @test refusal(checkpoint_case(sampler = () -> Nested(2, 250; proposal = NestedSamplers.Proposals.RWalk()))) ==
                "the sampler differs from that of the checkpoint $path. Its nactive is 250, and the checkpoint has 200"
            @test refusal(checkpoint_case(sampler = () -> Nested(2, 200))) ==
                "the sampler differs from that of the checkpoint $path. Its update_interval is 300, and the checkpoint has 750"
            @test refusal(checkpoint_case(sampler = () -> Nested(2, 200; proposal = NestedSamplers.Proposals.RWalk(walks = 30), update_interval = 3.75))) ==
                "the sampler differs from that of the checkpoint $path. Its proposal_settings is (ratio = 0.5, walks = 30), " *
                "and the checkpoint has (ratio = 0.5, walks = 25)"
            @test refusal(checkpoint_case(sampler = () -> Nested(2, 200; proposal = NestedSamplers.Proposals.RWalk(), bounds = NestedSamplers.Bounds.Ellipsoid))) ==
                "the sampler differs from that of the checkpoint $path. Its bounds is \"NestedSamplers.Bounds.Ellipsoid\", " *
                "and the checkpoint has \"NestedSamplers.Bounds.MultiEllipsoid\""
            @test refusal(checkpoint_case(sampler = () -> Nested(2, 200; proposal = NestedSamplers.Proposals.RWalk(), enlarge = 1.5))) ==
                "the sampler differs from that of the checkpoint $path. Its enlarge is 1.5, and the checkpoint has 1.25"
            # The adapted scale of the proposal is state and not configuration.
            write(path, bytes)
            scaled = checkpoint_case(sampler = () -> Nested(2, 200; proposal = NestedSamplers.Proposals.RWalk(scale = 0.7)))
            @test same_run(sample_case(scaled; checkpoint = path), baseline)

            # Generator
            @test refusal(merge(case, (seed = case.seed + 1,))) ==
                "the run starts from another generator state than the run that wrote the checkpoint $path. " *
                "Pass the same seed, or start anew with resume = false"
            write(path, bytes)
            @test_throws "a checkpoint stores the state of a Random.Xoshiro generator, found Random.MersenneTwister. Pass a seed to run_sampler" run_sampler(
                case.problem; sampler = case.sampler(), rng = Random.MersenneTwister(1), checkpoint = path,
            )
            @test_throws "a checkpoint stores the state of a Random.Xoshiro generator, found Random.TaskLocalRNG" run_sampler(
                case.problem; sampler = case.sampler(), checkpoint = path,
            )
            # A generator in the state of the seed continues the run. Only the result records no seed.
            by_generator = run_sampler(
                case.problem; sampler = case.sampler(), rng = Random.Xoshiro(case.seed), checkpoint = path, case.settings...,
            )
            @test same_samples(by_generator.weighted, baseline.weighted) && by_generator.evidence === baseline.evidence
            @test ismissing(by_generator.provenance.seed) && by_generator.provenance.initial_rng == Random.Xoshiro(case.seed)

            # Settings
            @test refusal(; thinning = 2) ==
                "a run with a checkpoint takes the settings dlogz, maxiter, maxcall, maxlogl, progress, found thinning"
            @test refusal(; chain_type = Array) ==
                "chain_type cannot be set, because GWBayes reads the steps and final live points of the run"

            # Other files, formats, versions and backends
            save_result(path, baseline; overwrite = true)
            @test_throws "$path is not a file of the format gwbayes.jl/checkpoint, but of gwbayes.jl/result" sample_case(case; checkpoint = path)
            @test_throws "$good is not a file of the format gwbayes.jl/result, but of gwbayes.jl/checkpoint" load_result(good)
            h5open(file -> (file["values"] = [1.0]), path, "w")
            @test_throws "$path is not a file of the format gwbayes.jl/checkpoint" sample_case(case; checkpoint = path)
            write(path, bytes)
            h5open(path, "r+") do file
                HDF5.delete_attribute(file, "schema_version")
                attributes(file)["schema_version"] = 2
            end
            @test_throws "$path has schema version 2, and this version of GWBayes reads versions 1 to 1" sample_case(case; checkpoint = path)
            @test refusal(; edit! = document -> set_attribute!(document, "backend_version", "0.8.0")) ==
                "the checkpoint $path holds the sampler state of version 0.8.0, and version $(pkgversion(NestedSamplers)) is loaded. " *
                "Resume with the version that wrote the checkpoint"
            @test refusal(; edit! = document -> set_attribute!(document, "backend", "Other.Sampler")) ==
                "the checkpoint $path was written by Other.Sampler and cannot continue a run of NestedSamplers.Nested"
            @test refusal(; edit! = document -> set_child!(entry(document, "rng"), "current", GWBayes.StoredData(UInt64[1, 2, 3]))) ==
                "the generator state of $path cannot be restored by Julia $VERSION. Resume with Julia $VERSION, which wrote the checkpoint"
            @test refusal(; edit! = document -> set_attribute!(entry(document, "rng"), "type", "Random.MersenneTwister")) ==
                "$path holds the state of a Random.MersenneTwister generator, which is not supported"

            # A sampler state of another shape than the sampler
            @test refusal(; edit! = document -> set_child!(entry(document, "state"), "live_u", GWBayes.StoredData(zeros(2, 199)))) ==
                "the entry live_u of the sampler state of $path is not a Float64 array of size (2, 200)"
            @test refusal(; edit! = document -> set_child!(entry(document, "state"), "dead_logl", GWBayes.StoredData(zeros(3)))) ==
                "the entry dead_logl of the sampler state of $path is not a Float64 array of size ($(case.stop + 1),)"
            @test refusal(; edit! = document -> set_child!(entry(document, "state"), "live_logl", nothing)) ==
                "the sampler state of $path has no entry live_logl"
            @test refusal(; edit! = document -> set_attribute!(entry(document, "state"), "logz", nothing)) ==
                "the sampler state of $path has no attribute logz"
            @test refusal(; edit! = document -> set_attribute!(entry(document, "state", "bound"), "type", "Cube")) ==
                "the bound of $path has the unknown type \"Cube\""
            @test refusal(; edit! = document -> set_child!(entry(document, "state", "bound", "1"), "A", GWBayes.StoredData(zeros(3, 3)))) ==
                "the entry A of the bound of $path is not a Float64 array of size (2, 2)"
            @test refusal(; edit! = document -> set_child!(document, "problem", nothing)) == "$path has no entry problem"

            # Files that were cut short or changed
            for kept in (0, 100, length(bytes) ÷ 2, length(bytes) - 1)
                write(path, bytes[1:kept])
                message = refusal_message(() -> sample_case(case; checkpoint = path))
                @test occursin(path, message)
                @test occursin(r"is not an HDF5 file|cannot be read as an HDF5 file. It may be truncated or corrupted", message)
                @test read(path) == bytes[1:kept]
            end
            needle = collect(reinterpret(UInt8, baseline.weighted.log_likelihood[1:3]))
            offsets = findall(index -> view(bytes, index:(index + length(needle) - 1)) == needle, 1:(length(bytes) - length(needle)))
            @test length(offsets) == 1
            changed = copy(bytes)
            changed[only(offsets)] ⊻= 0x01
            write(path, changed)
            @test_throws "the contents of $path do not match its checksum. The file is corrupted or was changed after it was written" sample_case(
                case; checkpoint = path,
            )
            @test read(path) == changed

            # A checkpoint of another minor version of Julia is continued with a warning.
            rewrite_checkpoint(document -> set_attribute!(document, "julia_version", "1.9.4"), good, path)
            continued = @test_logs (:warn, r"was written with Julia 1.9.4") match_mode = :any sample_case(case; checkpoint = path)
            @test same_run(continued, baseline)

            # The unchanged checkpoint is still good, also when it is rewritten.
            rewrite_checkpoint(identity, good, path)
            @test same_run(sample_case(case; checkpoint = path), baseline)
            @test same_run(sample_case(case; checkpoint = good), baseline)
            @test isempty(filter(endswith(".tmp"), readdir(directory)))
        end
    end
end
