# Checkpoints. A portable result describes an analysis and its samples. A
# checkpoint holds what a backend needs to continue an interrupted run: its
# working state, the state of the random number generator, and a description
# of the problem and the sampler that a resumed run must match.

const CHECKPOINT_FORMAT = "gwbayes.jl/checkpoint"
const CHECKPOINT_SCHEMA_VERSION = 1

"""
    GWBayes.CheckpointPlan(path; seconds = 600, iterations = nothing, resume = true, keep = false, callback = nothing)

Where and when a run writes its checkpoint. Pass it, or just the path, as the
`checkpoint` keyword of [`run_sampler`](@ref).

- `path` names the checkpoint file. It ends in `.h5` or `.hdf5`, and HDF5 must
  be loaded.
- A checkpoint is written when `seconds` have passed since the last one, and
  also every `iterations` iterations of the sampler when that is set.
- With `resume`, a run continues from the file when it exists. Without it, the
  run starts anew and replaces the file.
- The file is removed when the run completes, unless `keep` is set.
- `callback(path, iteration)` is called after each checkpoint is in place.
"""
struct CheckpointPlan
    path::String
    seconds::Float64
    iterations::Union{Nothing, Int}
    resume::Bool
    keep::Bool
    callback::Any

    function CheckpointPlan(
            path::AbstractString;
            seconds::Real = 600, iterations::Union{Nothing, Integer} = nothing,
            resume::Bool = true, keep::Bool = false, callback = nothing,
        )
        seconds >= 0 || throw(ArgumentError("seconds must not be negative, found $seconds"))
        iterations === nothing || iterations >= 1 ||
            throw(ArgumentError("iterations must be at least 1, found $iterations"))
        return new(String(path), Float64(seconds), iterations, resume, keep, callback)
    end
end

_checkpoint_plan(::Nothing) = nothing
_checkpoint_plan(plan::CheckpointPlan) = plan
_checkpoint_plan(path::AbstractString) = CheckpointPlan(path)
function _checkpoint_plan(value)
    throw(ArgumentError("checkpoint must be a path or a GWBayes.CheckpointPlan, found $(typeof(value))"))
end

"""
    GWBayes.checkpoint_due(plan, iterations, seconds) -> Bool

Whether a checkpoint is due after `iterations` iterations and `seconds`
seconds since the last one.
"""
function checkpoint_due(plan::CheckpointPlan, iterations::Integer, seconds::Real)
    return seconds >= plan.seconds || (plan.iterations !== nothing && iterations >= plan.iterations)
end

"""
    GWBayes.Checkpoint(; backend, backend_version, problem, sampler, initial_rng, rng, iteration,
        likelihood_evaluations, sampling_time, state)

The state of an interrupted run.

- `backend` names the sampler type and `backend_version` the version of its
  package, whose state layout the checkpoint holds.
- `problem` is the [`GWBayes.problem_fingerprint`](@ref) of the problem.
- `sampler` holds the configuration of the sampler as a named tuple.
- `initial_rng` is the generator state at the start of the run and `rng` the
  state at the checkpoint.
- `iteration`, `likelihood_evaluations` and `sampling_time` in seconds count
  the work up to the checkpoint.
- `state` is the working state of the backend as a [`GWBayes.StoredGroup`](@ref).
- `julia_version` and `gwbayes_version` identify the software that wrote it.
"""
Base.@kwdef struct Checkpoint
    backend::String
    backend_version::VersionNumber
    julia_version::VersionNumber = VERSION
    gwbayes_version::VersionNumber = GWBAYES_VERSION
    problem::StoredGroup
    sampler::NamedTuple
    initial_rng::Xoshiro
    rng::Xoshiro
    iteration::Int
    likelihood_evaluations::Int
    sampling_time::Float64
    state::StoredGroup
end

_rng_words(rng::Xoshiro) = UInt64[getfield(rng, field) for field in fieldnames(Xoshiro)]

function _checkpoint_document(checkpoint::Checkpoint)
    root = StoredGroup(
        "format" => CHECKPOINT_FORMAT,
        "schema_version" => CHECKPOINT_SCHEMA_VERSION,
        "backend" => checkpoint.backend,
        "backend_version" => string(checkpoint.backend_version),
        "julia_version" => string(checkpoint.julia_version),
        "gwbayes_version" => string(checkpoint.gwbayes_version),
        "iteration" => checkpoint.iteration,
        "likelihood_evaluations" => checkpoint.likelihood_evaluations,
        "sampling_time" => checkpoint.sampling_time,
    )
    generator = StoredGroup("type" => "Random.Xoshiro")
    push!(generator.children, "initial" => StoredData(_rng_words(checkpoint.initial_rng)))
    push!(generator.children, "current" => StoredData(_rng_words(checkpoint.rng)))
    push!(root.children, "problem" => checkpoint.problem)
    push!(root.children, "sampler" => _encode_value(checkpoint.sampler, "the sampler configuration", true))
    push!(root.children, "rng" => generator)
    push!(root.children, "state" => checkpoint.state)
    push!(root.attributes, "checksum" => _document_checksum(root))
    return root
end

function _checkpoint_rng(group::StoredGroup, name, source, written)
    data = _child(group, name, StoredData, "the generator of $source")
    words = data.value
    words isa Vector{UInt64} && length(words) == fieldcount(Xoshiro) || throw(ArgumentError(
        "the generator state of $source cannot be restored by Julia $VERSION. " *
        "Resume with Julia $written, which wrote the checkpoint",
    ))
    return Xoshiro(words...)
end

function _document_checkpoint(root::StoredGroup, source)
    _check_document(root, CHECKPOINT_FORMAT, CHECKPOINT_SCHEMA_VERSION, source)
    version(name) = VersionNumber(_attribute(root, name, String, source))
    julia_version = version("julia_version")
    generator = _child(root, "rng", StoredGroup, source)
    kind = _attribute(generator, "type", String, "the generator of $source")
    kind == "Random.Xoshiro" || throw(ArgumentError("$source holds the state of a $kind generator, which is not supported"))
    sampler = _decode_value(_child(root, "sampler", StoredGroup, source), "the sampler configuration")
    sampler isa NamedTuple || throw(ArgumentError("the sampler configuration of $source is not a named tuple"))
    return Checkpoint(;
        backend = _attribute(root, "backend", String, source),
        backend_version = version("backend_version"),
        julia_version,
        gwbayes_version = version("gwbayes_version"),
        problem = _child(root, "problem", StoredGroup, source),
        sampler,
        initial_rng = _checkpoint_rng(generator, "initial", source, julia_version),
        rng = _checkpoint_rng(generator, "current", source, julia_version),
        iteration = Int(_attribute(root, "iteration", Integer, source)),
        likelihood_evaluations = Int(_attribute(root, "likelihood_evaluations", Integer, source)),
        sampling_time = Float64(_attribute(root, "sampling_time", Real, source)),
        state = _child(root, "state", StoredGroup, source),
    )
end

"""
    GWBayes.save_checkpoint(path, checkpoint::GWBayes.Checkpoint) -> path

Write a checkpoint under schema version $CHECKPOINT_SCHEMA_VERSION with a
checksum of its contents, replacing an earlier one. The file is written under
a temporary name and moved into place, so that an interrupted write leaves the
earlier checkpoint as it was.
"""
function save_checkpoint(path::AbstractString, checkpoint::Checkpoint)
    format = _storage_format(path, "checkpoint")
    _require_storage(format, path)
    _check_target(path, true)
    document = _checkpoint_document(checkpoint)
    return _write_atomically(temporary -> write_document(format, temporary, document), path)
end

"""
    GWBayes.load_checkpoint(path) -> GWBayes.Checkpoint

Read a checkpoint and verify its schema version and checksum. Check it against
the run that continues it with [`GWBayes.check_checkpoint`](@ref).
"""
function load_checkpoint(path::AbstractString)
    format = _storage_format(path, "checkpoint")
    _require_storage(format, path)
    isfile(path) || throw(ArgumentError("there is no file at $path"))
    return _document_checkpoint(read_document(format, path), path)
end

# Problem fingerprint

# The number of unit-cube points at which a checkpoint records the problem.
const CHECKPOINT_PROBES = 8

"""
    GWBayes.problem_fingerprint(problem::BayesianProblem) -> GWBayes.StoredGroup

A description of a problem that a checkpoint stores and that a resumed run
must match. It holds the parameter names and roles, the fixed values, the
noise log likelihood and, at $CHECKPOINT_PROBES probe points of the unit cube,
the sampled parameters and the log likelihood. The probe points come from a
generator of their own, and their likelihood evaluations are not counted.
"""
function problem_fingerprint(problem::BayesianProblem)
    cube = rand(Xoshiro(0x62696c6279), cube_dimension(problem), CHECKPOINT_PROBES)
    return _problem_fingerprint(problem, cube)
end

function problem_fingerprint(problem)
    throw(ArgumentError("a checkpoint needs a BayesianProblem, found $(typeof(problem))"))
end

# `cube` holds one probe point per column.
function _problem_fingerprint(problem::BayesianProblem, cube::Matrix{Float64})
    prior = problem.prior
    points = [from_unit_cube(prior, cube[:, probe]) for probe in axes(cube, 2)]
    parameters = Matrix{Float64}(undef, dimension(prior), length(points))
    for (probe, point) in enumerate(points)
        parameters[:, probe] = flatten(prior, point)
    end
    fixed = NamedTuple{fixed_names(prior)}(first(points))
    group = StoredGroup(
        "names" => _strings(parameter_names(prior)),
        "sampled" => _strings(sampled_names(prior)),
        "fixed" => _strings(fixed_names(prior)),
        "coordinates" => coordinate_names(prior),
    )
    noise = noise_log_likelihood(problem)
    ismissing(noise) || push!(group.attributes, "noise_log_likelihood" => noise)
    push!(group.children, "cube" => StoredData(cube))
    push!(group.children, "parameters" => StoredData(parameters))
    push!(group.children, "log_likelihood" => StoredData(
        Float64[log_likelihood(problem.likelihood, point) for point in points],
    ))
    push!(group.children, "fixed_values" => _encode_value(fixed, "the fixed parameters", true))
    return group
end

_same_number(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1.0e-10, atol = 1.0e-10)

function _check_problem(stored::StoredGroup, problem, source)
    problem isa BayesianProblem || throw(ArgumentError("a checkpoint needs a BayesianProblem, found $(typeof(problem))"))
    location = "the problem of $source"
    prior = problem.prior
    listed(names) = isempty(names) ? "none" : join(names, ", ")
    for (field, label, current) in (
            ("names", "parameters", _strings(parameter_names(prior))),
            ("sampled", "sampled parameters", _strings(sampled_names(prior))),
            ("fixed", "fixed parameters", _strings(fixed_names(prior))),
            ("coordinates", "coordinates", coordinate_names(prior)),
        )
        recorded = _attribute(stored, field, Vector{String}, location)
        recorded == current || throw(ArgumentError(
            "the prior differs from that of the checkpoint $source. Its $label are $(listed(current)), " *
            "and the checkpoint has $(listed(recorded))",
        ))
    end

    cube = _child(stored, "cube", StoredData, location).value
    cube isa Matrix{Float64} && size(cube, 1) == cube_dimension(prior) || throw(ArgumentError(
        "the prior differs from that of the checkpoint $source. It takes $(cube_dimension(prior)) " *
        "unit-cube coordinates, and the checkpoint was written for another number",
    ))
    current = _problem_fingerprint(problem, cube)

    fixed = _child(stored, "fixed_values", StoredGroup, location)
    _document_checksum(fixed) == _document_checksum(_optional_child(current, "fixed_values")) || throw(ArgumentError(
        "the fixed parameters differ from those of the checkpoint $source, which has " *
        "$(_decode_value(fixed, "the fixed parameters"))",
    ))

    recorded = _child(stored, "parameters", StoredData, location).value
    found = _optional_child(current, "parameters").value
    recorded isa Matrix{Float64} && size(recorded) == size(found) ||
        throw(ArgumentError("the probe parameters of $location have another shape than the prior gives"))
    labels = coordinate_names(prior)
    for index in CartesianIndices(found)
        _same_number(found[index], recorded[index]) || throw(ArgumentError(
            "the prior differs from that of the checkpoint $source. It maps a probe point of the unit cube " *
            "to $(labels[index[1]]) = $(found[index]), and the checkpoint has $(recorded[index])",
        ))
    end

    noise = noise_log_likelihood(problem)
    recorded_noise = _optional_attribute(stored, "noise_log_likelihood", Real, location)
    ismissing(noise) == ismissing(recorded_noise) && (ismissing(noise) || _same_number(noise, recorded_noise)) ||
        throw(ArgumentError(
            "the noise log likelihood is $noise, and the checkpoint $source has $recorded_noise. " *
            "The data or the model differ from those of the interrupted run",
        ))

    recorded = _child(stored, "log_likelihood", StoredData, location).value
    found = _optional_child(current, "log_likelihood").value
    recorded isa Vector{Float64} && length(recorded) == length(found) ||
        throw(ArgumentError("the probe log likelihoods of $location have another shape than the probe points"))
    for probe in eachindex(found)
        _same_number(found[probe], recorded[probe]) || throw(ArgumentError(
            "the likelihood differs from that of the checkpoint $source. Its log likelihood at a probe point " *
            "is $(found[probe]), and the checkpoint has $(recorded[probe]). The data or the model differ " *
            "from those of the interrupted run",
        ))
    end
    return nothing
end

function _check_configuration(recorded::NamedTuple, current::NamedTuple, source)
    for name in union(keys(current), keys(recorded))
        haskey(current, name) && haskey(recorded, name) && isequal(current[name], recorded[name]) && continue
        describe(values) = haskey(values, name) ? repr(values[name]) : "not set"
        throw(ArgumentError(
            "the sampler differs from that of the checkpoint $source. Its $name is $(describe(current)), " *
            "and the checkpoint has $(describe(recorded))",
        ))
    end
    return nothing
end

# A setting that is not plain data is compared by its description, as a checkpoint stores it.
_recorded_configuration(sampler::NamedTuple) =
    _decode_value(_encode_value(sampler, "the sampler configuration", true), "the sampler configuration")

"""
    GWBayes.check_checkpoint(checkpoint, source; problem, backend, backend_version, sampler, rng)

Reject a checkpoint that the run cannot continue, with an error that names the
difference. `source` names the file in the messages.

- The checkpoint must come from the same `backend` and the same
  `backend_version`, whose state layout it holds.
- The prior and the likelihood of `problem` must reproduce the recorded
  [`GWBayes.problem_fingerprint`](@ref), so that changed data, a changed model
  or a changed prior are found.
- `sampler`, the configuration of the sampler as a named tuple, must equal the
  recorded one.
- `rng` must be a `Random.Xoshiro` in the state from which the interrupted run
  started, as it is when the run is repeated with the same seed.

A checkpoint that another minor version of Julia wrote is continued with a
warning, because the streams of the generator may differ between them.
"""
function check_checkpoint(
        checkpoint::Checkpoint, source;
        problem, backend::AbstractString, backend_version::VersionNumber, sampler::NamedTuple, rng,
    )
    checkpoint.backend == backend || throw(ArgumentError(
        "the checkpoint $source was written by $(checkpoint.backend) and cannot continue a run of $backend",
    ))
    checkpoint.backend_version == backend_version || throw(ArgumentError(
        "the checkpoint $source holds the sampler state of version $(checkpoint.backend_version), and version " *
        "$backend_version is loaded. Resume with the version that wrote the checkpoint",
    ))
    _check_problem(checkpoint.problem, problem, source)
    _check_configuration(_recorded_configuration(checkpoint.sampler), _recorded_configuration(sampler), source)
    rng isa Xoshiro && rng == checkpoint.initial_rng || throw(ArgumentError(
        "the run starts from another generator state than the run that wrote the checkpoint $source. " *
        "Pass the same seed, or start anew with resume = false",
    ))
    written, running = checkpoint.julia_version, VERSION
    if (written.major, written.minor) != (running.major, running.minor)
        @warn "The checkpoint $source was written with Julia $written. Julia $running continues it, and the " *
            "run may differ from an uninterrupted one."
    end
    return nothing
end
