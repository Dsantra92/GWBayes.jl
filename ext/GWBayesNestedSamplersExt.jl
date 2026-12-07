module GWBayesNestedSamplersExt

using GWBayes: GWBayes, BayesianProblem, SamplerCapabilities, SamplerOutput, StoredData, StoredGroup
using NestedSamplers: NestedSamplers, Bounds, Nested, NestedModel
using Random: AbstractRNG, Xoshiro

const AbstractMCMC = NestedSamplers.AbstractMCMC
const StatsBase = NestedSamplers.StatsBase

function GWBayes.capabilities(::Nested)
    return SamplerCapabilities(;
        input = :likelihood, evidence = true, evidence_error = true, weighted_samples = true, state_export = true,
    )
end

# Requested from NestedSamplers as the chain type, so that a run returns its
# steps instead of a chain that drops the likelihoods and cube coordinates.
struct StepRecord end

function AbstractMCMC.bundle_samples(
        steps, model::AbstractMCMC.AbstractModel, sampler::Nested, state, ::Type{StepRecord}; kwargs...,
    )
    # The final live points complete the evidence, exactly as in a NestedSamplers chain.
    steps, final = NestedSamplers.add_live_points(steps, model, sampler, state)
    return (; steps, state = final)
end

# NestedSamplers gives a starting point this value when its log likelihood is -Inf.
const EXCLUDED = -1.0e300

"""
    GWBayes.run_backend(rng, problem, sampler::NestedSamplers.Nested; settings...)

Sample a [`GWBayes.BayesianProblem`](@ref) with the static nested sampler of
NestedSamplers. The sampler is built for the unit-cube dimension of the
problem, `Nested(cube_dimension(problem), live_points; ...)`. Settings such as
`dlogz`, `maxiter` and `maxcall` go to the sampling loop of NestedSamplers.
Progress output is off unless `progress = true`.

The weighted samples are the points that left the live set, in order, followed
by the final live points. The posterior draws are a rejection sample of them,
and their `iteration` column gives the row of the weighted sample.

The native result is a `NamedTuple` with the unit-cube coordinates `cube`, the
`log_likelihood` and unnormalized `log_weight` of every weighted row, the
`log_evidence` and `log_evidence_err` that NestedSamplers reported, the
`excluded` count described below and the final sampler `state`.

With `checkpoint`, a [`GWBayes.CheckpointPlan`](@ref), the run writes the live
points, the points that left the live set, the bounds, the proposal scale, the
evidence sums and the generator state to the file of the plan, and a later run
continues from it. An iteration of the plan is one point leaving the live set.
The generator must be a `Random.Xoshiro`, as it is when `run_sampler` is given
a `seed`, and the settings are limited to `dlogz`, `maxiter`, `maxcall`,
`maxlogl` and `progress`, which may differ between the interrupted and the
continued run. A run that was interrupted and continued gives the same result
as an uninterrupted one on the same versions of Julia and NestedSamplers.

NestedSamplers shrinks the prior volume by a fixed factor for every point that
leaves the live set. That overstates the remaining volume when starting points
have a log likelihood of `-Inf`, because they leave together. GWBayes replaces
the assumed shrinkage of those `excluded` points by the fraction of starting
points that were valid, and adds the binomial uncertainty of that fraction to
the evidence error.
"""
function GWBayes.run_backend(
        rng::AbstractRNG, problem::BayesianProblem, sampler::Nested;
        checkpoint::Union{Nothing, GWBayes.CheckpointPlan} = nothing, settings...,
    )
    expected = GWBayes.cube_dimension(problem)
    sampler.ndims == expected || throw(ArgumentError(
        "the sampler was built for $(sampler.ndims) dimensions, but the prior takes $expected unit-cube " *
        "coordinates. Build it as Nested(cube_dimension(problem), live_points)",
    ))
    for name in (:chain_type, :add_live)
        haskey(settings, name) && throw(ArgumentError(
            "$name cannot be set, because GWBayes reads the steps and final live points of the run",
        ))
    end

    evaluations = Ref(0)
    function cube_log_likelihood(u)
        evaluations[] += 1
        point = GWBayes.from_unit_cube(problem.prior, u)
        value = GWBayes.log_likelihood(problem.likelihood, point)
        value < Inf || throw(ArgumentError("the log likelihood is $value at $point; it must be finite or -Inf"))
        return value
    end
    model = NestedModel(cube_log_likelihood, identity)
    record = if checkpoint === nothing
        StatsBase.sample(rng, model, sampler; progress = false, settings..., chain_type = StepRecord)
    else
        _sample_with_checkpoints(rng, problem, model, sampler, evaluations, checkpoint; settings...)
    end

    steps, state = record.steps, record.state
    live = sampler.nactive
    excluded = count(step -> step.logl == EXCLUDED, steps)
    reported = (log_likelihood = [step.logl for step in steps], log_weight = [step.logwt for step in steps])
    log_likelihood = map(_restore_excluded, reported.log_likelihood)
    log_weight = map((weight, value) -> value == EXCLUDED ? -Inf : weight, reported.log_weight, reported.log_likelihood)

    correction = GWBayes._excluded_start_correction(excluded, live)
    error = hypot(state.logzerr, correction.log_evidence_err)

    points = [GWBayes.from_unit_cube(problem.prior, step.u) for step in steps]
    kept = GWBayes.rejection_resample(rng, log_weight)
    return SamplerOutput(;
        draws = points[kept],
        log_likelihood = log_likelihood[kept],
        chain = ones(Int, length(kept)),
        iteration = kept,
        weighted_draws = points,
        weighted_log_likelihood = log_likelihood,
        log_weight,
        log_evidence = state.logz + correction.log_evidence,
        log_evidence_err = isnan(error) ? missing : error,
        likelihood_evaluations = evaluations[],
        earlier_sampling_time = checkpoint === nothing ? 0.0 : record.earlier_sampling_time,
        native = (;
            cube = permutedims(reduce(hcat, (step.u for step in steps))),
            reported...,
            log_evidence = state.logz,
            log_evidence_err = state.logzerr,
            excluded,
            state,
        ),
    )
end

_restore_excluded(value) = value == EXCLUDED ? -Inf : value

# Checkpoints

const BACKEND = "NestedSamplers.Nested"
const BACKEND_VERSION = something(pkgversion(NestedSamplers), v"0.0.0")
const CHECKPOINT_SETTINGS = (:dlogz, :maxiter, :maxcall, :maxlogl, :progress)

# The sampling loop of NestedSamplers, one step at a time, so that the state
# between two steps can be written to a checkpoint and a run can start from it.
function _sample_with_checkpoints(
        rng, problem, model, sampler::Nested, evaluations, plan::GWBayes.CheckpointPlan; settings...,
    )
    rng isa Xoshiro || throw(ArgumentError(
        "a checkpoint stores the state of a Random.Xoshiro generator, found $(typeof(rng)). " *
        "Pass a seed to run_sampler",
    ))
    for name in keys(settings)
        name in CHECKPOINT_SETTINGS || throw(ArgumentError(
            "a run with a checkpoint takes the settings $(join(CHECKPOINT_SETTINGS, ", ")), found $name",
        ))
    end
    path = plan.path
    configuration = _configuration(sampler)
    started = time()
    owned = false
    if plan.resume && isfile(path)
        saved = GWBayes.load_checkpoint(path)
        GWBayes.check_checkpoint(
            saved, path;
            problem, backend = BACKEND, backend_version = BACKEND_VERSION, sampler = configuration, rng,
        )
        steps, state = _restored_state(saved.state, sampler, path)
        copy!(rng, saved.rng)
        evaluations[] = saved.likelihood_evaluations
        fingerprint, initial_rng, earlier = saved.problem, saved.initial_rng, saved.sampling_time
        owned = true
    else
        fingerprint, initial_rng, earlier = GWBayes.problem_fingerprint(problem), copy(rng), 0.0
        sample, state = AbstractMCMC.step(rng, model, sampler)
        steps = [sample]
    end

    written, written_iteration = time(), state.it
    while !NestedSamplers.nested_isdone(rng, model, sampler, steps, state, length(steps) + 1; progress = false, settings...)
        sample, state = AbstractMCMC.step(rng, model, sampler, state)
        push!(steps, sample)
        GWBayes.checkpoint_due(plan, state.it - written_iteration, time() - written) || continue
        GWBayes.save_checkpoint(
            path,
            GWBayes.Checkpoint(;
                backend = BACKEND, backend_version = BACKEND_VERSION,
                problem = fingerprint, sampler = configuration,
                initial_rng, rng = copy(rng),
                iteration = state.it, likelihood_evaluations = evaluations[],
                sampling_time = earlier + time() - started,
                state = _stored_state(steps, state, sampler),
            ),
        )
        owned = true
        written, written_iteration = time(), state.it
        plan.callback === nothing || plan.callback(path, state.it)
    end
    # A completed run leaves no checkpoint of its own behind.
    owned && !plan.keep && rm(path; force = true)
    steps, final = NestedSamplers.add_live_points(steps, model, sampler, state)
    return (; steps, state = final, earlier_sampling_time = earlier)
end

# What a continued run must share with the interrupted one. The scale of a
# proposal adapts during the run and belongs to the state.
function _configuration(sampler::Nested)
    proposal = sampler.proposal
    names = filter(!=(:scale), fieldnames(typeof(proposal)))
    return (;
        ndims = sampler.ndims,
        nactive = sampler.nactive,
        bounds = string(sampler.bounds),
        enlarge = sampler.enlarge,
        update_interval = sampler.update_interval,
        min_ncall = sampler.min_ncall,
        min_eff = sampler.min_eff,
        proposal = string(typeof(proposal)),
        proposal_settings = NamedTuple{names}(map(name -> getfield(proposal, name), names)),
    )
end

function _stored_state(steps, state, sampler::Nested)
    group = StoredGroup(
        "it" => state.it,
        "ncall" => state.ncall,
        "logl_dead" => Float64(state.logl_dead),
        "logz" => Float64(state.logz),
        "logzerr" => Float64(state.logzerr),
        "h" => Float64(state.h),
        "logvol" => Float64(state.logvol),
        "since_update" => state.since_update,
        "has_bounds" => state.has_bounds,
    )
    hasproperty(sampler.proposal, :scale) && push!(group.attributes, "proposal_scale" => Float64(sampler.proposal.scale))
    # The prior transform of the model is the identity, so the points in prior
    # space equal those of the unit cube and are not stored again.
    push!(group.children, "live_u" => StoredData(Matrix{Float64}(state.us)))
    push!(group.children, "live_logl" => StoredData(Vector{Float64}(state.logl)))
    push!(group.children, "dead_u" => StoredData(reduce(hcat, (Vector{Float64}(step.u) for step in steps))))
    push!(group.children, "dead_logl" => StoredData(Float64[step.logl for step in steps]))
    push!(group.children, "dead_logwt" => StoredData(Float64[step.logwt for step in steps]))
    push!(group.children, "bound" => _stored_bound(state.active_bound))
    return group
end

_stored_bound(::Nothing) = StoredGroup("type" => "none")
_stored_bound(bound::Bounds.NoBounds{Float64}) = StoredGroup("type" => "NoBounds", "ndims" => bound.ndims)
function _stored_bound(bound::Bounds.Ellipsoid{Float64})
    group = StoredGroup("type" => "Ellipsoid", "volume" => bound.volume)
    for name in (:center, :A, :axes, :axlens)
        push!(group.children, String(name) => StoredData(copy(getfield(bound, name))))
    end
    return group
end
function _stored_bound(bound::Bounds.MultiEllipsoid{Float64})
    group = StoredGroup("type" => "MultiEllipsoid", "count" => length(bound.ellipsoids))
    for (index, ellipsoid) in enumerate(bound.ellipsoids)
        push!(group.children, string(index) => _stored_bound(ellipsoid))
    end
    return group
end
function _stored_bound(bound)
    throw(ArgumentError(
        "a checkpoint stores the bounds NoBounds, Ellipsoid and MultiEllipsoid of Float64, found $(typeof(bound))",
    ))
end

function _restored_bound(group::StoredGroup, dimension::Int, location)
    kind = GWBayes._attribute(group, "type", String, location)
    kind == "none" && return nothing
    kind == "NoBounds" && return Bounds.NoBounds{Float64}(Int(GWBayes._attribute(group, "ndims", Integer, location)))
    if kind == "Ellipsoid"
        array(name, dims) = _array(group, name, dims, location)
        return Bounds.Ellipsoid{Float64}(
            array("center", (dimension,)), array("A", (dimension, dimension)),
            array("axes", (dimension, dimension)), array("axlens", (dimension,)),
            GWBayes._attribute(group, "volume", Float64, location),
        )
    elseif kind == "MultiEllipsoid"
        count = Int(GWBayes._attribute(group, "count", Integer, location))
        return Bounds.MultiEllipsoid([
            _restored_bound(GWBayes._child(group, string(index), StoredGroup, location), dimension, location)::Bounds.Ellipsoid{Float64}
                for index in 1:count
        ])
    end
    throw(ArgumentError("$location has the unknown type $(repr(kind))"))
end

function _array(group::StoredGroup, name, dims, location)
    value = GWBayes._child(group, name, StoredData, location).value
    value isa Array{Float64} && size(value) == dims ||
        throw(DimensionMismatch("the entry $name of $location is not a Float64 array of size $dims"))
    return value
end

function _restored_state(group::StoredGroup, sampler::Nested, source)
    location = "the sampler state of $source"
    number(name, T) = GWBayes._attribute(group, name, T, location)
    it = Int(number("it", Integer))
    dimension, live = sampler.ndims, sampler.nactive
    us = _array(group, "live_u", (dimension, live), location)
    dead_u = _array(group, "dead_u", (dimension, it), location)
    dead_logl = _array(group, "dead_logl", (it,), location)
    dead_logwt = _array(group, "dead_logwt", (it,), location)
    steps = [
        (u = dead_u[:, index], v = dead_u[:, index], logwt = dead_logwt[index], logl = dead_logl[index])
            for index in 1:it
    ]
    if hasproperty(sampler.proposal, :scale)
        sampler.proposal.scale = number("proposal_scale", Float64)
    end
    state = (
        it = it,
        ncall = Int(number("ncall", Integer)),
        us = us,
        vs = copy(us),
        logl = _array(group, "live_logl", (live,), location),
        logl_dead = number("logl_dead", Float64),
        logz = number("logz", Float64),
        logzerr = number("logzerr", Float64),
        h = number("h", Float64),
        logvol = number("logvol", Float64),
        since_update = Int(number("since_update", Integer)),
        has_bounds = number("has_bounds", Bool),
        active_bound = _restored_bound(
            GWBayes._child(group, "bound", StoredGroup, location), dimension, "the bound of $source",
        ),
    )
    return steps, state
end

end
