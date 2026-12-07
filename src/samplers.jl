# The interface between a problem and a sampler backend.

"""
    SamplerCapabilities(; kwargs...)

What a sampler backend consumes and provides. Every flag defaults to `false`.

- `input` is `:log_joint` for a backend that evaluates the log joint density,
  or `:likelihood` for one that evaluates the likelihood and transforms the
  prior from the unit cube with [`from_unit_cube`](@ref), as a nested sampler
  does. Such a backend is rejected for a prior without that transform.
- `requires_gradient`: the backend differentiates its input.
- `evidence`: the backend estimates the evidence.
- `evidence_error`: the backend estimates the uncertainty of the evidence.
- `weighted_samples`: the backend returns weighted samples.
- `discrete`: the backend accepts discrete parameters.
- `boundaries`: the backend honors periodic and reflective boundaries.
- `state_export`: the backend can export its working state for a later resume.
- `threaded`: the backend can evaluate the likelihood from several threads.

Request capabilities with the `require` keyword of [`run_sampler`](@ref).
"""
Base.@kwdef struct SamplerCapabilities
    input::Symbol = :log_joint
    requires_gradient::Bool = false
    evidence::Bool = false
    evidence_error::Bool = false
    weighted_samples::Bool = false
    discrete::Bool = false
    boundaries::Bool = false
    state_export::Bool = false
    threaded::Bool = false

    function SamplerCapabilities(
            input, requires_gradient, evidence, evidence_error, weighted_samples,
            discrete, boundaries, state_export, threaded,
        )
        input in (:log_joint, :likelihood) ||
            throw(ArgumentError("input must be :log_joint or :likelihood, found $(repr(input))"))
        evidence_error && !evidence &&
            throw(ArgumentError("a backend cannot provide evidence_error without evidence"))
        return new(
            input, requires_gradient, evidence, evidence_error, weighted_samples,
            discrete, boundaries, state_export, threaded,
        )
    end
end

"Capabilities that the `require` keyword of `run_sampler` can request."
const REQUESTABLE_CAPABILITIES = (
    :evidence, :evidence_error, :weighted_samples, :discrete, :boundaries, :state_export, :threaded,
)

"""
    CapabilityError(sampler, capability, reason)

A sampler backend cannot provide what the run asks of it. `capability` names
the [`SamplerCapabilities`](@ref) field involved.
"""
struct CapabilityError <: Exception
    sampler::String
    capability::Symbol
    reason::String
end

function Base.showerror(io::IO, error::CapabilityError)
    print(io, "CapabilityError: ", error.sampler, " ", error.reason)
end

"""
    capabilities(sampler) -> SamplerCapabilities

The capabilities of a sampler backend. A backend defines a method for its
sampler type together with [`GWBayes.run_backend`](@ref).
"""
function capabilities(sampler)
    throw(ArgumentError(
        "no GWBayes sampler backend is defined for $(typeof(sampler)). Load the package that " *
        "provides it, or define GWBayes.capabilities and GWBayes.run_backend for this type",
    ))
end

"""
    GWBayes.SamplerOutput(; draws, kwargs...)

What a backend returns from [`GWBayes.run_backend`](@ref). All samples are in
the physical parameters.

- `draws` holds the equally weighted posterior draws, as a matrix with one row
  per draw and one column per coordinate in sample order, or as a vector of
  parameter points. A backend for a model without a GWBayes prior can also
  return a `NamedTuple` of parameter columns.
- `log_likelihood` holds the log likelihood of each draw, or `nothing`.
- `log_prior` holds the log prior density of each draw, or `nothing`. For a
  [`BayesianProblem`](@ref) it is computed from the prior when left out.
- `chain` and `iteration` number the Markov chain and iteration of each draw,
  or are `nothing`. Draws of several chains are stacked chain by chain.
- `weighted_draws`, `weighted_log_likelihood` and `log_weight` describe
  weighted samples in the same way, or are `nothing`. The log weights need not
  be normalized.
- `log_evidence` and `log_evidence_err` are `missing` when not estimated.
- `likelihood_ratio` is `true` when the backend sampled
  [`log_likelihood_ratio`](@ref) instead of the log likelihood. The returned
  log likelihoods and evidence are then relative to the noise reference.
- `likelihood_evaluations` counts likelihood calls, or is `missing`.
- `earlier_sampling_time` is the time in seconds that the run took before the
  checkpoint from which this call resumed it.
- `native` is the backend's own chain or state object.
"""
Base.@kwdef struct SamplerOutput
    draws
    log_likelihood = nothing
    log_prior = nothing
    chain = nothing
    iteration = nothing
    weighted_draws = nothing
    weighted_log_likelihood = nothing
    log_weight = nothing
    log_evidence = missing
    log_evidence_err = missing
    likelihood_ratio::Bool = false
    likelihood_evaluations = missing
    earlier_sampling_time::Float64 = 0.0
    native = nothing
end

"""
    GWBayes.run_backend(rng, problem, sampler; settings...) -> GWBayes.SamplerOutput

Run a sampler backend on a problem. A backend defines a method for its sampler
type and draws all randomness from `rng`. [`run_sampler`](@ref) calls it after
the capability checks and assembles the result.

A backend with the `state_export` capability also takes the keyword
`checkpoint`, a [`GWBayes.CheckpointPlan`](@ref). It writes a
[`GWBayes.Checkpoint`](@ref) with [`GWBayes.save_checkpoint`](@ref) as the plan
asks, and continues from the file of the plan after
[`GWBayes.check_checkpoint`](@ref) accepts it.
"""
function run_backend(rng, problem, sampler; settings...)
    throw(ArgumentError("$(_type_name(sampler)) cannot sample a $(typeof(problem))"))
end

"""
    GWBayes.turing_model(problem::BayesianProblem)

The Turing model that GWBayes samples for a problem. It draws the sampled
parameters as one named tuple `θ` from the prior and adds the log likelihood
of the problem. Available once Turing is loaded.
"""
function turing_model end

"""
    GWBayes.bat_prior(prior)
    GWBayes.bat_prior(problem::BayesianProblem)

The prior of the sampled parameters as a BAT distribution, built with BAT's
`distprod` and, for a [`ConditionalPrior`](@ref), `distbind`. Fixed parameters
are left out. Available once BAT is loaded.

BAT's `distbind` takes one conditional level, so every conditional prior may
depend only on parameters with unconditional priors. The unconditional
parameters come first in the BAT distribution, followed by the conditional
ones. A [`ConstrainedPrior`](@ref) has no BAT form.
"""
function bat_prior end

"""
    GWBayes.bat_posterior(problem::BayesianProblem)

The BAT posterior measure of a problem, with the prior of
[`GWBayes.bat_prior`](@ref) and the log likelihood of the problem. Its points
hold the sampled parameters, and the fixed parameters are added before the
likelihood is evaluated. Any BAT algorithm can sample it. Available once BAT
is loaded.
"""
function bat_posterior end

# A nested sampler that shrinks the prior volume by `exp(-1 / live)` for every
# point that leaves the live set overstates the volume left after `excluded`
# starting points with a log likelihood of `-Inf`, which leave together. The
# volume left is the valid fraction of the starting points. The correction to
# the log evidence replaces one by the other. The reported error of such a
# sampler already holds the variance `excluded / live^2` of the assumed
# shrinkage, and the returned error adds what the binomial variance of the
# valid fraction exceeds it by.
function _excluded_start_correction(excluded::Integer, live::Integer)
    excluded == 0 && return (log_evidence = 0.0, log_evidence_err = 0.0)
    valid = (live - excluded) / live
    return (log_evidence = excluded / live + log(valid), log_evidence_err = (1 - valid) / sqrt(valid * live))
end

"""
    run_sampler(problem; sampler, kwargs...) -> SamplingResult
    run_sampler(likelihood, prior; sampler, kwargs...) -> SamplingResult

Sample a problem with a sampler backend and return a [`SamplingResult`](@ref).
`problem` is a [`BayesianProblem`](@ref), or a model of another package that a
loaded backend supports, such as a Turing model.

- `sampler` selects the backend and holds its configuration.
- `rng` is the random number generator, by default `Random.default_rng()`.
  Pass `seed` instead to start from `Random.Xoshiro(seed)` and record the seed.
- `require` lists [`SamplerCapabilities`](@ref) flags that the backend must
  provide, such as `(:evidence, :evidence_error)`. The run fails with a
  [`CapabilityError`](@ref) before sampling when the backend lacks one.
- `label` and `metadata` are stored in the provenance of the result.
- `checkpoint` is the path of a checkpoint file, or a
  [`GWBayes.CheckpointPlan`](@ref). The backend writes its state to the file
  while it runs, and a repeated call with the same problem, sampler and seed
  continues an interrupted run from it. The backend must have the
  `state_export` capability. The checkpoint is not part of the settings that
  the result records.
- `noise_log_likelihood` is passed to [`BayesianProblem`](@ref) by the second
  form.

All other keywords are passed to the backend as settings and recorded.

A backend that needs gradients is rejected for a likelihood that is not
differentiable or a prior with discrete parameters. A backend that transforms
the prior from the unit cube is rejected for a prior without that transform.
"""
function run_sampler(
        problem;
        sampler,
        rng = nothing,
        seed = nothing,
        require = (),
        label::AbstractString = "",
        metadata::NamedTuple = (;),
        checkpoint = nothing,
        settings...,
    )
    name = _type_name(sampler)
    available = capabilities(sampler)
    available isa SamplerCapabilities ||
        throw(ArgumentError("capabilities of $name must be a SamplerCapabilities, found $(typeof(available))"))
    requested = _requested_capabilities(require)
    _check_capabilities(name, available, requested, problem)
    plan = _checkpoint_plan(checkpoint)
    if plan !== nothing
        available.state_export || throw(CapabilityError(
            name, :state_export, "cannot write a checkpoint, because it does not export its state",
        ))
        _require_storage(_storage_format(plan.path, "checkpoint"), plan.path)
        _check_target(plan.path, true)
    end

    generator, recorded_seed = _resolve_rng(rng, seed)
    initial_rng = _copy_rng(generator)
    started = time()
    output = plan === nothing ? run_backend(generator, problem, sampler; settings...) :
        run_backend(generator, problem, sampler; checkpoint = plan, settings...)
    output isa SamplerOutput ||
        throw(ArgumentError("$name must return a GWBayes.SamplerOutput, found $(typeof(output))"))
    sampling_time = time() - started + output.earlier_sampling_time

    provenance = Provenance(;
        sampler = name,
        settings = values(settings),
        label = String(label),
        metadata,
        rng_type = _type_name(generator),
        seed = recorded_seed,
        initial_rng,
        likelihood_ratio = output.likelihood_ratio,
        likelihood_evaluations = output.likelihood_evaluations,
        sampling_time,
    )
    result = _assemble_result(problem, output, provenance)
    _check_result(name, result, requested)
    return result
end

function run_sampler(likelihood, prior; noise_log_likelihood = nothing, kwargs...)
    return run_sampler(BayesianProblem(likelihood, prior; noise_log_likelihood); kwargs...)
end

_type_name(x) = string(parentmodule(typeof(x)), ".", nameof(typeof(x)))

_requested_capabilities(require::Symbol) = _requested_capabilities((require,))
function _requested_capabilities(require)
    requested = Tuple(require)
    for capability in requested
        capability in REQUESTABLE_CAPABILITIES ||
            throw(ArgumentError("unknown capability $(repr(capability)), expected one of $REQUESTABLE_CAPABILITIES"))
    end
    return requested
end

function _check_capabilities(name, available::SamplerCapabilities, requested, problem)
    for capability in requested
        getfield(available, capability) ||
            throw(CapabilityError(name, capability, "does not provide $capability"))
    end
    discrete = _discrete_names(problem)
    if available.requires_gradient
        is_differentiable(problem) ||
            throw(CapabilityError(name, :requires_gradient, "needs gradients, but the likelihood is not differentiable"))
        isempty(discrete) ||
            throw(CapabilityError(name, :requires_gradient, "needs gradients, but the parameters $discrete are discrete"))
    end
    isempty(discrete) || available.discrete ||
        throw(CapabilityError(name, :discrete, "does not accept the discrete parameters $discrete"))
    if available.input === :likelihood
        gap = _input_gap(problem)
        gap === nothing ||
            throw(CapabilityError(name, :input, "transforms the prior from the unit cube, but $gap"))
    end
    return nothing
end

_input_gap(problem::BayesianProblem) = _cube_transform_gap(problem)
_input_gap(problem) = nothing

function _resolve_rng(rng, seed)
    if seed !== nothing
        rng === nothing || throw(ArgumentError("pass either rng or seed, not both"))
        seed isa Integer || throw(ArgumentError("seed must be an integer, found $(typeof(seed))"))
        return Random.Xoshiro(seed), seed
    end
    rng === nothing && return Random.default_rng(), missing
    rng isa AbstractRNG || throw(ArgumentError("rng must be an AbstractRNG, found $(typeof(rng))"))
    return rng, missing
end

_copy_rng(rng) = hasmethod(copy, Tuple{typeof(rng)}) ? copy(rng) : nothing

function _assemble_result(problem, output::SamplerOutput, provenance::Provenance)
    noise = noise_log_likelihood(problem)
    if output.likelihood_ratio && ismissing(noise)
        throw(ArgumentError(
            "$(provenance.sampler) sampled a likelihood ratio, but the problem defines no noise log likelihood",
        ))
    end
    (output.weighted_draws === nothing) == (output.log_weight === nothing) ||
        throw(ArgumentError("$(provenance.sampler) must return weighted_draws and log_weight together"))

    # Stored log likelihoods are absolute, so a sampled ratio gets its reference back.
    offset = output.likelihood_ratio ? noise : 0.0
    table = _parameter_table(problem, output.draws)
    posterior = Samples(
        table.parameters;
        log_likelihood = _absolute(output.log_likelihood, offset),
        log_prior = _prior_column(problem, table, output.log_prior),
        chain = output.chain,
        iteration = output.iteration,
    )
    weighted = if output.weighted_draws === nothing
        nothing
    else
        weighted_table = _parameter_table(problem, output.weighted_draws)
        Samples(
            weighted_table.parameters;
            log_likelihood = _absolute(output.weighted_log_likelihood, offset),
            log_prior = _prior_column(problem, weighted_table, nothing),
            log_weight = output.log_weight,
        )
    end

    evidence = if output.likelihood_ratio
        Evidence(;
            log_bayes_factor = output.log_evidence,
            log_evidence_err = output.log_evidence_err,
            log_noise_evidence = noise,
        )
    else
        Evidence(;
            log_evidence = output.log_evidence,
            log_evidence_err = output.log_evidence_err,
            log_noise_evidence = noise,
        )
    end

    sampled, fixed, coordinates = _result_layout(problem, posterior)
    return SamplingResult(;
        posterior,
        weighted,
        evidence,
        sampled_names = sampled,
        fixed_names = fixed,
        coordinate_names = coordinates,
        native = output.native,
        provenance,
    )
end

_absolute(::Nothing, offset) = nothing
_absolute(likelihood_values, offset) = likelihood_values .+ offset

# A problem with a GWBayes prior completes fixed parameters and evaluates the
# prior itself. Any other model relies on what its backend returns.
_parameter_table(problem::BayesianProblem, draws) = Samples(problem.prior, draws)
_parameter_table(problem, draws) = _model_table(problem, draws)

_model_table(problem, draws::NamedTuple) = Samples(draws)
function _model_table(problem, draws::AbstractVector{<:NamedTuple})
    isempty(draws) && throw(ArgumentError("the backend returned no draws"))
    return Samples(_columns(keys(first(draws)), draws))
end
function _model_table(problem, draws)
    throw(ArgumentError(
        "draws for a $(typeof(problem)) must be a vector of parameter points or a NamedTuple of columns, " *
        "found $(typeof(draws))",
    ))
end

function _prior_column(problem::BayesianProblem, samples::Samples, ::Nothing)
    return [Float64(log_prior(problem.prior, samples[row])) for row in 1:length(samples)]
end
_prior_column(problem, samples::Samples, supplied) = supplied

function _result_layout(problem::BayesianProblem, samples::Samples)
    return sampled_names(problem), fixed_names(problem), coordinate_names(problem)
end
function _result_layout(problem, samples::Samples)
    labels = String[]
    if length(samples) > 0
        for (name, column) in pairs(samples.parameters)
            _value_labels!(labels, name, first(column))
        end
    end
    return parameter_names(samples), (), labels
end

# Coordinate labels of one value of a model without a GWBayes prior.
_value_labels!(labels, name, value::AbstractArray) = _push_labels!(labels, name, size(value))
_value_labels!(labels, name, value) = _push_labels!(labels, name, ())
function _value_labels!(labels, name, value::NamedTuple)
    for (field, entry) in pairs(value)
        _value_labels!(labels, string(name, ".", field), entry)
    end
    return labels
end

function _check_result(name, result::SamplingResult, requested)
    if :evidence in requested && ismissing(result.evidence.log_evidence)
        throw(CapabilityError(name, :evidence, "advertises evidence but returned no estimate"))
    end
    if :evidence_error in requested && ismissing(result.evidence.log_evidence_err)
        throw(CapabilityError(name, :evidence_error, "advertises evidence_error but returned no estimate"))
    end
    if :weighted_samples in requested && result.weighted === nothing
        throw(CapabilityError(name, :weighted_samples, "advertises weighted_samples but returned none"))
    end
    return nothing
end
