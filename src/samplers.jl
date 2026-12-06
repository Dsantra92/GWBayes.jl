# The interface between a problem and a sampler backend.

"""
    SamplerCapabilities(; kwargs...)

What a sampler backend consumes and provides. Every flag defaults to `false`.

- `input` is `:log_joint` for a backend that evaluates the log joint density,
  or `:likelihood` for one that evaluates the likelihood and transports the
  prior itself, as a nested sampler does.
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
sampler type together with [`Bilby.run_backend`](@ref).
"""
function capabilities(sampler)
    throw(ArgumentError(
        "no Bilby sampler backend is defined for $(typeof(sampler)). Load the package that " *
        "provides it, or define Bilby.capabilities and Bilby.run_backend for this type",
    ))
end

"""
    Bilby.SamplerOutput(; draws, kwargs...)

What a backend returns from [`Bilby.run_backend`](@ref). All samples are in
the physical parameters.

- `draws` holds the equally weighted posterior draws, as a matrix with one row
  per draw and one column per coordinate in sample order, or as a vector of
  parameter points.
- `log_likelihood` holds the log likelihood of each draw, or `nothing`.
- `weighted_draws`, `weighted_log_likelihood` and `log_weight` describe
  weighted samples in the same way, or are `nothing`. The log weights need not
  be normalized.
- `log_evidence` and `log_evidence_err` are `missing` when not estimated.
- `likelihood_ratio` is `true` when the backend sampled
  [`log_likelihood_ratio`](@ref) instead of the log likelihood. The returned
  log likelihoods and evidence are then relative to the noise reference.
- `likelihood_evaluations` counts likelihood calls, or is `missing`.
- `native` is the backend's own chain or state object.
"""
Base.@kwdef struct SamplerOutput
    draws
    log_likelihood = nothing
    weighted_draws = nothing
    weighted_log_likelihood = nothing
    log_weight = nothing
    log_evidence = missing
    log_evidence_err = missing
    likelihood_ratio::Bool = false
    likelihood_evaluations = missing
    native = nothing
end

"""
    Bilby.run_backend(rng, problem, sampler; settings...) -> Bilby.SamplerOutput

Run a sampler backend on a problem. A backend defines a method for its sampler
type and draws all randomness from `rng`. [`run_sampler`](@ref) calls it after
the capability checks and assembles the result.
"""
function run_backend end

"""
    run_sampler(problem::BayesianProblem; sampler, kwargs...) -> SamplingResult
    run_sampler(likelihood, prior; sampler, kwargs...) -> SamplingResult

Sample a problem with a sampler backend and return a [`SamplingResult`](@ref).

- `sampler` selects the backend and holds its configuration.
- `rng` is the random number generator, by default `Random.default_rng()`.
  Pass `seed` instead to start from `Random.Xoshiro(seed)` and record the seed.
- `require` lists [`SamplerCapabilities`](@ref) flags that the backend must
  provide, such as `(:evidence, :evidence_error)`. The run fails with a
  [`CapabilityError`](@ref) before sampling when the backend lacks one.
- `label` and `metadata` are stored in the provenance of the result.
- `noise_log_likelihood` is passed to [`BayesianProblem`](@ref) by the second
  form.

All other keywords are passed to the backend as settings and recorded.

A backend that needs gradients is rejected for a likelihood that is not
differentiable or a prior with discrete parameters.
"""
function run_sampler(
        problem::BayesianProblem;
        sampler,
        rng = nothing,
        seed = nothing,
        require = (),
        label::AbstractString = "",
        metadata::NamedTuple = (;),
        settings...,
    )
    name = _type_name(sampler)
    available = capabilities(sampler)
    available isa SamplerCapabilities ||
        throw(ArgumentError("capabilities of $name must be a SamplerCapabilities, found $(typeof(available))"))
    requested = _requested_capabilities(require)
    _check_capabilities(name, available, requested, problem)

    generator, recorded_seed = _resolve_rng(rng, seed)
    initial_rng = _copy_rng(generator)
    started = time()
    output = run_backend(generator, problem, sampler; settings...)
    sampling_time = time() - started
    output isa SamplerOutput ||
        throw(ArgumentError("$name must return a Bilby.SamplerOutput, found $(typeof(output))"))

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
    return nothing
end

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

function _assemble_result(problem::BayesianProblem, output::SamplerOutput, provenance::Provenance)
    noise = problem.noise_log_likelihood
    if output.likelihood_ratio && ismissing(noise)
        throw(ArgumentError(
            "$(provenance.sampler) sampled a likelihood ratio, but the problem defines no noise log likelihood",
        ))
    end
    (output.weighted_draws === nothing) == (output.log_weight === nothing) ||
        throw(ArgumentError("$(provenance.sampler) must return weighted_draws and log_weight together"))

    # Stored log likelihoods are absolute, so a sampled ratio gets its reference back.
    offset = output.likelihood_ratio ? noise : 0.0
    posterior = _result_samples(problem, output.draws, output.log_likelihood, nothing, offset)
    weighted = if output.weighted_draws === nothing
        nothing
    else
        _result_samples(problem, output.weighted_draws, output.weighted_log_likelihood, output.log_weight, offset)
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

    return SamplingResult(;
        posterior,
        weighted,
        evidence,
        sampled_names = sampled_names(problem),
        fixed_names = fixed_names(problem),
        coordinate_names = coordinate_names(problem),
        native = output.native,
        provenance,
    )
end

function _result_samples(problem::BayesianProblem, draws, likelihood_values, weight_values, offset)
    samples = Samples(problem.prior, draws)
    prior_values = [Float64(log_prior(problem.prior, samples[row])) for row in 1:length(samples)]
    absolute_values = likelihood_values === nothing ? nothing : likelihood_values .+ offset
    return Samples(
        samples.parameters;
        log_likelihood = absolute_values,
        log_prior = prior_values,
        log_weight = weight_values,
    )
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
