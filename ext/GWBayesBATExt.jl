module GWBayesBATExt

using BAT: BAT, BATContext, EllipsoidalNestedSampling, PosteriorMeasure, distbind, distprod, evalmeasure, samplesof
using GWBayes: GWBayes, BayesianProblem, ConditionalPrior, ConstrainedPrior, IndependentPrior, SamplerCapabilities,
    SamplerOutput
using Random: AbstractRNG

const DensityInterface = BAT.DensityInterface

# Priors

function GWBayes.bat_prior(prior::IndependentPrior)
    return distprod(; _sampled_entries(prior, GWBayes.sampled_names(prior))...)
end

function GWBayes.bat_prior(prior::ConditionalPrior)
    sampled = GWBayes.sampled_names(prior)
    conditional = filter(name -> prior.entries[name] isa Function, sampled)
    unconditional = filter(!in(conditional), sampled)
    isempty(conditional) && return distprod(; _sampled_entries(prior, unconditional)...)

    fixed = NamedTuple{GWBayes.fixed_names(prior)}(prior.entries)
    functions = NamedTuple{conditional}(prior.entries)
    given(θ) = distprod(; map(f -> f(merge(θ, fixed)), functions)...)
    # BAT evaluates the conditional priors from the unconditional parameters alone.
    center = map(GWBayes._center, NamedTuple{unconditional}(prior.entries))
    try
        given(center)
    catch error
        throw(ArgumentError(
            "the conditional priors of $conditional could not be evaluated from the parameters $unconditional " *
            "and the fixed parameters alone: $(sprint(showerror, error)). BAT's distbind takes one conditional " *
            "level, so every conditional prior may depend only on parameters with unconditional priors",
        ))
    end
    isempty(unconditional) && return given((;))
    return distbind(given, distprod(; NamedTuple{unconditional}(prior.entries)...), merge)
end

function GWBayes.bat_prior(::ConstrainedPrior)
    throw(ArgumentError(
        "a constrained prior is a mask that has no BAT form. Write the constraint into the prior with " *
        "truncated distributions or a ConditionalPrior",
    ))
end

GWBayes.bat_prior(problem::BayesianProblem) = GWBayes.bat_prior(problem.prior)

function _sampled_entries(prior, names)
    isempty(names) && throw(ArgumentError("the prior has no sampled parameters"))
    return NamedTuple{names}(prior.entries)
end

# Posterior

GWBayes.bat_posterior(problem::BayesianProblem) = _posterior(problem, nothing)

# BAT passes the sampled parameters, with arrays as views of its own storage.
_point(layout, θ::NamedTuple) = GWBayes._complete(layout, map(_plain, θ))

_plain(value) = value
_plain(value::Array) = value
_plain(value::AbstractArray) = collect(value)

_count!(::Nothing) = nothing
_count!(evaluations::Base.RefValue{Int}) = evaluations[] += 1

function _posterior(problem::BayesianProblem, evaluations)
    prior = GWBayes.bat_prior(problem)
    layout = GWBayes._layout(problem.prior)
    likelihood = problem.likelihood
    function log_likelihood(θ)
        _count!(evaluations)
        point = _point(layout, θ)
        value = GWBayes.log_likelihood(likelihood, point)
        value < Inf || throw(ArgumentError("the log likelihood is $value at $point; it must be finite or -Inf"))
        return value
    end
    return PosteriorMeasure(DensityInterface.logfuncdensity(log_likelihood), prior)
end

# Nested sampling

function GWBayes.capabilities(::EllipsoidalNestedSampling)
    return SamplerCapabilities(; input = :likelihood, evidence = true, evidence_error = true, weighted_samples = true)
end

"""
    GWBayes.run_backend(rng, problem, algorithm::BAT.EllipsoidalNestedSampling)

Sample a [`GWBayes.BayesianProblem`](@ref) with BAT's nested sampling, which runs
NestedSamplers on BAT's transform of [`GWBayes.bat_prior`](@ref) to the unit
cube. NestedSamplers must be loaded as well. All settings belong to the
algorithm, `EllipsoidalNestedSampling(num_live_points = 1000, dlogz = 0.1)`.

The weighted samples are BAT's samples in the order of the run, and the
posterior draws are a rejection sample of them whose `iteration` column gives
the row of the weighted sample. BAT returns the posterior density of each
sample, from which GWBayes subtracts the log prior to get the log likelihood.
The native result is BAT's evaluated measure.

The evidence is corrected for starting points with a log likelihood of `-Inf`
as described for `NestedSamplers.Nested`. The likelihood evaluations include
the second evaluation that BAT makes of every sample.
"""
function GWBayes.run_backend(rng::AbstractRNG, problem::BayesianProblem, algorithm::EllipsoidalNestedSampling; settings...)
    isempty(settings) || throw(ArgumentError(
        "BAT's nested sampling takes its settings in the algorithm, EllipsoidalNestedSampling(; ...), " *
        "found $(join(keys(settings), ", "))",
    ))
    evaluations = Ref(0)
    evaluated = evalmeasure(_posterior(problem, evaluations), algorithm, BATContext(; rng))
    samples = samplesof(evaluated)
    # BAT keeps the final state of NestedSamplers, with the evidence, in its evaluation record.
    state = evaluated.evalinfo.result.state

    layout = GWBayes._layout(problem.prior)
    points = [_point(layout, θ) for θ in samples.v]
    log_likelihood = map(points, samples.logd) do point, log_density
        log_density == -Inf ? -Inf : log_density - GWBayes.log_prior(problem.prior, point)
    end
    log_weight = map(log, samples.weight)

    excluded = count(==(-Inf), samples.logd)
    correction = GWBayes._excluded_start_correction(excluded, algorithm.num_live_points)
    error = hypot(state.logzerr, correction.log_evidence_err)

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
        native = evaluated,
    )
end

end
