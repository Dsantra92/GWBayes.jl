module BilbyNestedSamplersExt

using Bilby: Bilby, BayesianProblem, SamplerCapabilities, SamplerOutput
using NestedSamplers: NestedSamplers, Nested, NestedModel
using Random: AbstractRNG

const AbstractMCMC = NestedSamplers.AbstractMCMC
const StatsBase = NestedSamplers.StatsBase

function Bilby.capabilities(::Nested)
    return SamplerCapabilities(; input = :likelihood, evidence = true, evidence_error = true, weighted_samples = true)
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
    Bilby.run_backend(rng, problem, sampler::NestedSamplers.Nested; settings...)

Sample a [`Bilby.BayesianProblem`](@ref) with the static nested sampler of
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

NestedSamplers shrinks the prior volume by a fixed factor for every point that
leaves the live set. That overstates the remaining volume when starting points
have a log likelihood of `-Inf`, because they leave together. Bilby replaces
the assumed shrinkage of those `excluded` points by the fraction of starting
points that were valid, and adds the binomial uncertainty of that fraction to
the evidence error.
"""
function Bilby.run_backend(rng::AbstractRNG, problem::BayesianProblem, sampler::Nested; settings...)
    expected = Bilby.cube_dimension(problem)
    sampler.ndims == expected || throw(ArgumentError(
        "the sampler was built for $(sampler.ndims) dimensions, but the prior takes $expected unit-cube " *
        "coordinates. Build it as Nested(cube_dimension(problem), live_points)",
    ))
    for name in (:chain_type, :add_live)
        haskey(settings, name) && throw(ArgumentError(
            "$name cannot be set, because Bilby reads the steps and final live points of the run",
        ))
    end

    evaluations = Ref(0)
    function cube_log_likelihood(u)
        evaluations[] += 1
        point = Bilby.from_unit_cube(problem.prior, u)
        value = Bilby.log_likelihood(problem.likelihood, point)
        value < Inf || throw(ArgumentError("the log likelihood is $value at $point; it must be finite or -Inf"))
        return value
    end
    record = StatsBase.sample(
        rng, NestedModel(cube_log_likelihood, identity), sampler;
        progress = false, settings..., chain_type = StepRecord,
    )

    steps, state = record.steps, record.state
    live = sampler.nactive
    excluded = count(step -> step.logl == EXCLUDED, steps)
    reported = (log_likelihood = [step.logl for step in steps], log_weight = [step.logwt for step in steps])
    log_likelihood = map(_restore_excluded, reported.log_likelihood)
    log_weight = map((weight, value) -> value == EXCLUDED ? -Inf : weight, reported.log_weight, reported.log_likelihood)

    correction = Bilby._excluded_start_correction(excluded, live)
    error = hypot(state.logzerr, correction.log_evidence_err)

    points = [Bilby.from_unit_cube(problem.prior, step.u) for step in steps]
    kept = Bilby.rejection_resample(rng, log_weight)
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

end
