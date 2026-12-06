module BilbyTuringExt

using Bilby: Bilby, BayesianProblem, IndependentPrior, SamplerCapabilities, SamplerOutput
using Distributions: product_distribution
using Random: AbstractRNG
using Turing: Turing, @addlogprob!, @model, @varname

const DynamicPPL = Turing.DynamicPPL
const FlexiChains = Turing.FlexiChains

"Turing samplers that Bilby runs."
const TuringSampler = Union{Turing.NUTS, Turing.MH}

Bilby.capabilities(::Turing.NUTS) = SamplerCapabilities(; requires_gradient = true)
Bilby.capabilities(::Turing.MH) = SamplerCapabilities()

# The sampled parameters are one named tuple, so that Turing transforms each
# entry to unconstrained coordinates and the likelihood receives the complete
# parameter point in declared order.
@model function problem_model(likelihood, sampled, fixed, ::Val{names}) where {names}
    θ ~ sampled
    @addlogprob! Bilby.log_likelihood(likelihood, NamedTuple{names}(merge(θ, fixed)))
end

function Bilby.turing_model(problem::BayesianProblem{<:Any, <:IndependentPrior})
    entries = problem.prior.entries
    sampled = NamedTuple{Bilby.sampled_names(problem)}(entries)
    isempty(sampled) && throw(ArgumentError("the problem has no sampled parameters"))
    fixed = NamedTuple{Bilby.fixed_names(problem)}(entries)
    return problem_model(
        problem.likelihood, product_distribution(sampled), fixed, Val(Bilby.parameter_names(problem)),
    )
end

function Bilby.turing_model(problem::BayesianProblem)
    throw(ArgumentError(
        "the Turing model of a problem needs an IndependentPrior, found a $(nameof(typeof(problem.prior))). " *
        "Sample this prior with a nested sampler, or write the model with Turing and pass it to run_sampler",
    ))
end

"""
    Bilby.run_backend(rng, problem, sampler::Union{Turing.NUTS, Turing.MH}; draws, chains, settings...)

Sample a [`Bilby.BayesianProblem`](@ref) or a Turing model with a Turing
sampler. `draws` is the number of kept iterations per chain and `chains` the
number of chains, which run one after another. Other settings go to
`Turing.sample`. The native result is the `FlexiChains` chain.
"""
function Bilby.run_backend(
        rng::AbstractRNG, problem::BayesianProblem, sampler::TuringSampler;
        draws::Integer = 1_000, chains::Integer = 1, settings...,
    )
    chain = _sample(rng, Bilby.turing_model(problem), sampler, draws, chains; settings...)
    points = map(_plain, _column(chain, @varname(θ)))
    # The log prior is left to Bilby, which evaluates it from the problem.
    columns = _chain_columns(chain)
    return SamplerOutput(;
        draws = points,
        log_likelihood = columns.log_likelihood,
        chain = columns.chain,
        iteration = columns.iteration,
        native = chain,
    )
end

function Bilby.run_backend(
        rng::AbstractRNG, model::DynamicPPL.Model, sampler::TuringSampler;
        draws::Integer = 1_000, chains::Integer = 1, settings...,
    )
    chain = _sample(rng, model, sampler, draws, chains; settings...)
    keys = FlexiChains.parameters(chain)
    names = Tuple(Symbol(string(key)) for key in keys)
    parameters = NamedTuple{names}(Tuple(map(_plain, _column(chain, key)) for key in keys))
    return SamplerOutput(; draws = parameters, _chain_columns(chain)..., native = chain)
end

function _sample(rng, model, sampler, draws, chains; settings...)
    haskey(settings, :chain_type) &&
        throw(ArgumentError("chain_type cannot be set, because Bilby reads the native FlexiChains chain"))
    draws >= 1 && chains >= 1 ||
        throw(ArgumentError("draws and chains must be positive, found draws = $draws and chains = $chains"))
    return Turing.sample(rng, model, sampler, Turing.MCMCSerial(), draws, chains; settings...)
end

# One value per draw, with the draws of each chain stacked after the previous chain.
_column(chain, key) = vec(collect(chain[key]))

function _extra_column(chain, name::Symbol)
    FlexiChains.Extra(name) in FlexiChains.extras(chain) || return nothing
    return Vector{Float64}(_column(chain, name))
end

function _chain_columns(chain)
    iterations = collect(FlexiChains.iter_indices(chain))
    chains = collect(FlexiChains.chain_indices(chain))
    return (
        log_likelihood = _extra_column(chain, :loglikelihood),
        log_prior = _extra_column(chain, :logprior),
        chain = repeat(chains; inner = length(iterations)),
        iteration = repeat(iterations; outer = length(chains)),
    )
end

_plain(value::AbstractArray) = Array(value)
_plain(value::NamedTuple) = map(_plain, value)
_plain(value) = value

end
