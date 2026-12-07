# Named parameters, priors, likelihoods and the problem that combines them.

"Result column names that a parameter cannot use."
const RESERVED_NAMES = (:log_likelihood, :log_prior, :log_weight, :chain, :iteration)

# Priors

"""
    IndependentPrior(entries::NamedTuple)
    IndependentPrior(; entries...)

An ordered set of named parameters with independent priors.

Each entry is either a `Distributions.Distribution`, which makes the parameter
sampled, or any other value, which fixes the parameter at that value. A `Dirac`
entry also fixes its parameter. Scalar and array-valued distributions are
supported, so a parameter can be a number, a vector or a matrix.

A parameter point is a `NamedTuple` with every name in the declared order,
fixed parameters included. The sample order is the declared order of the
sampled parameters. Array-valued parameters occupy consecutive coordinates in
column-major order.

```julia
prior = IndependentPrior(slope = Normal(0, 2), offsets = MvNormal(zeros(2), I), sigma = 0.5)
```
"""
struct IndependentPrior{names, T <: Tuple}
    entries::NamedTuple{names, T}

    function IndependentPrior(entries::NamedTuple{names}) where {names}
        isempty(names) && throw(ArgumentError("a prior needs at least one parameter"))
        for name in names
            name in RESERVED_NAMES &&
                throw(ArgumentError("parameter name $name is reserved for a result column"))
        end
        normalized = map(_prior_entry, entries)
        return new{names, typeof(values(normalized))}(normalized)
    end
end

IndependentPrior(; entries...) = IndependentPrior(values(entries))

_prior_entry(d::Distributions.Dirac) = d.value
_prior_entry(d::Distribution{<:ArrayLikeVariate}) = d
function _prior_entry(d::Distribution)
    throw(ArgumentError("unsupported prior $(typeof(d)): a sampled parameter must be a number or an array"))
end
_prior_entry(value) = value

_is_sampled(entry) = entry isa Distribution
_is_discrete(entry) = entry isa Distribution{<:VariateForm, Discrete}

function _names_where(predicate, prior::IndependentPrior{names}) where {names}
    return Tuple(name for (name, entry) in zip(names, values(prior.entries)) if predicate(entry))
end

"""
    parameter_names(x)

Names of all parameters of a prior, problem or result in declared order,
fixed parameters included.
"""
parameter_names(::IndependentPrior{names}) where {names} = names

"""
    sampled_names(x)

Names of the sampled parameters of a prior, problem or result in sample order.
"""
sampled_names(prior::IndependentPrior) = _names_where(_is_sampled, prior)

"""
    fixed_names(x)

Names of the fixed parameters of a prior, problem or result in declared order.
"""
fixed_names(prior::IndependentPrior) = _names_where(!_is_sampled, prior)

_discrete_names(prior::IndependentPrior) = _names_where(_is_discrete, prior)
_discrete_names(prior) = ()

"""
    dimension(x)

Number of scalar coordinates spanned by the sampled parameters of a prior or
problem. An array-valued parameter counts once per element.
"""
dimension(prior::IndependentPrior) = _dimension(values(prior.entries))

_dimension(::Tuple{}) = 0
_dimension(entries::Tuple) = _entry_length(first(entries)) + _dimension(Base.tail(entries))
_entry_length(d::Distribution) = length(d)
_entry_length(_) = 0

"""
    coordinate_names(x)

Labels of the scalar coordinates of a prior, problem or result in sample order.
An element of an array-valued parameter is labelled like `offsets[2]`.
"""
function coordinate_names(prior::IndependentPrior)
    labels = String[]
    for (name, entry) in pairs(prior.entries)
        entry isa Distribution && _push_labels!(labels, name, size(entry))
    end
    return labels
end

function _push_labels!(labels, name, dims::Tuple)
    if isempty(dims)
        push!(labels, String(name))
    else
        for index in CartesianIndices(dims)
            push!(labels, string(name, "[", join(Tuple(index), ","), "]"))
        end
    end
    return labels
end

# Return the parameter point with every name in declared order. A point that
# omits fixed parameters is completed. A point that contradicts one is rejected.
function _complete(prior::IndependentPrior{names}, θ::NamedTuple{names}) where {names}
    _check_fixed(names, values(prior.entries), values(θ))
    return θ
end

function _complete(prior::IndependentPrior{names}, θ::NamedTuple) where {names}
    for name in keys(θ)
        name in names || throw(ArgumentError("unknown parameter $name, expected names from $names"))
    end
    completed = map(names, values(prior.entries)) do name, entry
        if _is_sampled(entry)
            haskey(θ, name) || throw(ArgumentError("missing sampled parameter $name"))
            θ[name]
        else
            haskey(θ, name) && _check_fixed_entry(name, entry, θ[name])
            entry
        end
    end
    return NamedTuple{names}(completed)
end

_complete(prior, θ::NamedTuple) = θ

_check_fixed(::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing
function _check_fixed(names::Tuple, entries::Tuple, point::Tuple)
    _check_fixed_entry(first(names), first(entries), first(point))
    return _check_fixed(Base.tail(names), Base.tail(entries), Base.tail(point))
end

_check_fixed_entry(name, ::Distribution, value) = nothing
function _check_fixed_entry(name, fixed, value)
    value === fixed || isequal(value, fixed) ||
        throw(ArgumentError("parameter $name is fixed at $(repr(fixed)), received $(repr(value))"))
    return nothing
end

"""
    GWBayes.flatten(x, θ::NamedTuple)

Vector of the sampled values of `θ` in the sample order of a prior or problem.
Fixed parameters are left out. See also [`GWBayes.unflatten`](@ref).
"""
function flatten(prior::IndependentPrior, θ::NamedTuple)
    entries = values(prior.entries)
    point = values(_complete(prior, θ))
    x = Vector{_flat_eltype(entries, point)}(undef, dimension(prior))
    _flatten!(x, firstindex(x), entries, point)
    return x
end

_flat_eltype(::Tuple{}, ::Tuple{}) = Union{}
function _flat_eltype(entries::Tuple, point::Tuple)
    return promote_type(
        _value_eltype(first(entries), first(point)),
        _flat_eltype(Base.tail(entries), Base.tail(point)),
    )
end
_value_eltype(::Distribution, value::Number) = typeof(value)
_value_eltype(::Distribution, value::AbstractArray) = eltype(value)
_value_eltype(_, _) = Union{}

_flatten!(x, i, ::Tuple{}, ::Tuple{}) = x
function _flatten!(x, i, entries::Tuple, point::Tuple)
    next = _put!(x, i, first(entries), first(point))
    return _flatten!(x, next, Base.tail(entries), Base.tail(point))
end

function _put!(x, i, ::UnivariateDistribution, value::Number)
    x[i] = value
    return i + 1
end
function _put!(x, i, d::Distribution, value::AbstractArray)
    _check_shape(d, value)
    copyto!(x, i, value, firstindex(value), length(value))
    return i + length(value)
end
function _put!(x, i, d::Distribution, value)
    throw(ArgumentError("expected a value with size $(size(d)) for $(typeof(d)), found $(typeof(value))"))
end
_put!(x, i, fixed, value) = i

function _check_shape(d::Distribution, value::AbstractArray)
    size(value) == size(d) ||
        throw(DimensionMismatch("expected a value with size $(size(d)), found size $(size(value))"))
    return nothing
end

"""
    GWBayes.unflatten(x, coordinates::AbstractVector)

Parameter point for a vector of sampled values in the sample order of a prior
or problem. The point includes the fixed parameters. Values of discrete
parameters are converted back to their integer type.
See also [`GWBayes.flatten`](@ref).
"""
function unflatten(prior::IndependentPrior{names}, x::AbstractVector{<:Real}) where {names}
    length(x) == dimension(prior) ||
        throw(DimensionMismatch("expected $(dimension(prior)) coordinates in sample order, found $(length(x))"))
    return NamedTuple{names}(_unflatten(values(prior.entries), x, firstindex(x)))
end

_unflatten(::Tuple{}, x, i) = ()
function _unflatten(entries::Tuple, x, i)
    value, next = _take(first(entries), x, i)
    return (value, _unflatten(Base.tail(entries), x, next)...)
end

_take(d::UnivariateDistribution, x, i) = (_restore(d, x[i]), i + 1)
function _take(d::Distribution, x, i)
    n = length(d)
    return (_restore(d, reshape(x[i:(i + n - 1)], size(d))), i + n)
end
_take(fixed, x, i) = (fixed, i)

_restore(::Distribution, value) = value
_restore(d::Distribution{<:VariateForm, Discrete}, value::Number) = convert(eltype(d), value)
_restore(d::Distribution{<:VariateForm, Discrete}, value::AbstractArray) = convert.(eltype(d), value)

"""
    log_prior(x, θ)

Log prior density of a prior or problem at the parameter point `θ`, in the
physical parameters. `θ` is a `NamedTuple`, or a vector in sample order. The
density is `-Inf` outside the prior support. Fixed parameters contribute
nothing.
"""
function log_prior(prior::IndependentPrior, θ::NamedTuple)
    return _log_prior(values(prior.entries), values(_complete(prior, θ)))
end
log_prior(prior::IndependentPrior, x::AbstractVector{<:Real}) = log_prior(prior, unflatten(prior, x))

_log_prior(::Tuple{}, ::Tuple{}) = 0.0
function _log_prior(entries::Tuple, point::Tuple)
    return _entry_log_prior(first(entries), first(point)) +
           _log_prior(Base.tail(entries), Base.tail(point))
end

_entry_log_prior(d::UnivariateDistribution, value::Real) = logpdf(d, value)
function _entry_log_prior(d::Distribution, value::AbstractArray)
    _check_shape(d, value)
    return logpdf(d, value)
end
function _entry_log_prior(d::Distribution, value)
    throw(ArgumentError("expected a value with size $(size(d)) for $(typeof(d)), found $(typeof(value))"))
end
_entry_log_prior(fixed, value) = 0.0

"""
    rand([rng], prior::IndependentPrior)

Draw one parameter point from the prior. The point includes the fixed
parameters.
"""
function Base.rand(rng::AbstractRNG, prior::IndependentPrior{names}) where {names}
    return NamedTuple{names}(_draw(rng, values(prior.entries)))
end
Base.rand(prior::IndependentPrior) = rand(Random.default_rng(), prior)

_draw(rng, ::Tuple{}) = ()
_draw(rng, entries::Tuple) = (_draw_entry(rng, first(entries)), _draw(rng, Base.tail(entries))...)
_draw_entry(rng, d::Distribution) = rand(rng, d)
_draw_entry(rng, fixed) = fixed

function Base.show(io::IO, prior::IndependentPrior)
    print(io, "IndependentPrior(")
    join(io, parameter_names(prior), ", ")
    print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", prior::IndependentPrior)
    total = length(parameter_names(prior))
    print(io, "IndependentPrior with ", total, total == 1 ? " parameter" : " parameters")
    print(io, " (dimension ", dimension(prior), ")")
    for (name, entry) in pairs(prior.entries)
        print(io, "\n  ", name, " = ", entry)
        _is_sampled(entry) || print(io, " (fixed)")
    end
end

# Likelihoods

"""
    log_likelihood(likelihood, θ::NamedTuple)
    log_likelihood(problem::BayesianProblem, θ)

Log likelihood at the parameter point `θ`, in the physical parameters.

Any callable that maps a `NamedTuple` of parameters to a real log likelihood is
a likelihood. A likelihood type can instead define a method of this function.
Use [`ObservationLikelihood`](@ref) for a model that returns a distribution
over the observations.

For a problem, `θ` is a `NamedTuple` that may omit the fixed parameters, or a
vector in sample order.
"""
log_likelihood(likelihood, θ::NamedTuple) = _log_likelihood_value(likelihood(θ))

_log_likelihood_value(value::Real) = value
function _log_likelihood_value(::Distribution)
    throw(ArgumentError(
        "the likelihood returned a distribution; pair the model with its observations " *
        "using ObservationLikelihood(model, observations)",
    ))
end
function _log_likelihood_value(value)
    throw(ArgumentError("a likelihood must return a real log likelihood, found $(typeof(value))"))
end

"""
    noise_log_likelihood(likelihood)
    noise_log_likelihood(problem::BayesianProblem)

Log likelihood of the observations under the reference hypothesis with no
signal. The value is a constant that does not depend on the parameters. It is
`missing` unless the likelihood defines that reference.

Define a method for a likelihood type to supply the reference, or pass
`noise_log_likelihood` to [`BayesianProblem`](@ref).
"""
noise_log_likelihood(likelihood) = missing

"""
    GWBayes.is_differentiable(likelihood)

Whether automatic differentiation can take gradients of the likelihood. The
default is `true`. Define a method that returns `false` for a likelihood that
calls foreign code, so that it is only paired with gradient-free samplers.
"""
is_differentiable(likelihood) = true

"""
    ObservationLikelihood(model, observations; noise = nothing)

Likelihood of an observation model. `model` maps a `NamedTuple` of parameters
to a distribution over `observations`, and the log likelihood is the log
density of that distribution at the observations. A scalar distribution with
an array of observations treats them as independent draws.

`noise` is an optional distribution over the observations under the reference
hypothesis with no signal. It defines [`noise_log_likelihood`](@ref).

```julia
line(θ) = MvNormal(θ.slope .* x .+ θ.intercept, θ.sigma^2 * I)
likelihood = ObservationLikelihood(line, y)
```
"""
struct ObservationLikelihood{M, O, N}
    model::M
    observations::O
    noise::N

    function ObservationLikelihood(model, observations; noise = nothing)
        noise === nothing || noise isa Distribution ||
            throw(ArgumentError("noise must be a distribution over the observations, found $(typeof(noise))"))
        return new{typeof(model), typeof(observations), typeof(noise)}(model, observations, noise)
    end
end

function log_likelihood(likelihood::ObservationLikelihood, θ::NamedTuple)
    return _observation_log_likelihood(likelihood.model(θ), likelihood.observations)
end

function noise_log_likelihood(likelihood::ObservationLikelihood)
    likelihood.noise === nothing && return missing
    return _observation_log_likelihood(likelihood.noise, likelihood.observations)
end

is_differentiable(likelihood::ObservationLikelihood) = is_differentiable(likelihood.model)

_observation_log_likelihood(d::Distribution, observations) = Distributions.loglikelihood(d, observations)
function _observation_log_likelihood(value, observations)
    throw(ArgumentError("an observation model must return a distribution, found $(typeof(value))"))
end

# Problem

"""
    BayesianProblem(likelihood, prior; noise_log_likelihood = nothing)

A likelihood and a prior over named physical parameters.

`likelihood` is any callable that maps a `NamedTuple` of parameters to a real
log likelihood, an [`ObservationLikelihood`](@ref), or a type with a
[`log_likelihood`](@ref) method. `prior` is an [`IndependentPrior`](@ref), a
`NamedTuple` that builds one, a [`ConditionalPrior`](@ref) or a
[`ConstrainedPrior`](@ref).

`noise_log_likelihood` sets the constant reference for likelihood ratios and
Bayes factors. By default it comes from [`noise_log_likelihood`](@ref) of the
likelihood. Pass `missing` to leave the reference undefined.

Evaluate the problem with [`log_likelihood`](@ref), [`log_prior`](@ref),
[`log_joint`](@ref) and [`log_likelihood_ratio`](@ref).
"""
struct BayesianProblem{L, P}
    likelihood::L
    prior::P
    noise_log_likelihood::Union{Missing, Float64}

    function BayesianProblem(likelihood, prior; noise_log_likelihood = nothing)
        checked_prior = _as_prior(prior)
        reference = noise_log_likelihood === nothing ? _default_noise(likelihood) : noise_log_likelihood
        return new{typeof(likelihood), typeof(checked_prior)}(likelihood, checked_prior, _noise_value(reference))
    end
end

_as_prior(prior::NamedTuple) = IndependentPrior(prior)
_as_prior(prior) = prior

_default_noise(likelihood) = noise_log_likelihood(likelihood)

_noise_value(::Missing) = missing
function _noise_value(value::Real)
    isfinite(value) ||
        throw(ArgumentError("the noise log likelihood must be finite or `missing`, found $value"))
    return Float64(value)
end
function _noise_value(value)
    throw(ArgumentError("the noise log likelihood must be a real number or `missing`, found $(typeof(value))"))
end

for name in (:parameter_names, :sampled_names, :fixed_names, :dimension, :coordinate_names, :_discrete_names)
    @eval $name(problem::BayesianProblem) = $name(problem.prior)
end

_complete(problem::BayesianProblem, θ::NamedTuple) = _complete(problem.prior, θ)
flatten(problem::BayesianProblem, θ::NamedTuple) = flatten(problem.prior, θ)
unflatten(problem::BayesianProblem, x::AbstractVector{<:Real}) = unflatten(problem.prior, x)

function log_likelihood(problem::BayesianProblem, θ::NamedTuple)
    return log_likelihood(problem.likelihood, _complete(problem.prior, θ))
end
function log_likelihood(problem::BayesianProblem, x::AbstractVector{<:Real})
    return log_likelihood(problem.likelihood, unflatten(problem.prior, x))
end

noise_log_likelihood(problem::BayesianProblem) = problem.noise_log_likelihood

is_differentiable(problem::BayesianProblem) = is_differentiable(problem.likelihood)

"""
    log_likelihood_ratio(problem::BayesianProblem, θ)

Log likelihood at `θ` minus the noise log likelihood of the problem. The
result is `missing` when the problem defines no noise reference.
"""
function log_likelihood_ratio(problem::BayesianProblem, θ::Union{NamedTuple, AbstractVector{<:Real}})
    return log_likelihood(problem, θ) - problem.noise_log_likelihood
end

function log_prior(problem::BayesianProblem, θ::Union{NamedTuple, AbstractVector{<:Real}})
    return log_prior(problem.prior, θ)
end

"""
    log_joint(problem::BayesianProblem, θ)

Sum of the log prior and the log likelihood at `θ`, which is the log posterior
density up to the evidence. The likelihood is not evaluated where the prior
density is zero.
"""
function log_joint(problem::BayesianProblem, θ::NamedTuple)
    point = _complete(problem.prior, θ)
    prior_value = log_prior(problem.prior, point)
    prior_value == -Inf && return prior_value
    return prior_value + log_likelihood(problem.likelihood, point)
end
log_joint(problem::BayesianProblem, x::AbstractVector{<:Real}) = log_joint(problem, unflatten(problem.prior, x))

function Base.show(io::IO, problem::BayesianProblem)
    print(io, "BayesianProblem(", nameof(typeof(problem.likelihood)), ", ", problem.prior, ")")
end

function Base.show(io::IO, ::MIME"text/plain", problem::BayesianProblem)
    print(io, "BayesianProblem\n  likelihood: ", nameof(typeof(problem.likelihood)))
    print(io, "\n  noise_log_likelihood: ", problem.noise_log_likelihood)
    print(io, "\n  prior: ")
    show(io, problem.prior)
end
