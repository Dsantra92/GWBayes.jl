# The unit-cube transform of a prior, and priors with conditional entries or constraints.

# Unit-cube transform of one prior entry
#
# A sampled entry maps consecutive unit-cube coordinates to its value so that
# uniform coordinates give draws from the entry. A fixed entry uses none.

"Products of scalar distributions, which transform one coordinate per element."
const ScalarProduct = Union{Distributions.Product, Distributions.ProductDistribution{<:Any, 0}}

_components(d::Distributions.Product) = d.v
_components(d::Distributions.ProductDistribution) = d.dists

_has_cube_transform(::UnivariateDistribution) = true
_has_cube_transform(::MvNormal) = true
_has_cube_transform(::Dirichlet) = true
_has_cube_transform(::ScalarProduct) = true
_has_cube_transform(::Distribution) = false
_has_cube_transform(fixed) = true

_cube_length(::UnivariateDistribution) = 1
_cube_length(d::MvNormal) = length(d)
# The last element of a Dirichlet variate follows from the others.
_cube_length(d::Dirichlet) = length(d) - 1
_cube_length(d::ScalarProduct) = length(d)
_cube_length(fixed) = 0
_cube_length(d::Distribution) = throw(_no_cube_transform(d))

function _no_cube_transform(d::Distribution)
    return ArgumentError(
        "no unit-cube transform is defined for a prior of type $(nameof(typeof(d))). Supported are scalar " *
        "distributions and their products, MvNormal and Dirichlet",
    )
end

@inline function _unit(u::Real)
    zero(u) <= u <= one(u) || throw(DomainError(u, "unit-cube coordinates must lie in [0, 1]"))
    return u
end

# The value of an entry for the coordinates of `u` that start at index `i`,
# and the index of the next unused coordinate.
_from_cube(d::UnivariateDistribution, u, i) = (quantile(d, _unit(u[i])), i + 1)
_from_cube(fixed, u, i) = (fixed, i)
_from_cube(d::Distribution, u, i) = throw(_no_cube_transform(d))

function _from_cube(d::MvNormal, u, i)
    n = length(d)
    standard = [quantile(Normal(), _unit(u[j])) for j in i:(i + n - 1)]
    return (d.μ + cholesky(d.Σ).L * standard, i + n)
end

# Stick breaking: each coordinate takes a Beta-distributed fraction of what
# the earlier elements left over.
function _from_cube(d::Dirichlet, u, i)
    α = d.alpha
    last = length(α)
    value = Vector{float(promote_type(eltype(α), eltype(u)))}(undef, last)
    remaining = one(eltype(value))
    for k in 1:(last - 1)
        fraction = quantile(Beta(α[k], sum(view(α, (k + 1):last))), _unit(u[i + k - 1]))
        value[k] = remaining * fraction
        remaining *= 1 - fraction
    end
    value[last] = remaining
    return (value, i + last - 1)
end

function _from_cube(d::ScalarProduct, u, i)
    value = eltype(d)[quantile(component, _unit(u[i + k - 1])) for (k, component) in enumerate(_components(d))]
    return (reshape(value, size(d)), i + length(d))
end

# Write the coordinates of a value into `u` from index `i`, and return the
# index of the next unused coordinate.
function _to_cube!(u, i, d::UnivariateDistribution{Continuous}, value::Real)
    u[i] = cdf(d, value)
    return i + 1
end
_to_cube!(u, i, fixed, value) = i
function _to_cube!(u, i, d::Distribution, value)
    _has_cube_transform(d) || throw(_no_cube_transform(d))
    _is_discrete(d) &&
        throw(ArgumentError("a discrete $(nameof(typeof(d))) parameter has no unit-cube coordinates"))
    throw(ArgumentError("expected a value with size $(size(d)) for $(typeof(d)), found $(typeof(value))"))
end

function _to_cube!(u, i, d::MvNormal, value::AbstractVector{<:Real})
    _check_shape(d, value)
    standard = cholesky(d.Σ).L \ (value - d.μ)
    for (k, z) in enumerate(standard)
        u[i + k - 1] = cdf(Normal(), z)
    end
    return i + length(d)
end

function _to_cube!(u, i, d::Dirichlet, value::AbstractVector{<:Real})
    _check_shape(d, value)
    α = d.alpha
    last = length(α)
    remaining = one(float(eltype(value)))
    for k in 1:(last - 1)
        fraction = remaining > 0 ? clamp(value[k] / remaining, 0, 1) : zero(remaining)
        u[i + k - 1] = cdf(Beta(α[k], sum(view(α, (k + 1):last))), fraction)
        remaining -= value[k]
    end
    return i + last - 1
end

function _to_cube!(u, i, d::ScalarProduct, value::AbstractArray{<:Real})
    _check_shape(d, value)
    for (k, component) in enumerate(_components(d))
        _to_cube!(u, i + k - 1, component, value[k])
    end
    return i + length(d)
end

# Unit-cube transform of an independent prior

"""
    cube_dimension(x)

Number of unit-cube coordinates that the [`from_unit_cube`](@ref) transform of
a prior or problem takes. It can be smaller than [`dimension`](@ref): a
Dirichlet parameter with `K` elements takes `K - 1` coordinates.
"""
cube_dimension(prior::IndependentPrior) = _cube_dimension(values(prior.entries))

_cube_dimension(::Tuple{}) = 0
_cube_dimension(entries::Tuple) = _cube_length(first(entries)) + _cube_dimension(Base.tail(entries))

"""
    from_unit_cube(x, u::AbstractVector)

Parameter point of a prior or problem for the unit-cube coordinates `u`.
Coordinates that are independent and uniform on `[0, 1]` give a draw from the
prior, which is how a nested sampler explores it. The point includes the fixed
parameters, which take no coordinates.

Sampled parameters take consecutive coordinates in declared order. A scalar
uses its quantile function. `MvNormal` uses the Cholesky factor of its
covariance, `Dirichlet` breaks a stick over one coordinate less than it has
elements, and a product of scalar distributions uses one quantile per element.
Other array-valued distributions have no transform.

See also [`to_unit_cube`](@ref) and [`cube_dimension`](@ref).
"""
function from_unit_cube(prior::IndependentPrior{names}, u::AbstractVector{<:Real}) where {names}
    _check_cube(prior, u)
    return NamedTuple{names}(_from_cube_entries(values(prior.entries), u, firstindex(u)))
end

_from_cube_entries(::Tuple{}, u, i) = ()
function _from_cube_entries(entries::Tuple, u, i)
    value, next = _from_cube(first(entries), u, i)
    return (value, _from_cube_entries(Base.tail(entries), u, next)...)
end

function _check_cube(prior, u)
    expected = cube_dimension(prior)
    length(u) == expected ||
        throw(DimensionMismatch("expected $expected unit-cube coordinates, found $(length(u))"))
    return nothing
end

"""
    to_unit_cube(x, θ::NamedTuple)

Unit-cube coordinates of the parameter point `θ` of a prior or problem, the
inverse of [`from_unit_cube`](@ref). Discrete parameters have no inverse.
"""
function to_unit_cube(prior::IndependentPrior, θ::NamedTuple)
    u = Vector{Float64}(undef, cube_dimension(prior))
    _to_cube_entries!(u, firstindex(u), values(prior.entries), values(_complete(prior, θ)))
    return u
end

_to_cube_entries!(u, i, ::Tuple{}, ::Tuple{}) = u
function _to_cube_entries!(u, i, entries::Tuple, point::Tuple)
    next = _to_cube!(u, i, first(entries), first(point))
    return _to_cube_entries!(u, next, Base.tail(entries), Base.tail(point))
end

"""
    GWBayes.has_cube_transform(x)

Whether [`from_unit_cube`](@ref) is defined for a prior or problem.
"""
has_cube_transform(prior::IndependentPrior) = all(_has_cube_transform, values(prior.entries))
has_cube_transform(prior) = false

# Why a prior has no unit-cube transform, or `nothing` when it has one.
function _cube_transform_gap(prior::IndependentPrior)
    missing_names = _names_where(!_has_cube_transform, prior)
    isempty(missing_names) && return nothing
    return "the priors of $missing_names have no unit-cube transform"
end
_cube_transform_gap(prior) = "a prior of type $(nameof(typeof(prior))) has no unit-cube transform"

# Conditional priors

"""
    ConditionalPrior(entries::NamedTuple)
    ConditionalPrior(; entries...)

An ordered set of named parameters in which the prior of a parameter can
depend on the parameters declared before it.

Each entry is a `Distributions.Distribution`, a function, or any other value,
which fixes the parameter. A function receives a `NamedTuple` of the earlier
parameters and returns the distribution of its parameter given them. The
returned distribution must keep its size and must stay either continuous or
discrete.

```julia
prior = ConditionalPrior(x = Uniform(0, 1), y = θ -> Uniform(0, θ.x))
```

The prior density is the product of the entries, so it is normalized, and
[`from_unit_cube`](@ref) transforms the parameters in declared order. Here
`x` keeps a flat marginal and the density is `1 / x` on the triangle
`0 < y < x < 1`. A prior that is uniform on that triangle is a different
prior, `ConditionalPrior(x = Beta(2, 1), y = θ -> Uniform(0, θ.x))`.

Points, names and coordinates follow [`IndependentPrior`](@ref).
"""
struct ConditionalPrior{names, T <: Tuple, L <: IndependentPrior{names}}
    entries::NamedTuple{names, T}
    # The distributions at a central point, which define sizes and coordinates.
    layout::L

    function ConditionalPrior(entries::NamedTuple{names}) where {names}
        isempty(names) && throw(ArgumentError("a prior needs at least one parameter"))
        normalized = map(_conditional_entry, entries)
        layout = IndependentPrior(_reference_entries((;), (;), normalized))
        return new{names, typeof(values(normalized)), typeof(layout)}(normalized, layout)
    end
end

ConditionalPrior(; entries...) = ConditionalPrior(values(entries))

_conditional_entry(f::Function) = f
_conditional_entry(entry) = _prior_entry(entry)

# The distribution of each entry with the earlier parameters at their centers.
_reference_entries(references, center, ::NamedTuple{()}) = references
function _reference_entries(references, center, rest::NamedTuple{names}) where {names}
    name = first(names)
    entry = _conditional_distribution(name, first(rest), center)
    key = NamedTuple{(name,)}
    return _reference_entries(
        merge(references, key((entry,))), merge(center, key((_center(entry),))), Base.tail(rest),
    )
end

_center(d::UnivariateDistribution) = quantile(d, 0.5)
_center(d::Distribution) = mean(d)
_center(fixed) = fixed

_conditional_distribution(name, entry, parents) = entry
function _conditional_distribution(name, f::Function, parents)
    d = f(parents)
    d isa Distribution{<:ArrayLikeVariate} || throw(ArgumentError(
        "the conditional prior of $name must return a distribution of numbers or arrays, found $(typeof(d))",
    ))
    return d
end

# The entry for one parameter given the earlier ones. A conditional entry must
# keep the layout of its reference distribution.
@inline _resolve(name, entry, reference, parents) = entry
@inline function _resolve(name, f::Function, reference, parents)
    d = _conditional_distribution(name, f, parents)
    size(d) == size(reference) || throw(DimensionMismatch(
        "the conditional prior of $name changed size from $(size(reference)) to $(size(d))",
    ))
    _is_discrete(d) == _is_discrete(reference) || throw(ArgumentError(
        "the conditional prior of $name changed between a continuous and a discrete distribution",
    ))
    return d
end

cube_dimension(prior::ConditionalPrior) = cube_dimension(prior.layout)
has_cube_transform(prior::ConditionalPrior) = has_cube_transform(prior.layout)
_cube_transform_gap(prior::ConditionalPrior) = _cube_transform_gap(prior.layout)

# Code that visits the entries of a conditional prior in declared order. Each
# entry is resolved with the values of the parameters before it. `visit`
# returns the statements for one entry from the name of its value and the
# expression of its resolved entry. Unrolled code keeps the parameter types
# known to the compiler for priors of any length.
function _conditional_code(names, visit, result)
    code = Expr(:block, :(entries = values(prior.entries)), :(references = values(prior.layout.entries)))
    values = Symbol[]
    for (k, name) in enumerate(names)
        value = Symbol(:value_, k)
        parents = :(NamedTuple{$(names[1:(k - 1)])}(($(values...),)))
        entry = :(_resolve($(QuoteNode(name)), entries[$k], references[$k], $parents))
        append!(code.args, visit(k, value, entry))
        push!(values, value)
    end
    push!(code.args, result(values))
    return code
end

function from_unit_cube(prior::ConditionalPrior, u::AbstractVector{<:Real})
    _check_cube(prior, u)
    return _conditional_from_cube(prior, u, firstindex(u))
end

@generated function _conditional_from_cube(prior::ConditionalPrior{names}, u, i) where {names}
    return _conditional_code(
        names,
        (k, value, entry) -> [:(($value, i) = _from_cube($entry, u, i))],
        values -> :(return NamedTuple{$names}(($(values...),))),
    )
end

function to_unit_cube(prior::ConditionalPrior, θ::NamedTuple)
    u = Vector{Float64}(undef, cube_dimension(prior))
    return _conditional_to_cube!(u, firstindex(u), prior, _complete(prior.layout, θ))
end

@generated function _conditional_to_cube!(u, i, prior::ConditionalPrior{names}, point) where {names}
    return _conditional_code(
        names,
        (k, value, entry) -> [:($value = point[$k]), :(i = _to_cube!(u, i, $entry, $value))],
        values -> :(return u),
    )
end

function log_prior(prior::ConditionalPrior, θ::NamedTuple)
    return _conditional_log_prior(prior, _complete(prior.layout, θ))
end

# A conditional prior is only evaluated while the earlier parameters are
# inside their support, where its distribution is defined.
@generated function _conditional_log_prior(prior::ConditionalPrior{names}, point) where {names}
    code = _conditional_code(
        names,
        (k, value, entry) -> [
            :($value = point[$k]),
            :(total += _entry_log_prior($entry, $value)),
            :(total == -Inf && return total),
        ],
        values -> :(return total),
    )
    pushfirst!(code.args, :(total = 0.0))
    return code
end

"""
    rand([rng], prior::ConditionalPrior)

Draw one parameter point from the prior in declared order.
"""
Base.rand(rng::AbstractRNG, prior::ConditionalPrior) = _conditional_draw(rng, prior)

@generated function _conditional_draw(rng, prior::ConditionalPrior{names}) where {names}
    return _conditional_code(
        names,
        (k, value, entry) -> [:($value = _draw_entry(rng, $entry))],
        values -> :(return NamedTuple{$names}(($(values...),))),
    )
end

function Base.show(io::IO, prior::ConditionalPrior)
    print(io, "ConditionalPrior(")
    join(io, parameter_names(prior), ", ")
    print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", prior::ConditionalPrior)
    total = length(parameter_names(prior))
    print(io, "ConditionalPrior with ", total, total == 1 ? " parameter" : " parameters")
    print(io, " (dimension ", dimension(prior), ")")
    for (name, entry) in pairs(prior.entries)
        if entry isa Function
            print(io, "\n  ", name, " = ", prior.layout.entries[name], " (conditional, shown at a central point)")
        else
            print(io, "\n  ", name, " = ", entry)
            _is_sampled(entry) || print(io, " (fixed)")
        end
    end
end

# Constrained priors

"""
    ConstrainedPrior(prior, constraint; acceptance, acceptance_err = 0)

A prior restricted to the parameter points where `constraint` holds.

`prior` is an [`IndependentPrior`](@ref), a [`ConditionalPrior`](@ref) or a
`NamedTuple` that builds an independent prior. `constraint` maps a complete
parameter point to `true` or `false`.

`acceptance` states how the restricted prior is normalized, and has no
default.

- A number is the probability that a draw from `prior` satisfies the
  constraint. The restricted prior is then normalized: its density is the
  density of `prior` divided by `acceptance` where the constraint holds.
  `acceptance_err` records the standard error of an estimated value, as
  [`estimate_acceptance`](@ref) returns it.
- `nothing` leaves the mask unnormalized: the density is that of `prior` where
  the constraint holds. Evidence then integrates the likelihood over the
  unrestricted prior measure, and equals `acceptance` times the evidence under
  the normalized prior.

```julia
box = (x = Uniform(0, 1), y = Uniform(0, 1))
prior = ConstrainedPrior(box, θ -> θ.x < 0.5; acceptance = 0.5)
```

A constrained prior has no unit-cube transform, so samplers that transform the
prior from the unit cube, such as nested samplers, reject it. Write the
restricted region into the prior instead where that is possible, with
truncated distributions or a [`ConditionalPrior`](@ref).
"""
struct ConstrainedPrior{P <: Union{IndependentPrior, ConditionalPrior}, C}
    prior::P
    constraint::C
    acceptance::Union{Nothing, Float64}
    acceptance_err::Float64

    function ConstrainedPrior(prior, constraint; acceptance, acceptance_err::Real = 0.0)
        base = _as_prior(prior)
        base isa Union{IndependentPrior, ConditionalPrior} || throw(ArgumentError(
            "a constraint applies to an IndependentPrior or a ConditionalPrior, found $(typeof(base))",
        ))
        mass = _acceptance_value(acceptance)
        isfinite(acceptance_err) && acceptance_err >= 0 ||
            throw(ArgumentError("acceptance_err must be finite and non-negative, found $acceptance_err"))
        mass === nothing && acceptance_err > 0 &&
            throw(ArgumentError("acceptance_err needs an acceptance"))
        return new{typeof(base), typeof(constraint)}(base, constraint, mass, Float64(acceptance_err))
    end
end

_acceptance_value(::Nothing) = nothing
function _acceptance_value(acceptance::Real)
    0 < acceptance <= 1 ||
        throw(ArgumentError("acceptance must be a probability in (0, 1] or `nothing`, found $acceptance"))
    return Float64(acceptance)
end
function _acceptance_value(acceptance)
    throw(ArgumentError("acceptance must be a probability in (0, 1] or `nothing`, found $(typeof(acceptance))"))
end

_satisfied(value::Bool) = value
_satisfied(value) = throw(ArgumentError("a constraint must return true or false, found $(typeof(value))"))

function log_prior(prior::ConstrainedPrior, θ::NamedTuple)
    point = _complete(prior.prior, θ)
    value = log_prior(prior.prior, point)
    value == -Inf && return value
    _satisfied(prior.constraint(point)) || return oftype(value, -Inf)
    return prior.acceptance === nothing ? value : value - log(prior.acceptance)
end

"Attempts that `rand` makes to draw a point that satisfies a constraint."
const CONSTRAINT_ATTEMPTS = 1_000_000

"""
    rand([rng], prior::ConstrainedPrior)

Draw one parameter point that satisfies the constraint, by rejection.
"""
function Base.rand(rng::AbstractRNG, prior::ConstrainedPrior)
    for _ in 1:CONSTRAINT_ATTEMPTS
        point = rand(rng, prior.prior)
        _satisfied(prior.constraint(point)) && return point
    end
    throw(ArgumentError("no prior draw satisfied the constraint in $CONSTRAINT_ATTEMPTS attempts"))
end

"""
    estimate_acceptance([rng], prior, constraint; draws = 100_000)

Estimate the probability that a draw from `prior` satisfies `constraint`.
Returns `(; acceptance, acceptance_err)` with the binomial standard error, in
the form that [`ConstrainedPrior`](@ref) accepts as keywords.
"""
function estimate_acceptance(rng::AbstractRNG, prior, constraint; draws::Integer = 100_000)
    draws > 0 || throw(ArgumentError("draws must be positive, found $draws"))
    base = _as_prior(prior)
    accepted = count(_ -> _satisfied(constraint(rand(rng, base))), 1:draws)
    accepted > 0 || throw(ArgumentError("none of $draws prior draws satisfied the constraint"))
    acceptance = accepted / draws
    return (; acceptance, acceptance_err = sqrt(acceptance * (1 - acceptance) / draws))
end
function estimate_acceptance(prior, constraint; kwargs...)
    return estimate_acceptance(Random.default_rng(), prior, constraint; kwargs...)
end

function _cube_transform_gap(::ConstrainedPrior)
    return "a constrained prior is a mask that has no unit-cube transform. Write the constraint into " *
           "the prior with truncated distributions or a ConditionalPrior"
end

function cube_dimension(prior::ConstrainedPrior)
    throw(ArgumentError(_cube_transform_gap(prior)))
end
function from_unit_cube(prior::ConstrainedPrior, u::AbstractVector{<:Real})
    throw(ArgumentError(_cube_transform_gap(prior)))
end
function to_unit_cube(prior::ConstrainedPrior, θ::NamedTuple)
    throw(ArgumentError(_cube_transform_gap(prior)))
end

function Base.show(io::IO, prior::ConstrainedPrior)
    print(io, "ConstrainedPrior(", prior.prior, ", ")
    _show_normalization(io, prior)
    print(io, ")")
end

function Base.show(io::IO, mime::MIME"text/plain", prior::ConstrainedPrior)
    print(io, "ConstrainedPrior, ")
    _show_normalization(io, prior)
    print(io, "\n")
    show(io, mime, prior.prior)
end

function _show_normalization(io::IO, prior::ConstrainedPrior)
    if prior.acceptance === nothing
        print(io, "unnormalized mask")
    else
        print(io, "normalized with acceptance ", prior.acceptance)
        prior.acceptance_err > 0 && print(io, " ± ", prior.acceptance_err)
    end
end

# Shared behavior

# Names, sizes and coordinates of structured priors follow an independent prior.
_layout(prior::ConditionalPrior) = prior.layout
_layout(prior::ConstrainedPrior) = _layout(prior.prior)
_layout(prior::IndependentPrior) = prior

const StructuredPrior = Union{ConditionalPrior, ConstrainedPrior}

for name in (:parameter_names, :sampled_names, :fixed_names, :dimension, :coordinate_names, :_discrete_names)
    @eval $name(prior::StructuredPrior) = $name(_layout(prior))
end

_complete(prior::StructuredPrior, θ::NamedTuple) = _complete(_layout(prior), θ)
flatten(prior::StructuredPrior, θ::NamedTuple) = flatten(_layout(prior), θ)
unflatten(prior::StructuredPrior, x::AbstractVector{<:Real}) = unflatten(_layout(prior), x)
log_prior(prior::StructuredPrior, x::AbstractVector{<:Real}) = log_prior(prior, unflatten(prior, x))
Base.rand(prior::StructuredPrior) = rand(Random.default_rng(), prior)

cube_dimension(problem::BayesianProblem) = cube_dimension(problem.prior)
has_cube_transform(problem::BayesianProblem) = has_cube_transform(problem.prior)
_cube_transform_gap(problem::BayesianProblem) = _cube_transform_gap(problem.prior)
from_unit_cube(problem::BayesianProblem, u::AbstractVector{<:Real}) = from_unit_cube(problem.prior, u)
to_unit_cube(problem::BayesianProblem, θ::NamedTuple) = to_unit_cube(problem.prior, θ)
