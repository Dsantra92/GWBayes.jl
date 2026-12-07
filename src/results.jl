# Evidence, sample tables, provenance and the result that combines them.

"""
    Evidence(; log_evidence, log_evidence_err, log_noise_evidence, log_bayes_factor)

Evidence estimates of a run. Every field is `missing` unless it is available.

- `log_evidence` is the absolute log evidence of the model.
- `log_evidence_err` is the uncertainty of the estimate. It applies to
  `log_evidence` and `log_bayes_factor` alike.
- `log_noise_evidence` is the constant noise log likelihood of the problem.
- `log_bayes_factor` is the evidence relative to the noise reference,
  `log_evidence - log_noise_evidence`.

When two of `log_evidence`, `log_noise_evidence` and `log_bayes_factor` are
given, the third is derived. When all three are given they must agree.
"""
struct Evidence
    log_evidence::Union{Missing, Float64}
    log_evidence_err::Union{Missing, Float64}
    log_noise_evidence::Union{Missing, Float64}
    log_bayes_factor::Union{Missing, Float64}

    function Evidence(;
            log_evidence = missing,
            log_evidence_err = missing,
            log_noise_evidence = missing,
            log_bayes_factor = missing,
        )
        signal = _evidence_value(log_evidence, "log_evidence")
        noise = _evidence_value(log_noise_evidence, "log_noise_evidence")
        ratio = _evidence_value(log_bayes_factor, "log_bayes_factor")
        err = _evidence_value(log_evidence_err, "log_evidence_err")
        if !ismissing(err)
            err >= 0 || throw(ArgumentError("log_evidence_err must not be negative, found $err"))
            ismissing(signal) && ismissing(ratio) &&
                throw(ArgumentError("log_evidence_err needs log_evidence or log_bayes_factor"))
        end

        known = count(!ismissing, (signal, noise, ratio))
        if known == 3
            _evidence_agrees(signal, noise, ratio) ||
                throw(ArgumentError(
                    "inconsistent evidence: log_evidence = $signal, but " *
                    "log_bayes_factor + log_noise_evidence = $(ratio + noise)",
                ))
        elseif known == 2
            if ismissing(signal)
                signal = ratio + noise
            elseif ismissing(ratio)
                ratio = signal - noise
            else
                noise = signal - ratio
            end
            any(isnan, (signal, noise, ratio)) &&
                throw(ArgumentError("cannot relate infinite evidence values"))
        end
        return new(signal, err, noise, ratio)
    end
end

# Whether three evidence values satisfy signal = ratio + noise. With infinite
# values, one of them must follow exactly from the other two.
function _evidence_agrees(signal, noise, ratio)
    all(isfinite, (signal, noise, ratio)) && return isapprox(signal, ratio + noise; atol = 1e-8, rtol = 1e-10)
    return signal - noise == ratio || ratio + noise == signal || signal - ratio == noise
end

_evidence_value(::Missing, name) = missing
function _evidence_value(value::Real, name)
    isnan(value) && throw(ArgumentError("$name must not be NaN; use `missing` for an unavailable value"))
    return Float64(value)
end
function _evidence_value(value, name)
    throw(ArgumentError("$name must be a real number or `missing`, found $(typeof(value))"))
end

function Base.show(io::IO, evidence::Evidence)
    print(io, "Evidence(")
    fields = fieldnames(Evidence)
    for (index, field) in enumerate(fields)
        print(io, field, " = ", getfield(evidence, field), index == length(fields) ? "" : ", ")
    end
    print(io, ")")
end

"""
    GWBayes.normalize_log_weights(log_weights) -> (; log_weight, log_total)

Normalize log weights so that the weights sum to one. `log_total` is the log
of the original sum.

For samples with log likelihoods `logL` and log prior-measure weights `logw`,
`normalize_log_weights(logL .+ logw)` returns the normalized log posterior
weights and the log evidence. Adding a constant to every log likelihood shifts
`log_total` by that constant and leaves the weights unchanged.
"""
function normalize_log_weights(log_weights::AbstractVector{<:Real})
    isempty(log_weights) && throw(ArgumentError("there are no weights to normalize"))
    any(isnan, log_weights) && throw(ArgumentError("log weights must not be NaN"))
    log_total = logsumexp(log_weights)
    isfinite(log_total) || throw(ArgumentError("the weights must have a finite, nonzero sum"))
    return (log_weight = Float64.(log_weights) .- log_total, log_total = Float64(log_total))
end

"""
    GWBayes.rejection_resample(rng, log_weights) -> Vector{Int}

Rows of weighted samples that form equally weighted draws. Each row is kept
with a probability proportional to its weight, and the heaviest row is always
kept. The rows stay in their order and none repeats, so the draws are as
independent as the weighted samples. The log weights need not be normalized.
"""
function rejection_resample(rng::AbstractRNG, log_weights::AbstractVector{<:Real})
    isempty(log_weights) && throw(ArgumentError("there are no weights to resample"))
    any(isnan, log_weights) && throw(ArgumentError("log weights must not be NaN"))
    heaviest = maximum(log_weights)
    isfinite(heaviest) || throw(ArgumentError("the weights must have a finite, nonzero maximum"))
    return [row for row in eachindex(log_weights) if rand(rng) < exp(log_weights[row] - heaviest)]
end

"""
    Samples(parameters::NamedTuple; log_likelihood, log_prior, log_weight, chain, iteration)
    Samples(prior, draws; kwargs...)

A column table of samples. `parameters` holds one column per parameter, fixed
parameters included, so that each row is a complete parameter point. A column
of an array-valued parameter holds one array per row.

The optional columns `log_likelihood`, `log_prior`, `log_weight`, `chain` and
`iteration` are `nothing` when unavailable. `log_likelihood` is the absolute
log likelihood. `log_weight` holds log posterior weights, normalized on
construction so that the weights sum to one. Samples without `log_weight` are
equally weighted. `chain` and `iteration` number the Markov chain and the
iteration that produced each row, and come together.

The second form builds the columns for a prior from `draws`, which is a matrix
with one row per draw and one column per coordinate in sample order, or a
vector of parameter points.

`samples[i]` returns the parameter point of row `i`. The object is a
[Tables.jl](https://tables.juliadata.org) column table whose columns are the
parameters followed by the available optional columns.
"""
struct Samples{names, C <: Tuple}
    parameters::NamedTuple{names, C}
    log_likelihood::Union{Nothing, Vector{Float64}}
    log_prior::Union{Nothing, Vector{Float64}}
    log_weight::Union{Nothing, Vector{Float64}}
    chain::Union{Nothing, Vector{Int}}
    iteration::Union{Nothing, Vector{Int}}

    function Samples(
            parameters::NamedTuple{names};
            log_likelihood = nothing,
            log_prior = nothing,
            log_weight = nothing,
            chain = nothing,
            iteration = nothing,
            _renormalize::Bool = true,
        ) where {names}
        isempty(names) && throw(ArgumentError("samples need at least one parameter column"))
        for name in names
            name in RESERVED_NAMES &&
                throw(ArgumentError("parameter name $name is reserved for a result column"))
        end
        all(column -> column isa AbstractVector, values(parameters)) ||
            throw(ArgumentError("every parameter column must be a vector"))
        rows = length(first(parameters))
        for (name, column) in pairs(parameters)
            length(column) == rows ||
                throw(DimensionMismatch("column $name has $(length(column)) rows, expected $rows"))
        end
        likelihood_column = _auxiliary_column(log_likelihood, rows, "log_likelihood")
        prior_column = _auxiliary_column(log_prior, rows, "log_prior")
        weight_column = _auxiliary_column(log_weight, rows, "log_weight")
        # Weights read back from a file are already normalized and are kept exactly.
        if weight_column !== nothing && _renormalize
            weight_column = normalize_log_weights(weight_column).log_weight
        end
        (chain === nothing) == (iteration === nothing) ||
            throw(ArgumentError("the chain and iteration columns must be given together"))
        chain_column = _index_column(chain, rows, "chain")
        iteration_column = _index_column(iteration, rows, "iteration")
        return new{names, typeof(values(parameters))}(
            parameters, likelihood_column, prior_column, weight_column, chain_column, iteration_column,
        )
    end
end

_auxiliary_column(::Nothing, rows, name) = nothing
function _auxiliary_column(column::AbstractVector{<:Real}, rows, name)
    length(column) == rows ||
        throw(DimensionMismatch("column $name has $(length(column)) rows, expected $rows"))
    any(isnan, column) && throw(ArgumentError("column $name must not contain NaN"))
    return Vector{Float64}(column)
end
function _auxiliary_column(column, rows, name)
    throw(ArgumentError("column $name must be a vector of real numbers or `nothing`, found $(typeof(column))"))
end

_index_column(::Nothing, rows, name) = nothing
function _index_column(column::AbstractVector{<:Integer}, rows, name)
    length(column) == rows ||
        throw(DimensionMismatch("column $name has $(length(column)) rows, expected $rows"))
    return Vector{Int}(column)
end
function _index_column(column, rows, name)
    throw(ArgumentError("column $name must be a vector of integers or `nothing`, found $(typeof(column))"))
end

function Samples(prior, draws::AbstractMatrix{<:Real}; kwargs...)
    size(draws, 2) == dimension(prior) ||
        throw(DimensionMismatch(
            "expected one column per coordinate in sample order " *
            "($(dimension(prior))), found $(size(draws, 2))",
        ))
    points = [unflatten(prior, draws[row, :]) for row in axes(draws, 1)]
    return Samples(_columns(parameter_names(prior), points); kwargs...)
end

function Samples(prior, draws::AbstractVector{<:NamedTuple}; kwargs...)
    points = [_complete(prior, point) for point in draws]
    return Samples(_columns(parameter_names(prior), points); kwargs...)
end

function _columns(names::Tuple{Vararg{Symbol}}, points::AbstractVector)
    return NamedTuple{names}(map(name -> [point[name] for point in points], names))
end

Base.length(samples::Samples) = length(first(samples.parameters))
Base.firstindex(samples::Samples) = firstindex(first(samples.parameters))
Base.lastindex(samples::Samples) = lastindex(first(samples.parameters))
Base.getindex(samples::Samples, row::Integer) = map(column -> column[row], samples.parameters)

parameter_names(::Samples{names}) where {names} = names

function _auxiliary_columns(samples::Samples)
    names = Symbol[]
    columns = AbstractVector[]
    for name in RESERVED_NAMES
        column = getfield(samples, name)
        column === nothing && continue
        push!(names, name)
        push!(columns, column)
    end
    return NamedTuple{Tuple(names)}(Tuple(columns))
end

Tables.istable(::Type{<:Samples}) = true
Tables.columnaccess(::Type{<:Samples}) = true
Tables.columns(samples::Samples) = merge(samples.parameters, _auxiliary_columns(samples))
Tables.schema(samples::Samples) = Tables.schema(Tables.columns(samples))

function Base.show(io::IO, samples::Samples)
    print(io, "Samples(", length(samples), " rows of ")
    join(io, keys(Tables.columns(samples)), ", ")
    print(io, ")")
end

const GWBAYES_VERSION = something(pkgversion(@__MODULE__), v"0.0.0")

"""
    GWBayes.Provenance(; sampler, kwargs...)

How a result was produced.

- `sampler` names the backend, and `settings` holds the settings passed to it.
- `label` and `metadata` carry what the caller supplied.
- `rng_type` names the random number generator and `seed` is the seed, when
  the run was started from one. `initial_rng` is a copy of the generator state
  before the run, kept in memory, or `nothing` when it cannot be copied.
  Running again with a copy of it repeats the run on the same Julia version.
- `likelihood_ratio` tells whether the backend sampled the likelihood ratio
  against the noise reference. Stored log likelihoods are absolute either way.
- `likelihood_evaluations` and `sampling_time` in seconds are `missing` when
  unknown.
- `julia_version` and `gwbayes_version` identify the software.
"""
Base.@kwdef struct Provenance
    sampler::String
    settings::NamedTuple = (;)
    label::String = ""
    metadata::NamedTuple = (;)
    rng_type::Union{Missing, String} = missing
    seed::Union{Missing, Integer} = missing
    initial_rng::Union{Nothing, AbstractRNG} = nothing
    likelihood_ratio::Bool = false
    likelihood_evaluations::Union{Missing, Int} = missing
    sampling_time::Union{Missing, Float64} = missing
    julia_version::VersionNumber = VERSION
    gwbayes_version::VersionNumber = GWBAYES_VERSION
end

"""
    SamplingResult(; posterior, sampled_names, provenance, kwargs...)

The outcome of a sampler run, as returned by [`run_sampler`](@ref).

- `posterior` is a [`Samples`](@ref) table of equally weighted posterior draws.
  Draws of several Markov chains are stacked chain by chain, and the `chain`
  and `iteration` columns identify each row.
- `weighted` is a [`Samples`](@ref) table with a `log_weight` column, such as
  the dead points of a nested sampler, or `nothing`.
- `evidence` is an [`Evidence`](@ref) whose unavailable fields are `missing`.
- `sampled_names`, `fixed_names` and `coordinate_names` record the sampled and
  fixed parameters and the sample order.
- `derived_names` records the columns computed from the others after sampling,
  as [`add_derived`](@ref) adds them. The weighted samples may leave derived
  columns out.
- `native` is the backend's own chain or state object, kept in memory.
- `provenance` is a [`GWBayes.Provenance`](@ref).
"""
struct SamplingResult{P <: Samples, W <: Union{Nothing, Samples}, N}
    posterior::P
    weighted::W
    evidence::Evidence
    sampled_names::Tuple{Vararg{Symbol}}
    fixed_names::Tuple{Vararg{Symbol}}
    derived_names::Tuple{Vararg{Symbol}}
    coordinate_names::Vector{String}
    native::N
    provenance::Provenance

    function SamplingResult(;
            posterior::Samples,
            weighted::Union{Nothing, Samples} = nothing,
            evidence::Evidence = Evidence(),
            sampled_names,
            fixed_names = (),
            derived_names = (),
            coordinate_names = String.(collect(sampled_names)),
            native = nothing,
            provenance::Provenance,
        )
        sampled = Tuple(Symbol.(collect(sampled_names)))
        fixed = Tuple(Symbol.(collect(fixed_names)))
        derived = Tuple(Symbol.(collect(derived_names)))
        names = parameter_names(posterior)
        length(sampled) + length(fixed) + length(derived) == length(names) &&
            issetequal(union(sampled, fixed, derived), names) ||
            throw(ArgumentError(
                "sampled names $sampled, fixed names $fixed and derived names $derived " *
                "must partition the parameter columns $names",
            ))
        posterior.log_weight === nothing ||
            throw(ArgumentError("posterior draws are equally weighted and cannot carry log_weight"))
        if weighted !== nothing
            present = parameter_names(weighted)
            present == filter(in(present), names) && all(name -> name in present || name in derived, names) ||
                throw(ArgumentError(
                    "weighted samples must have the parameter columns $names in this order, " *
                    "and may leave out derived ones only, found $present",
                ))
            weighted.log_weight === nothing &&
                throw(ArgumentError("weighted samples need a log_weight column"))
        end
        return new{typeof(posterior), typeof(weighted), typeof(native)}(
            posterior, weighted, evidence, sampled, fixed, derived, collect(String, coordinate_names), native,
            provenance,
        )
    end
end

parameter_names(result::SamplingResult) = parameter_names(result.posterior)
sampled_names(result::SamplingResult) = result.sampled_names
fixed_names(result::SamplingResult) = result.fixed_names

"""
    derived_names(result::SamplingResult)

The columns that were computed from the other parameters after sampling.
"""
derived_names(result::SamplingResult) = result.derived_names

"""
    add_derived(result::SamplingResult; name = f, ...) -> SamplingResult

Add columns computed from the parameters of each row. Every function receives
the parameter point of a row as a `NamedTuple` and returns a number or an
array. The functions run in the given order, and a later one sees the columns
that earlier ones added. The columns are added to the posterior draws and to
the weighted samples that hold every column they need.

```julia
result = add_derived(result; total = θ -> θ.slope + θ.intercept)
result.posterior.parameters.total
```
"""
function add_derived(result::SamplingResult; functions...)
    isempty(functions) && throw(ArgumentError("give the derived columns as keywords, name = θ -> value"))
    posterior = result.posterior
    weighted = result.weighted
    for (name, f) in pairs(functions)
        name in parameter_names(posterior) &&
            throw(ArgumentError("the result already has a column $name"))
        posterior = _with_column(posterior, name, f)
        # Weighted samples that lack an earlier derived column cannot take a later one either.
        if weighted !== nothing && parameter_names(weighted) == parameter_names(posterior)[1:(end - 1)]
            weighted = _with_column(weighted, name, f)
        end
    end
    return SamplingResult(;
        posterior, weighted, result.evidence, result.sampled_names, result.fixed_names,
        derived_names = (result.derived_names..., keys(functions)...),
        result.coordinate_names, result.native, result.provenance,
    )
end

function _with_column(samples::Samples, name::Symbol, f)
    column = [f(samples[row]) for row in 1:length(samples)]
    return Samples(
        merge(samples.parameters, NamedTuple{(name,)}((column,)));
        samples.log_likelihood, samples.log_prior, samples.log_weight, samples.chain, samples.iteration,
        _renormalize = false,
    )
end

coordinate_names(result::SamplingResult) = result.coordinate_names

function Base.show(io::IO, result::SamplingResult)
    print(io, "SamplingResult(", result.provenance.sampler, ", ", length(result.posterior), " posterior draws)")
end

function Base.show(io::IO, ::MIME"text/plain", result::SamplingResult)
    print(io, "SamplingResult from ", result.provenance.sampler)
    print(io, "\n  posterior: ", length(result.posterior), " draws of ")
    join(io, result.sampled_names, ", ")
    if !isempty(result.fixed_names)
        print(io, " (fixed: ")
        join(io, result.fixed_names, ", ")
        print(io, ")")
    end
    if !isempty(result.derived_names)
        print(io, " (derived: ")
        join(io, result.derived_names, ", ")
        print(io, ")")
    end
    print(io, "\n  weighted: ")
    result.weighted === nothing ? print(io, "none") : print(io, length(result.weighted), " samples")
    evidence = result.evidence
    print(io, "\n  log_evidence: ", evidence.log_evidence)
    ismissing(evidence.log_evidence_err) || print(io, " ± ", evidence.log_evidence_err)
    print(io, "\n  log_bayes_factor: ", evidence.log_bayes_factor)
end
