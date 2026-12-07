# Reading result files that Python Bilby wrote. Only plain data is read: no
# Python object is rebuilt and no code from the file runs.

"""
    GWBayes.read_python_document(format, path) -> Dict{String, Any}

Read the contents of a Python Bilby result file as nested dictionaries. The
core reads `Val(:json)`, and the HDF5 extension reads `Val(:hdf5)`.
"""
function read_python_document end

read_python_document(::Val{:json}, path::AbstractString) = parse_json(read(path, String); source = path)

function _python_result_format(path::AbstractString)
    name = lowercase(basename(path))
    endswith(name, ".json") && return Val(:json)
    (endswith(name, ".h5") || endswith(name, ".hdf5")) && return Val(:hdf5)
    endswith(name, ".gz") && throw(ArgumentError("$path is compressed. Decompress it to a .json file first"))
    (endswith(name, ".pkl") || endswith(name, ".pickle")) && throw(ArgumentError(
        "$path is a pickle file, which can run code when it is loaded and is not read. " *
        "Save the result as JSON or HDF5 from Python",
    ))
    throw(ArgumentError(
        "cannot tell the format of $path from its name. A Python Bilby result file ends in .json, .h5 or .hdf5",
    ))
end

# Plain data

_python_data(value) = value
_python_data(value::AbstractString) = value == "__none__" ? nothing : String(value)
_python_data(value::AbstractArray{<:StoredNumber}) = _c_order(value)
_python_data(value::AbstractArray) = _narrow(Any[_python_data(item) for item in vec(collect(value))])

_marked(value::AbstractDict, marker) = get(value, marker, false) === true

function _python_data(value::AbstractDict)
    if haskey(value, "content") && (_marked(value, "__array__") || _marked(value, "__dataframe__"))
        content = _python_data(value["content"])
        return _marked(value, "__array__") ? _stacked(content) : content
    elseif _marked(value, "__complex__") && get(value, "real", nothing) isa Real && get(value, "imag", nothing) isa Real
        return complex(Float64(value["real"]), Float64(value["imag"]))
    elseif _marked(value, "__timedelta__") && get(value, "__total_seconds__", nothing) isa Real
        return Float64(value["__total_seconds__"])
    end
    return Dict{String, Any}(String(key) => _python_data(entry) for (key, entry) in value)
end

# A list of one kind of value becomes a typed vector.
function _narrow(items::Vector{Any})
    isempty(items) && return items
    all(item -> item isa Bool, items) && return Vector{Bool}(items)
    all(item -> item isa Int64, items) && return Vector{Int64}(items)
    all(item -> item isa Real && !(item isa Bool), items) && return Float64.(items)
    all(item -> item isa String, items) && return Vector{String}(items)
    return items
end

# Nested lists of numbers of one shape become an array with the outer list first.
function _stacked(content)
    content isa Vector{Any} && !isempty(content) || return content
    rows = Any[_stacked(row) for row in content]
    first_row = first(rows)
    first_row isa Array{<:Real} && all(row -> typeof(row) === typeof(first_row) && size(row) == size(first_row), rows) ||
        return content
    return stack(rows; dims = 1)
end

_python_real(value) = value isa Real && !(value isa Bool) && !isnan(value) ? Float64(value) : missing
_python_count(value) = value isa Real && !(value isa Bool) && isinteger(value) ? Int(value) : missing
_python_text(value, default) = value isa String ? value : default

function _python_names(value, field, source)
    (value === nothing || isempty(value)) && return String[]
    value isa Vector{String} && return value
    throw(ArgumentError("the $field of $source are not a list of names"))
end

function _python_column(column, location, source)
    column isa Vector{Float64} && return column
    column isa Vector{Int64} && return column
    column isa Vector{Bool} && return column
    column isa Vector{<:Real} && return Float64.(column)
    throw(ArgumentError("the $location of $source is not a column of numbers"))
end

function _python_table(value, table, source)
    data = _python_data(value)
    data === nothing && return nothing
    data isa Dict{String, Any} || throw(ArgumentError("the $table of $source is not a table of columns"))
    return Dict{String, Any}(name => _python_column(column, "$table column $name", source) for (name, column) in data)
end

# Python Bilby stores log likelihood ratios when `use_ratio` is set. Adding
# the noise evidence, a constant, makes them absolute.
function _absolute_log_likelihood(table, use_ratio, evidence, source)
    haskey(table, "log_likelihood") || return nothing
    column = table["log_likelihood"]
    use_ratio || return column
    noise = evidence.log_noise_evidence
    ismissing(noise) && throw(ArgumentError(
        "$source stores log likelihood ratios without the noise evidence that makes them absolute",
    ))
    return column .+ noise
end

function _python_settings(value)
    value isa Dict{String, Any} || return (;)
    names = sort!(collect(keys(value)))
    return NamedTuple{Tuple(Symbol.(names))}(Tuple(value[name] for name in names))
end

# HDF5 files hold the priors as JSON text.
function _python_priors(value)
    value isa String || return value
    try
        return _python_data(parse_json(value; source = "the priors"))
    catch error
        error isa ArgumentError || rethrow()
        return value
    end
end

function _python_result(data::AbstractDict, source)
    field(name) = _python_data(get(data, name, nothing))
    posterior_table = _python_table(get(data, "posterior", nothing), "posterior", source)
    posterior_table === nothing && throw(ArgumentError("$source has no posterior samples"))

    sampled = _python_names(field("search_parameter_keys"), "search_parameter_keys", source)
    isempty(sampled) && throw(ArgumentError("$source names no sampled parameters in search_parameter_keys"))
    for name in sampled
        haskey(posterior_table, name) ||
            throw(ArgumentError("the posterior of $source has no column for the sampled parameter $name"))
    end
    fixed = filter(
        name -> haskey(posterior_table, name) && !(name in sampled),
        _python_names(field("fixed_parameter_keys"), "fixed_parameter_keys", source),
    )
    known = vcat(sampled, fixed, ["log_likelihood", "log_prior"])
    derived = sort!([name for name in keys(posterior_table) if !(name in known)])
    names = vcat(sampled, fixed, derived)
    isempty(names) && throw(ArgumentError("the posterior of $source has no parameter columns"))

    err = _python_real(field("log_evidence_err"))
    signal = _python_real(field("log_evidence"))
    ratio = _python_real(field("log_bayes_factor"))
    evidence = Evidence(;
        log_evidence = signal,
        log_evidence_err = ismissing(signal) && ismissing(ratio) ? missing : err,
        log_noise_evidence = _python_real(field("log_noise_evidence")),
        log_bayes_factor = ratio,
    )
    use_ratio = field("use_ratio") === true

    posterior = Samples(
        NamedTuple{Tuple(Symbol.(names))}(Tuple(posterior_table[name] for name in names));
        log_likelihood = _absolute_log_likelihood(posterior_table, use_ratio, evidence, source),
        log_prior = get(posterior_table, "log_prior", nothing),
    )

    # Nested samples hold the sampled parameters with their weights. Fixed
    # parameters are filled in, and derived ones are absent.
    weighted = nothing
    nested = _python_table(get(data, "nested_samples", nothing), "nested_samples", source)
    if nested !== nothing && haskey(nested, "weights") && all(name -> haskey(nested, name), sampled)
        weights = nested["weights"]
        all(weight -> weight >= 0, weights) ||
            throw(ArgumentError("the nested samples of $source have negative or NaN weights"))
        present = filter(name -> name in fixed || haskey(nested, name), names)
        columns = map(present) do name
            name in fixed ? fill(first(posterior_table[name]), length(weights)) : nested[name]
        end
        weighted = Samples(
            NamedTuple{Tuple(Symbol.(present))}(Tuple(columns));
            log_likelihood = _absolute_log_likelihood(nested, use_ratio, evidence, source),
            log_weight = log.(weights),
        )
    end

    metadata = (
        source = "Python Bilby",
        version = field("version"),
        outdir = field("outdir"),
        parameter_labels = field("parameter_labels"),
        information_gain = field("information_gain"),
        injection_parameters = field("injection_parameters"),
        priors = _python_priors(field("priors")),
        meta_data = field("meta_data"),
    )
    provenance = Provenance(;
        sampler = _python_text(field("sampler"), "unknown"),
        settings = _python_settings(field("sampler_kwargs")),
        label = _python_text(field("label"), ""),
        metadata,
        likelihood_ratio = use_ratio,
        likelihood_evaluations = _python_count(field("num_likelihood_evaluations")),
        sampling_time = _python_real(field("sampling_time")),
    )
    return SamplingResult(;
        posterior, weighted, evidence,
        sampled_names = sampled, fixed_names = fixed, derived_names = derived, coordinate_names = sampled,
        provenance,
    )
end

"""
    read_python_result(path) -> SamplingResult

Read a result file that Python Bilby saved as JSON (`.json`) or, once HDF5 is
loaded, as HDF5 (`.h5`, `.hdf5`). Only data is read. Pickle files are refused.

- The posterior columns named by `search_parameter_keys` become the sampled
  parameters and those named by `fixed_parameter_keys` the fixed ones. Other
  columns, such as converted parameters, become derived columns in
  alphabetical order. `log_likelihood` and `log_prior` become result columns.
- Nested samples with a `weights` column become the weighted samples. Fixed
  parameters are filled in, and derived columns are left out.
- With `use_ratio`, Python Bilby stores log likelihood ratios. The noise
  evidence is added so that the stored log likelihoods are absolute, as in
  every GWBayes.jl result, and the provenance records `likelihood_ratio`.
- Evidence values that are `NaN` or `None` become `missing`.
- The provenance holds the sampler, the label, the sampler settings, the
  number of likelihood evaluations and the sampling time in seconds. Its
  metadata holds the Bilby version, `outdir`, the parameter labels, the
  information gain, the injection parameters, the priors and `meta_data` as
  nested dictionaries. Its Julia and GWBayes versions are those of the reader.

The result can be stored with [`save_result`](@ref).
"""
function read_python_result(path::AbstractString)
    format = _python_result_format(path)
    format === Val(:hdf5) && _require_storage(format, path)
    isfile(path) || throw(ArgumentError("there is no file at $path"))
    data = read_python_document(format, path)
    data isa AbstractDict || throw(ArgumentError("$path does not hold a Python Bilby result"))
    return _python_result(data, path)
end
