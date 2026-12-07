# Portable result files. A result is turned into a document of groups, values
# and arrays with a schema version and a checksum, and a storage extension
# writes the document to a file format.

const RESULT_FORMAT = "gwbayes.jl/result"
const RESULT_SCHEMA_VERSION = 1

"""
    GWBayes.StoredGroup(attributes, children)

A group of a stored document. `attributes` holds small named values, and
`children` holds named groups and [`GWBayes.StoredData`](@ref) values.
"""
struct StoredGroup
    attributes::Vector{Pair{String, Any}}
    children::Vector{Pair{String, Any}}
end

StoredGroup() = StoredGroup(Pair{String, Any}[], Pair{String, Any}[])
StoredGroup(attributes::Pair...) = StoredGroup(Pair{String, Any}[attributes...], Pair{String, Any}[])

"""
    GWBayes.StoredData(value, attributes)

A value of a stored document with its attributes. The value is a number, a
string, or an array of numbers or strings.
"""
struct StoredData
    value::Any
    attributes::Vector{Pair{String, Any}}
end

StoredData(value, attributes::Pair...) = StoredData(value, Pair{String, Any}[attributes...])

# The numbers that every storage format keeps with their type.
const StoredNumber = Union{
    Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64, ComplexF32, ComplexF64,
}

_is_stored_array(value) = false
_is_stored_array(value::AbstractArray{<:AbstractString}) = true
_is_stored_array(value::AbstractArray{T}) where {T <: StoredNumber} = isconcretetype(T)

"""
    GWBayes.Opaque(type, text)

A sampler setting that a result file could only describe. `type` names the
type of the original value and `text` is how it printed.
"""
struct Opaque
    type::String
    text::String
end

Base.show(io::IO, value::Opaque) = print(io, "Opaque(", value.type, ": ", value.text, ")")

"""
    GWBayes.write_document(format, path, document::GWBayes.StoredGroup)
    GWBayes.read_document(format, path) -> GWBayes.StoredGroup

Write a stored document to a file and read it back. A storage extension
defines both for its format, such as `Val(:hdf5)`. Reading returns every value
with the type and shape that were written.
"""
function write_document end
function read_document end

# Arrays are stored in C order, so that a reader such as h5py sees the shape
# that Julia reports. Applying the function twice returns the array.
_c_order(array::AbstractArray) = ndims(array) <= 1 ? collect(array) : permutedims(array, ndims(array):-1:1)

_strings(names) = String[String(name) for name in names]

# Access with readable errors

function _attribute(node, name::String, ::Type{T}, location) where {T}
    for (key, value) in node.attributes
        key == name || continue
        value isa T && return value
        throw(ArgumentError("the attribute $name of $location has type $(typeof(value)), expected $T"))
    end
    throw(ArgumentError("$location has no attribute $name"))
end

function _optional_attribute(node, name::String, ::Type{T}, location) where {T}
    any(attribute -> first(attribute) == name, node.attributes) || return missing
    return _attribute(node, name, T, location)
end

function _optional_child(group::StoredGroup, name::String)
    for (key, child) in group.children
        key == name && return child
    end
    return nothing
end

function _child(group::StoredGroup, name::String, ::Type{T}, location) where {T}
    child = _optional_child(group, name)
    child === nothing && throw(ArgumentError("$location has no entry $name"))
    child isa T && return child
    expected, found = T === StoredGroup ? ("group", "value") : ("value", "group")
    throw(ArgumentError("the entry $name of $location is a $found, expected a $expected"))
end

function _check_key(key::String, location)
    if isempty(key) || occursin('/', key) || key in (".", "..")
        throw(ArgumentError(
            "the name $(repr(key)) in $location cannot be stored. A name is not empty and holds no slash",
        ))
    end
    return key
end

# Settings and metadata

function _unsupported(value, location, lenient)
    lenient || throw(ArgumentError(
        "$location holds a value of type $(typeof(value)), which a result file cannot store. Use numbers, " *
        "strings, symbols, nothing, missing, arrays, tuples, named tuples or dictionaries with text keys",
    ))
    text = sprint(show, value; context = :limit => true)
    return StoredData(first(text, 2_000), "kind" => "opaque", "type" => string(typeof(value)))
end

_encode_value(value::StoredNumber, location, lenient) = StoredData(value, "kind" => "value")
_encode_value(value::AbstractString, location, lenient) = StoredData(String(value), "kind" => "value")
_encode_value(value::Symbol, location, lenient) = StoredData(String(value), "kind" => "symbol")
_encode_value(::Nothing, location, lenient) = StoredData(false, "kind" => "nothing")
_encode_value(::Missing, location, lenient) = StoredData(false, "kind" => "missing")
_encode_value(value::VersionNumber, location, lenient) = StoredData(string(value), "kind" => "version")
_encode_value(value::BigInt, location, lenient) = StoredData(string(value), "kind" => "integer")
_encode_value(value::Opaque, location, lenient) = StoredData(value.text, "kind" => "opaque", "type" => value.type)
_encode_value(value, location, lenient) = _unsupported(value, location, lenient)

function _encode_value(value::AbstractArray, location, lenient)
    if _is_stored_array(value)
        stored = value isa AbstractArray{<:AbstractString} ? _c_order(String.(value)) : _c_order(value)
        return StoredData(stored, "kind" => "array")
    end
    value isa AbstractVector || return _unsupported(value, location, lenient)
    return _encode_sequence("list", value, location, lenient)
end

_encode_value(value::Tuple, location, lenient) = _encode_sequence("tuple", value, location, lenient)

function _encode_sequence(kind, values, location, lenient)
    group = StoredGroup("kind" => kind, "length" => length(values))
    for (index, value) in enumerate(values)
        push!(group.children, string(index) => _encode_value(value, "$location[$index]", lenient))
    end
    return group
end

function _encode_value(value::NamedTuple, location, lenient)
    group = StoredGroup("kind" => "namedtuple", "keys" => _strings(keys(value)))
    for (key, entry) in pairs(value)
        name = _check_key(String(key), location)
        push!(group.children, name => _encode_value(entry, "$location.$name", lenient))
    end
    return group
end

function _encode_value(value::AbstractDict, location, lenient)
    all(key -> key isa Union{AbstractString, Symbol}, keys(value)) || return _unsupported(value, location, lenient)
    names = sort!(_strings(keys(value)))
    allunique(names) || throw(ArgumentError("$location has keys that are equal as text"))
    group = StoredGroup("kind" => "dict", "keys" => names)
    entries = Dict(String(key) => entry for (key, entry) in value)
    for name in names
        _check_key(name, location)
        push!(group.children, name => _encode_value(entries[name], "$location.$name", lenient))
    end
    return group
end

function _decode_value(node::StoredData, location)
    kind = _attribute(node, "kind", String, location)
    value = node.value
    kind == "value" && return value
    kind == "array" && value isa AbstractArray && return _c_order(value)
    kind == "nothing" && return nothing
    kind == "missing" && return missing
    if value isa String
        kind == "symbol" && return Symbol(value)
        kind == "version" && return VersionNumber(value)
        kind == "integer" && tryparse(BigInt, value) !== nothing && return parse(BigInt, value)
        kind == "opaque" && return Opaque(_attribute(node, "type", String, location), value)
    end
    throw(ArgumentError("$location has the unknown kind $(repr(kind)) for a value of type $(typeof(value))"))
end

function _decode_value(node::StoredGroup, location)
    kind = _attribute(node, "kind", String, location)
    if kind == "namedtuple" || kind == "dict"
        names = _attribute(node, "keys", Vector{String}, location)
        entries = [_decode_value(_child(node, name, Union{StoredGroup, StoredData}, location), "$location.$name") for name in names]
        kind == "dict" && return Dict{String, Any}(name => entry for (name, entry) in zip(names, entries))
        return NamedTuple{Tuple(Symbol.(names))}(Tuple(entries))
    elseif kind == "tuple" || kind == "list"
        count = _attribute(node, "length", Integer, location)
        entries = Any[
            _decode_value(_child(node, string(index), Union{StoredGroup, StoredData}, location), "$location[$index]")
                for index in 1:count
        ]
        return kind == "tuple" ? Tuple(entries) : entries
    end
    throw(ArgumentError("$location has the unknown kind $(repr(kind)) for a group"))
end

# Sample tables

function _stored_column(column::AbstractVector, fixed::Bool, location)
    if fixed
        value = first(column)
        all(row -> isequal(row, value), column) ||
            throw(ArgumentError("$location belongs to a fixed parameter, but its values vary across rows"))
        return _stored_constant(value, location)
    end
    rows = isconcretetype(eltype(column)) ? column : identity.(column)
    T = eltype(rows)
    if T <: StoredNumber && isconcretetype(T)
        return StoredData(Vector{T}(rows), "layout" => "scalar")
    elseif T <: AbstractArray{<:StoredNumber} && isconcretetype(eltype(T))
        dims = size(first(rows))
        for row in rows
            size(row) == dims || throw(DimensionMismatch(
                "$location holds arrays of sizes $dims and $(size(row)); a column needs one size",
            ))
        end
        stacked = Array{eltype(T)}(undef, reverse(dims)..., length(rows))
        for (index, row) in enumerate(rows)
            selectdim(stacked, length(dims) + 1, index) .= _c_order(row)
        end
        return StoredData(stacked, "layout" => "array", "value_size" => collect(Int, dims))
    end
    throw(ArgumentError(
        "$location holds values of type $T, which a result file cannot store. " *
        "A column holds numbers of one type or arrays of numbers of one size",
    ))
end

function _stored_constant(value, location)
    value isa StoredNumber && return StoredData(value, "layout" => "constant", "value_type" => "value")
    value isa AbstractString && return StoredData(String(value), "layout" => "constant", "value_type" => "value")
    value isa Symbol && return StoredData(String(value), "layout" => "constant", "value_type" => "symbol")
    value === nothing && return StoredData(false, "layout" => "constant", "value_type" => "nothing")
    _is_stored_array(value) && !(value isa AbstractArray{<:AbstractString}) &&
        return StoredData(_c_order(value), "layout" => "constant", "value_type" => "array")
    throw(ArgumentError(
        "$location is fixed to a value of type $(typeof(value)), which a result file cannot store. " *
        "A fixed parameter holds a number, a string, a symbol, nothing or an array of numbers",
    ))
end

function _loaded_column(data::StoredData, rows::Int, location)
    layout = _attribute(data, "layout", String, location)
    value = data.value
    if layout == "scalar"
        value isa Vector{<:StoredNumber} || throw(ArgumentError("$location is not a vector of numbers"))
        length(value) == rows || throw(DimensionMismatch("$location has $(length(value)) rows, expected $rows"))
        return value
    elseif layout == "array"
        dims = Tuple(_attribute(data, "value_size", Vector{<:Integer}, location))
        value isa Array{<:StoredNumber} && size(value) == (reverse(dims)..., rows) || throw(DimensionMismatch(
            "$location should hold $rows rows of arrays of size $dims, found a stored size of $(size(value))",
        ))
        return [_c_order(row) for row in eachslice(value; dims = length(dims) + 1)]
    elseif layout == "constant"
        kind = _attribute(data, "value_type", String, location)
        kind == "value" && value isa Union{StoredNumber, String} && return fill(value, rows)
        kind == "symbol" && value isa String && return fill(Symbol(value), rows)
        kind == "nothing" && return fill(nothing, rows)
        kind == "array" && value isa Array{<:StoredNumber} && return [_c_order(value) for _ in 1:rows]
        throw(ArgumentError("$location has the unknown constant kind $(repr(kind)) for a value of type $(typeof(value))"))
    end
    throw(ArgumentError("$location has the unknown layout $(repr(layout))"))
end

function _samples_group(samples::Samples, fixed, table)
    rows = length(samples)
    rows > 0 || throw(ArgumentError("the $table samples have no rows to store"))
    names = parameter_names(samples)
    columns = StoredGroup()
    for name in names
        key = _check_key(String(name), "the $table columns")
        push!(columns.children, key => _stored_column(samples.parameters[name], name in fixed, "the $table column $name"))
    end
    group = StoredGroup("rows" => rows, "columns" => _strings(names))
    push!(group.children, "columns" => columns)
    for name in RESERVED_NAMES
        column = getfield(samples, name)
        column === nothing || push!(group.children, String(name) => StoredData(copy(column)))
    end
    return group
end

function _loaded_samples(group::StoredGroup, table)
    location = "the $table samples"
    rows = Int(_attribute(group, "rows", Integer, location))
    names = _attribute(group, "columns", Vector{String}, location)
    stored = _child(group, "columns", StoredGroup, location)
    columns = map(names) do name
        _loaded_column(_child(stored, name, StoredData, "the $table columns"), rows, "the $table column $name")
    end
    auxiliary = map(RESERVED_NAMES) do name
        child = _optional_child(group, String(name))
        child === nothing && return nothing
        child isa StoredData && child.value isa Vector{<:Real} ||
            throw(ArgumentError("the entry $name of $location is not a vector of numbers"))
        child.value
    end
    return Samples(
        NamedTuple{Tuple(Symbol.(names))}(Tuple(columns));
        NamedTuple{RESERVED_NAMES}(auxiliary)..., _renormalize = false,
    )
end

# Evidence and provenance

function _evidence_group(evidence::Evidence)
    group = StoredGroup()
    for field in fieldnames(Evidence)
        value = getfield(evidence, field)
        ismissing(value) || push!(group.attributes, String(field) => value)
    end
    return group
end

function _loaded_evidence(group::StoredGroup)
    fields = map(fieldnames(Evidence)) do field
        _optional_attribute(group, String(field), Real, "the evidence")
    end
    return Evidence(; NamedTuple{fieldnames(Evidence)}(fields)...)
end

function _provenance_group(provenance::Provenance)
    group = StoredGroup(
        "sampler" => provenance.sampler,
        "label" => provenance.label,
        "likelihood_ratio" => provenance.likelihood_ratio,
        "julia_version" => string(provenance.julia_version),
        "gwbayes_version" => string(provenance.gwbayes_version),
    )
    for field in (:rng_type, :likelihood_evaluations, :sampling_time)
        value = getfield(provenance, field)
        ismissing(value) || push!(group.attributes, String(field) => value)
    end
    seed = provenance.seed
    if !ismissing(seed)
        seed isa StoredNumber || throw(ArgumentError(
            "the seed has type $(typeof(seed)), which a result file cannot store. Use an integer of 64 bits or fewer",
        ))
        push!(group.children, "seed" => StoredData(seed))
    end
    # The state of the default generator is plain data, so the run can be repeated from the file.
    rng = provenance.initial_rng
    rng isa Xoshiro &&
        push!(group.children, "rng_state" => StoredData(UInt64[getfield(rng, field) for field in fieldnames(Xoshiro)]))
    push!(group.children, "settings" => _encode_value(provenance.settings, "settings", true))
    push!(group.children, "metadata" => _encode_value(provenance.metadata, "metadata", false))
    return group
end

function _loaded_provenance(group::StoredGroup)
    location = "the provenance"
    settings = _decode_value(_child(group, "settings", StoredGroup, location), "settings")
    metadata = _decode_value(_child(group, "metadata", StoredGroup, location), "metadata")
    settings isa NamedTuple && metadata isa NamedTuple ||
        throw(ArgumentError("the settings and metadata of $location must be named tuples"))
    seed = _optional_child(group, "seed")
    seed === nothing || seed isa StoredData && seed.value isa Integer ||
        throw(ArgumentError("the seed of $location is not an integer"))
    return Provenance(;
        sampler = _attribute(group, "sampler", String, location),
        settings,
        label = _attribute(group, "label", String, location),
        metadata,
        rng_type = _optional_attribute(group, "rng_type", String, location),
        seed = seed === nothing ? missing : seed.value,
        initial_rng = _loaded_rng(_optional_child(group, "rng_state")),
        likelihood_ratio = _attribute(group, "likelihood_ratio", Bool, location),
        likelihood_evaluations = _optional_attribute(group, "likelihood_evaluations", Integer, location),
        sampling_time = _optional_attribute(group, "sampling_time", Real, location),
        julia_version = VersionNumber(_attribute(group, "julia_version", String, location)),
        gwbayes_version = VersionNumber(_attribute(group, "gwbayes_version", String, location)),
    )
end

# A generator state that this Julia version cannot rebuild is left out.
_loaded_rng(::Nothing) = nothing
function _loaded_rng(data)
    data isa StoredData && data.value isa Vector{UInt64} && length(data.value) == fieldcount(Xoshiro) || return nothing
    return Xoshiro(data.value...)
end

# Checksum

_digest!(context, text::String) = (SHA.update!(context, _bytes([UInt64(ncodeunits(text))])); SHA.update!(context, codeunits(text)))
_bytes(array::Array) = collect(reinterpret(UInt8, vec(array)))

# The bytes are those of a little-endian machine, which every platform that Julia supports is.
function _digest_value!(context, value)
    if value isa String
        _digest!(context, "String")
        _digest!(context, value)
    elseif value isa StoredNumber
        _digest!(context, string(typeof(value)))
        SHA.update!(context, _bytes([value]))
    elseif value isa Array{String}
        _digest!(context, "String[]")
        SHA.update!(context, _bytes(collect(UInt64, size(value))))
        foreach(text -> _digest!(context, text), value)
    elseif value isa Array{<:StoredNumber}
        _digest!(context, string(eltype(value), "[]"))
        SHA.update!(context, _bytes(collect(UInt64, size(value))))
        SHA.update!(context, _bytes(value))
    else
        throw(ArgumentError("a stored document cannot hold a value of type $(typeof(value))"))
    end
    return nothing
end

function _digest_attributes!(context, attributes, skip)
    for (name, value) in sort(attributes; by = first)
        name == skip && continue
        _digest!(context, name)
        _digest_value!(context, value)
    end
    return nothing
end

function _digest_node!(context, group::StoredGroup, skip = nothing)
    _digest!(context, "group")
    _digest_attributes!(context, group.attributes, skip)
    _digest!(context, "children")
    for (name, child) in sort(group.children; by = first)
        _digest!(context, name)
        _digest_node!(context, child)
    end
    _digest!(context, "end")
    return nothing
end

function _digest_node!(context, data::StoredData, skip = nothing)
    _digest!(context, "data")
    _digest_attributes!(context, data.attributes, skip)
    _digest!(context, "value")
    _digest_value!(context, data.value)
    return nothing
end

# SHA-256 of the names, types, shapes and bytes of a document, apart from the
# checksum attribute of its root. The order of attributes and children in the
# file does not enter.
function _document_checksum(root::StoredGroup)
    context = SHA.SHA256_CTX()
    _digest_node!(context, root, "checksum")
    return "sha256:" * bytes2hex(SHA.digest!(context))
end

# Results

function _result_document(result::SamplingResult)
    root = StoredGroup("format" => RESULT_FORMAT, "schema_version" => RESULT_SCHEMA_VERSION)
    parameters = StoredGroup(
        "names" => _strings(parameter_names(result)),
        "sampled" => _strings(result.sampled_names),
        "fixed" => _strings(result.fixed_names),
        "derived" => _strings(result.derived_names),
        "coordinates" => copy(result.coordinate_names),
    )
    push!(root.children, "parameters" => parameters)
    push!(root.children, "posterior" => _samples_group(result.posterior, result.fixed_names, "posterior"))
    result.weighted === nothing ||
        push!(root.children, "weighted" => _samples_group(result.weighted, result.fixed_names, "weighted"))
    push!(root.children, "evidence" => _evidence_group(result.evidence))
    push!(root.children, "provenance" => _provenance_group(result.provenance))
    push!(root.attributes, "checksum" => _document_checksum(root))
    return root
end

function _check_document(root::StoredGroup, format::String, version::Int, source)
    found = _optional_attribute(root, "format", String, source)
    isequal(found, format) || throw(ArgumentError(
        "$source is not a file of the format $format" * (
            !ismissing(found) ? ", but of $found" :
                format == RESULT_FORMAT ? ". A result that Python Bilby saved is read with read_python_result" : ""
        ),
    ))
    stored = _attribute(root, "schema_version", Integer, source)
    1 <= stored <= version || throw(ArgumentError(
        "$source has schema version $stored, and this version of GWBayes reads versions 1 to $version",
    ))
    _attribute(root, "checksum", String, source) == _document_checksum(root) || throw(ArgumentError(
        "the contents of $source do not match its checksum. The file is corrupted or was changed after it was written",
    ))
    return Int(stored)
end

function _document_result(root::StoredGroup, source)
    _check_document(root, RESULT_FORMAT, RESULT_SCHEMA_VERSION, source)
    parameters = _child(root, "parameters", StoredGroup, source)
    names(field) = _attribute(parameters, field, Vector{String}, "the parameters")
    posterior = _loaded_samples(_child(root, "posterior", StoredGroup, source), "posterior")
    weighted = _optional_child(root, "weighted")
    weighted isa Union{Nothing, StoredGroup} || throw(ArgumentError("the weighted samples of $source are not a group"))
    _strings(parameter_names(posterior)) == names("names") ||
        throw(ArgumentError("the posterior columns of $source differ from its parameter names"))
    return SamplingResult(;
        posterior,
        weighted = weighted === nothing ? nothing : _loaded_samples(weighted, "weighted"),
        evidence = _loaded_evidence(_child(root, "evidence", StoredGroup, source)),
        sampled_names = names("sampled"),
        fixed_names = names("fixed"),
        derived_names = names("derived"),
        coordinate_names = names("coordinates"),
        provenance = _loaded_provenance(_child(root, "provenance", StoredGroup, source)),
    )
end

# Files

function _storage_format(path::AbstractString, kind = "result")
    extension = lowercase(splitext(path)[2])
    extension in (".h5", ".hdf5") && return Val(:hdf5)
    throw(ArgumentError("cannot tell the format of $path from its name. A $kind file ends in .h5 or .hdf5"))
end

function _require_storage(::Val{:hdf5}, path)
    Base.get_extension(@__MODULE__, :GWBayesHDF5Ext) === nothing && throw(ArgumentError(
        "reading and writing $path needs the HDF5 package. Load it with `using HDF5`",
    ))
    return nothing
end

# Write to a temporary file in the same directory and move it into place, so
# that the path holds either the old file or the complete new one.
function _write_atomically(write, path::AbstractString)
    target = abspath(path)
    temporary = joinpath(dirname(target), string(".", basename(target), ".", getpid(), ".", time_ns(), ".tmp"))
    try
        write(temporary)
        Base.Filesystem.rename(temporary, target)
    finally
        rm(temporary; force = true)
    end
    return path
end

function _check_target(path, overwrite)
    isdir(path) && throw(ArgumentError("$path is a directory"))
    !overwrite && ispath(path) &&
        throw(ArgumentError("$path already exists. Pass overwrite = true to replace it"))
    isdir(dirname(abspath(path))) || throw(ArgumentError("the directory of $path does not exist"))
    return nothing
end

"""
    save_result(path, result::SamplingResult; overwrite = false) -> path

Write a result to a file whose name ends in `.h5` or `.hdf5`, once HDF5 is
loaded. The file holds the posterior and weighted samples, the evidence, the
parameter roles and the provenance, under schema version
$RESULT_SCHEMA_VERSION with a checksum of its contents.

The native object of the backend is not stored. Sampler settings that are not
plain data are stored as a description and load as [`GWBayes.Opaque`](@ref).
Metadata must be plain data: numbers, strings, symbols, arrays, tuples, named
tuples and dictionaries with text keys. The state of a `Random.Xoshiro`
generator is stored, so that the run can be repeated.

The file is written under a temporary name and moved into place, so an
interrupted write leaves an existing file as it was.
"""
function save_result(path::AbstractString, result::SamplingResult; overwrite::Bool = false)
    format = _storage_format(path)
    _require_storage(format, path)
    _check_target(path, overwrite)
    document = _result_document(result)
    return _write_atomically(temporary -> write_document(format, temporary, document), path)
end

"""
    load_result(path) -> SamplingResult

Read a result that [`save_result`](@ref) wrote. The checksum of the contents
is verified. `native` is `nothing`, and the provenance keeps the versions of
Julia and GWBayes that produced the result.
"""
function load_result(path::AbstractString)
    format = _storage_format(path)
    _require_storage(format, path)
    isfile(path) || throw(ArgumentError("there is no file at $path"))
    return _document_result(read_document(format, path), path)
end
