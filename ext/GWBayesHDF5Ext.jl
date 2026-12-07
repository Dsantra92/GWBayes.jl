module GWBayesHDF5Ext

using GWBayes: GWBayes, StoredData, StoredGroup
using HDF5: HDF5, attributes, create_group, h5open

# Stored documents

function GWBayes.write_document(::Val{:hdf5}, path::AbstractString, document::StoredGroup)
    h5open(file -> _write_group!(file, document), path, "w")
    return nothing
end

function _write_group!(parent, group::StoredGroup)
    _write_attributes!(parent, group.attributes)
    for (name, child) in group.children
        if child isa StoredGroup
            created = create_group(parent, name)
            try
                _write_group!(created, child)
            finally
                close(created)
            end
        else
            parent[name] = child.value
            dataset = parent[name]
            try
                _write_attributes!(dataset, child.attributes)
            finally
                close(dataset)
            end
        end
    end
    return nothing
end

function _write_attributes!(object, values)
    for (name, value) in values
        attributes(object)[name] = value
    end
    return nothing
end

function GWBayes.read_document(::Val{:hdf5}, path::AbstractString)
    return _open(file -> _read_group(file, path), path)
end

# Open a file for reading, with errors that name what is wrong with it.
function _open(read, path)
    HDF5.ishdf5(path) || throw(ArgumentError("$path is not an HDF5 file"))
    try
        return h5open(read, path, "r")
    catch error
        error isa HDF5.API.H5Error || rethrow()
        reason = first(split(sprint(showerror, error), '\n'))
        throw(ArgumentError("$path cannot be read as an HDF5 file. It may be truncated or corrupted ($reason)"))
    end
end

function _read_group(group, path)
    stored = StoredGroup(_read_attributes(group, path), Pair{String, Any}[])
    for name in keys(group)
        child = group[name]
        try
            if child isa HDF5.Group
                push!(stored.children, name => _read_group(child, path))
            elseif child isa HDF5.Dataset
                value = _stored_value(read(child), "the entry $(HDF5.name(child))", path)
                push!(stored.children, name => StoredData(value, _read_attributes(child, path)))
            else
                throw(ArgumentError("the entry $(HDF5.name(child)) of $path is neither a group nor a dataset"))
            end
        finally
            close(child)
        end
    end
    return stored
end

function _read_attributes(object, path)
    values = Pair{String, Any}[]
    for name in keys(attributes(object))
        attribute = attributes(object)[name]
        try
            push!(values, name => _stored_value(read(attribute), "the attribute $name of $(HDF5.name(object))", path))
        finally
            close(attribute)
        end
    end
    return values
end

# Python Bilby result files

function GWBayes.read_python_document(::Val{:hdf5}, path::AbstractString)
    return _open(path) do file
        if haskey(attributes(file), "format")
            format = read(attributes(file)["format"])
            throw(ArgumentError(
                "$path is a file of the format $format and not a Python Bilby result. " *
                "A result that GWBayes.jl saved is read with load_result",
            ))
        end
        _read_python_group(file)
    end
end

function _read_python_group(group)
    data = Dict{String, Any}()
    for name in keys(group)
        child = group[name]
        try
            data[name] = child isa HDF5.Group ? _read_python_group(child) : _read_python_value(child)
        finally
            close(child)
        end
    end
    return data
end

# h5py stores a boolean as an enumeration of FALSE and TRUE, which reads as an integer.
function _read_python_value(dataset)
    value = read(dataset)
    value isa Union{Integer, AbstractArray{<:Integer}} && _is_python_bool(dataset) || return value
    return value isa Integer ? value != 0 : value .!= 0
end

function _is_python_bool(dataset)
    type = HDF5.datatype(dataset)
    try
        HDF5.API.h5t_get_class(type) == HDF5.API.H5T_ENUM || return false
        members = [HDF5.API.h5t_get_member_name(type, index - 1) for index in 1:HDF5.API.h5t_get_nmembers(type)]
        return sort!(members) == ["FALSE", "TRUE"]
    finally
        close(type)
    end
end

_stored_value(value::Union{GWBayes.StoredNumber, String}, location, path) = value
_stored_value(value::Array{String}, location, path) = value
_stored_value(value::Array{<:GWBayes.StoredNumber}, location, path) = value
function _stored_value(value, location, path)
    throw(ArgumentError("$location of $path has the type $(typeof(value)), which a GWBayes document does not hold"))
end

end
