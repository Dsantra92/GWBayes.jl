# A reader for the JSON that Python writes. It keeps integers apart from
# floats and accepts the literals NaN, Infinity and -Infinity, which Python
# Bilby result files contain and standard JSON does not.

mutable struct JSONReader
    const bytes::Base.CodeUnits{UInt8, String}
    const source::String
    position::Int
end

function _json_error(reader::JSONReader, message)
    throw(ArgumentError("invalid JSON in $(reader.source) at byte $(reader.position): $message"))
end

"""
    GWBayes.parse_json(text; source = "the text")

Parse JSON into dictionaries with text keys, vectors, strings, `Int64` or
`BigInt` integers, `Float64` numbers, `Bool` and `nothing`. The literals
`NaN`, `Infinity` and `-Infinity` are accepted. `source` names the text in
error messages.
"""
function parse_json(text::AbstractString; source = "the text")
    reader = JSONReader(codeunits(String(text)), String(source), 1)
    value = _json_value(reader, 0)
    _skip_space(reader)
    reader.position > length(reader.bytes) || _json_error(reader, "unexpected text after the value")
    return value
end

@inline _peek(reader::JSONReader) = reader.position <= length(reader.bytes) ? reader.bytes[reader.position] : 0x00

function _skip_space(reader::JSONReader)
    while _peek(reader) in (UInt8(' '), UInt8('\t'), UInt8('\n'), UInt8('\r'))
        reader.position += 1
    end
    return nothing
end

function _expect(reader::JSONReader, literal::String, value)
    stop = reader.position + ncodeunits(literal) - 1
    stop <= length(reader.bytes) && view(reader.bytes, reader.position:stop) == codeunits(literal) ||
        _json_error(reader, "expected $literal")
    reader.position = stop + 1
    return value
end

# Nesting deeper than this is not data that Bilby writes.
const JSON_DEPTH = 512

function _json_value(reader::JSONReader, depth::Int)
    depth <= JSON_DEPTH || _json_error(reader, "nesting deeper than $JSON_DEPTH levels")
    _skip_space(reader)
    reader.position <= length(reader.bytes) || _json_error(reader, "the text ends where a value is expected")
    byte = _peek(reader)
    byte == UInt8('{') && return _json_object(reader, depth)
    byte == UInt8('[') && return _json_array(reader, depth)
    byte == UInt8('"') && return _json_string(reader)
    byte == UInt8('t') && return _expect(reader, "true", true)
    byte == UInt8('f') && return _expect(reader, "false", false)
    byte == UInt8('n') && return _expect(reader, "null", nothing)
    byte == UInt8('N') && return _expect(reader, "NaN", NaN)
    byte == UInt8('I') && return _expect(reader, "Infinity", Inf)
    if byte == UInt8('-') && reader.position < length(reader.bytes) && reader.bytes[reader.position + 1] == UInt8('I')
        return _expect(reader, "-Infinity", -Inf)
    end
    (byte == UInt8('-') || UInt8('0') <= byte <= UInt8('9')) && return _json_number(reader)
    _json_error(reader, "unexpected character $(repr(Char(byte)))")
end

function _json_object(reader::JSONReader, depth::Int)
    object = Dict{String, Any}()
    reader.position += 1
    _skip_space(reader)
    if _peek(reader) == UInt8('}')
        reader.position += 1
        return object
    end
    while true
        _skip_space(reader)
        _peek(reader) == UInt8('"') || _json_error(reader, "expected a key in quotes")
        key = _json_string(reader)
        _skip_space(reader)
        _peek(reader) == UInt8(':') || _json_error(reader, "expected a colon after the key $(repr(key))")
        reader.position += 1
        object[key] = _json_value(reader, depth + 1)
        _skip_space(reader)
        byte = _peek(reader)
        reader.position += 1
        byte == UInt8('}') && return object
        byte == UInt8(',') || (reader.position -= 1; _json_error(reader, "expected a comma or the end of the object"))
    end
end

function _json_array(reader::JSONReader, depth::Int)
    array = Any[]
    reader.position += 1
    _skip_space(reader)
    if _peek(reader) == UInt8(']')
        reader.position += 1
        return array
    end
    while true
        push!(array, _json_value(reader, depth + 1))
        _skip_space(reader)
        byte = _peek(reader)
        reader.position += 1
        byte == UInt8(']') && return array
        byte == UInt8(',') || (reader.position -= 1; _json_error(reader, "expected a comma or the end of the array"))
    end
end

function _json_number(reader::JSONReader)
    start = reader.position
    integer = true
    while true
        byte = _peek(reader)
        if byte in (UInt8('.'), UInt8('e'), UInt8('E'))
            integer = false
        elseif !(UInt8('0') <= byte <= UInt8('9') || byte == UInt8('-') || byte == UInt8('+'))
            break
        end
        reader.position += 1
    end
    token = String(reader.bytes[start:(reader.position - 1)])
    number = integer ? something(tryparse(Int64, token), tryparse(BigInt, token), Some(nothing)) :
        tryparse(Float64, token)
    if number === nothing
        reader.position = start
        _json_error(reader, "invalid number $(repr(token))")
    end
    return number
end

function _json_hex(reader::JSONReader)
    stop = reader.position + 3
    code = stop <= length(reader.bytes) ? tryparse(UInt16, String(reader.bytes[reader.position:stop]); base = 16) : nothing
    code === nothing && _json_error(reader, "expected four hexadecimal digits")
    reader.position = stop + 1
    return code
end

function _json_string(reader::JSONReader)
    reader.position += 1
    start = reader.position
    # Most strings hold no escape and are copied in one piece.
    while true
        reader.position <= length(reader.bytes) || _json_error(reader, "the text ends inside a string")
        byte = reader.bytes[reader.position]
        byte == UInt8('"') && break
        byte == UInt8('\\') && return _json_escaped_string(reader, start)
        byte < 0x20 && _json_error(reader, "a control character inside a string")
        reader.position += 1
    end
    text = String(reader.bytes[start:(reader.position - 1)])
    reader.position += 1
    isvalid(text) || (reader.position = start; _json_error(reader, "a string that is not valid UTF-8"))
    return text
end

function _json_escaped_string(reader::JSONReader, start::Int)
    buffer = IOBuffer()
    write(buffer, view(reader.bytes, start:(reader.position - 1)))
    while true
        reader.position <= length(reader.bytes) || _json_error(reader, "the text ends inside a string")
        byte = reader.bytes[reader.position]
        reader.position += 1
        if byte == UInt8('"')
            text = String(take!(buffer))
            isvalid(text) || (reader.position = start; _json_error(reader, "a string that is not valid UTF-8"))
            return text
        elseif byte == UInt8('\\')
            escape = _peek(reader)
            reader.position += 1
            if escape == UInt8('u')
                code = UInt32(_json_hex(reader))
                if 0xd800 <= code <= 0xdbff
                    # A high surrogate is followed by an escaped low surrogate.
                    _peek(reader) == UInt8('\\') && reader.position < length(reader.bytes) &&
                        reader.bytes[reader.position + 1] == UInt8('u') ||
                        _json_error(reader, "half of a surrogate pair")
                    reader.position += 2
                    low = UInt32(_json_hex(reader))
                    0xdc00 <= low <= 0xdfff || _json_error(reader, "half of a surrogate pair")
                    code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00)
                elseif 0xdc00 <= code <= 0xdfff
                    _json_error(reader, "half of a surrogate pair")
                end
                print(buffer, Char(code))
            else
                index = findfirst(==(escape), codeunits("\"\\/bfnrt"))
                index === nothing && (reader.position -= 1; _json_error(reader, "unknown escape in a string"))
                write(buffer, codeunits("\"\\/\b\f\n\r\t")[index])
            end
        elseif byte < 0x20
            reader.position -= 1
            _json_error(reader, "a control character inside a string")
        else
            write(buffer, byte)
        end
    end
end
