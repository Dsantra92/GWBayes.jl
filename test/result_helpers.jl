using Random: Xoshiro

# Helpers for stored documents. A storage format need not keep the order of
# attributes and entries, so the tests read documents back in reverse order.

scrambled(data::GWBayes.StoredData) = GWBayes.StoredData(data.value, reverse(data.attributes))
function scrambled(group::GWBayes.StoredGroup)
    children = Pair{String, Any}[name => scrambled(child) for (name, child) in reverse(group.children)]
    return GWBayes.StoredGroup(reverse(group.attributes), children)
end

function set_attribute!(node, name, value)
    filter!(attribute -> first(attribute) != name, node.attributes)
    value === nothing || push!(node.attributes, name => value)
    return node
end

function set_child!(group, name, child)
    filter!(entry -> first(entry) != name, group.children)
    child === nothing || push!(group.children, name => child)
    return group
end

entry(group, names...) = foldl((node, name) -> GWBayes._optional_child(node, name), names; init = group)

# Give a changed document the checksum of its contents, as a writer would.
resign!(root) = set_attribute!(root, "checksum", GWBayes._document_checksum(root))

stored_copy(result) = GWBayes._document_result(scrambled(GWBayes._result_document(result)), "memory")

same_bits(a::Vector{Float64}, b::Vector{Float64}) = reinterpret(UInt64, a) == reinterpret(UInt64, b)
same_bits(a, b) = isequal(a, b)

function same_samples(a, b)
    (a === nothing || b === nothing) && return a === b
    names = parameter_names(a)
    return names == parameter_names(b) &&
        all(name -> typeof(a.parameters[name]) == typeof(b.parameters[name]), names) &&
        all(name -> same_bits(a.parameters[name], b.parameters[name]), names) &&
        all(name -> same_bits(getfield(a, name), getfield(b, name)), GWBayes.RESERVED_NAMES)
end

function same_provenance(a, b; settings = true)
    return all(fieldnames(GWBayes.Provenance)) do field
        x, y = getfield(a, field), getfield(b, field)
        field === :initial_rng && return x == y
        field === :settings && !settings && return true
        isequal(x, y) && typeof(x) == typeof(y)
    end
end

function same_result(a, b; settings = true)
    return same_samples(a.posterior, b.posterior) && same_samples(a.weighted, b.weighted) &&
        a.evidence === b.evidence && a.sampled_names == b.sampled_names && a.fixed_names == b.fixed_names &&
        a.derived_names == b.derived_names && a.coordinate_names == b.coordinate_names &&
        same_provenance(a.provenance, b.provenance; settings)
end

# A result that uses every kind of column and field that a file stores.
function storage_result(;
        evidence = Evidence(log_evidence = -5.0, log_evidence_err = 0.1, log_noise_evidence = -8.0),
        metadata = (note = "fixture", tags = ["a", "b"], table = Dict{String, Any}("k" => 1.5), shape = (2, 3)),
        settings = (draws = 4, tolerance = 1.0e-3, method = :fast, callback = sin, nested = (depth = 1,)),
        seed = 20261401,
    )
    rows = 5
    sampled = (
        slope = [0.5, -1.25, floatmax(), -0.0, 5.0e-324],
        offsets = [[row, row + 0.5] for row in 1:rows],
        grid = [reshape(collect(1.0:6.0) .+ 10row, 2, 3) for row in 1:rows],
        count = [3, 1, 4, 1, 5],
    )
    fixed = (
        scale = fill(2.5, rows),
        template = fill(:fast, rows),
        name = fill("line", rows),
        none = fill(nothing, rows),
        anchor = [[1.0 2.0; 3.0 4.0] for _ in 1:rows],
    )
    derived = (total = sampled.slope .+ 1.0,)
    posterior = Samples(
        merge(sampled, fixed, derived);
        log_likelihood = [-1.0, -Inf, 1.0e300, -1.0e300, 0.0],
        log_prior = [-0.5, -1.5, -2.5, -3.5, -4.5],
        chain = [1, 1, 1, 2, 2],
        iteration = [11, 12, 13, 11, 12],
    )
    weighted = Samples(
        merge(sampled, fixed);
        log_likelihood = [-1.0, -Inf, 1.0e300, -1.0e300, 0.0],
        log_weight = [-0.3, -Inf, -2.0, -7.5, -1.1],
    )
    provenance = GWBayes.Provenance(;
        sampler = "test sampler", settings, label = "run 1", metadata,
        rng_type = "Random.Xoshiro", seed, initial_rng = Xoshiro(20261401),
        likelihood_ratio = true, likelihood_evaluations = 1_234, sampling_time = 0.25,
        julia_version = v"1.10.4", gwbayes_version = v"0.0.9-dev",
    )
    coordinates = ["slope", "offsets[1]", "offsets[2]", ("grid[$i,$j]" for j in 1:3 for i in 1:2)..., "count"]
    return SamplingResult(;
        posterior, weighted, evidence, provenance,
        sampled_names = keys(sampled), fixed_names = keys(fixed), derived_names = keys(derived),
        coordinate_names = coordinates, native = :chain,
    )
end
