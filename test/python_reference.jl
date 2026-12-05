using LinearAlgebra: Diagonal, I, Symmetric, cholesky, dot, logdet
using SHA: sha256
import TOML

const PYTHON_REFERENCE_PROFILES = (
    stable = (commit = "4d9b8b874cb944712305da7cbf62c0b844483fa3", version = "2.8.3"),
    main = (commit = "8ee582ac16e4d77edbb9cf1955c3870fb6a8623c", version = "3.1.0.dev12+g8ee582ac1"),
)
const PYTHON_REFERENCE_ROOT = joinpath(@__DIR__, "fixtures", "generated")
const PYTHON_LOCK_ROOT = joinpath(@__DIR__, "..", "validation", "python")
const GAUSSIAN_REFERENCE_FILE = "gaussian_regression.toml"

function require_reference_value(table, key, expected)
    value = get(table, key, nothing)
    valid = isequal(value, expected) && (!(expected isa Number) || typeof(value) === typeof(expected))
    valid || throw(ArgumentError("expected $key = $(repr(expected)), found $(repr(value))"))
end

function read_python_reference(directory, profile)
    origin = getproperty(PYTHON_REFERENCE_PROFILES, Symbol(profile))
    manifest_path = joinpath(directory, "manifest.toml")
    isfile(manifest_path) || throw(ArgumentError("missing required manifest $manifest_path"))
    manifest = TOML.parsefile(manifest_path)
    require_reference_value(manifest, "schema_version", 1)
    require_reference_value(manifest, "profile", profile)
    require_reference_value(manifest, "bilby_commit", origin.commit)
    require_reference_value(manifest, "bilby_version", origin.version)
    require_reference_value(manifest, "python_version", "3.12.12")
    require_reference_value(manifest, "legacy_psd_normalization", false)
    require_reference_value(manifest, "fixture", GAUSSIAN_REFERENCE_FILE)

    dependencies = get(manifest, "dependencies", nothing)
    dependencies isa AbstractDict || throw(ArgumentError("missing dependencies table in $manifest_path"))
    lock_path = joinpath(PYTHON_LOCK_ROOT, profile, "uv.lock")
    packages = TOML.parsefile(lock_path)["package"]
    for key in ("numpy", "scipy")
        versions = [package["version"] for package in packages if package["name"] == key]
        if length(versions) != 1 || !(only(versions) isa String)
            throw(ArgumentError("expected one locked $key version in $lock_path"))
        end
        require_reference_value(dependencies, key, only(versions))
    end

    digest = get(manifest, "sha256", nothing)
    if !(digest isa String && occursin(r"\A[0-9a-f]{64}\z", digest))
        throw(ArgumentError("expected a lowercase SHA-256 digest in $manifest_path"))
    end
    fixture_path = joinpath(directory, GAUSSIAN_REFERENCE_FILE)
    isfile(fixture_path) || throw(ArgumentError("missing required fixture $fixture_path"))
    bytes = read(fixture_path)
    actual_digest = bytes2hex(sha256(bytes))
    if actual_digest != digest
        throw(ArgumentError("SHA-256 mismatch for $fixture_path: expected $digest, found $actual_digest"))
    end

    fixture = TOML.parse(String(bytes))
    require_reference_value(fixture, "schema_version", 1)
    require_reference_value(fixture, "case", "gaussian_regression")
    require_reference_value(fixture, "profile", profile)
    return fixture
end

function reference_number(value, name)
    if !(value isa Real && !(value isa Bool) && isfinite(value))
        throw(ArgumentError("expected a finite number for $name"))
    end
    return Float64(value)
end

function reference_array(value, name, count = nothing)
    if !(value isa AbstractVector && !isempty(value))
        throw(ArgumentError("expected a nonempty array for $name"))
    end
    if count !== nothing && length(value) != count
        throw(ArgumentError("expected $count values for $name, found $(length(value))"))
    end
    return value
end

function reference_vector(value, name, count = nothing)
    array = reference_array(value, name, count)
    return [reference_number(entry, "$name[$index]") for (index, entry) in enumerate(array)]
end

function reference_rows(value, name, width, count = nothing)
    rows = reference_array(value, name, count)
    return [reference_vector(row, "$name[$index]", width) for (index, row) in enumerate(rows)]
end

function gaussian_reference_data(fixture)
    require_reference_value(fixture, "parameters", ["slope", "intercept"])
    require_reference_value(fixture, "observation_unit", "dimensionless")
    require_reference_value(fixture, "predictor_unit", "dimensionless")
    require_reference_value(fixture, "likelihood_normalization", "normalised_gaussian")
    require_reference_value(fixture, "prior_normalization", "normalised_gaussian")
    require_reference_value(
        fixture, "evidence_normalization", "Absolute marginal density of the observations under the prior",
    )
    construction = get(fixture, "construction", nothing)
    if !(construction isa String && !isempty(strip(construction)))
        throw(ArgumentError("expected a construction description"))
    end

    x = reference_vector(get(fixture, "x", nothing), "x")
    y = reference_vector(get(fixture, "y", nothing), "y", length(x))
    sigma = reference_number(get(fixture, "sigma", nothing), "sigma")
    prior_mean = reference_vector(get(fixture, "prior_mean", nothing), "prior_mean", 2)
    prior_std = reference_vector(get(fixture, "prior_std", nothing), "prior_std", 2)
    sigma > 0 || throw(ArgumentError("sigma must be positive"))
    all(>(0), prior_std) || throw(ArgumentError("prior_std must be positive"))

    points = reference_rows(get(fixture, "points", nothing), "points", 2)
    log_likelihood = reference_vector(get(fixture, "log_likelihood", nothing), "log_likelihood", length(points))
    log_prior = reference_vector(get(fixture, "log_prior", nothing), "log_prior", length(points))
    posterior_mean = reference_vector(get(fixture, "posterior_mean", nothing), "posterior_mean", 2)
    covariance_rows = reference_rows(get(fixture, "posterior_covariance", nothing), "posterior_covariance", 2, 2)
    posterior_covariance = permutedims(hcat(covariance_rows...))
    log_evidence = reference_number(get(fixture, "log_evidence", nothing), "log_evidence")

    return (; x, y, sigma, prior_mean, prior_std, points, log_likelihood, log_prior,
            posterior_mean, posterior_covariance, log_evidence)
end

function normal_logpdf(residual, sigma)
    return -(residual / sigma)^2 / 2 - log(sigma) - log(2π) / 2
end

function check_gaussian_reference(data)
    (; x, y, sigma, prior_mean, prior_std, points) = data
    design = hcat(x, ones(length(x)))
    atol = rtol = 1e-10
    for (index, point) in enumerate(points)
        @testset "point $index $point" begin
            log_likelihood = sum(normal_logpdf.(y - design * point, sigma))
            log_prior = sum(normal_logpdf.(point - prior_mean, prior_std))
            @test isapprox(log_likelihood, data.log_likelihood[index]; atol, rtol)
            @test isapprox(log_prior, data.log_prior[index]; atol, rtol)
        end
    end

    noise_variance = sigma^2
    prior_precision = Diagonal(inv.(prior_std .^ 2))
    precision_factor = cholesky(Symmetric(prior_precision + design' * design / noise_variance))
    centered_y = y - design * prior_mean
    linear_term = design' * centered_y / noise_variance
    posterior_shift = precision_factor \ linear_term
    posterior_mean = prior_mean + posterior_shift
    posterior_covariance = precision_factor \ Matrix{Float64}(I, length(prior_mean), length(prior_mean))

    # Complete the square and integrate the resulting density over the parameters.
    residual_at_prior_mean = dot(centered_y, centered_y) / noise_variance
    residual_adjustment = dot(linear_term, posterior_shift)
    log_normalization = length(y) * (log(2π) + log(noise_variance)) +
                        2 * sum(log, prior_std) + logdet(precision_factor)
    log_evidence = -(log_normalization + residual_at_prior_mean - residual_adjustment) / 2

    @testset "analytic posterior and evidence" begin
        for index in eachindex(posterior_mean)
            @test isapprox(posterior_mean[index], data.posterior_mean[index]; atol, rtol)
        end
        for index in CartesianIndices(posterior_covariance)
            @test isapprox(posterior_covariance[index], data.posterior_covariance[index]; atol, rtol)
        end
        @test isapprox(log_evidence, data.log_evidence; atol, rtol)
    end
end

@testset "Python Gaussian regression reference" begin
    for profile in ("stable", "main")
        @testset "$profile" begin
            fixture = read_python_reference(joinpath(PYTHON_REFERENCE_ROOT, profile), profile)
            check_gaussian_reference(gaussian_reference_data(fixture))
        end
    end

    @testset "fixture integrity failures" begin
        stable_directory = joinpath(PYTHON_REFERENCE_ROOT, "stable")
        mktempdir() do directory
            @test_throws r"missing required manifest" read_python_reference(directory, "stable")
            manifest_path = joinpath(directory, "manifest.toml")
            cp(joinpath(stable_directory, "manifest.toml"), manifest_path)
            @test_throws r"expected profile" read_python_reference(directory, "main")
            @test_throws r"missing required fixture" read_python_reference(directory, "stable")
            fixture_path = joinpath(directory, GAUSSIAN_REFERENCE_FILE)
            write(fixture_path, "")
            @test_throws r"SHA-256 mismatch" read_python_reference(directory, "stable")

            cp(joinpath(stable_directory, GAUSSIAN_REFERENCE_FILE), fixture_path; force = true)
            manifest = TOML.parsefile(manifest_path)
            manifest["dependencies"]["numpy"] = "0.0.0"
            open(manifest_path, "w") do io
                TOML.print(io, manifest)
            end
            @test_throws r"expected numpy = .*0\.0\.0" read_python_reference(directory, "stable")
        end
    end
end
