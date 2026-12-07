using LinearAlgebra: Diagonal, I, Symmetric, cholesky, dot, logdet
using SHA: sha256
import TOML

const REFERENCE_SCHEMA_VERSION = 2
const CORE_REFERENCE_CASES = (
    "gaussian_regression",
    "sampled_noise_regression",
    "scalar_and_correlated_gaussian_prior",
    "dirichlet_prior",
    "nested_conditional_prior",
    "half_box_constraint",
    "gaussian_mixture",
    "synthetic_gw_psd",
)
# A result that Python Bilby saved as JSON and HDF5, with values to check a reader against.
const RESULT_REFERENCE_CASE = "dynesty_regression_result"
const RESULT_REFERENCE_CASES = (CORE_REFERENCE_CASES..., RESULT_REFERENCE_CASE)
const PYTHON_REFERENCE_PROFILES = (
    stable = (
        lock_dir = "stable",
        commit = "4d9b8b874cb944712305da7cbf62c0b844483fa3",
        version = "2.8.3",
        legacy_psd_normalization = false,
        cases = RESULT_REFERENCE_CASES,
    ),
    main = (
        lock_dir = "main",
        commit = "8ee582ac16e4d77edbb9cf1955c3870fb6a8623c",
        version = "3.1.0.dev12+g8ee582ac1",
        legacy_psd_normalization = false,
        cases = RESULT_REFERENCE_CASES,
    ),
    stable_legacy_psd = (
        lock_dir = "stable",
        commit = "4d9b8b874cb944712305da7cbf62c0b844483fa3",
        version = "2.8.3",
        legacy_psd_normalization = true,
        cases = ("synthetic_gw_psd",),
    ),
)
const PYTHON_REFERENCE_ROOT = joinpath(@__DIR__, "fixtures", "generated")
const PYTHON_LOCK_ROOT = joinpath(@__DIR__, "..", "validation", "python")

function require_reference_value(table, key, expected)
    value = get(table, key, nothing)
    valid = isequal(value, expected) && (!(expected isa Number) || typeof(value) === typeof(expected))
    valid || throw(ArgumentError("expected $key = $(repr(expected)), found $(repr(value))"))
end

function read_python_reference_profile(directory, profile)
    origin = getproperty(PYTHON_REFERENCE_PROFILES, Symbol(profile))
    manifest_path = joinpath(directory, "manifest.toml")
    isfile(manifest_path) || throw(ArgumentError("missing required manifest $manifest_path"))
    manifest = TOML.parsefile(manifest_path)
    require_reference_value(manifest, "schema_version", REFERENCE_SCHEMA_VERSION)
    require_reference_value(manifest, "profile", profile)
    require_reference_value(manifest, "bilby_commit", origin.commit)
    require_reference_value(manifest, "bilby_version", origin.version)
    require_reference_value(manifest, "python_version", "3.12.12")
    require_reference_value(manifest, "legacy_psd_normalization", origin.legacy_psd_normalization)

    dependencies = get(manifest, "dependencies", nothing)
    dependencies isa AbstractDict || throw(ArgumentError("missing dependencies table in $manifest_path"))
    lock_path = joinpath(PYTHON_LOCK_ROOT, origin.lock_dir, "uv.lock")
    packages = TOML.parsefile(lock_path)["package"]
    for key in ("numpy", "scipy")
        versions = [package["version"] for package in packages if package["name"] == key]
        if length(versions) != 1 || !(only(versions) isa String)
            throw(ArgumentError("expected one locked $key version in $lock_path"))
        end
        require_reference_value(dependencies, key, only(versions))
    end

    fixtures_table = get(manifest, "fixtures", nothing)
    fixtures_table isa AbstractDict || throw(ArgumentError("missing fixtures table in $manifest_path"))
    expected_cases = Set(origin.cases)
    actual_cases = Set(keys(fixtures_table))
    if actual_cases != expected_cases
        throw(ArgumentError("manifest fixture cases $(sort!(collect(actual_cases))) do not match expected $(sort!(collect(expected_cases)))"))
    end

    loaded = Dict{String, Dict{String, Any}}()
    for case in origin.cases
        entry = fixtures_table[case]
        entry isa AbstractDict || throw(ArgumentError("manifest fixtures.$case must be a table"))
        expected_file = "$case.toml"
        require_reference_value(entry, "file", expected_file)
        digest = get(entry, "sha256", nothing)
        if !(digest isa String && occursin(r"\A[0-9a-f]{64}\z", digest))
            throw(ArgumentError("expected a lowercase SHA-256 digest for $case in $manifest_path"))
        end
        fixture_path = joinpath(directory, expected_file)
        isfile(fixture_path) || throw(ArgumentError("missing required fixture $fixture_path"))
        bytes = read(fixture_path)
        actual_digest = bytes2hex(sha256(bytes))
        if actual_digest != digest
            throw(ArgumentError("SHA-256 mismatch for $fixture_path: expected $digest, found $actual_digest"))
        end
        fixture = TOML.parse(String(bytes))
        require_reference_value(fixture, "schema_version", REFERENCE_SCHEMA_VERSION)
        require_reference_value(fixture, "case", case)
        require_reference_value(fixture, "profile", profile)
        check_reference_attachments(directory, fixture, expected_file)
        loaded[case] = fixture
    end
    return loaded
end

# The files that accompany a fixture are listed with their checksums in its `files` table.
function check_reference_attachments(directory, fixture, fixture_file)
    for (kind, attachment) in get(fixture, "files", Dict{String, Any}())
        file = attachment isa AbstractDict ? get(attachment, "file", nothing) : nothing
        digest = attachment isa AbstractDict ? get(attachment, "sha256", nothing) : nothing
        if !(file isa String && basename(file) == file && digest isa String && occursin(r"\A[0-9a-f]{64}\z", digest))
            throw(ArgumentError("expected a file name and a lowercase SHA-256 digest for the $kind file of $fixture_file"))
        end
        path = joinpath(directory, file)
        isfile(path) || throw(ArgumentError("missing required $kind file $path of $fixture_file"))
        actual_digest = bytes2hex(sha256(read(path)))
        if actual_digest != digest
            throw(ArgumentError("SHA-256 mismatch for $path: expected $digest, found $actual_digest"))
        end
    end
    return nothing
end

reference_attachment(directory, fixture, kind) = joinpath(directory, fixture["files"][kind]["file"])

function reference_number(value, name; allow_inf = false)
    if !(value isa Real && !(value isa Bool) && !isnan(value))
        throw(ArgumentError("expected a non-NaN number for $name"))
    end
    if !allow_inf && !isfinite(value)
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

function reference_vector(value, name, count = nothing; allow_inf = false)
    array = reference_array(value, name, count)
    return [reference_number(entry, "$name[$index]"; allow_inf) for (index, entry) in enumerate(array)]
end

function reference_bool_vector(value, name, count = nothing)
    array = reference_array(value, name, count)
    for (index, entry) in enumerate(array)
        entry isa Bool || throw(ArgumentError("expected a Bool for $name[$index]"))
    end
    return Bool[entry for entry in array]
end

function reference_rows(value, name, width, count = nothing; allow_inf = false)
    rows = reference_array(value, name, count)
    return [reference_vector(row, "$name[$index]", width; allow_inf) for (index, row) in enumerate(rows)]
end

# Pure stdlib Float64 error function without alternating-sign cancellation:
# erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{k=0}^\infty (2^k x^(2k+1)) / (2k+1)!!
function stdlib_erf(x::Float64)
    ax = abs(x)
    ax == 0.0 && return 0.0
    ax >= 6.0 && return copysign(1.0, x)
    term = ax
    total = term
    two_x2 = 2.0 * ax * ax
    for k in 1:150
        term *= two_x2 / (2k + 1)
        total += term
        term <= eps(total) && break
    end
    val = (2.0 / sqrt(pi)) * exp(-ax * ax) * total
    return copysign(min(val, 1.0), x)
end

function stdlib_erfinv(y::Float64)
    y == 0.0 && return 0.0
    abs(y) < 1.0 || throw(DomainError(y, "erfinv requires |y| < 1"))
    # Winitzki initial guess followed by Newton-Raphson refinement to Float64 precision.
    a = 0.147
    ln1my2 = log(1.0 - y * y)
    t = 2.0 / (pi * a) + ln1my2 / 2.0
    x = copysign(sqrt(sqrt(t * t - ln1my2 / a) - t), y)
    scale = 2.0 / sqrt(pi)
    for _ in 1:12
        err = stdlib_erf(x) - y
        dx = err / (scale * exp(-x * x))
        x -= dx
        abs(dx) <= 4 * eps(max(abs(x), 1.0)) && break
    end
    return x
end

normal_cdf(z::Float64) = 0.5 * (1.0 + stdlib_erf(z / sqrt(2.0)))
normal_invcdf(u::Float64) = sqrt(2.0) * stdlib_erfinv(2.0 * u - 1.0)
normal_logpdf(residual, sigma) = -(residual / sigma)^2 / 2 - log(sigma) - log(2π) / 2

function test_logpdf_match(actual, expected; atol = 1e-10, rtol = 1e-10)
    if isinf(expected)
        @test isinf(actual) && sign(actual) == sign(expected)
    else
        @test isapprox(actual, expected; atol, rtol)
    end
end

function check_gaussian_regression(fixture)
    require_reference_value(fixture, "parameters", ["slope", "intercept"])
    require_reference_value(fixture, "observation_unit", "dimensionless")
    require_reference_value(fixture, "predictor_unit", "dimensionless")
    require_reference_value(fixture, "likelihood_normalization", "normalised_gaussian")
    require_reference_value(fixture, "prior_normalization", "normalised_gaussian")
    require_reference_value(
        fixture, "evidence_normalization", "Absolute marginal density of the observations under the prior",
    )

    x = reference_vector(get(fixture, "x", nothing), "x")
    y = reference_vector(get(fixture, "y", nothing), "y", length(x))
    sigma = reference_number(get(fixture, "sigma", nothing), "sigma")
    prior_mean = reference_vector(get(fixture, "prior_mean", nothing), "prior_mean", 2)
    prior_std = reference_vector(get(fixture, "prior_std", nothing), "prior_std", 2)
    points = reference_rows(get(fixture, "points", nothing), "points", 2)
    ref_ll = reference_vector(get(fixture, "log_likelihood", nothing), "log_likelihood", length(points))
    ref_lp = reference_vector(get(fixture, "log_prior", nothing), "log_prior", length(points))
    ref_mean = reference_vector(get(fixture, "posterior_mean", nothing), "posterior_mean", 2)
    cov_rows = reference_rows(get(fixture, "posterior_covariance", nothing), "posterior_covariance", 2, 2)
    ref_cov = permutedims(hcat(cov_rows...))
    ref_logz = reference_number(get(fixture, "log_evidence", nothing), "log_evidence")

    design = hcat(x, ones(length(x)))
    atol = rtol = 1e-10
    for (index, point) in enumerate(points)
        ll = sum(normal_logpdf.(y - design * point, sigma))
        lp = sum(normal_logpdf.(point - prior_mean, prior_std))
        @test isapprox(ll, ref_ll[index]; atol, rtol)
        @test isapprox(lp, ref_lp[index]; atol, rtol)
    end

    noise_variance = sigma^2
    prior_precision = Diagonal(inv.(prior_std .^ 2))
    precision_factor = cholesky(Symmetric(prior_precision + design' * design / noise_variance))
    centered_y = y - design * prior_mean
    linear_term = design' * centered_y / noise_variance
    posterior_shift = precision_factor \ linear_term
    posterior_mean = prior_mean + posterior_shift
    posterior_covariance = precision_factor \ Matrix{Float64}(I, 2, 2)

    residual_at_prior_mean = dot(centered_y, centered_y) / noise_variance
    residual_adjustment = dot(linear_term, posterior_shift)
    log_normalization = length(y) * (log(2π) + log(noise_variance)) +
                        2 * sum(log, prior_std) + logdet(precision_factor)
    log_evidence = -(log_normalization + residual_at_prior_mean - residual_adjustment) / 2

    @test isapprox(posterior_mean, ref_mean; atol, rtol)
    @test isapprox(posterior_covariance, ref_cov; atol, rtol)
    @test isapprox(log_evidence, ref_logz; atol, rtol)
end

function check_sampled_noise_regression(fixture)
    require_reference_value(fixture, "parameters", ["slope", "intercept", "sigma"])
    x = reference_vector(fixture["x"], "x")
    y = reference_vector(fixture["y"], "y", length(x))
    prior_mean = reference_vector(fixture["prior_mean"], "prior_mean", 2)
    prior_std = reference_vector(fixture["prior_std"], "prior_std", 2)
    sigma_lo, sigma_hi = reference_vector(fixture["sigma_bounds"], "sigma_bounds", 2)
    points = reference_rows(fixture["points"], "points", 3)
    ref_ll = reference_vector(fixture["log_likelihood"], "log_likelihood", length(points))
    ref_lp = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)

    design = hcat(x, ones(length(x)))
    for (index, point) in enumerate(points)
        slope, intercept, sigma = point
        ll = sum(normal_logpdf.(y - design * [slope, intercept], sigma))
        lp_sigma = (sigma_lo <= sigma <= sigma_hi) ? -log(sigma_hi - sigma_lo) : -Inf
        lp = normal_logpdf(slope - prior_mean[1], prior_std[1]) +
             normal_logpdf(intercept - prior_mean[2], prior_std[2]) + lp_sigma
        @test isapprox(ll, ref_ll[index]; atol = 1e-10, rtol = 1e-10)
        test_logpdf_match(lp, ref_lp[index])
    end
end

function check_scalar_and_correlated_gaussian_prior(fixture)
    mu = reference_number(fixture["scalar_mu"], "scalar_mu")
    sigma = reference_number(fixture["scalar_sigma"], "scalar_sigma")
    lo, hi = reference_vector(fixture["scalar_bounds"], "scalar_bounds", 2)
    s_pts = reference_vector(fixture["scalar_points"], "scalar_points")
    ref_s_lp = reference_vector(fixture["scalar_log_prior"], "scalar_log_prior", length(s_pts); allow_inf = true)
    s_cube = reference_vector(fixture["scalar_cube_points"], "scalar_cube_points")
    ref_s_rescaled = reference_vector(fixture["scalar_rescaled"], "scalar_rescaled", length(s_cube))

    cdf_lo = normal_cdf((lo - mu) / sigma)
    cdf_hi = normal_cdf((hi - mu) / sigma)
    trunc_mass = cdf_hi - cdf_lo
    for (val, expected) in zip(s_pts, ref_s_lp)
        actual = (lo <= val <= hi) ? normal_logpdf(val - mu, sigma) - log(trunc_mass) : -Inf
        test_logpdf_match(actual, expected)
    end
    for (u, expected) in zip(s_cube, ref_s_rescaled)
        actual = if u == 0.0
            lo
        elseif u == 1.0
            hi
        else
            mu + sigma * normal_invcdf(cdf_lo + u * trunc_mass)
        end
        @test isapprox(actual, expected; atol = 1e-10, rtol = 1e-10)
    end

    mv_mean = reference_vector(fixture["mv_mean"], "mv_mean", 2)
    mv_cov_rows = reference_rows(fixture["mv_covariance"], "mv_covariance", 2, 2)
    mv_cov = permutedims(hcat(mv_cov_rows...))
    mv_pts = reference_rows(fixture["mv_points"], "mv_points", 2)
    ref_mv_lp = reference_vector(fixture["mv_log_prior"], "mv_log_prior", length(mv_pts))
    mv_cube = reference_rows(fixture["mv_cube_points"], "mv_cube_points", 2)
    ref_mv_rescaled = reference_rows(fixture["mv_rescaled"], "mv_rescaled", 2, length(mv_cube))

    cov_chol = cholesky(Symmetric(mv_cov))
    for (pt, expected) in zip(mv_pts, ref_mv_lp)
        diff = pt - mv_mean
        quad = dot(diff, cov_chol \ diff)
        actual = -0.5 * (2 * log(2π) + logdet(cov_chol) + quad)
        @test isapprox(actual, expected; atol = 1e-10, rtol = 1e-10)
    end
    # Verify cube transport invariants: center u=[0.5,0.5] maps to mean, and
    # Mahalanobis distance equals ||Phi^{-1}(u)||^2 regardless of square-root basis.
    for (u, rescaled) in zip(mv_cube, ref_mv_rescaled)
        z = normal_invcdf.(u)
        diff = rescaled - mv_mean
        @test isapprox(dot(diff, cov_chol \ diff), dot(z, z); atol = 1e-10, rtol = 1e-10)
        if all(==(0.5), u)
            @test isapprox(rescaled, mv_mean; atol = 1e-10, rtol = 1e-10)
        end
    end
end

function check_dirichlet_prior(fixture)
    require_reference_value(fixture, "n_dim", 3)
    require_reference_value(fixture, "parameters", ["w0", "w1"])
    points = reference_rows(fixture["points"], "points", 2)
    ref_lp = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)
    cube = reference_rows(fixture["cube_points"], "cube_points", 2)
    ref_rescaled = reference_rows(fixture["rescaled"], "rescaled", 2, length(cube))

    # Symmetric Dirichlet(1, 1, 1) has density Gamma(3) = 2 on the open 2-simplex
    for ((w0, w1), expected) in zip(points, ref_lp)
        in_simplex = (0.0 <= w0 <= 1.0) && (0.0 <= w1 <= 1.0) && (w0 + w1 <= 1.0)
        # Note: Bilby DirichletElement has density 2 inside and on valid edges (w0 >= 0, w1 >= 0, w0+w1 <= 1)
        actual = in_simplex ? log(2.0) : -Inf
        test_logpdf_match(actual, expected)
    end

    # Stick-breaking transport for Dirichlet(1, 1, 1):
    # w0 = 1 - (1 - u0)^(1/2), w1 = (1 - w0) * u1
    for ((u0, u1), expected) in zip(cube, ref_rescaled)
        w0 = 1.0 - sqrt(1.0 - u0)
        w1 = (1.0 - w0) * u1
        @test isapprox([w0, w1], expected; atol = 1e-10, rtol = 1e-10)
    end
end

function check_nested_conditional_prior(fixture)
    require_reference_value(fixture, "parameters", ["x", "y"])
    points = reference_rows(fixture["points"], "points", 2)
    ref_lp = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)
    cube = reference_rows(fixture["cube_points"], "cube_points", 2)
    ref_rescaled = reference_rows(fixture["rescaled"], "rescaled", 2, length(cube))

    for ((x, y), expected) in zip(points, ref_lp)
        valid = (0.0 <= x <= 1.0) && (0.0 <= y <= x) && (x > 0.0)
        actual = valid ? -log(x) : -Inf
        test_logpdf_match(actual, expected)
    end
    for ((ux, uy), expected) in zip(cube, ref_rescaled)
        @test isapprox([ux, ux * uy], expected; atol = 1e-10, rtol = 1e-10)
    end
    @test isapprox(fixture["analytic_evidence_L_equals_x"], 0.5; atol = 1e-12)
    @test isapprox(fixture["uniform_triangle_evidence_L_equals_x"], 2.0 / 3.0; atol = 1e-11)
    @test isapprox(fixture["uniform_triangle_posterior_mean_L_equals_x"], [0.75, 0.375]; atol = 1e-12)
end

function check_half_box_constraint(fixture)
    require_reference_value(fixture, "parameters", ["x", "y"])
    lo, hi = reference_vector(fixture["x_constraint_bounds"], "x_constraint_bounds", 2)
    points = reference_rows(fixture["points"], "points", 2)
    ref_norm = reference_vector(fixture["log_prior_normalized"], "log_prior_normalized", length(points); allow_inf = true)
    ref_unnorm = reference_vector(fixture["log_prior_unnormalized"], "log_prior_unnormalized", length(points); allow_inf = true)

    # Bilby Constraint uses strict inequality (lo < x < hi) inside [0, 1]^2
    for (idx, (x, y)) in enumerate(points)
        inside = (lo < x < hi) && (0.0 <= y <= 1.0)
        test_logpdf_match(inside ? log(2.0) : -Inf, ref_norm[idx])
        test_logpdf_match(inside ? 0.0 : -Inf, ref_unnorm[idx])
    end
    @test isapprox(fixture["analytic_unit_likelihood_evidence_normalized"], 1.0; atol = 1e-12)
    @test isapprox(fixture["analytic_unit_likelihood_evidence_masked"], 0.5; atol = 1e-12)
    @test isapprox(fixture["analytic_linear_2x_evidence_normalized"], 0.5; atol = 1e-12)
    @test isapprox(fixture["analytic_linear_2x_evidence_masked"], 0.25; atol = 1e-12)
end

function check_gaussian_mixture(fixture)
    require_reference_value(fixture, "parameters", ["x", "y"])
    lo, hi = reference_vector(fixture["bounds"], "bounds", 2)
    weights = reference_vector(fixture["weights"], "weights", 2)
    means = reference_rows(fixture["means"], "means", 2, 2)
    stds = reference_vector(fixture["stds"], "stds", 2)
    points = reference_rows(fixture["points"], "points", 2)
    ref_ll = reference_vector(fixture["log_likelihood"], "log_likelihood", length(points))
    ref_lp = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)
    ref_logz = reference_number(fixture["log_evidence"], "log_evidence")

    box_area = (hi - lo)^2
    for (idx, (xv, yv)) in enumerate(points)
        terms = [
            log(weights[k]) - ((xv - means[k][1])^2 + (yv - means[k][2])^2) / (2 * stds[k]^2) - log(2π * stds[k]^2)
            for k in 1:2
        ]
        m = max(terms[1], terms[2])
        ll = m + log(exp(terms[1] - m) + exp(terms[2] - m))
        lp = (lo <= xv <= hi && lo <= yv <= hi) ? -log(box_area) : -Inf
        @test isapprox(ll, ref_ll[idx]; atol = 1e-10, rtol = 1e-10)
        test_logpdf_match(lp, ref_lp[idx])
    end

    evidence = 0.0
    for k in 1:2
        ix = 0.5 * (stdlib_erf((hi - means[k][1]) / (sqrt(2.0) * stds[k])) -
                    stdlib_erf((lo - means[k][1]) / (sqrt(2.0) * stds[k])))
        iy = 0.5 * (stdlib_erf((hi - means[k][2]) / (sqrt(2.0) * stds[k])) -
                    stdlib_erf((lo - means[k][2]) / (sqrt(2.0) * stds[k])))
        evidence += weights[k] * ix * iy / box_area
    end
    @test isapprox(log(evidence), ref_logz; atol = 1e-10, rtol = 1e-10)
end

function check_synthetic_gw_psd(fixture, expected_legacy::Bool)
    require_reference_value(fixture, "legacy_psd_normalization", expected_legacy)
    require_reference_value(fixture, "time_reference_frame", "geocentric_gps")
    require_reference_value(fixture, "observation_unit", "strain")
    duration = reference_number(fixture["duration"], "duration")
    start_time = reference_number(fixture["start_time"], "start_time")
    window_factor = reference_number(fixture["window_factor"], "window_factor")
    psd_level = reference_number(fixture["psd_level"], "psd_level")
    fmin = reference_number(fixture["minimum_frequency"], "minimum_frequency")
    fmax = reference_number(fixture["maximum_frequency"], "maximum_frequency")
    freqs = reference_vector(fixture["frequency_array"], "frequency_array")
    nfreq = length(freqs)

    h_plus = complex.(
        reference_vector(fixture["anchor_h_plus_real"], "anchor_h_plus_real", nfreq),
        reference_vector(fixture["anchor_h_plus_imag"], "anchor_h_plus_imag", nfreq),
    )
    h_cross = complex.(
        reference_vector(fixture["anchor_h_cross_real"], "anchor_h_cross_real", nfreq),
        reference_vector(fixture["anchor_h_cross_imag"], "anchor_h_cross_imag", nfreq),
    )
    points = reference_rows(fixture["points"], "points", 6)
    anchor_amp, anchor_phase, _, _, _, anchor_tc = points[1]

    # Verify analytic toy FD waveform against exported anchor complex polarizations
    expected_h_plus = [f > 0 ? anchor_amp * cis(anchor_phase) * (f / 30.0)^(-7 / 6) : 0.0 + 0.0im for f in freqs]
    expected_h_cross = 0.5im .* expected_h_plus
    @test isapprox(h_plus, expected_h_plus; atol = 0.0, rtol = 1e-10)
    @test isapprox(h_cross, expected_h_cross; atol = 0.0, rtol = 1e-10)

    expected_psd_level = expected_legacy ? psd_level * window_factor : psd_level
    net_noise_ll = 0.0
    net_log_lr = 0.0

    for det_name in ("H1", "L1")
        det = fixture["detectors"][det_name]
        mask = reference_bool_vector(det["frequency_mask"], "$det_name.frequency_mask", nfreq)
        @test mask == [(fmin <= f <= fmax) for f in freqs]

        psd = reference_vector(det["psd_array"], "$det_name.psd_array", nfreq)
        @test all(p -> isapprox(p, expected_psd_level; atol = 0.0, rtol = 1e-10), psd)

        strain = complex.(
            reference_vector(det["strain_real"], "$det_name.strain_real", nfreq),
            reference_vector(det["strain_imag"], "$det_name.strain_imag", nfreq),
        )
        f_plus = reference_number(det["antenna_plus"], "$det_name.antenna_plus")
        f_cross = reference_number(det["antenna_cross"], "$det_name.antenna_cross")
        dt_site = reference_number(det["time_delay_from_geocenter"], "$det_name.time_delay_from_geocenter")
        ref_proj = complex.(
            reference_vector(det["projected_real"], "$det_name.projected_real", nfreq),
            reference_vector(det["projected_imag"], "$det_name.projected_imag", nfreq),
        )

        # Independent projection using epoch-relative time shift and mask
        dt = (anchor_tc - start_time) + dt_site
        proj = zeros(ComplexF64, nfreq)
        for i in eachindex(freqs)
            if mask[i]
                proj[i] = (f_plus * h_plus[i] + f_cross * h_cross[i]) * cis(-2π * dt * freqs[i])
            end
        end
        @test isapprox(proj, ref_proj; atol = 0.0, rtol = 1e-10)

        # Independent one-sided 4*df inner products
        df = 1.0 / duration
        opt_snr_sq = 4 * df * sum(abs2(proj[i]) / psd[i] for i in eachindex(freqs) if mask[i])
        d_inner_h = 4 * df * sum(conj(proj[i]) * strain[i] / psd[i] for i in eachindex(freqs) if mask[i])
        mf_snr = d_inner_h / sqrt(opt_snr_sq)
        det_noise_ll = -2 * df * sum(abs2(strain[i]) / psd[i] for i in eachindex(freqs) if mask[i])

        @test isapprox(opt_snr_sq, det["optimal_snr_squared"]; atol = 1e-9, rtol = 1e-9)
        @test isapprox(real(mf_snr), det["matched_filter_snr_real"]; atol = 1e-9, rtol = 1e-9)
        @test isapprox(imag(mf_snr), det["matched_filter_snr_imag"]; atol = 1e-9, rtol = 1e-9)
        @test isapprox(det_noise_ll, det["noise_log_likelihood"]; atol = 1e-8, rtol = 1e-9)

        net_noise_ll += det_noise_ll
        net_log_lr += real(d_inner_h) - 0.5 * opt_snr_sq
    end

    ref_noise_ll = reference_number(fixture["noise_log_likelihood"], "noise_log_likelihood")
    ref_log_l = reference_vector(fixture["log_likelihood"], "log_likelihood", length(points))
    ref_log_lr = reference_vector(fixture["log_likelihood_ratio"], "log_likelihood_ratio", length(points))

    @test isapprox(net_noise_ll, ref_noise_ll; atol = 1e-8, rtol = 1e-9)
    @test isapprox(net_log_lr, ref_log_lr[1]; atol = 1e-8, rtol = 1e-9)
    @test isapprox(net_noise_ll + net_log_lr, ref_log_l[1]; atol = 1e-8, rtol = 1e-9)
    # Null signal boundary point: log_lr == 0 and log_l == noise_log_l
    @test isapprox(ref_log_lr[3], 0.0; atol = 1e-12)
    @test isapprox(ref_log_l[3], ref_noise_ll; atol = 1e-8, rtol = 1e-10)
end

# Compare a result that GWBayes.jl read from a Python Bilby result file with the
# values that Python Bilby reported for it. The fixture holds 12 significant digits.
function check_python_result(result, fixture)
    agrees(actual, expected) = isapprox(actual, expected; rtol = 1.0e-10, atol = 1.0e-12)
    sampled = Tuple(Symbol.(fixture["search_parameter_keys"]))
    fixed = Tuple(Symbol.(fixture["fixed_parameter_keys"]))
    columns = fixture["posterior_columns"]
    derived = Tuple(sort!(Symbol.(setdiff(columns, String.(sampled), String.(fixed), ["log_likelihood", "log_prior"]))))
    noise = fixture["log_noise_evidence"]
    @test fixture["use_ratio"] === true

    @test GWBayes.sampled_names(result) == sampled
    @test GWBayes.fixed_names(result) == fixed
    @test derived_names(result) == derived == (:sum,)
    @test parameter_names(result) == (sampled..., fixed..., derived...)
    @test GWBayes.coordinate_names(result) == fixture["search_parameter_keys"]

    posterior = result.posterior
    @test length(posterior) == fixture["posterior_rows"]
    @test posterior.log_weight === nothing && posterior.chain === nothing && posterior.iteration === nothing
    for name in parameter_names(result)
        column = posterior.parameters[name]
        @test column isa Vector{Float64}
        @test agrees(sum(column) / length(column), fixture["posterior_mean"][String(name)])
        @test agrees(first(column), fixture["posterior_first"][String(name)])
        @test agrees(last(column), fixture["posterior_last"][String(name)])
    end
    @test posterior.parameters.sum == posterior.parameters.slope .+ posterior.parameters.intercept
    # Python Bilby stored log likelihood ratios. The result holds absolute log likelihoods.
    @test agrees(sum(posterior.log_likelihood) / length(posterior), fixture["posterior_mean"]["log_likelihood"] + noise)
    @test agrees(first(posterior.log_likelihood), fixture["posterior_first"]["log_likelihood"] + noise)
    @test agrees(last(posterior.log_likelihood), fixture["posterior_last"]["log_likelihood"] + noise)
    @test agrees(sum(posterior.log_prior) / length(posterior), fixture["posterior_mean"]["log_prior"])
    # The stored values are those of the model that the fixture describes.
    x, y, sigma = Float64.(fixture["x"]), Float64.(fixture["y"]), fixture["injection_parameters"]["sigma"]
    for row in (1, length(posterior))
        point = posterior[row]
        expected = sum(@. -0.5 * ((y - point.slope * x - point.intercept) / sigma)^2 - log(sigma * sqrt(2π)))
        @test isapprox(posterior.log_likelihood[row], expected; rtol = 1.0e-12)
        prior = sum(zip((point.slope, point.intercept), fixture["prior_mean"], fixture["prior_std"])) do (value, mean, std)
            -0.5 * ((value - mean) / std)^2 - log(std * sqrt(2π))
        end
        @test isapprox(posterior.log_prior[row], prior; rtol = 1.0e-12)
    end

    weighted = result.weighted
    @test parameter_names(weighted) == (sampled..., fixed...)
    @test length(weighted) == fixture["nested_rows"]
    @test agrees(sum(exp, weighted.log_weight), fixture["nested_weight_sum"])
    @test all(==(sigma), weighted.parameters.sigma)
    weights = exp.(weighted.log_weight)
    for (index, name) in enumerate(sampled)
        column = weighted.parameters[name]
        @test agrees(sum(weights .* column), fixture["nested_weighted_mean"][index])
        @test agrees(first(column), fixture["nested_first"][String(name)])
        @test agrees(last(column), fixture["nested_last"][String(name)])
    end
    @test agrees(first(weights), fixture["nested_first"]["weights"])
    @test agrees(last(weights), fixture["nested_last"]["weights"])
    @test agrees(first(weighted.log_likelihood), fixture["nested_first"]["log_likelihood"] + noise)
    @test agrees(last(weighted.log_likelihood), fixture["nested_last"]["log_likelihood"] + noise)

    evidence = result.evidence
    @test agrees(evidence.log_evidence, fixture["log_evidence"])
    @test agrees(evidence.log_evidence_err, fixture["log_evidence_err"])
    @test agrees(evidence.log_noise_evidence, noise)
    @test agrees(evidence.log_bayes_factor, fixture["log_bayes_factor"])

    provenance = result.provenance
    @test provenance.sampler == fixture["sampler"]
    @test provenance.label == fixture["label"]
    @test provenance.likelihood_ratio === true
    @test provenance.likelihood_evaluations === fixture["num_likelihood_evaluations"]
    @test provenance.sampling_time === fixture["sampling_time"]
    @test ismissing(provenance.seed) && ismissing(provenance.rng_type) && provenance.initial_rng === nothing
    @test provenance.julia_version == VERSION
    settings = provenance.settings
    @test issorted(collect(String.(keys(settings))))
    @test settings.nlive === fixture["sampler_nlive"]
    @test settings.sample == fixture["sampler_sample"]
    @test settings.dlogz === fixture["sampler_dlogz"]
    @test settings.print_func === nothing

    metadata = provenance.metadata
    @test metadata.source == "Python Bilby"
    @test metadata.version == fixture["version"]
    @test metadata.outdir == fixture["outdir"]
    @test metadata.parameter_labels == fixture["parameter_labels"]
    @test agrees(metadata.information_gain, fixture["information_gain"])
    @test metadata.injection_parameters == fixture["injection_parameters"]
    @test metadata.priors["slope"]["__name__"] == "Gaussian"
    @test metadata.priors["slope"]["kwargs"]["mu"] === fixture["prior_mean"][1]
    @test metadata.priors["intercept"]["kwargs"]["sigma"] === fixture["prior_std"][2]
    @test metadata.priors["sigma"]["kwargs"]["peak"] === sigma
    @test metadata.meta_data["note"] == fixture["meta_data_note"]
    @test metadata.meta_data["shape"] == [5]
    @test metadata.meta_data["nested"] == Dict{String, Any}("flag" => true, "none" => nothing)
    @test metadata.meta_data["nested"]["flag"] === true
    @test metadata.meta_data["likelihood"] === nothing
    return nothing
end

@testset "Python Bilby reference fixtures" begin
    loaded_profiles = Dict{String, Dict{String, Dict{String, Any}}}()
    for profile in ("stable", "main", "stable_legacy_psd")
        @testset "$profile" begin
            fixtures = read_python_reference_profile(joinpath(PYTHON_REFERENCE_ROOT, profile), profile)
            loaded_profiles[profile] = fixtures

            if haskey(fixtures, "gaussian_regression")
                @testset "gaussian_regression" begin
                    check_gaussian_regression(fixtures["gaussian_regression"])
                end
            end
            if haskey(fixtures, "sampled_noise_regression")
                @testset "sampled_noise_regression" begin
                    check_sampled_noise_regression(fixtures["sampled_noise_regression"])
                end
            end
            if haskey(fixtures, "scalar_and_correlated_gaussian_prior")
                @testset "scalar_and_correlated_gaussian_prior" begin
                    check_scalar_and_correlated_gaussian_prior(fixtures["scalar_and_correlated_gaussian_prior"])
                end
            end
            if haskey(fixtures, "dirichlet_prior")
                @testset "dirichlet_prior" begin
                    check_dirichlet_prior(fixtures["dirichlet_prior"])
                end
            end
            if haskey(fixtures, "nested_conditional_prior")
                @testset "nested_conditional_prior" begin
                    check_nested_conditional_prior(fixtures["nested_conditional_prior"])
                end
            end
            if haskey(fixtures, "half_box_constraint")
                @testset "half_box_constraint" begin
                    check_half_box_constraint(fixtures["half_box_constraint"])
                end
            end
            if haskey(fixtures, "gaussian_mixture")
                @testset "gaussian_mixture" begin
                    check_gaussian_mixture(fixtures["gaussian_mixture"])
                end
            end
            if haskey(fixtures, "synthetic_gw_psd")
                @testset "synthetic_gw_psd" begin
                    is_legacy = profile == "stable_legacy_psd"
                    check_synthetic_gw_psd(fixtures["synthetic_gw_psd"], is_legacy)
                end
            end
            if haskey(fixtures, RESULT_REFERENCE_CASE)
                @testset "$RESULT_REFERENCE_CASE" begin
                    fixture = fixtures[RESULT_REFERENCE_CASE]
                    @test fixture["version"] == "bilby=$(PYTHON_REFERENCE_PROFILES[Symbol(profile)].version)"
                    @test sort!(collect(keys(fixture["files"]))) == ["hdf5", "json"]
                    @test fixture["normalized_fields"] == ["outdir", "sampling_time", "sampler_kwargs.print_func"]
                end
            end
        end
    end

    @testset "cross-profile PSD normalization parity and legacy scaling" begin
        gw_stable = loaded_profiles["stable"]["synthetic_gw_psd"]
        gw_main = loaded_profiles["main"]["synthetic_gw_psd"]
        gw_legacy = loaded_profiles["stable_legacy_psd"]["synthetic_gw_psd"]
        wf = Float64(gw_stable["window_factor"])

        # Default stable (v2.8.3, BILBY_INCORRECT_PSD_NORMALIZATION=FALSE) matches main (3.1.0 dev)
        @test isapprox(gw_stable["window_factor"], gw_main["window_factor"]; rtol = 1e-11)
        @test isapprox(gw_stable["noise_log_likelihood"], gw_main["noise_log_likelihood"]; rtol = 1e-11)
        @test isapprox(gw_stable["log_likelihood"], gw_main["log_likelihood"]; rtol = 1e-11)
        @test isapprox(gw_stable["log_likelihood_ratio"], gw_main["log_likelihood_ratio"]; rtol = 1e-11)

        # Opt-in legacy PSD normalization multiplies PSD by window_factor (< 1),
        # scaling SNR^2, noise_log_likelihood, and log_likelihood_ratio by 1 / window_factor.
        @test 0.0 < wf < 1.0
        @test isapprox(gw_legacy["noise_log_likelihood"], gw_stable["noise_log_likelihood"] / wf; rtol = 1e-10)
        @test isapprox(gw_legacy["log_likelihood"], gw_stable["log_likelihood"] ./ wf; rtol = 1e-10)
        @test isapprox(gw_legacy["log_likelihood_ratio"], gw_stable["log_likelihood_ratio"] ./ wf; rtol = 1e-10)
        for det_name in ("H1", "L1")
            d_std = gw_stable["detectors"][det_name]
            d_leg = gw_legacy["detectors"][det_name]
            @test isapprox(d_leg["psd_array"], d_std["psd_array"] .* wf; rtol = 1e-10)
            @test isapprox(d_leg["optimal_snr_squared"], d_std["optimal_snr_squared"] / wf; rtol = 1e-10)
            @test isapprox(d_leg["matched_filter_snr_real"], d_std["matched_filter_snr_real"] / sqrt(wf); rtol = 1e-10)
            @test isapprox(d_leg["matched_filter_snr_imag"], d_std["matched_filter_snr_imag"] / sqrt(wf); rtol = 1e-10)
        end
    end

    @testset "fixture integrity failures" begin
        stable_directory = joinpath(PYTHON_REFERENCE_ROOT, "stable")
        mktempdir() do directory
            @test_throws r"missing required manifest" read_python_reference_profile(directory, "stable")
            manifest_path = joinpath(directory, "manifest.toml")
            cp(joinpath(stable_directory, "manifest.toml"), manifest_path)
            @test_throws r"expected profile" read_python_reference_profile(directory, "main")
            @test_throws r"missing required fixture" read_python_reference_profile(directory, "stable")

            for case in CORE_REFERENCE_CASES
                cp(joinpath(stable_directory, "$case.toml"), joinpath(directory, "$case.toml"); force = true)
            end
            # A fixture with files needs each of them, unchanged.
            cp(joinpath(stable_directory, "$RESULT_REFERENCE_CASE.toml"), joinpath(directory, "$RESULT_REFERENCE_CASE.toml"))
            @test_throws r"missing required (json|hdf5) file" read_python_reference_profile(directory, "stable")
            for extension in ("json", "hdf5")
                file = "$RESULT_REFERENCE_CASE.$extension"
                cp(joinpath(stable_directory, file), joinpath(directory, file))
            end
            @test length(read_python_reference_profile(directory, "stable")) == length(RESULT_REFERENCE_CASES)
            write(joinpath(directory, "$RESULT_REFERENCE_CASE.json"), "{}")
            @test_throws r"SHA-256 mismatch for .*dynesty_regression_result\.json" read_python_reference_profile(directory, "stable")
            cp(joinpath(stable_directory, "$RESULT_REFERENCE_CASE.json"),
               joinpath(directory, "$RESULT_REFERENCE_CASE.json"); force = true)
            # Corrupt one fixture file
            write(joinpath(directory, "gaussian_regression.toml"), "")
            @test_throws r"SHA-256 mismatch" read_python_reference_profile(directory, "stable")

            cp(joinpath(stable_directory, "gaussian_regression.toml"),
               joinpath(directory, "gaussian_regression.toml"); force = true)

            # Corrupt dependency version
            manifest = TOML.parsefile(manifest_path)
            manifest["dependencies"]["numpy"] = "0.0.0"
            open(manifest_path, "w") do io
                TOML.print(io, manifest)
            end
            @test_throws r"expected numpy = .*0\.0\.0" read_python_reference_profile(directory, "stable")

            # Missing case in manifest fixtures table
            manifest = TOML.parsefile(joinpath(stable_directory, "manifest.toml"))
            delete!(manifest["fixtures"], "gaussian_mixture")
            open(manifest_path, "w") do io
                TOML.print(io, manifest)
            end
            @test_throws r"manifest fixture cases .* do not match expected" read_python_reference_profile(directory, "stable")
        end
    end
end
