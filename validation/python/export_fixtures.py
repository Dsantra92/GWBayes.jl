"""Export or verify the pinned Python Bilby reference fixtures."""

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import re
import tempfile
import tomllib
from importlib import metadata
from pathlib import Path


SCHEMA_VERSION = 2
PYTHON_VERSION = "3.12.12"
BILBY_REPOSITORY = "https://github.com/bilby-dev/bilby"
PSD_FLAG = "BILBY_INCORRECT_PSD_NORMALIZATION"
MANIFEST_NAME = "manifest.toml"
# A case builder returns the files that accompany its fixture under this key.
# The fixture lists their names and checksums in its `files` table.
ATTACHMENTS = "__attachments__"

PROFILES = {
    "stable": {
        "lock_dir": "stable",
        "commit": "4d9b8b874cb944712305da7cbf62c0b844483fa3",
        "version": "2.8.3",
        "legacy_psd_normalization": False,
        "cases": [
            "gaussian_regression",
            "sampled_noise_regression",
            "scalar_and_correlated_gaussian_prior",
            "dirichlet_prior",
            "nested_conditional_prior",
            "half_box_constraint",
            "gaussian_mixture",
            "synthetic_gw_psd",
            "dynesty_regression_result",
        ],
    },
    "main": {
        "lock_dir": "main",
        "commit": "8ee582ac16e4d77edbb9cf1955c3870fb6a8623c",
        "version": "3.1.0.dev12+g8ee582ac1",
        "legacy_psd_normalization": False,
        "cases": [
            "gaussian_regression",
            "sampled_noise_regression",
            "scalar_and_correlated_gaussian_prior",
            "dirichlet_prior",
            "nested_conditional_prior",
            "half_box_constraint",
            "gaussian_mixture",
            "synthetic_gw_psd",
            "dynesty_regression_result",
        ],
    },
    "stable_legacy_psd": {
        "lock_dir": "stable",
        "commit": "4d9b8b874cb944712305da7cbf62c0b844483fa3",
        "version": "2.8.3",
        "legacy_psd_normalization": True,
        "cases": [
            "synthetic_gw_psd",
        ],
    },
}


def toml_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(map(toml_value, value)) + "]"
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("fixture values must not be NaN")
        if math.isinf(value):
            return "-inf" if value < 0 else "inf"
        if value == 0.0:
            return "0.0"
        # Preserve 12 significant digits (well below the 1e-10 comparison budget)
        # across O(1) generic values and O(1e-46) GW PSDs while discarding
        # platform-level math library ULP differences.
        formatted = f"{value:.12g}"
        if "." not in formatted and "e" not in formatted and "E" not in formatted:
            formatted += ".0"
        return formatted
    if isinstance(value, int):
        return str(value)
    raise TypeError(f"unsupported fixture value {value!r}")


def toml_document(data, prefix=()):
    scalars = []
    tables = []
    for key, value in data.items():
        if isinstance(value, dict):
            tables.append((key, value))
        else:
            scalars.append(f"{key} = {toml_value(value)}\n")
    parts = []
    if prefix:
        parts.append(f"[{'.'.join(prefix)}]\n")
    parts.extend(scalars)
    for key, subtable in tables:
        if parts and not parts[-1].endswith("\n\n"):
            parts.append("\n")
        parts.append(toml_document(subtable, prefix + (key,)))
    return "".join(parts)


def locked_dependency_versions(profile):
    lock_dir = PROFILES[profile]["lock_dir"]
    lockfile = Path(__file__).resolve().parent / lock_dir / "uv.lock"
    with lockfile.open("rb") as file:
        packages = tomllib.load(file).get("package", [])

    dependencies = {}
    for name in ("numpy", "scipy"):
        versions = [package.get("version") for package in packages if package.get("name") == name]
        if len(versions) != 1 or not isinstance(versions[0], str) or not versions[0]:
            raise ValueError(f"{lock_dir} uv.lock must pin exactly one {name} version")
        dependencies[name] = versions[0]
    return dependencies


def installed_oracle(profile):
    spec = PROFILES[profile]
    python_version = platform.python_version()
    if python_version != PYTHON_VERSION:
        raise ValueError(f"expected Python {PYTHON_VERSION}, found {python_version}")

    legacy_psd = spec["legacy_psd_normalization"]
    env_psd_flag = os.environ.get(PSD_FLAG, "FALSE").upper()
    if legacy_psd:
        if env_psd_flag != "TRUE":
            raise ValueError(f"{profile} requires {PSD_FLAG}=TRUE, found {env_psd_flag!r}")
    else:
        if env_psd_flag != "FALSE":
            raise ValueError(f"{profile} requires {PSD_FLAG} to be FALSE or unset, found {env_psd_flag!r}")

    expected_commit = spec["commit"]
    expected_version = spec["version"]
    distribution = metadata.distribution("bilby")
    direct_url = distribution.read_text("direct_url.json")
    source = json.loads(direct_url) if direct_url else None
    vcs = source.get("vcs_info") if isinstance(source, dict) else None
    commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
    if (
        commit != expected_commit
        or vcs.get("vcs") != "git"
        or source.get("url") not in (BILBY_REPOSITORY, BILBY_REPOSITORY + ".git")
    ):
        raise ValueError(
            f"{profile} requires Bilby installed from {BILBY_REPOSITORY} "
            f"at {expected_commit}, found commit {commit!r}"
        )
    if distribution.version != expected_version:
        raise ValueError(
            f"{profile} requires Bilby {expected_version}, found {distribution.version}"
        )

    dependencies = {}
    for name, expected_dependency in locked_dependency_versions(profile).items():
        actual = metadata.version(name)
        if actual != expected_dependency:
            raise ValueError(
                f"installed {name} {actual!r} does not match uv.lock version {expected_dependency!r}"
            )
        dependencies[name] = actual

    import bilby

    installed_module = distribution.locate_file("bilby/__init__.py")
    if Path(bilby.__file__).resolve() != Path(installed_module).resolve():
        raise ValueError("the imported Bilby does not match the installed distribution")
    if spec["lock_dir"] == "stable":
        # Require explicit likelihood arguments on the stable transition API.
        bilby.likelihood.set_parameters_as_state("FALSE")

    return bilby, commit, distribution.version, python_version, dependencies


def case_gaussian_regression(bilby, np, profile):
    parameters = ["slope", "intercept"]
    x = np.array([-1.0, 0.0, 1.5, 2.0, 3.0])
    y = np.array([-1.625, -0.25, 1.875, 2.125, 3.625])
    sigma = 0.5
    prior_mean = np.array([0.25, 0.5])
    prior_std = np.array([1.25, 0.75])
    points = [[0.0, 0.0], [0.25, 0.5], [1.25, -0.25], [-0.5, 1.0]]

    def line(x, slope, intercept):
        return slope * x + intercept

    likelihood = bilby.likelihood.GaussianLikelihood(x, y, line, sigma=sigma)
    priors = [
        bilby.prior.Gaussian(mean, std, name=name)
        for name, mean, std in zip(parameters, prior_mean, prior_std, strict=True)
    ]
    parameter_points = [dict(zip(parameters, point, strict=True)) for point in points]
    log_likelihood = [
        float(likelihood.log_likelihood(parameters=point)) for point in parameter_points
    ]
    log_prior = [
        math.fsum(prior.ln_prob(value) for prior, value in zip(priors, point, strict=True))
        for point in points
    ]

    design = np.column_stack((x, np.ones_like(x)))
    prior_precision = np.diag(1 / prior_std**2)
    posterior_precision = prior_precision + design.T @ design / sigma**2
    posterior_covariance = np.linalg.inv(posterior_precision)
    posterior_mean = np.linalg.solve(
        posterior_precision, prior_precision @ prior_mean + design.T @ y / sigma**2
    )

    predictive_covariance = sigma**2 * np.eye(x.size) + (design * prior_std**2) @ design.T
    factor = np.linalg.cholesky(predictive_covariance)
    whitened = np.linalg.solve(factor, y - design @ prior_mean)
    log_evidence = -0.5 * (
        x.size * math.log(math.tau) + 2 * np.log(factor.diagonal()).sum() + whitened @ whitened
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "case": "gaussian_regression",
        "profile": profile,
        "parameters": parameters,
        "x": x.tolist(),
        "y": y.tolist(),
        "sigma": sigma,
        "prior_mean": prior_mean.tolist(),
        "prior_std": prior_std.tolist(),
        "points": points,
        "point_classifications": ["valid", "valid", "valid", "valid"],
        "log_likelihood": log_likelihood,
        "log_prior": log_prior,
        "posterior_mean": posterior_mean.tolist(),
        "posterior_covariance": posterior_covariance.tolist(),
        "log_evidence": float(log_evidence),
        "observation_unit": "dimensionless",
        "predictor_unit": "dimensionless",
        "construction": "Fixed synthetic observations and evaluation points without random draws",
        "likelihood_normalization": "normalised_gaussian",
        "prior_normalization": "normalised_gaussian",
        "evidence_normalization": "Absolute marginal density of the observations under the prior",
    }


def case_sampled_noise_regression(bilby, np, profile):
    parameters = ["slope", "intercept", "sigma"]
    x = np.array([-1.0, 0.0, 1.5, 2.0, 3.0])
    y = np.array([-1.625, -0.25, 1.875, 2.125, 3.625])
    prior_mean = [0.25, 0.5]
    prior_std = [1.25, 0.75]
    sigma_bounds = [0.1, 2.0]

    points = [
        [1.25, -0.25, 0.5],
        [0.0, 0.0, 1.0],
        [1.25, -0.25, 0.1],
        [1.25, -0.25, 2.0],
        [1.25, -0.25, 0.05],
        [1.25, -0.25, 2.5],
    ]
    classifications = ["valid", "valid", "boundary", "boundary", "invalid", "invalid"]

    def line(x, slope, intercept):
        return slope * x + intercept

    likelihood = bilby.likelihood.GaussianLikelihood(x, y, line, sigma=None)
    priors = bilby.core.prior.PriorDict(
        {
            "slope": bilby.core.prior.Gaussian(prior_mean[0], prior_std[0], name="slope"),
            "intercept": bilby.core.prior.Gaussian(prior_mean[1], prior_std[1], name="intercept"),
            "sigma": bilby.core.prior.Uniform(sigma_bounds[0], sigma_bounds[1], name="sigma"),
        }
    )

    log_likelihood = []
    log_prior = []
    for point in points:
        sample = dict(zip(parameters, point, strict=True))
        log_likelihood.append(float(likelihood.log_likelihood(parameters=sample)))
        log_prior.append(float(priors.ln_prob(sample)))

    return {
        "schema_version": SCHEMA_VERSION,
        "case": "sampled_noise_regression",
        "profile": profile,
        "parameters": parameters,
        "x": x.tolist(),
        "y": y.tolist(),
        "prior_mean": prior_mean,
        "prior_std": prior_std,
        "sigma_bounds": sigma_bounds,
        "points": points,
        "point_classifications": classifications,
        "log_likelihood": log_likelihood,
        "log_prior": log_prior,
        "observation_unit": "dimensionless",
        "predictor_unit": "dimensionless",
        "construction": "Fixed synthetic observations with sampled Gaussian noise standard deviation",
        "likelihood_normalization": "normalised_gaussian",
        "prior_normalization": "normalised_product_gaussian_uniform",
    }


def case_scalar_and_correlated_gaussian_prior(bilby, np, profile):
    scalar_mu = 0.5
    scalar_sigma = 1.25
    scalar_bounds = [-1.0, 2.0]
    scalar_points = [-1.5, -1.0, 0.5, 2.0, 2.5]
    scalar_classifications = ["invalid", "boundary", "valid", "boundary", "invalid"]
    scalar_cube_points = [0.0, 0.25, 0.5, 0.75, 1.0]

    scalar_prior = bilby.core.prior.TruncatedGaussian(
        mu=scalar_mu,
        sigma=scalar_sigma,
        minimum=scalar_bounds[0],
        maximum=scalar_bounds[1],
        name="s",
    )
    scalar_log_prior = [float(scalar_prior.ln_prob(val)) for val in scalar_points]
    scalar_rescaled = [float(scalar_prior.rescale(u)) for u in scalar_cube_points]

    mv_names = ["a", "b"]
    mv_mean = [0.5, -0.25]
    mv_cov = [[1.0, 0.6], [0.6, 1.5]]
    mv_points = [[0.5, -0.25], [0.2, 0.1], [-1.0, 1.25], [2.0, -0.75]]
    mv_classifications = ["valid", "valid", "valid", "valid"]
    mv_cube_points = [[0.5, 0.5], [0.25, 0.75], [0.8, 0.2]]

    mv_dist = bilby.core.prior.MultivariateGaussianDist(mv_names, mus=mv_mean, covs=mv_cov)
    mv_log_prior = [float(np.asarray(mv_dist.ln_prob(np.array([pt]))).reshape(-1)[0]) for pt in mv_points]
    mv_rescaled = [
        [float(v) for v in np.asarray(mv_dist.rescale(np.array([u]))).reshape(-1)]
        for u in mv_cube_points
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "case": "scalar_and_correlated_gaussian_prior",
        "profile": profile,
        "observation_unit": "dimensionless",
        "construction": "Fixed points and unit-cube coordinates for scalar truncated and 2D correlated Gaussian priors",
        "prior_normalization": "normalised_truncated_and_multivariate_gaussian",
        "scalar_parameter": "s",
        "scalar_mu": scalar_mu,
        "scalar_sigma": scalar_sigma,
        "scalar_bounds": scalar_bounds,
        "scalar_points": scalar_points,
        "scalar_point_classifications": scalar_classifications,
        "scalar_log_prior": scalar_log_prior,
        "scalar_cube_points": scalar_cube_points,
        "scalar_rescaled": scalar_rescaled,
        "mv_parameters": mv_names,
        "mv_mean": mv_mean,
        "mv_covariance": mv_cov,
        "mv_points": mv_points,
        "mv_point_classifications": mv_classifications,
        "mv_log_prior": mv_log_prior,
        "mv_cube_points": mv_cube_points,
        "mv_rescaled": mv_rescaled,
    }


def case_dirichlet_prior(bilby, np, profile):
    n_dim = 3
    priors = bilby.core.prior.DirichletPriorDict(n_dim=n_dim, label="w")
    parameters = list(priors.keys())
    points = [
        [0.2, 0.3],
        [0.5, 0.25],
        [0.0, 0.5],
        [0.4, 0.6],
        [-0.1, 0.3],
        [0.7, 0.5],
    ]
    classifications = ["valid", "valid", "boundary", "boundary", "invalid", "invalid"]
    cube_points = [[0.25, 0.5], [0.5, 0.25], [0.75, 0.8]]

    log_prior = [float(priors.ln_prob(dict(zip(parameters, pt, strict=True)))) for pt in points]
    rescaled = [
        [float(v) for v in priors.rescale(parameters, u)]
        for u in cube_points
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "case": "dirichlet_prior",
        "profile": profile,
        "n_dim": n_dim,
        "parameters": parameters,
        "points": points,
        "point_classifications": classifications,
        "log_prior": log_prior,
        "cube_points": cube_points,
        "rescaled": rescaled,
        "observation_unit": "dimensionless",
        "construction": "Fixed simplex and unit-cube points for 3-component symmetric Dirichlet(1,1,1) prior",
        "prior_normalization": "normalised_simplex_density",
    }


def case_nested_conditional_prior(bilby, np, profile):
    parameters = ["x", "y"]

    def condition_func(reference_params, x):
        return dict(minimum=0.0, maximum=x)

    priors = bilby.core.prior.ConditionalPriorDict(
        {
            "x": bilby.core.prior.Uniform(0.0, 1.0, name="x"),
            "y": bilby.core.prior.ConditionalUniform(
                condition_func=condition_func, minimum=0.0, maximum=1.0, name="y"
            ),
        }
    )

    points = [
        [0.8, 0.4],
        [0.5, 0.1],
        [0.5, 0.0],
        [0.5, 0.5],
        [0.4, 0.8],
        [1.2, 0.3],
        [0.5, -0.1],
    ]
    classifications = ["valid", "valid", "boundary", "boundary", "invalid", "invalid", "invalid"]
    cube_points = [[0.5, 0.25], [0.8, 0.5], [0.2, 0.75]]

    log_prior = [float(priors.ln_prob(dict(zip(parameters, pt, strict=True)))) for pt in points]
    rescaled = [[float(v) for v in priors.rescale(parameters, u)] for u in cube_points]

    return {
        "schema_version": SCHEMA_VERSION,
        "case": "nested_conditional_prior",
        "profile": profile,
        "parameters": parameters,
        "points": points,
        "point_classifications": classifications,
        "log_prior": log_prior,
        "cube_points": cube_points,
        "rescaled": rescaled,
        "analytic_evidence_L_equals_x": 0.5,
        "uniform_triangle_evidence_L_equals_x": 2.0 / 3.0,
        "uniform_triangle_posterior_mean_L_equals_x": [0.75, 0.375],
        "observation_unit": "dimensionless",
        "construction": "Flat marginal x~Uniform(0,1) with conditional y|x~Uniform(0,x), contrasted with uniform triangle",
        "prior_normalization": "normalised_conditional_product",
    }


def case_half_box_constraint(bilby, np, profile):
    parameters = ["x", "y"]
    random_seed = 20261205
    bilby.core.utils.random.seed(random_seed)

    def conversion_function(params):
        out = dict(params)
        out["x_constraint"] = out["x"]
        return out

    priors = bilby.core.prior.PriorDict(conversion_function=conversion_function)
    priors["x"] = bilby.core.prior.Uniform(0.0, 1.0, name="x")
    priors["y"] = bilby.core.prior.Uniform(0.0, 1.0, name="y")
    priors["x_constraint"] = bilby.core.prior.Constraint(minimum=0.0, maximum=0.5, name="x_constraint")

    points = [
        [0.25, 0.4],
        [0.1, 0.8],
        [0.0, 0.5],
        [0.5, 0.5],
        [0.7, 0.4],
        [0.25, 1.2],
    ]
    classifications = ["valid", "valid", "boundary", "boundary", "invalid", "invalid"]

    log_prior_normalized = [
        float(priors.ln_prob(dict(zip(parameters, pt, strict=True)), normalized=True))
        for pt in points
    ]
    log_prior_unnormalized = [
        float(priors.ln_prob(dict(zip(parameters, pt, strict=True)), normalized=False))
        for pt in points
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "case": "half_box_constraint",
        "profile": profile,
        "parameters": parameters,
        "random_seed": random_seed,
        "x_constraint_bounds": [0.0, 0.5],
        "points": points,
        "point_classifications": classifications,
        "log_prior_normalized": log_prior_normalized,
        "log_prior_unnormalized": log_prior_unnormalized,
        "analytic_unit_likelihood_evidence_normalized": 1.0,
        "analytic_unit_likelihood_evidence_masked": 0.5,
        "analytic_linear_2x_evidence_normalized": 0.5,
        "analytic_linear_2x_evidence_masked": 0.25,
        "observation_unit": "dimensionless",
        "construction": "Unit box Uniform(0,1)^2 with Constraint(0 <= x <= 0.5) evaluated normalized and unnormalized",
        "prior_normalization": "constrained_box_normalized_and_unnormalized",
    }


def case_gaussian_mixture(bilby, np, profile):
    parameters = ["x", "y"]
    bounds = [-6.0, 6.0]
    weights = [0.4, 0.6]
    means = [[-3.0, -2.0], [3.0, 2.5]]
    stds = [0.4, 0.6]

    class MixtureLikelihood(bilby.core.likelihood.Likelihood):
        def __init__(self):
            super().__init__()

        def log_likelihood(self, parameters=None):
            p = parameters
            xv = float(p["x"])
            yv = float(p["y"])
            terms = []
            for w, (mx, my), s in zip(weights, means, stds, strict=True):
                lp = (
                    math.log(w)
                    - ((xv - mx) ** 2 + (yv - my) ** 2) / (2.0 * s**2)
                    - math.log(math.tau * s**2)
                )
                terms.append(lp)
            m = max(terms)
            return m + math.log(sum(math.exp(t - m) for t in terms))

    likelihood = MixtureLikelihood()
    priors = bilby.core.prior.PriorDict(
        {
            "x": bilby.core.prior.Uniform(bounds[0], bounds[1], name="x"),
            "y": bilby.core.prior.Uniform(bounds[0], bounds[1], name="y"),
        }
    )

    points = [
        [-3.0, -2.0],
        [3.0, 2.5],
        [0.0, 0.0],
        [-2.6, -1.6],
        [-6.0, 6.0],
        [6.5, 0.0],
    ]
    classifications = ["valid", "valid", "valid", "valid", "boundary", "invalid"]

    log_likelihood = [
        float(likelihood.log_likelihood(parameters=dict(zip(parameters, pt, strict=True))))
        for pt in points
    ]
    log_prior = [float(priors.ln_prob(dict(zip(parameters, pt, strict=True)))) for pt in points]

    # Exact integral over [-6, 6]^2 divided by box area 12^2
    box_area = (bounds[1] - bounds[0]) ** 2
    evidence = 0.0
    for w, (mx, my), s in zip(weights, means, stds, strict=True):
        ix = 0.5 * (
            math.erf((bounds[1] - mx) / (math.sqrt(2.0) * s))
            - math.erf((bounds[0] - mx) / (math.sqrt(2.0) * s))
        )
        iy = 0.5 * (
            math.erf((bounds[1] - my) / (math.sqrt(2.0) * s))
            - math.erf((bounds[0] - my) / (math.sqrt(2.0) * s))
        )
        evidence += w * ix * iy / box_area

    return {
        "schema_version": SCHEMA_VERSION,
        "case": "gaussian_mixture",
        "profile": profile,
        "parameters": parameters,
        "bounds": bounds,
        "weights": weights,
        "means": means,
        "stds": stds,
        "points": points,
        "point_classifications": classifications,
        "log_likelihood": log_likelihood,
        "log_prior": log_prior,
        "log_evidence": float(math.log(evidence)),
        "observation_unit": "dimensionless",
        "construction": "Separated 2-mode 2D Gaussian mixture likelihood over Uniform(-6, 6)^2 prior",
        "likelihood_normalization": "normalised_gaussian_mixture",
        "prior_normalization": "normalised_uniform_box",
        "evidence_normalization": "Exact integral over prior box via error functions",
    }


def case_synthetic_gw_psd(bilby, np, profile):
    from bilby.gw.detector import InterferometerList, PowerSpectralDensity
    from bilby.gw.likelihood import GravitationalWaveTransient
    from bilby.gw.waveform_generator import WaveformGenerator

    legacy_psd = PROFILES[profile]["legacy_psd_normalization"]
    duration = 1.0
    sampling_frequency = 128.0
    start_time = 1126259460.0
    roll_off = 0.2
    minimum_frequency = 20.0
    maximum_frequency = 40.0
    psd_level = 1e-46

    def toy_fd_model(frequency_array, amplitude, phase, **kwargs):
        plus = np.zeros_like(frequency_array, dtype=np.complex128)
        mask = frequency_array > 0
        plus[mask] = amplitude * np.exp(1j * phase) * (frequency_array[mask] / 30.0) ** (-7.0 / 6.0)
        return {"plus": plus, "cross": 0.5j * plus}

    n_samples = int(duration * sampling_frequency)
    times = np.arange(n_samples, dtype=np.float64) / sampling_frequency
    td_h1 = 1e-21 * np.sin(2.0 * np.pi * 24.0 * times) + 5e-22 * np.cos(2.0 * np.pi * 33.0 * times)
    td_l1 = 8e-22 * np.cos(2.0 * np.pi * 24.0 * times) - 4e-22 * np.sin(2.0 * np.pi * 33.0 * times)

    ifos = InterferometerList(["H1", "L1"])
    for ifo, td in zip(ifos, (td_h1, td_l1), strict=True):
        ifo.strain_data.roll_off = roll_off
        ifo.strain_data.set_from_time_domain_strain(
            td,
            sampling_frequency=sampling_frequency,
            duration=duration,
            start_time=start_time,
        )
        # Materialize windowed FFT so strain_data.window_factor reflects the Tukey taper.
        _ = ifo.strain_data.frequency_domain_strain
        ifo.minimum_frequency = minimum_frequency
        ifo.maximum_frequency = maximum_frequency
        freqs = ifo.strain_data.frequency_array
        ifo.power_spectral_density = PowerSpectralDensity(
            frequency_array=freqs,
            psd_array=np.full_like(freqs, psd_level),
        )

    wg = WaveformGenerator(
        duration=duration,
        sampling_frequency=sampling_frequency,
        start_time=start_time,
        frequency_domain_source_model=toy_fd_model,
        parameter_conversion=lambda params: (params, []),
    )
    likelihood = GravitationalWaveTransient(ifos, wg)

    param_names = ["amplitude", "phase", "ra", "dec", "psi", "geocent_time"]
    point_dicts = [
        {
            "amplitude": 1e-22,
            "phase": 0.3,
            "ra": 0.5,
            "dec": -0.2,
            "psi": 0.4,
            "geocent_time": 1126259460.5,
        },
        {
            "amplitude": 2.5e-22,
            "phase": -0.7,
            "ra": 1.2,
            "dec": 0.45,
            "psi": 1.1,
            "geocent_time": 1126259460.65,
        },
        {
            "amplitude": 0.0,
            "phase": 0.0,
            "ra": 0.5,
            "dec": -0.2,
            "psi": 0.4,
            "geocent_time": 1126259460.5,
        },
    ]
    classifications = ["valid", "valid", "boundary"]

    noise_log_l = float(likelihood.noise_log_likelihood())
    log_l = [float(likelihood.log_likelihood(parameters=p)) for p in point_dicts]
    log_lr = [float(likelihood.log_likelihood_ratio(parameters=p)) for p in point_dicts]

    anchor = point_dicts[0]
    polarizations = wg.frequency_domain_strain(anchor)

    detectors_table = {}
    for ifo in ifos:
        mask = ifo.strain_data.frequency_mask
        fd_strain = ifo.strain_data.frequency_domain_strain
        psd_arr = ifo.power_spectral_density_array
        projected = ifo.get_detector_response(polarizations, anchor)
        opt_snr_sq = float(np.real(ifo.optimal_snr_squared(projected)))
        mf_snr = complex(ifo.matched_filter_snr(projected))
        detectors_table[ifo.name] = {
            "frequency_mask": [bool(v) for v in mask],
            "psd_array": [float(v) for v in psd_arr],
            "strain_real": [float(v) for v in np.real(fd_strain)],
            "strain_imag": [float(v) for v in np.imag(fd_strain)],
            "antenna_plus": float(
                ifo.antenna_response(anchor["ra"], anchor["dec"], anchor["geocent_time"], anchor["psi"], "plus")
            ),
            "antenna_cross": float(
                ifo.antenna_response(anchor["ra"], anchor["dec"], anchor["geocent_time"], anchor["psi"], "cross")
            ),
            "time_delay_from_geocenter": float(
                ifo.time_delay_from_geocenter(anchor["ra"], anchor["dec"], anchor["geocent_time"])
            ),
            "projected_real": [float(v) for v in np.real(projected)],
            "projected_imag": [float(v) for v in np.imag(projected)],
            "optimal_snr_squared": opt_snr_sq,
            "matched_filter_snr_real": float(np.real(mf_snr)),
            "matched_filter_snr_imag": float(np.imag(mf_snr)),
            "noise_log_likelihood": float(
                np.real(GravitationalWaveTransient(InterferometerList([ifo]), wg).noise_log_likelihood())
            ),
        }

    result = {
        "schema_version": SCHEMA_VERSION,
        "case": "synthetic_gw_psd",
        "profile": profile,
        "legacy_psd_normalization": legacy_psd,
        "psd_normalization_reference": (
            "bilby/gw/detector/interferometer.py:_window_power_correction at commit 4d9b8b874cb944712305da7cbf62c0b844483fa3"
            if legacy_psd
            else "standard unscaled PSD (BILBY_INCORRECT_PSD_NORMALIZATION=FALSE)"
        ),
        "duration": duration,
        "sampling_frequency": sampling_frequency,
        "start_time": start_time,
        "roll_off": roll_off,
        "window": "tukey",
        "window_factor": float(ifos[0].strain_data.window_factor),
        "minimum_frequency": minimum_frequency,
        "maximum_frequency": maximum_frequency,
        "psd_level": psd_level,
        "time_reference_frame": "geocentric_gps",
        "observation_unit": "strain",
        "frequency_unit": "Hz",
        "psd_unit": "strain^2 / Hz",
        "construction": "Deterministic synthetic H1/L1 time-domain strain with analytic toy FD polarizations (no LAL)",
        "likelihood_normalization": "unnormalized_gw_gaussian_inner_product",
        "parameters": param_names,
        "points": [[p[k] for k in param_names] for p in point_dicts],
        "point_classifications": classifications,
        "frequency_array": [float(v) for v in ifos[0].strain_data.frequency_array],
        "anchor_h_plus_real": [float(v) for v in np.real(polarizations["plus"])],
        "anchor_h_plus_imag": [float(v) for v in np.imag(polarizations["plus"])],
        "anchor_h_cross_real": [float(v) for v in np.real(polarizations["cross"])],
        "anchor_h_cross_imag": [float(v) for v in np.imag(polarizations["cross"])],
        "noise_log_likelihood": noise_log_l,
        "log_likelihood": log_l,
        "log_likelihood_ratio": log_lr,
        "detectors": detectors_table,
    }
    return result


def case_dynesty_regression_result(bilby, np, profile):
    case = "dynesty_regression_result"
    random_seed = 20261361
    x = [-1.0, 0.0, 1.5, 2.0, 3.0]
    y = [-1.625, -0.25, 1.875, 2.125, 3.625]
    sigma = 0.5
    prior_mean = [0.25, 0.5]
    prior_std = [1.25, 0.75]
    injection = {"slope": 1.25, "intercept": -0.25, "sigma": sigma}
    x_array = np.array(x)
    y_array = np.array(y)

    def gaussian_log_likelihood(residual, noise):
        return float(-0.5 * np.sum((residual / noise) ** 2) - len(x) * math.log(noise * math.sqrt(math.tau)))

    # A finite noise likelihood makes Bilby sample and store the likelihood ratio.
    class LineLikelihood(bilby.core.likelihood.Likelihood):
        def __init__(self):
            super().__init__()

        def log_likelihood(self, parameters=None):
            p = parameters
            model = float(p["slope"]) * x_array + float(p["intercept"])
            return gaussian_log_likelihood(y_array - model, float(p["sigma"]))

        def noise_log_likelihood(self, parameters=None):
            return gaussian_log_likelihood(y_array, sigma)

    priors = bilby.core.prior.PriorDict()
    priors["slope"] = bilby.core.prior.Gaussian(prior_mean[0], prior_std[0], name="slope", latex_label="$m$")
    priors["intercept"] = bilby.core.prior.Gaussian(prior_mean[1], prior_std[1], name="intercept", latex_label="$c$")
    priors["sigma"] = bilby.core.prior.DeltaFunction(sigma, name="sigma")

    def add_sum(sample, *args, **kwargs):
        converted = sample.copy()
        converted["sum"] = converted["slope"] + converted["intercept"]
        return converted

    logger = bilby.core.utils.logger
    level = logger.level
    logger.setLevel(logging.ERROR)
    attachments = {}
    try:
        with tempfile.TemporaryDirectory() as directory:
            bilby.core.utils.random.seed(random_seed)
            result = bilby.run_sampler(
                likelihood=LineLikelihood(),
                priors=priors,
                sampler="dynesty",
                nlive=40,
                dlogz=0.5,
                sample="rwalk",
                npool=1,
                seed=random_seed,
                outdir=directory,
                label="regression",
                save=False,
                resume=False,
                check_point=False,
                check_point_plot=False,
                print_progress=False,
                injection_parameters=dict(injection),
                conversion_function=add_sum,
                meta_data={"note": "fixture", "shape": [5], "nested": {"flag": True, "none": None}},
            )
            # Fix the fields that depend on the machine or the clock, so that
            # the files regenerate with the same content.
            result.outdir = "outdir"
            result.sampling_time = 1.5
            result.sampler_kwargs["print_func"] = None
            for extension in ("json", "hdf5"):
                filename = f"{case}.{extension}"
                result.save_to_file(filename=filename, outdir=directory, extension=extension, overwrite=True)
                attachments[extension] = (filename, Path(directory, filename).read_bytes())
            reread = {
                extension: bilby.core.result.read_in_result(filename=str(Path(directory, filename)))
                for extension, (filename, _) in attachments.items()
            }
    finally:
        logger.setLevel(level)

    posterior = result.posterior
    nested = result.nested_samples
    def same_table(one, other):
        return set(one.columns) == set(other.columns) and all(
            np.array_equal(one[name].to_numpy(), other[name].to_numpy()) for name in one.columns
        )

    for extension, other in reread.items():
        if not same_table(other.posterior, posterior) or not same_table(other.nested_samples, nested):
            raise ValueError(f"the {extension} result file does not read back as it was written")
    if result.outdir != "outdir" or not result.use_ratio:
        raise ValueError("the result does not have the expected outdir and likelihood ratio settings")

    def column_means(table):
        return {name: float(table[name].mean()) for name in table.columns}

    def row(table, index):
        return {name: float(table[name].iloc[index]) for name in table.columns}

    weights = nested["weights"].to_numpy()
    return {
        "schema_version": SCHEMA_VERSION,
        "case": case,
        "profile": profile,
        "construction": (
            "Seeded dynesty run of the linear regression with a fixed noise level, saved by Bilby as JSON and HDF5"
        ),
        "random_seed": random_seed,
        "normalized_fields": ["outdir", "sampling_time", "sampler_kwargs.print_func"],
        "x": x,
        "y": y,
        "prior_mean": prior_mean,
        "prior_std": prior_std,
        "label": result.label,
        "sampler": result.sampler,
        "version": result.version,
        "outdir": result.outdir,
        "use_ratio": bool(result.use_ratio),
        "search_parameter_keys": list(result.search_parameter_keys),
        "fixed_parameter_keys": list(result.fixed_parameter_keys),
        "parameter_labels": list(result.parameter_labels),
        "posterior_columns": list(posterior.columns),
        "posterior_rows": len(posterior),
        "nested_columns": list(nested.columns),
        "nested_rows": len(nested),
        "nested_weight_sum": float(weights.sum()),
        "nested_weighted_mean": [
            float((weights * nested[name].to_numpy()).sum() / weights.sum()) for name in result.search_parameter_keys
        ],
        "log_evidence": float(result.log_evidence),
        "log_evidence_err": float(result.log_evidence_err),
        "log_noise_evidence": float(result.log_noise_evidence),
        "log_bayes_factor": float(result.log_bayes_factor),
        "information_gain": float(result.information_gain),
        "num_likelihood_evaluations": int(result.num_likelihood_evaluations),
        "sampling_time": float(result.sampling_time),
        "sampler_nlive": int(result.sampler_kwargs["nlive"]),
        "sampler_sample": str(result.sampler_kwargs["sample"]),
        "sampler_dlogz": float(result.sampler_kwargs["dlogz"]),
        "meta_data_note": result.meta_data["note"],
        "files": {
            extension: {"file": filename, "sha256": hashlib.sha256(payload).hexdigest()}
            for extension, (filename, payload) in attachments.items()
        },
        "injection_parameters": {name: float(value) for name, value in result.injection_parameters.items()},
        "posterior_mean": column_means(posterior),
        "posterior_first": row(posterior, 0),
        "posterior_last": row(posterior, -1),
        "nested_first": row(nested, 0),
        "nested_last": row(nested, -1),
        ATTACHMENTS: dict(attachments.values()),
    }


CASE_BUILDERS = {
    "gaussian_regression": case_gaussian_regression,
    "sampled_noise_regression": case_sampled_noise_regression,
    "scalar_and_correlated_gaussian_prior": case_scalar_and_correlated_gaussian_prior,
    "dirichlet_prior": case_dirichlet_prior,
    "nested_conditional_prior": case_nested_conditional_prior,
    "half_box_constraint": case_half_box_constraint,
    "gaussian_mixture": case_gaussian_mixture,
    "synthetic_gw_psd": case_synthetic_gw_psd,
    "dynesty_regression_result": case_dynesty_regression_result,
}


def export(profile, output):
    bilby, commit, bilby_version, python_version, dependencies = installed_oracle(profile)

    import numpy as np

    spec = PROFILES[profile]
    output.mkdir(parents=True, exist_ok=True)

    fixtures_manifest = {}
    for case in spec["cases"]:
        filename = f"{case}.toml"
        data = CASE_BUILDERS[case](bilby, np, profile)
        for attachment, content in data.pop(ATTACHMENTS, {}).items():
            (output / attachment).write_bytes(content)
        payload = toml_document(data).encode("utf-8")
        (output / filename).write_bytes(payload)
        fixtures_manifest[case] = {
            "file": filename,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "bilby_commit": commit,
        "bilby_version": bilby_version,
        "python_version": python_version,
        "legacy_psd_normalization": spec["legacy_psd_normalization"],
        "dependencies": dependencies,
        "fixtures": fixtures_manifest,
    }
    (output / MANIFEST_NAME).write_bytes(toml_document(manifest).encode("utf-8"))


def verify(profile, output):
    spec = PROFILES[profile]
    with (output / MANIFEST_NAME).open("rb") as file:
        manifest = tomllib.load(file)

    expected = {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "bilby_commit": spec["commit"],
        "bilby_version": spec["version"],
        "python_version": PYTHON_VERSION,
        "legacy_psd_normalization": spec["legacy_psd_normalization"],
    }
    for key, value in expected.items():
        actual = manifest.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"manifest {key} must equal {value!r}, found {actual!r}")

    dependencies = manifest.get("dependencies")
    if not isinstance(dependencies, dict):
        raise ValueError("manifest is missing its dependencies table")
    for name, expected_dependency in locked_dependency_versions(profile).items():
        actual = dependencies.get(name)
        if actual != expected_dependency:
            raise ValueError(
                f"manifest dependencies.{name} must equal uv.lock version "
                f"{expected_dependency!r}, found {actual!r}"
            )

    fixtures = manifest.get("fixtures")
    if not isinstance(fixtures, dict):
        raise ValueError("manifest is missing its fixtures table")
    expected_cases = set(spec["cases"])
    if set(fixtures.keys()) != expected_cases:
        raise ValueError(
            f"manifest fixtures keys {sorted(fixtures.keys())} do not match expected {sorted(expected_cases)}"
        )

    for case in spec["cases"]:
        entry = fixtures[case]
        if not isinstance(entry, dict):
            raise ValueError(f"manifest fixtures.{case} must be a table")
        filename = entry.get("file")
        expected_filename = f"{case}.toml"
        if filename != expected_filename:
            raise ValueError(f"manifest fixtures.{case}.file must equal {expected_filename!r}, found {filename!r}")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"manifest fixtures.{case}.sha256 must contain 64 lowercase hexadecimal digits")
        fixture_path = output / filename
        if not fixture_path.is_file():
            raise ValueError(f"missing fixture file {fixture_path}")
        payload = fixture_path.read_bytes()
        actual_digest = hashlib.sha256(payload).hexdigest()
        if actual_digest != digest:
            raise ValueError(f"{filename} SHA-256 mismatch: expected {digest}, found {actual_digest}")
        data = tomllib.loads(payload.decode("utf-8"))
        if (
            type(data.get("schema_version")) is not int
            or data["schema_version"] != SCHEMA_VERSION
            or data.get("case") != case
            or data.get("profile") != profile
        ):
            raise ValueError(f"{filename} schema, case or profile is incompatible")
        for kind, attachment in data.get("files", {}).items():
            attachment_path = output / attachment["file"]
            if not attachment_path.is_file():
                raise ValueError(f"missing {kind} file {attachment_path} of {filename}")
            attachment_digest = hashlib.sha256(attachment_path.read_bytes()).hexdigest()
            if attachment_digest != attachment["sha256"]:
                raise ValueError(
                    f"{attachment['file']} SHA-256 mismatch: expected {attachment['sha256']}, "
                    f"found {attachment_digest}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="verify an existing export offline")
    args = parser.parse_args()
    try:
        if not args.verify:
            export(args.profile, args.output)
        verify(args.profile, args.output)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{args.profile}: {error}\n")
    action = "Verified" if args.verify else "Exported"
    print(f"{action} {args.profile} ({len(PROFILES[args.profile]['cases'])} fixtures) in {args.output}")


if __name__ == "__main__":
    main()
