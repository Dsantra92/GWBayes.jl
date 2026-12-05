"""Export or verify the pinned Python Bilby regression oracle."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import tomllib
from importlib import metadata
from pathlib import Path


SCHEMA_VERSION = 1
PYTHON_VERSION = "3.12.12"
PROFILES = {
    "stable": ("4d9b8b874cb944712305da7cbf62c0b844483fa3", "2.8.3"),
    "main": ("8ee582ac16e4d77edbb9cf1955c3870fb6a8623c", "3.1.0.dev12+g8ee582ac1"),
}
BILBY_REPOSITORY = "https://github.com/bilby-dev/bilby"
PSD_FLAG = "BILBY_INCORRECT_PSD_NORMALIZATION"
CASE = "gaussian_regression"
FIXTURE_NAME = f"{CASE}.toml"
MANIFEST_NAME = "manifest.toml"
PARAMETERS = ["slope", "intercept"]


def toml_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(map(toml_value, value)) + "]"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("fixture values must be finite")
        # Preserve precision below the 1e-10 comparison budget while
        # discarding roundoff at the level of the platform math libraries.
        return repr(round(value, 11))
    if isinstance(value, int):
        return str(value)
    raise TypeError(f"unsupported fixture value {value!r}")


def toml_fields(fields):
    return "".join(f"{key} = {toml_value(value)}\n" for key, value in fields.items())


def locked_dependency_versions(profile):
    lockfile = Path(__file__).resolve().parent / profile / "uv.lock"
    with lockfile.open("rb") as file:
        packages = tomllib.load(file).get("package", [])

    dependencies = {}
    for name in ("numpy", "scipy"):
        versions = [package.get("version") for package in packages if package.get("name") == name]
        if len(versions) != 1 or not isinstance(versions[0], str) or not versions[0]:
            raise ValueError(f"{profile} uv.lock must pin exactly one {name} version")
        dependencies[name] = versions[0]
    return dependencies


def installed_oracle(profile):
    python_version = platform.python_version()
    if python_version != PYTHON_VERSION:
        raise ValueError(f"expected Python {PYTHON_VERSION}, found {python_version}")
    if os.environ.get(PSD_FLAG, "FALSE").upper() != "FALSE":
        raise ValueError(f"{PSD_FLAG} must be FALSE or unset")

    expected_commit, expected_version = PROFILES[profile]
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
    if profile == "stable":
        # Require explicit likelihood arguments on the stable transition API.
        bilby.likelihood.set_parameters_as_state("FALSE")

    return bilby, commit, distribution.version, python_version, dependencies


def regression(bilby, np, profile):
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
        for name, mean, std in zip(PARAMETERS, prior_mean, prior_std, strict=True)
    ]
    parameter_points = [dict(zip(PARAMETERS, point, strict=True)) for point in points]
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

    # Marginalizing the Gaussian prior gives a Gaussian density in observation space.
    predictive_covariance = sigma**2 * np.eye(x.size) + (design * prior_std**2) @ design.T
    factor = np.linalg.cholesky(predictive_covariance)
    whitened = np.linalg.solve(factor, y - design @ prior_mean)
    log_evidence = -0.5 * (
        x.size * math.log(math.tau) + 2 * np.log(factor.diagonal()).sum() + whitened @ whitened
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "case": CASE,
        "profile": profile,
        "parameters": PARAMETERS,
        "x": x.tolist(),
        "y": y.tolist(),
        "sigma": sigma,
        "prior_mean": prior_mean.tolist(),
        "prior_std": prior_std.tolist(),
        "points": points,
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


def export(profile, output):
    bilby, commit, bilby_version, python_version, dependencies = installed_oracle(profile)

    import numpy as np

    fixture = toml_fields(regression(bilby, np, profile)).encode("utf-8")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "bilby_commit": commit,
        "bilby_version": bilby_version,
        "python_version": python_version,
        "legacy_psd_normalization": False,
        "fixture": FIXTURE_NAME,
        "sha256": hashlib.sha256(fixture).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / FIXTURE_NAME).write_bytes(fixture)
    (output / MANIFEST_NAME).write_bytes(
        (toml_fields(manifest) + "\n[dependencies]\n" + toml_fields(dependencies)).encode("utf-8")
    )


def verify(profile, output):
    with (output / MANIFEST_NAME).open("rb") as file:
        manifest = tomllib.load(file)
    expected_commit, expected_version = PROFILES[profile]
    expected = {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "bilby_commit": expected_commit,
        "bilby_version": expected_version,
        "python_version": PYTHON_VERSION,
        "legacy_psd_normalization": False,
        "fixture": FIXTURE_NAME,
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

    digest = manifest.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("manifest sha256 must contain 64 lowercase hexadecimal digits")
    fixture = (output / FIXTURE_NAME).read_bytes()
    actual_digest = hashlib.sha256(fixture).hexdigest()
    if actual_digest != digest:
        raise ValueError(f"{FIXTURE_NAME} SHA-256 mismatch: expected {digest}, found {actual_digest}")

    data = tomllib.loads(fixture.decode("utf-8"))
    if (
        type(data.get("schema_version")) is not int
        or data["schema_version"] != SCHEMA_VERSION
        or data.get("case") != CASE
        or data.get("profile") != profile
    ):
        raise ValueError(f"{FIXTURE_NAME} schema, case or profile is incompatible")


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
    print(f"{action} {args.profile} {args.output / FIXTURE_NAME}")


if __name__ == "__main__":
    main()
