# Python Bilby reference fixtures

The reference harness uses two independent uv projects with Python 3.12.12.
Each lock pins the Git source revision and the resolved runtime dependencies
used to generate deterministic synthetic fixtures.

| Profile | Python Bilby revision | PSD normalization |
| --- | --- | --- |
| `stable` | [v2.8.3](https://github.com/bilby-dev/bilby/commit/4d9b8b874cb944712305da7cbf62c0b844483fa3) | Default (`BILBY_INCORRECT_PSD_NORMALIZATION=FALSE`) |
| `main` | [Pinned upstream main, 3.1.0.dev12+g8ee582ac1](https://github.com/bilby-dev/bilby/commit/8ee582ac16e4d77edbb9cf1955c3870fb6a8623c) | Default (legacy flag removed) |
| `stable_legacy_psd` | [v2.8.3](https://github.com/bilby-dev/bilby/commit/4d9b8b874cb944712305da7cbf62c0b844483fa3) | Opt-in legacy (`BILBY_INCORRECT_PSD_NORMALIZATION=TRUE`) |

## Fixture cases

Both `stable` and `main` export 8 deterministic synthetic cases:

1. `gaussian_regression`: linear regression with known noise, normalized Gaussian priors, conjugate posterior mean/covariance, and log evidence.
2. `sampled_noise_regression`: linear regression with sampled `sigma`, including valid, boundary, and invalid support points.
3. `scalar_and_correlated_gaussian_prior`: scalar `TruncatedGaussian` and 2D correlated `MultivariateGaussianDist` densities and unit-cube transforms.
4. `dirichlet_prior`: 3-component symmetric `DirichletPriorDict` simplex densities and stick-breaking cube transforms.
5. `nested_conditional_prior`: `ConditionalPriorDict` (`x ~ Uniform(0,1)`, `y|x ~ Uniform(0,x)`) vs uniform-triangle analytic moments.
6. `half_box_constraint`: constrained `PriorDict` (`0 < x < 0.5`) evaluated with `normalized=True` and `normalized=False` (seeded deterministically).
7. `gaussian_mixture`: separated 2-mode 2D Gaussian mixture likelihood over `Uniform(-6, 6)^2` with exact `erf`-based log evidence.
8. `synthetic_gw_psd`: synthetic H1/L1 time-domain strain with Tukey window, analytic toy frequency-domain waveform (no LAL dependency), explicit real/imag complex arrays, antenna factors, site delays, SNR, and log-likelihoods.

`stable_legacy_psd` exports `synthetic_gw_psd` under `BILBY_INCORRECT_PSD_NORMALIZATION=TRUE` to verify the opt-in `window_factor` scaling on PSD, SNR, and log-likelihoods.

## Regenerate

Run from the repository root with uv 0.10.7 and Git. On Linux arm64, the
stable environment also needs a C compiler and C library headers for
`bilby-cython`. The commands use the optional `rtk` shell wrapper.

```sh
for profile in stable main
do
  rtk uv lock --project "validation/python/$profile" --check
  rtk uv run --project "validation/python/$profile" --frozen \
    python validation/python/export_fixtures.py --profile "$profile" \
    --output "test/fixtures/generated/$profile"
done

BILBY_INCORRECT_PSD_NORMALIZATION=TRUE \
  rtk uv run --project validation/python/stable --frozen \
  python validation/python/export_fixtures.py --profile stable_legacy_psd \
  --output test/fixtures/generated/stable_legacy_psd
```

The exporter checks the installed Bilby source revision before writing.
Each profile directory contains a versioned `manifest.toml` (schema version 2)
with provenance and per-fixture SHA-256 checksums. Floating-point values are
formatted to 12 significant digits with LF line endings for reproducible hashes
across generic O(1) and GW O(1e-46) scales. With the locked environments
already installed, `--verify` checks the cache offline without regenerating it:

```sh
for profile in stable main
do
  rtk uv run --project "validation/python/$profile" --frozen --offline \
    python validation/python/export_fixtures.py --profile "$profile" \
    --output "test/fixtures/generated/$profile" --verify
done

rtk uv run --project validation/python/stable --frozen --offline \
  python validation/python/export_fixtures.py --profile stable_legacy_psd \
  --output test/fixtures/generated/stable_legacy_psd --verify
```

## Verify from Julia

Run the core suite from the repository root. The fixture checks read all
committed files and independently compute every reference quantity using Julia
standard libraries only:

```sh
rtk julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```
