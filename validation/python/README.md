# Python Bilby reference fixtures

The reference harness uses two independent uv projects with Python 3.12.12.
Each lock pins the Git source revision and the resolved runtime dependencies
used for the Gaussian regression fixture.

| Profile | Python Bilby revision |
| --- | --- |
| `stable` | [v2.8.3](https://github.com/bilby-dev/bilby/commit/4d9b8b874cb944712305da7cbf62c0b844483fa3) |
| `main` | [Pinned upstream main, 3.1.0.dev12+g8ee582ac1](https://github.com/bilby-dev/bilby/commit/8ee582ac16e4d77edbb9cf1955c3870fb6a8623c) |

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
```

The exporter checks the installed Bilby source revision before writing.
Each profile directory contains a versioned TOML manifest with provenance and
the SHA-256 of its fixture. Computed values are rounded to 11 decimal
places, with LF line endings for reproducible hashes. With the locked
environment already installed, `--verify` checks the cache without
regenerating it.

Clean exports on macOS arm64 and Linux arm64 reproduced both manifests and
fixtures byte for byte.

```sh
for profile in stable main
do
  rtk uv run --project "validation/python/$profile" --frozen --offline \
    python validation/python/export_fixtures.py --profile "$profile" \
    --output "test/fixtures/generated/$profile" --verify
done
```

## Verify from Julia

Run the core suite from the repository root. The fixture check reads the
committed files using Julia standard libraries.

```sh
rtk julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

The fixture fixes the observations, noise standard deviation, and parameter
order `slope`, `intercept`. It records Bilby's normalized Gaussian likelihood
and prior at fixed points, plus the conjugate posterior mean, covariance, and
absolute log evidence. Julia independently evaluates these quantities.
