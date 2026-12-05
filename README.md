# Bilby.jl

Bilby.jl is a Julia package for Bayesian inference, with gravitational-wave
workflows designed for numerical comparison with Python Bilby.

The core currently provides the `Bilby` package entry point and supports Julia
1.x starting at 1.10. Run these commands from the repository root to load the
package and run its tests.

```sh
rtk julia --startup-file=no --project=. -e 'using Bilby'
rtk julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

The commands use the optional `rtk` wrapper. Run `julia` directly wherever
`rtk` is unavailable.

The core CI matrix covers Julia 1.10.0 and the latest stable Julia 1.x
on macOS arm64 and Linux x86_64. The initial local checks used fresh copies
of the package and clean depots. The Julia 1.10.0 tests also passed with
`JULIA_PKG_OFFLINE=true`.

| Platform | Julia versions that passed |
| --- | --- |
| macOS arm64 | 1.10.0, 1.13.3 |
| Linux x86_64 (emulated containers) | 1.10.14, 1.13.3 |

The core tests verify checked-in Gaussian regression fixtures from two Python
Bilby revisions using Julia alone. See the [Python reference harness](validation/python/README.md)
to regenerate the fixtures or check their hashes.

The [generic integration environment](test/environments/README.md) pins
Turing, BAT, NestedSamplers, and HDF5 separately from the core.

See the [implementation plan](.omo/plans/bilby-jl-implementation.md) for the
ordered work packages, reference revisions, and acceptance tests.
