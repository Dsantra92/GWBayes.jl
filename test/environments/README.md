# Optional Julia environments

## Generic inference

Use Julia **1.13.3** to reproduce the [generic environment](generic/Project.toml).
Its [manifest](generic/Manifest.toml) records the full dependency graph.
These packages are optional and stay outside the core runtime dependencies.

| Package | Version |
| --- | --- |
| Bilby | 0.1.0 from this checkout |
| BAT | 5.2.2 |
| HDF5 | 0.17.4 |
| NestedSamplers | 0.9.0 |
| Turing | 0.49.0 |

From the repository root, run the following commands in a POSIX shell.
The first command installs the locked dependencies. The second checks that
the packages load together and prints their versions and Bilby's source path.

```sh
JULIA_LOAD_PATH=@:@stdlib JULIA_PKG_PRECOMPILE_AUTO=0 \
  rtk julia --startup-file=no --project=. validation/instantiate_env.jl test/environments/generic
JULIA_LOAD_PATH=@:@stdlib \
  rtk julia --startup-file=no --project=test/environments/generic --compiled-modules=existing -O0 \
  -e 'import Bilby, Turing, BAT, NestedSamplers, HDF5; @show pathof(Bilby); @show pkgversion.((Turing, BAT, NestedSamplers, HDF5))'
```

To repeat the clean install, set `JULIA_DEPOT_PATH` to an empty directory
followed by `:` for both commands. The trailing separator keeps Julia's
system depots available. The bootstrap requires the exact Julia version
recorded in the lock and rejects a missing or stale manifest. Keep the
directory layout intact so that `../../..` resolves to this checkout.

### Integration tests

The integration tests sample with the locked packages and compare the
posteriors with analytic or quadrature results.

```sh
JULIA_LOAD_PATH=@:@stdlib \
  rtk julia --startup-file=no --project=test/environments/generic test/integration/generic.jl --suite smoke
```

`--suite smoke` runs two chains of 1,000 draws with loose margins, in about
half a minute after precompilation. `--suite statistical` runs four chains of
36,000 draws in about a minute. It requires R̂ ≤ 1.01, bulk and tail effective
sample sizes of at least 400, and each posterior mean within 0.05 posterior
standard deviations of the truth, counting the 95% Monte Carlo interval. Both
suites use fixed seeds and require zero divergent transitions.

The Turing tests cover fixed and sampled noise, a correlated prior, a
dependent prior written as a Turing model, and a likelihood that calls C and
is sampled with Metropolis-Hastings. They compare the pointwise prior,
likelihood and transformed density including its Jacobian with the Python
Bilby fixtures.

### Verification scope

A fresh installation and combined import passed on macOS arm64 and in an
emulated Linux x86_64 container. Dependencies emitted warnings about
undeclared imports. On macOS, the bootstrap and core tests also passed offline
after moving the checkout and reusing the same depot. The load check skips
new precompiled caches and uses minimal optimization.

Full precompilation and both Turing suites passed on macOS arm64 only. BAT,
NestedSamplers, their prior transforms and HDF5 result round trips remain
unverified.

## Gravitational waves

The generic environment does not include LALSuite or native waveform
packages. Separate environments will need installation and numerical
checks before those backends can be supported.
