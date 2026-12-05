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

### Verification scope

A fresh installation and combined import passed on macOS arm64 and in an
emulated Linux x86_64 container. Dependencies emitted warnings about
undeclared imports. On macOS, the bootstrap and core tests also passed offline
after moving the checkout and reusing the same depot. The load check skips
new precompiled caches and uses minimal optimization. Full precompilation,
sampler behavior, prior transforms and result round trips remain unverified.

## Gravitational waves

The generic environment does not include LALSuite or native waveform
packages. Separate environments will need installation and numerical
checks before those backends can be supported.
