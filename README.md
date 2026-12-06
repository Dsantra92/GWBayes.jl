# Bilby.jl

Bilby.jl is a Julia package for Bayesian inference, with gravitational-wave
workflows designed for numerical comparison with Python Bilby.

The core defines a Bayesian problem from a likelihood and named priors,
evaluates its densities, and specifies the result that sampler backends
return. No sampler backend ships with the core yet.

```julia
using Bilby, Distributions, LinearAlgebra

x = [-1.0, 0.0, 1.5, 2.0, 3.0]
y = [-1.625, -0.25, 1.875, 2.125, 3.625]
line(θ) = MvNormal(θ.slope .* x .+ θ.intercept, θ.sigma^2 * I)

problem = BayesianProblem(
    ObservationLikelihood(line, y),
    (slope = Normal(0.25, 1.25), intercept = Normal(0.5, 0.75), sigma = 0.5),
)

θ = (slope = 1.25, intercept = -0.25)
log_likelihood(problem, θ)  # -1.3477
log_prior(problem, θ)       # -2.5933
```

A prior entry is a distribution for a sampled parameter or a plain value for a
fixed one. A likelihood is any function of the named parameters that returns a
log likelihood, or an `ObservationLikelihood` whose model returns a
distribution over the observations. `run_sampler(problem; sampler, seed)`
returns a `SamplingResult` with posterior draws as a
[Tables.jl](https://tables.juliadata.org) table, optional weighted samples,
evidence and provenance. A backend supports a sampler type by defining
`Bilby.capabilities` and `Bilby.run_backend` for it.

The core supports Julia 1.x starting at 1.10. Run these commands from the
repository root to load the package and run its tests.

```sh
rtk julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(); using Bilby'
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

The problem and result contracts were added after those checks. They have so
far run on macOS arm64 with Julia 1.13.3 only.

The core tests verify checked-in fixtures from two Python Bilby revisions
using Julia alone, and compare the Bilby.jl densities with them. See the
[Python reference harness](validation/python/README.md) to regenerate the
fixtures or check their hashes.

The [generic integration environment](test/environments/README.md) pins
Turing, BAT, NestedSamplers, and HDF5 separately from the core.

See the [implementation plan](.omo/plans/bilby-jl-implementation.md) for the
ordered work packages, reference revisions, and acceptance tests.
