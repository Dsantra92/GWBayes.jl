# Bilby.jl

Bilby.jl is a Julia package for Bayesian inference, with gravitational-wave
workflows designed for numerical comparison with Python Bilby.

The core defines a Bayesian problem from a likelihood and named priors,
evaluates its densities, and specifies the result that sampler backends
return. Loading [Turing](https://turinglang.org) adds the first backend, with
NUTS and Metropolis-Hastings sampling.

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

## Sampling with Turing

Bilby samples with Turing 0.49 once both packages are loaded. Turing exports
the distributions used below.

```julia
using Bilby, LinearAlgebra, Turing

result = run_sampler(problem; sampler = NUTS(), seed = 1, draws = 1_000, chains = 4)

result.posterior.parameters.slope  # 4000 draws, with a mean near 1.25
result.posterior.chain             # the chain of each draw, 1 to 4
result.posterior.iteration         # its iteration within the chain
result.native                      # the chain that Turing returned
```

`draws` counts the kept iterations of each chain. The chains run one after
another from the same generator, so a seed reproduces the result. Other
keywords, such as `progress = false`, go to `Turing.sample`. The posterior
table stacks the chains and adds the columns `log_likelihood`, `log_prior`,
`chain` and `iteration`. Fixed parameters appear as constant columns. Markov
chain samplers estimate no evidence, so `result.evidence.log_evidence` is
`missing` and `require = :evidence` fails before sampling.

`Bilby.turing_model(problem)` returns the model that Bilby samples. It draws
the sampled parameters from the prior as one named tuple `θ`, so the native
chain holds them under that name and `result.native[@varname(θ.slope)]` reads
one of them. Turing samples each parameter in unconstrained coordinates and
includes the Jacobian of that transform.

A Turing model of your own is sampled the same way. Write a prior that Bilby's
independent priors cannot express, such as one parameter bounded by another,
as a model and add a Bilby likelihood with `@addlogprob!`.

```julia
@model function regression(likelihood)
    slope ~ Normal(0.25, 1.25)
    intercept ~ Normal(0.5, 0.75)
    sigma ~ Uniform(0.1, 2.0)
    @addlogprob! log_likelihood(likelihood, (; slope, intercept, sigma))
end

model = regression(ObservationLikelihood(line, y))
result = run_sampler(model; sampler = NUTS(1_000, 0.95), seed = 2, draws = 1_000, chains = 4)
```

The log prior and log likelihood columns of such a result are the values that
Turing recorded. A posterior that presses against a prior bound, as the noise
level does here, can need a target acceptance above the default 0.8 to avoid
divergent transitions. Check `sum(result.native[:numerical_error])`.

NUTS differentiates the model. A likelihood that cannot be differentiated,
such as one that calls a C library, declares this with
`Bilby.is_differentiable(::MyLikelihood) = false`. Bilby then rejects NUTS for
it, and `sampler = MH()` samples it without gradients, proposing from the
prior. Bilby cannot make this check for a Turing model of your own.

Bilby runs `NUTS` and `MH` only, and neither accepts a Bilby prior with
discrete parameters. An `LKJ` prior can fail under NUTS in the pinned
packages, with or without Bilby, when a trajectory reaches a singular matrix.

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

The problem and result contracts and the Turing extension were added after
those checks. They have so far run on macOS arm64 with Julia 1.13.3 only, the
extension with Turing 0.49.0 from the generic integration environment.

The core tests verify checked-in fixtures from two Python Bilby revisions
using Julia alone, and compare the Bilby.jl densities with them. See the
[Python reference harness](validation/python/README.md) to regenerate the
fixtures or check their hashes.

The [generic integration environment](test/environments/README.md) pins
Turing, BAT, NestedSamplers, and HDF5 separately from the core, and runs the
sampler tests.

See the [implementation plan](.omo/plans/bilby-jl-implementation.md) for the
ordered work packages, reference revisions, and acceptance tests.
