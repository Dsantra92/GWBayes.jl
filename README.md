# GWBayes.jl

GWBayes.jl is a Julia package for Bayesian inference, with gravitational-wave
workflows designed for numerical comparison with Python Bilby.

The core defines a Bayesian problem from a likelihood and named priors,
evaluates its densities, transforms priors from the unit cube, and specifies
the result that sampler backends return. A backend loads with its package:
[Turing](https://turinglang.org) for NUTS and Metropolis-Hastings,
[NestedSamplers](https://github.com/TuringLang/NestedSamplers.jl) for nested
sampling with an evidence, and [BAT](https://github.com/bat/BAT.jl) for its
priors, posterior measures and nested sampling. Results are saved to HDF5
files, result files of Python Bilby are read, and a nested sampling run can
continue from a checkpoint.

```julia
using GWBayes, Distributions, LinearAlgebra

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
`GWBayes.capabilities` and `GWBayes.run_backend` for it.

## Installation

The repository uses SHA-256 object IDs, which the libgit2 library inside
Julia's package manager cannot read yet. `Pkg.add` and `Pkg.develop` with
this URL therefore fail with `unknown remote object format 'sha256'`, even
with `JULIA_PKG_USE_CLI_GIT=true`. Clone the repository with `git` 2.42 or
newer and develop it from its path:

```sh
git clone https://github.com/Dsantra92/GWBayes.jl
julia --project=path/to/your/project -e 'using Pkg; Pkg.develop(path="GWBayes.jl")'
```

Pkg then reads the package from the clone without using Git, so `using
GWBayes`, `Pkg.update` and `Pkg.test("GWBayes")` work as usual. Update the
package with `git pull` in the clone. The dependencies come from the General
registry, and the backends are added the usual way, such as
`Pkg.add("Turing")`. The package is not registered.

## Priors

A named tuple of distributions and fixed values is an independent prior. A
`ConditionalPrior` lets the prior of a parameter depend on the parameters
declared before it, and stays normalized.

```julia
prior = ConditionalPrior(x = Beta(2, 1), y = θ -> Uniform(0, θ.x))  # uniform on 0 < y < x < 1

from_unit_cube(prior, [0.25, 0.5])        # (x = 0.5, y = 0.25)
to_unit_cube(prior, (x = 0.5, y = 0.25))  # [0.25, 0.5]
cube_dimension(prior)                     # 2
```

`from_unit_cube` maps unit-cube coordinates to a parameter point in declared
order, and `to_unit_cube` inverts it. Fixed parameters take no coordinate.
The transform uses the quantile of a univariate continuous distribution, the
Cholesky factor of an `MvNormal`, and stick breaking for a `Dirichlet`, which
takes one coordinate fewer than it has weights and follows the order of
Python Bilby. It also covers products of univariate distributions. Other
multivariate distributions and discrete parameters have no transform.

A `ConstrainedPrior` restricts a prior to the points where a function returns
`true`.

```julia
box = (x = Uniform(0, 1), y = Uniform(0, 1))
inside(θ) = θ.x < 0.5
normalized = ConstrainedPrior(box, inside; acceptance = 0.5)
mask = ConstrainedPrior(box, inside; acceptance = nothing)

log_prior(normalized, (x = 0.25, y = 0.5))  # log(2)
log_prior(mask, (x = 0.25, y = 0.5))        # 0.0
```

`acceptance` is the prior mass that satisfies the constraint, and it has no
default. With it the density is normalized. With `acceptance = nothing` the
density stays that of the unrestricted prior inside the constraint, so an
evidence integrates over the unrestricted prior measure and comes out smaller
by the acceptance. `estimate_acceptance(box, inside)` estimates the mass and
its uncertainty from prior draws. A constrained prior has no unit-cube
transform, and the nested samplers reject it. Write the constraint into the
prior instead, with truncated distributions or a `ConditionalPrior` such as
the one above.

## Sampling with Turing

GWBayes samples with Turing 0.49 once both packages are loaded. Turing exports
the distributions used below.

```julia
using GWBayes, LinearAlgebra, Turing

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

`GWBayes.turing_model(problem)` returns the model that GWBayes samples. It draws
the sampled parameters from the prior as one named tuple `θ`, so the native
chain holds them under that name and `result.native[@varname(θ.slope)]` reads
one of them. Turing samples each parameter in unconstrained coordinates and
includes the Jacobian of that transform.

Turing samples independent GWBayes priors. A Turing model of your own is
sampled the same way, so write a prior in which one parameter bounds another
as a model and add a GWBayes likelihood with `@addlogprob!`. The nested samplers
below take such a prior as a `ConditionalPrior`.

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
`GWBayes.is_differentiable(::MyLikelihood) = false`. GWBayes then rejects NUTS for
it, and `sampler = MH()` samples it without gradients, proposing from the
prior. GWBayes cannot make this check for a Turing model of your own.

GWBayes runs `NUTS` and `MH` only, and neither accepts a GWBayes prior with
discrete parameters. An `LKJ` prior can fail under NUTS in the pinned
packages, with or without GWBayes, when a trajectory reaches a singular matrix.

## Nested sampling

GWBayes samples with NestedSamplers 0.9 once both packages are loaded.

```julia
using GWBayes, Distributions, LinearAlgebra, NestedSamplers

sampler = Nested(cube_dimension(problem), 1_000)  # two sampled parameters, 1000 live points
result = run_sampler(problem; sampler, seed = 1, dlogz = 0.1)

result.evidence.log_evidence      # -5.484, where the exact value is -5.452
result.evidence.log_evidence_err  # 0.056
result.weighted                   # 7537 steps of the run with their log_weight
result.posterior                  # 2657 equally weighted draws
result.posterior.iteration        # the weighted row of each draw
```

Build the sampler for `cube_dimension(problem)`, which leaves out fixed
parameters. Settings such as `dlogz`, `maxiter` and `maxcall` go to
NestedSamplers, whose default `dlogz` is 0.5. Progress output is off unless
`progress = true`. The weighted table holds the points that left the live set,
in order, followed by the final live points, and its weights sum to one. The
posterior is a rejection sample of those rows, with `chain` set to 1.
`result.native` holds the unit-cube coordinates, and the log likelihoods,
weights, evidence and evidence error as NestedSamplers reported them.

A likelihood may return `-Inf` to exclude a region. NestedSamplers counts the
starting points excluded this way as ordinary shrinkage, which raised the log
evidence by 0.19 in a test that excludes half of the prior. GWBayes replaces
that shrinkage by the valid fraction of the starting points and adds the
uncertainty of that fraction to the evidence error. `result.native.excluded`
counts those points.

NestedSamplers 0.9 refits its bounding ellipsoids only when a call counter
lands exactly on the refit interval, and the counter often steps over it. The
stale bounds cost likelihood calls and can end a run with the error "Couldn't
generate a proper point". In a regression with a sampled noise level and 1,000
live points, the default took about 400,000 likelihood calls per run and
failed for 1 of 20 seeds. `Nested(3, 1_000; update_interval = 0.1)` took about
22,000 calls without a failure, and its mean evidence error over those seeds
was -0.003 ± 0.031. With 500 live points and the default interval, the mean
evidence error of that problem was -0.07 ± 0.04.

## BAT

Loading BAT 5.2 converts GWBayes problems to BAT.

```julia
using BAT, GWBayes, Distributions, LinearAlgebra, NestedSamplers

GWBayes.bat_prior(problem)                  # distprod(slope = Normal(0.25, 1.25), intercept = Normal(0.5, 0.75))
posterior = GWBayes.bat_posterior(problem)  # a BAT posterior measure

algorithm = EllipsoidalNestedSampling(num_live_points = 1_000, dlogz = 0.1)
result = run_sampler(problem; sampler = algorithm, seed = 1)
result.evidence.log_evidence  # -5.485 ± 0.056
result.native                 # the evaluated measure that BAT returned
```

`GWBayes.bat_prior` builds the prior of the sampled parameters with `distprod`,
and a `ConditionalPrior` with `distbind`. Fixed parameters stay out of it, and
`GWBayes.bat_posterior` adds them back before the likelihood runs. BAT's
`distbind` takes one conditional level, so every conditional prior may depend
only on parameters with unconditional priors, which then come first in the
BAT prior. NestedSamplers samples deeper chains with GWBayes's own transform.
BAT's transform from the unit cube gives the same points as GWBayes's for the
tested priors, except that it breaks the Dirichlet stick from the other end,
which mirrors those coordinates.

`run_sampler` runs BAT's `EllipsoidalNestedSampling`, which BAT marks as
experimental and which needs NestedSamplers loaded. All settings belong to the
algorithm. The result has the same layout as a NestedSamplers result and the
same correction for `-Inf` starting points. BAT prints its progress and
evaluates every sample a second time. Sample with any other BAT algorithm
through BAT itself, as `bat_sample(GWBayes.bat_posterior(problem), algorithm)`.

## Result files

`save_result` and `load_result` store a result in an HDF5 file once
[HDF5](https://github.com/JuliaIO/HDF5.jl) is loaded.

```julia
using GWBayes, HDF5

result = add_derived(result; total = θ -> θ.slope + θ.intercept)
save_result("run.h5", result)
loaded = load_result("run.h5")

loaded.posterior.parameters.total  # the derived column
loaded.evidence.log_evidence       # as it was estimated
loaded.provenance.seed             # 1
```

`add_derived` adds columns that are computed from the parameters of each row,
and the result records them as derived. The file holds the posterior and
weighted samples, the evidence, the sampled, fixed and derived parameter
names, and the provenance with the settings, the seed and the state of the
generator before the run. A fixed parameter is stored once. Evidence fields
that are `missing` are left out. The backend's own object, `result.native`,
is not stored.

The file follows schema version 1 of the format `gwbayes.jl/result` and carries
a SHA-256 checksum of its names, types, shapes and values. `load_result`
verifies the checksum and refuses a file of another format or of a later
schema version. Arrays are stored with one sample per row, as h5py reports
them. `save_result` writes to a temporary file and moves it into place, and
replaces an existing file only with `overwrite = true`.

Metadata must be plain data: numbers, strings, symbols, arrays, tuples, named
tuples and dictionaries with text keys. A sampler setting that is not plain
data, such as a function, is stored as its description and loads as a
`GWBayes.Opaque`.

`read_python_result` reads a result that Python Bilby saved as JSON or, with
HDF5 loaded, as HDF5. It reads data only and refuses pickle files.

```julia
result = read_python_result("outdir/label_result.json")
save_result("label.h5", result)
```

The columns that `search_parameter_keys` names become the sampled parameters,
those of `fixed_parameter_keys` the fixed ones, and other columns, such as
converted parameters, derived ones. Nested samples with a `weights` column
become the weighted samples. With `use_ratio`, Python Bilby stores log
likelihood ratios, and the reader adds the noise evidence so that the log
likelihoods are absolute as in every GWBayes.jl result. Evidence values of
`NaN` become `missing`. The sampler settings, and the Bilby version, labels,
injection parameters, priors and `meta_data` in the metadata, are kept as
nested data. The reader is tested on result files of dynesty runs from Bilby
2.8.3 and from the pinned upstream revision 3.1.0.dev12.

## Checkpoints

A nested sampling run with NestedSamplers can write its state to a file and
continue from it after an interruption.

```julia
using GWBayes, HDF5, NestedSamplers

result = run_sampler(problem; sampler, seed = 1, dlogz = 0.1, checkpoint = "run.checkpoint.h5")
```

The run writes a checkpoint every ten minutes. When the same call runs again
after an interruption, it continues from the file. The file is removed when
the run completes. `GWBayes.CheckpointPlan(path; seconds, iterations, resume,
keep, callback)` sets the interval in seconds or in iterations, starts anew
with `resume = false`, keeps the file with `keep = true`, and calls
`callback(path, iteration)` after each checkpoint.

A checkpoint holds the live points, the points that left the live set, the
bounds, the proposal scale, the evidence sums and the state of the generator.
It follows schema version 1 of the format `gwbayes.jl/checkpoint` with a
checksum, and each write replaces the file in one move. A run needs a seed,
or a `Random.Xoshiro` generator, so that its generator state can be stored.

A run refuses a checkpoint that it cannot continue, with an error that names
the difference: another parameter set, prior or fixed value, a likelihood
that gives other values at eight probe points, which finds changed data,
another sampler configuration, seed or NestedSamplers version, a file of
another format or schema version, and a file that is truncated or fails its
checksum. The stopping settings `dlogz`, `maxiter`, `maxcall` and `maxlogl`
may change between the interrupted and the continued run. A checkpoint from
another minor version of Julia is continued with a warning.

In the tests, a process that is killed after a checkpoint and a new process
that continues from it give the same weighted samples, posterior draws,
evidence and likelihood count as an uninterrupted run. That holds on the same
versions of Julia and NestedSamplers, where a run is repeatable from its seed.
Turing and BAT runs have no checkpoints.

The core supports Julia 1.x starting at 1.10. Run these commands from the
repository root to load the package and run its tests.

```sh
rtk julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(); using GWBayes'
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

The problem and result contracts, the structured priors, the sampler
extensions, the result files and the checkpoints were added after those
checks. They have so far run on macOS arm64 with Julia 1.13.3 only, the
extensions with Turing 0.49.0, NestedSamplers 0.9.0, BAT 5.2.2 and HDF5 0.17.4
from the generic integration environment.

The core tests verify checked-in fixtures from two Python Bilby revisions
using Julia alone, and compare the GWBayes.jl densities with them. See the
[Python reference harness](validation/python/README.md) to regenerate the
fixtures or check their hashes.

The [generic integration environment](test/environments/README.md) pins
Turing, BAT, NestedSamplers, and HDF5 separately from the core, and runs the
sampler, result file and checkpoint tests.

See the [implementation plan](.omo/plans/gwbayes-jl-implementation.md) for the
ordered work packages, reference revisions, and acceptance tests.
