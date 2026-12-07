# Optional Julia environments

## Generic inference

Use Julia **1.13.3** to reproduce the [generic environment](generic/Project.toml).
Its [manifest](generic/Manifest.toml) records the full dependency graph.
These packages are optional and stay outside the core runtime dependencies.

| Package | Version |
| --- | --- |
| GWBayes | 0.1.0 from this checkout |
| BAT | 5.2.2 |
| HDF5 | 0.17.4 |
| NestedSamplers | 0.9.0 |
| Turing | 0.49.0 |

From the repository root, run the following commands in a POSIX shell.
The first command installs the locked dependencies. The second checks that
the packages load together and prints their versions and GWBayes's source path.

```sh
JULIA_LOAD_PATH=@:@stdlib JULIA_PKG_PRECOMPILE_AUTO=0 \
  rtk julia --startup-file=no --project=. validation/instantiate_env.jl test/environments/generic
JULIA_LOAD_PATH=@:@stdlib \
  rtk julia --startup-file=no --project=test/environments/generic --compiled-modules=existing -O0 \
  -e 'import GWBayes, Turing, BAT, NestedSamplers, HDF5; @show pathof(GWBayes); @show pkgversion.((Turing, BAT, NestedSamplers, HDF5))'
```

To repeat the clean install, set `JULIA_DEPOT_PATH` to an empty directory
followed by `:` for both commands. The trailing separator keeps Julia's
system depots available. The bootstrap requires the exact Julia version
recorded in the lock and rejects a missing or stale manifest. Keep the
directory layout intact so that `../../..` resolves to this checkout.

### Integration tests

The integration tests sample with the locked packages and compare the
posteriors and evidences with analytic or quadrature results.

```sh
JULIA_LOAD_PATH=@:@stdlib \
  rtk julia --startup-file=no --project=test/environments/generic test/integration/generic.jl --suite smoke
```

The tests come in six groups, `turing`, `nested`, `bat`, `gate`, `storage`
and `checkpoint`. `--only nested,bat` runs the named groups. Both suites use
fixed seeds. `--suite smoke` takes about two minutes after precompilation,
and `--suite statistical` a little over three minutes.
The `storage` and `checkpoint` groups are the same in both suites.

| | Smoke | Statistical |
| --- | --- | --- |
| NUTS | 2 chains of 1,000 draws | 4 chains of 36,000 draws |
| Nested sampling | 1 seed, 400 live points, `dlogz = 0.1` | 20 seeds, 1,000 live points, `dlogz = 0.05` |

The statistical suite requires R̂ ≤ 1.01, bulk and tail effective sample
sizes of at least 400, and each posterior mean within 0.05 posterior standard
deviations of the truth, counting the 95% Monte Carlo interval. For nested
sampling it requires the mean evidence error over the seeds within 0.1 log
units, counting its 95% interval, and allows at most 5% of the runs of a case
to end in a sampler error. Both suites require zero divergent transitions.

The Turing tests cover fixed and sampled noise, a correlated prior, a
dependent prior written as a Turing model, and a likelihood that calls C and
is sampled with Metropolis-Hastings. They compare the pointwise prior,
likelihood and transformed density including its Jacobian with the Python
Bilby fixtures.

The nested tests run NestedSamplers on the regression with fixed and sampled
noise, truncated and uniform marginals, a correlated Gaussian prior, a
Dirichlet prior, two conditional priors, and a half box that is either
written as a normalized prior or cut out by the likelihood. The evidence of
the fixed-noise regression comes from the Python Bilby fixtures and the
others from closed forms or quadrature. The tests also compare one run with
the same run through NestedSamplers alone.

The BAT tests compare BAT's unit-cube transform and prior density with GWBayes's
for independent and conditional priors, and run BAT's nested sampling on five
of the cases above. The gate tests sample the regression with independent and
with correlated Gaussian priors through NUTS, NestedSamplers and BAT, and
compare the posterior moments of the three with each other and the evidences
of the two nested samplers. They also save the result of each backend to an
HDF5 file and require that it loads as it was written.

The storage tests write results to HDF5 and read them back: weighted and
unweighted samples, array-valued, fixed and derived columns, empty and
infinite evidence fields, settings, metadata and the generator state. They
read the JSON and HDF5 result files that Python Bilby 2.8.3 and the pinned
upstream revision wrote, compare them with the values that Python Bilby
reported, and convert them to result files. They also check the errors for
truncated and changed files, other formats and schema versions, and shapes
that disagree with the schema.

The checkpoint tests interrupt a NestedSamplers run after a checkpoint and
continue it, and require the weighted samples, posterior draws, evidence and
likelihood count of the uninterrupted run, bit for bit. One test kills the
sampling process with `SIGKILL` right after a checkpoint and continues in a
new process. The cases cover single and multiple bounding ellipsoids, no
bounds, and the rejection, random walk, random stagger and slice proposals.
The tests also check that a run refuses a checkpoint with other data, another
prior, sampler, seed, NestedSamplers version, format or schema version, and a
truncated or changed file, and leaves that file as it was.

In the statistical suite the largest mean evidence error over 20 seeds was
-0.021 ± 0.029, in the fixed-noise regression through BAT. The scatter of the
evidence exceeded the reported error by up to 47%, in the conditional priors,
and the reported error covered the true evidence in 9 to 17 of the runs of a
case, where 68% of 20 is about 14. One of the 20 runs of the regression with
sampled noise ended in the NestedSamplers error "Couldn't generate a proper
point", which the [README](../../README.md#nested-sampling) explains.

### Verification scope

A fresh installation and combined import passed on macOS arm64 and in an
emulated Linux x86_64 container. Dependencies emitted warnings about
undeclared imports. On macOS, the bootstrap and core tests also passed offline
after moving the checkout and reusing the same depot. The load check skips
new precompiled caches and uses minimal optimization.

Full precompilation and both suites of all six groups passed on macOS arm64
only. Of BAT's samplers only its nested sampling runs through GWBayes. A
checkpoint continues a NestedSamplers run only. The equality of a continued
run with an uninterrupted one is tested within one version of Julia and
NestedSamplers on one machine.

## Gravitational waves

The generic environment does not include LALSuite or native waveform
packages. Separate environments will need installation and numerical
checks before those backends can be supported.
