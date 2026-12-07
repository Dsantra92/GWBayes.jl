using Distributions
using LinearAlgebra: I
using Random: Random, Xoshiro
import Tables

# Test backends. `PriorMonteCarlo` weights prior draws by their likelihood and
# fills every result field. `PriorWalk` returns prior draws as a matrix in
# sample order, like an MCMC backend without evidence.

Base.@kwdef struct PriorMonteCarlo
    draws::Int = 2_000
    likelihood_ratio::Bool = false
end

function GWBayes.capabilities(::PriorMonteCarlo)
    return SamplerCapabilities(;
        input = :likelihood, evidence = true, evidence_error = true, weighted_samples = true, discrete = true,
    )
end

function GWBayes.run_backend(rng, problem, sampler::PriorMonteCarlo; posterior_draws = 500)
    points = [rand(rng, problem.prior) for _ in 1:sampler.draws]
    evaluate = sampler.likelihood_ratio ? log_likelihood_ratio : log_likelihood
    likelihoods = [evaluate(problem, point) for point in points]
    normalized = GWBayes.normalize_log_weights(likelihoods)
    weights = exp.(normalized.log_weight)
    relative_variance = sampler.draws * sum(abs2, weights) - 1
    positions = (rand(rng) .+ (0:(posterior_draws - 1))) ./ posterior_draws
    chosen = min.(searchsortedfirst.(Ref(cumsum(weights)), positions), sampler.draws)
    return GWBayes.SamplerOutput(;
        draws = points[chosen],
        log_likelihood = likelihoods[chosen],
        weighted_draws = points,
        weighted_log_likelihood = likelihoods,
        log_weight = normalized.log_weight,
        log_evidence = normalized.log_total - log(sampler.draws),
        log_evidence_err = sqrt(relative_variance / sampler.draws),
        likelihood_ratio = sampler.likelihood_ratio,
        likelihood_evaluations = sampler.draws,
        native = (; points, likelihoods),
    )
end

Base.@kwdef struct PriorWalk
    requires_gradient::Bool = false
    calls::Base.RefValue{Int} = Ref(0)
end

GWBayes.capabilities(sampler::PriorWalk) = SamplerCapabilities(; requires_gradient = sampler.requires_gradient)

function GWBayes.run_backend(rng, problem, sampler::PriorWalk; draws = 4)
    sampler.calls[] += 1
    matrix = zeros(draws, dimension(problem))
    for row in 1:draws
        matrix[row, :] = GWBayes.flatten(problem, rand(rng, problem.prior))
    end
    return GWBayes.SamplerOutput(; draws = matrix)
end

# A Markov chain backend that numbers its draws by chain and iteration.
struct ChainedWalk end
GWBayes.capabilities(::ChainedWalk) = SamplerCapabilities()
function GWBayes.run_backend(rng, problem::BayesianProblem, ::ChainedWalk; draws = 3, chains = 2, warmup = 10)
    points = [rand(rng, problem.prior) for _ in 1:(draws * chains)]
    return GWBayes.SamplerOutput(;
        draws = points,
        log_likelihood = [log_likelihood(problem, point) for point in points],
        chain = repeat(1:chains; inner = draws),
        iteration = repeat((warmup + 1):(warmup + draws); outer = chains),
    )
end

# A model of another package, which has no GWBayes prior, and its backend.
struct ForeignModel
    scale::Float64
end
struct ForeignModelSampler
    layout::Symbol
end
GWBayes.capabilities(::ForeignModelSampler) = SamplerCapabilities()
function GWBayes.run_backend(rng, model::ForeignModel, sampler::ForeignModelSampler; draws = 4)
    points = map(1:draws) do _
        (rate = model.scale * rand(rng), pair = (shift = randn(rng), weights = rand(rng, 2)), grid = rand(rng, 2, 2))
    end
    columns = (rate = map(p -> p.rate, points), pair = map(p -> p.pair, points), grid = map(p -> p.grid, points))
    parameters = sampler.layout === :columns ? columns :
        sampler.layout === :rows ? points : sampler.layout === :empty ? empty(points) : reduce(hcat, columns.rate)
    return GWBayes.SamplerOutput(;
        draws = parameters,
        log_likelihood = zeros(draws),
        log_prior = fill(-log(model.scale), draws),
        chain = ones(Int, draws),
        iteration = collect(1:draws),
        native = points,
    )
end

# Backends that break the contract in one way each.
struct SilentEvidence end
GWBayes.capabilities(::SilentEvidence) = SamplerCapabilities(; evidence = true, evidence_error = true, weighted_samples = true)
GWBayes.run_backend(rng, problem, ::SilentEvidence) = GWBayes.SamplerOutput(; draws = [rand(rng, problem.prior)])

struct UnreferencedRatio end
GWBayes.capabilities(::UnreferencedRatio) = SamplerCapabilities()
function GWBayes.run_backend(rng, problem, ::UnreferencedRatio)
    return GWBayes.SamplerOutput(; draws = [rand(rng, problem.prior)], likelihood_ratio = true)
end

struct UnweightedDraws end
GWBayes.capabilities(::UnweightedDraws) = SamplerCapabilities()
function GWBayes.run_backend(rng, problem, ::UnweightedDraws)
    point = rand(rng, problem.prior)
    return GWBayes.SamplerOutput(; draws = [point], weighted_draws = [point])
end

struct RawOutput end
GWBayes.capabilities(::RawOutput) = SamplerCapabilities()
GWBayes.run_backend(rng, problem, ::RawOutput) = [rand(rng, problem.prior)]

struct WrongCapabilities end
GWBayes.capabilities(::WrongCapabilities) = (evidence = true,)

struct ForeignLikelihood end
GWBayes.log_likelihood(::ForeignLikelihood, θ::NamedTuple) = -θ.x^2 / 2
GWBayes.is_differentiable(::ForeignLikelihood) = false

struct UnknownSampler end

function sampler_regression_problem(fixture)
    x = reference_vector(fixture["x"], "x")
    y = reference_vector(fixture["y"], "y", length(x))
    prior_mean = reference_vector(fixture["prior_mean"], "prior_mean", 2)
    prior_std = reference_vector(fixture["prior_std"], "prior_std", 2)
    line(θ) = MvNormal(θ.slope .* x .+ θ.intercept, θ.sigma^2 * I)
    prior = (
        slope = Normal(prior_mean[1], prior_std[1]),
        intercept = Normal(prior_mean[2], prior_std[2]),
        sigma = reference_number(fixture["sigma"], "sigma"),
    )
    return BayesianProblem(ObservationLikelihood(line, y), prior)
end

@testset "Sampler contracts" begin
    fixtures = read_python_reference_profile(joinpath(PYTHON_REFERENCE_ROOT, "stable"), "stable")
    regression = fixtures["gaussian_regression"]
    problem = sampler_regression_problem(regression)

    @testset "weighted result against the analytic regression" begin
        sampler = PriorMonteCarlo(draws = 40_000)
        result = run_sampler(
            problem;
            sampler, seed = 20261207, posterior_draws = 1_000,
            require = (:evidence, :evidence_error, :weighted_samples),
            label = "regression", metadata = (fixture = "gaussian_regression",),
        )
        @test result isa SamplingResult
        @test sampled_names(result) == (:slope, :intercept)
        @test fixed_names(result) == (:sigma,)
        @test coordinate_names(result) == ["slope", "intercept"]
        @test length(result.native.points) == 40_000

        evidence = result.evidence
        reference = reference_number(regression["log_evidence"], "log_evidence")
        @test 0 < evidence.log_evidence_err < 0.05
        @test abs(evidence.log_evidence - reference) < 5 * evidence.log_evidence_err
        @test ismissing(evidence.log_noise_evidence)
        @test ismissing(evidence.log_bayes_factor)

        weighted = result.weighted
        @test length(weighted) == 40_000
        weights = exp.(weighted.log_weight)
        @test all(>=(0), weights)
        @test sum(weights) ≈ 1
        posterior_mean = reference_vector(regression["posterior_mean"], "posterior_mean", 2)
        @test isapprox(sum(weights .* weighted.parameters.slope), posterior_mean[1]; atol = 0.05)
        @test isapprox(sum(weights .* weighted.parameters.intercept), posterior_mean[2]; atol = 0.05)

        # Every row keeps its own likelihood, prior and fixed values.
        posterior = result.posterior
        @test length(posterior) == 1_000
        @test posterior.log_weight === nothing
        @test all(==(0.5), posterior.parameters.sigma)
        for samples in (posterior, weighted), row in (1, 17, length(samples))
            @test samples.log_likelihood[row] == log_likelihood(problem, samples[row])
            @test samples.log_prior[row] == log_prior(problem, samples[row])
        end
        @test Tables.schema(posterior).names == (:slope, :intercept, :sigma, :log_likelihood, :log_prior)
        @test Tables.schema(weighted).names ==
              (:slope, :intercept, :sigma, :log_likelihood, :log_prior, :log_weight)
        @test isapprox(sum(posterior.parameters.slope) / 1_000, posterior_mean[1]; atol = 0.05)

        provenance = result.provenance
        @test provenance.sampler == string(parentmodule(PriorMonteCarlo), ".PriorMonteCarlo")
        @test provenance.settings == (posterior_draws = 1_000,)
        @test provenance.label == "regression"
        @test provenance.metadata == (fixture = "gaussian_regression",)
        @test provenance.rng_type == "Random.Xoshiro"
        @test provenance.seed == 20261207
        @test provenance.initial_rng == Xoshiro(20261207)
        @test !provenance.likelihood_ratio
        @test provenance.likelihood_evaluations == 40_000
        @test provenance.sampling_time >= 0
        @test provenance.julia_version == VERSION
        @test provenance.gwbayes_version == v"0.1.0"
        @test occursin("log_evidence: ", sprint(show, MIME"text/plain"(), result))
    end

    @testset "random number generators" begin
        sampler = PriorMonteCarlo(draws = 200)
        seeded = run_sampler(problem; sampler, seed = 11, posterior_draws = 50)
        repeated = run_sampler(problem; sampler, seed = 11, posterior_draws = 50)
        replayed = run_sampler(problem; sampler, rng = copy(seeded.provenance.initial_rng), posterior_draws = 50)
        other = run_sampler(problem; sampler, seed = 12, posterior_draws = 50)
        for result in (repeated, replayed)
            @test result.posterior.parameters == seeded.posterior.parameters
            @test result.weighted.log_weight == seeded.weighted.log_weight
            @test result.evidence.log_evidence == seeded.evidence.log_evidence
        end
        @test other.posterior.parameters != seeded.posterior.parameters
        @test ismissing(replayed.provenance.seed)
        @test replayed.provenance.rng_type == "Random.Xoshiro"

        # The default generator is recorded well enough to repeat the run.
        default = run_sampler(problem; sampler, posterior_draws = 50)
        @test ismissing(default.provenance.seed)
        @test default.provenance.rng_type == "Random.TaskLocalRNG"
        again = run_sampler(problem; sampler, rng = copy(default.provenance.initial_rng), posterior_draws = 50)
        @test again.posterior.parameters == default.posterior.parameters

        device = run_sampler(problem; sampler, rng = Random.RandomDevice(), posterior_draws = 50)
        @test device.provenance.rng_type == "Random.RandomDevice"
        @test device.provenance.initial_rng === nothing

        @test_throws r"either rng or seed" run_sampler(problem; sampler, rng = Xoshiro(1), seed = 1)
        @test_throws r"rng must be an AbstractRNG" run_sampler(problem; sampler, rng = 1)
        @test_throws r"seed must be an integer" run_sampler(problem; sampler, seed = 1.5)
        @test_throws MethodError run_sampler(problem; sampler, seed = 1, unknown_setting = true)
    end

    @testset "likelihood ratio and noise reference" begin
        template = [0.5, -1.0, 2.0, 1.5]
        observations = [0.75, -0.5, 1.25, 2.0]
        signal(θ) = MvNormal(θ.amplitude .* template, 0.8^2 * I)
        noise = MvNormal(zeros(4), 0.8^2 * I)
        prior = (amplitude = Uniform(-2, 2),)
        referenced = BayesianProblem(ObservationLikelihood(signal, observations; noise), prior)
        noise_value = noise_log_likelihood(referenced)

        absolute = run_sampler(referenced; sampler = PriorMonteCarlo(draws = 5_000), seed = 3)
        ratio = run_sampler(referenced; sampler = PriorMonteCarlo(draws = 5_000, likelihood_ratio = true), seed = 3)
        @test !absolute.provenance.likelihood_ratio
        @test ratio.provenance.likelihood_ratio

        # Exact evidence of the uniform prior by a fine Riemann sum.
        grid = range(-2, 2; length = 40_001)
        integrand = [exp(log_likelihood_ratio(referenced, (amplitude = a,))) for a in grid]
        exact_ratio = log((sum(integrand) - (integrand[1] + integrand[end]) / 2) * step(grid) / 4)
        for result in (absolute, ratio)
            evidence = result.evidence
            @test evidence.log_noise_evidence == noise_value
            @test evidence.log_bayes_factor ≈ evidence.log_evidence - noise_value
            @test abs(evidence.log_bayes_factor - exact_ratio) < 5 * evidence.log_evidence_err
            @test evidence.log_evidence_err < 0.05
        end
        @test isapprox(ratio.evidence.log_evidence, absolute.evidence.log_evidence; atol = 1e-9)
        @test isapprox(ratio.evidence.log_bayes_factor, absolute.evidence.log_bayes_factor; atol = 1e-9)
        @test ratio.evidence.log_evidence_err ≈ absolute.evidence.log_evidence_err

        # Stored log likelihoods are absolute whichever quantity was sampled.
        @test ratio.posterior.parameters == absolute.posterior.parameters
        @test isapprox(ratio.posterior.log_likelihood, absolute.posterior.log_likelihood; atol = 1e-9)
        @test isapprox(ratio.weighted.log_likelihood, absolute.weighted.log_likelihood; atol = 1e-9)
        @test isapprox(ratio.weighted.log_weight, absolute.weighted.log_weight; atol = 1e-9)
        @test ratio.weighted.log_likelihood[5] ≈ log_likelihood(referenced, ratio.weighted[5])

        @test_throws r"defines no noise log likelihood" run_sampler(problem; sampler = UnreferencedRatio())

        # The two-argument form builds the problem and forwards the reference.
        direct = run_sampler(
            θ -> -θ.x^2 / 2, (x = Normal(),);
            sampler = PriorMonteCarlo(draws = 100), seed = 5, noise_log_likelihood = -2.0,
        )
        @test direct.evidence.log_noise_evidence === -2.0
        @test direct.evidence.log_bayes_factor ≈ direct.evidence.log_evidence + 2.0
    end

    @testset "fixed and array-valued parameters" begin
        prior = (
            amplitude = Normal(1.0, 0.5),
            offsets = MvNormal(zeros(2), I),
            template = [1.0, 2.0, 3.0],
            scale = 2.0,
        )
        likelihood(θ) = -sum(abs2, θ.scale .* θ.amplitude .* θ.template .- 4.0 .+ θ.offsets[1] .- θ.offsets[2]) / 2
        arrays = BayesianProblem(likelihood, prior)

        walk = run_sampler(arrays; sampler = PriorWalk(), seed = 2, draws = 6)
        @test sampled_names(walk) == (:amplitude, :offsets)
        @test fixed_names(walk) == (:template, :scale)
        @test coordinate_names(walk) == ["amplitude", "offsets[1]", "offsets[2]"]
        posterior = walk.posterior
        @test length(posterior) == 6
        @test posterior.parameters.offsets isa Vector{Vector{Float64}}
        @test all(row -> row === arrays.prior.entries.template, posterior.parameters.template)
        @test posterior.parameters.scale == fill(2.0, 6)
        @test posterior.log_likelihood === nothing
        @test posterior.log_prior == [log_prior(arrays, posterior[row]) for row in 1:6]
        @test all(isfinite, [log_likelihood(arrays, posterior[row]) for row in 1:6])
        rows = Tables.rowtable(posterior)
        @test keys(rows[1]) == (:amplitude, :offsets, :template, :scale, :log_prior)
        @test rows[3].offsets == posterior[3].offsets

        # Unavailable outputs stay empty rather than being invented.
        @test walk.weighted === nothing
        @test walk.native === nothing
        @test all(ismissing, (
            walk.evidence.log_evidence, walk.evidence.log_evidence_err,
            walk.evidence.log_noise_evidence, walk.evidence.log_bayes_factor,
        ))
        @test ismissing(walk.provenance.likelihood_evaluations)
        @test walk.provenance.settings == (draws = 6,)

        weighted = run_sampler(arrays; sampler = PriorMonteCarlo(draws = 300), seed = 2, posterior_draws = 20)
        @test weighted.weighted.parameters.offsets isa Vector{Vector{Float64}}
        @test weighted.posterior.log_likelihood[20] == log_likelihood(arrays, weighted.posterior[20])
    end

    @testset "chain and iteration axes" begin
        result = run_sampler(problem; sampler = ChainedWalk(), seed = 8, draws = 5, chains = 3, warmup = 100)
        posterior = result.posterior
        @test length(posterior) == 15
        @test posterior.chain == repeat(1:3; inner = 5)
        @test posterior.iteration == repeat(101:105; outer = 3)
        @test Tables.schema(posterior).names[end - 3:end] == (:log_likelihood, :log_prior, :chain, :iteration)
        @test posterior.log_prior[7] == log_prior(problem, posterior[7])
        @test result.provenance.settings == (draws = 5, chains = 3, warmup = 100)
        # Backends without chains leave the columns out.
        @test run_sampler(problem; sampler = PriorWalk(), seed = 8).posterior.chain === nothing
    end

    @testset "models without a GWBayes prior" begin
        model = ForeignModel(4.0)
        for layout in (:columns, :rows)
            result = run_sampler(model; sampler = ForeignModelSampler(layout), seed = 9, draws = 6, label = "foreign")
            posterior = result.posterior
            @test length(posterior) == 6
            @test sampled_names(result) == (:rate, :pair, :grid)
            @test fixed_names(result) == ()
            @test coordinate_names(result) ==
                  ["rate", "pair.shift", "pair.weights[1]", "pair.weights[2]", "grid[1,1]", "grid[2,1]", "grid[1,2]", "grid[2,2]"]
            @test posterior.parameters.rate == [point.rate for point in result.native]
            @test posterior[4] == result.native[4]
            # The backend supplies the log prior, because GWBayes cannot evaluate it.
            @test posterior.log_prior == fill(-log(4.0), 6)
            @test posterior.log_likelihood == zeros(6)
            @test posterior.chain == ones(Int, 6) && posterior.iteration == 1:6
            @test ismissing(result.evidence.log_evidence) && ismissing(result.evidence.log_noise_evidence)
            @test result.provenance.label == "foreign" && result.provenance.seed == 9
        end
        same = run_sampler(model; sampler = ForeignModelSampler(:rows), seed = 9, draws = 6)
        @test same.posterior.parameters.rate ==
              run_sampler(model; sampler = ForeignModelSampler(:columns), seed = 9, draws = 6).posterior.parameters.rate

        @test_throws r"the backend returned no draws" run_sampler(model; sampler = ForeignModelSampler(:empty))
        @test_throws r"must be a vector of parameter points or a NamedTuple of columns" run_sampler(
            model; sampler = ForeignModelSampler(:matrix),
        )
        @test_throws CapabilityError run_sampler(model; sampler = ForeignModelSampler(:rows), require = :evidence)
        # A backend only samples the problem types it defines.
        @test_throws r"ForeignModelSampler cannot sample a .*BayesianProblem" run_sampler(
            problem; sampler = ForeignModelSampler(:rows),
        )
        @test_throws r"ChainedWalk cannot sample a .*ForeignModel" run_sampler(model; sampler = ChainedWalk())
    end

    @testset "capability checks" begin
        walk = PriorWalk()
        for capability in (:evidence, :evidence_error, :weighted_samples, :discrete, :boundaries, :state_export, :threaded)
            error = try
                run_sampler(problem; sampler = walk, require = capability)
            catch caught
                caught
            end
            @test error isa CapabilityError
            @test error.capability === capability
            @test occursin("PriorWalk does not provide $capability", sprint(showerror, error))
        end
        @test_throws CapabilityError run_sampler(problem; sampler = walk, require = [:evidence, :threaded])
        @test walk.calls[] == 0
        @test_throws r"unknown capability :gradients" run_sampler(problem; sampler = walk, require = :gradients)
        @test run_sampler(problem; sampler = walk, seed = 1) isa SamplingResult
        @test walk.calls[] == 1

        # Gradient backends need a differentiable likelihood and continuous parameters.
        gradient = PriorWalk(requires_gradient = true)
        @test run_sampler(problem; sampler = gradient, seed = 1) isa SamplingResult
        foreign = BayesianProblem(ForeignLikelihood(), (x = Normal(),))
        @test !GWBayes.is_differentiable(foreign)
        @test_throws r"needs gradients, but the likelihood is not differentiable" run_sampler(
            foreign; sampler = gradient,
        )
        @test run_sampler(foreign; sampler = PriorWalk(), seed = 1) isa SamplingResult

        counted = BayesianProblem(θ -> logpdf(Poisson(θ.rate), θ.count), (rate = Gamma(2.0, 1.0), count = Poisson(3.0)))
        @test_throws r"needs gradients, but the parameters \(:count,\) are discrete" run_sampler(
            counted; sampler = gradient,
        )
        @test_throws r"does not accept the discrete parameters \(:count,\)" run_sampler(counted; sampler = PriorWalk())
        @test gradient.calls[] == 1
        discrete = run_sampler(counted; sampler = PriorMonteCarlo(draws = 200), seed = 4, require = :discrete)
        @test eltype(discrete.posterior.parameters.count) === Int

        # A backend must deliver what it advertises when the run requires it.
        @test run_sampler(problem; sampler = SilentEvidence(), seed = 1) isa SamplingResult
        for capability in (:evidence, :evidence_error, :weighted_samples)
            @test_throws Regex("advertises $capability but returned") run_sampler(
                problem; sampler = SilentEvidence(), require = capability,
            )
        end

        @test_throws r"no GWBayes sampler backend is defined for .*UnknownSampler" run_sampler(
            problem; sampler = UnknownSampler(),
        )
        @test_throws r"must be a SamplerCapabilities" run_sampler(problem; sampler = WrongCapabilities())
        @test_throws r"must return a GWBayes.SamplerOutput" run_sampler(problem; sampler = RawOutput())
        @test_throws r"weighted_draws and log_weight together" run_sampler(problem; sampler = UnweightedDraws())
        @test_throws UndefKeywordError run_sampler(problem)

        @test capabilities(PriorMonteCarlo()).input === :likelihood
        @test capabilities(walk) == SamplerCapabilities()
        @test_throws r"input must be :log_joint or :likelihood" SamplerCapabilities(input = :posterior)
        @test_throws r"evidence_error without evidence" SamplerCapabilities(evidence_error = true)
    end

    @testset "priors without a unit-cube transform" begin
        # A backend that takes the likelihood transforms the prior from the unit cube.
        cube = PriorMonteCarlo(draws = 50)
        box = (x = Uniform(0, 1), y = Uniform(0, 1))
        masked = BayesianProblem(θ -> 0.0, ConstrainedPrior(box, θ -> θ.x < 0.5; acceptance = 0.5))
        gap = try
            run_sampler(masked; sampler = cube)
        catch caught
            caught
        end
        @test gap isa CapabilityError
        @test gap.capability === :input
        @test occursin(
            "PriorMonteCarlo transforms the prior from the unit cube, but a constrained prior is a mask",
            sprint(showerror, gap),
        )
        wide = BayesianProblem(θ -> 0.0, (m = MvTDist(3.0, zeros(2), [1.0 0.0; 0.0 1.0]), x = Normal()))
        @test_throws r"the priors of \(:m,\) have no unit-cube transform" run_sampler(wide; sampler = cube)

        # A backend that takes the log joint samples the same priors.
        @test run_sampler(masked; sampler = PriorWalk(), seed = 1) isa SamplingResult
        @test run_sampler(wide; sampler = PriorWalk(), seed = 1) isa SamplingResult
        # A conditional prior has a transform.
        conditional = BayesianProblem(θ -> 0.0, ConditionalPrior(x = Uniform(0, 1), y = θ -> Uniform(0, θ.x)))
        result = run_sampler(conditional; sampler = cube, seed = 1)
        @test all(row -> 0 <= result.weighted[row].y <= result.weighted[row].x <= 1, 1:length(result.weighted))
    end

    @testset "excluded starting points of a nested sampler" begin
        @test GWBayes._excluded_start_correction(0, 400) == (log_evidence = 0.0, log_evidence_err = 0.0)
        correction = GWBayes._excluded_start_correction(200, 400)
        @test correction.log_evidence ≈ 0.5 + log(0.5)
        @test correction.log_evidence_err ≈ 0.5 / sqrt(200)
        # With the variance of the assumed shrinkage, the added error makes up
        # the binomial variance of the log of the valid fraction.
        for (excluded, live) in ((200, 400), (30, 500), (900, 1000))
            valid = 1 - excluded / live
            added = GWBayes._excluded_start_correction(excluded, live).log_evidence_err
            @test excluded / live^2 + added^2 ≈ (1 - valid) / (valid * live)
        end
        # The corrected volume is the valid fraction, whatever was assumed.
        @test -30 / 500 + GWBayes._excluded_start_correction(30, 500).log_evidence ≈ log(470 / 500)
    end
end
