using LinearAlgebra: Diagonal, I, Symmetric
using Random: Xoshiro
using Statistics: mean, std
using Turing

const FlexiChains = Turing.FlexiChains
const DynamicPPL = Turing.DynamicPPL
const LogDensityProblems = Turing.LogDensityProblems

# Predeclared budgets. The statistical suite decides equivalence with the 95%
# Monte Carlo interval of each posterior mean. Its draw count leaves the margin
# at least seven Monte Carlo standard errors wide for the sampled noise level,
# the heaviest-tailed coordinate here, so that a correct sampler rarely fails.
# The smoke suite only checks that short chains land near the truth.
const MCMC = if SUITE == "statistical"
    (chains = 4, draws = 36_000, adapts = 1_000, mean_margin = 0.05, std_margin = 0.05,
     interval = 1.96, rhat = 1.01, ess = 400.0)
else
    (chains = 2, draws = 1_000, adapts = 500, mean_margin = 0.25, std_margin = 0.25,
     interval = 0.0, rhat = 1.05, ess = 100.0)
end

nuts(; target_acceptance = 0.8) = NUTS(MCMC.adapts, target_acceptance)

function sample_nuts(problem; seed, target_acceptance = 0.8)
    return run_sampler(
        problem;
        sampler = nuts(; target_acceptance), seed, draws = MCMC.draws, chains = MCMC.chains,
        progress = false, verbose = false,
    )
end

# Compare one scalar coordinate of a result with its true posterior mean and
# standard deviation, and check the convergence diagnostics of its chain.
function check_coordinate(result, varname, draws, truth_mean, truth_std)
    chain = result.native
    @test FlexiChains.rhat(chain)[varname] <= MCMC.rhat
    @test FlexiChains.ess(chain; kind = :bulk)[varname] >= MCMC.ess
    @test FlexiChains.ess(chain; kind = :tail)[varname] >= MCMC.ess
    mcse = FlexiChains.mcse(chain)[varname]
    @test abs(mean(draws) - truth_mean) + MCMC.interval * mcse <= MCMC.mean_margin * truth_std
    @test abs(std(draws) / truth_std - 1) <= MCMC.std_margin
end

divergences(result) = sum(result.native[:numerical_error])

function conjugate_posterior(design, y, sigma, prior_mean, prior_covariance)
    precision = Symmetric(inv(prior_covariance) + design' * design / sigma^2)
    covariance = inv(precision)
    return covariance * (prior_covariance \ prior_mean + design' * y / sigma^2), covariance
end

# Posterior moments of the regression with a uniform prior on the noise level,
# by quadrature over the noise level of the conjugate posterior at each level.
function sampled_noise_truth(design, y, prior_mean, prior_covariance, lo, hi)
    grid = range(lo, hi; length = 40_001)
    log_weight = map(grid) do sigma
        marginal = Symmetric(sigma^2 * I + design * prior_covariance * design')
        logpdf(MvNormal(design * prior_mean, marginal), y)
    end
    weight = exp.(log_weight .- maximum(log_weight))
    weight[begin] /= 2
    weight[end] /= 2
    weight ./= sum(weight)

    first_moment = zeros(3)
    second_moment = zeros(3)
    for (sigma, w) in zip(grid, weight)
        center, covariance = conjugate_posterior(design, y, sigma, prior_mean, prior_covariance)
        first_moment .+= w .* [center[1], center[2], sigma]
        second_moment .+= w .* [covariance[1, 1] + center[1]^2, covariance[2, 2] + center[2]^2, sigma^2]
    end
    return first_moment, sqrt.(second_moment .- first_moment .^ 2)
end

# A likelihood that calls C and therefore cannot be differentiated.
struct ForeignGaussian
    observations::Vector{Float64}
end
foreign_square(value::Float64) = ccall(:pow, Cdouble, (Cdouble, Cdouble), value, 2.0)
function Bilby.log_likelihood(likelihood::ForeignGaussian, θ::NamedTuple)
    return -sum(foreign_square(observation - θ.mu) for observation in likelihood.observations) / 2
end
Bilby.is_differentiable(::ForeignGaussian) = false

# A dependent prior written as a Turing model around a Bilby likelihood.
@model function triangle(likelihood)
    x ~ Uniform(0, 1)
    y ~ Uniform(0, x)
    @addlogprob! log_likelihood(likelihood, (; x, y))
end

@model function vector_model()
    offsets ~ MvNormal([1.0, -1.0], I)
    scale ~ Exponential(2.0)
end

@testset "Turing workflow ($SUITE)" begin
    extension = Base.get_extension(Bilby, :BilbyTuringExt)
    @test extension isa Module
    @test isempty(Test.detect_ambiguities(Bilby, extension))
    fixtures = read_python_reference_profile(joinpath(PYTHON_REFERENCE_ROOT, "stable"), "stable")
    regression = fixtures["gaussian_regression"]
    x = reference_vector(regression["x"], "x")
    y = reference_vector(regression["y"], "y", length(x))
    design = hcat(x, ones(length(x)))
    prior_mean = reference_vector(regression["prior_mean"], "prior_mean", 2)
    prior_std = reference_vector(regression["prior_std"], "prior_std", 2)
    fixed_sigma = reference_number(regression["sigma"], "sigma")
    line(θ) = MvNormal(θ.slope .* x .+ θ.intercept, θ.sigma^2 * I)
    scalar_priors = (slope = Normal(prior_mean[1], prior_std[1]), intercept = Normal(prior_mean[2], prior_std[2]))

    fixed_noise = BayesianProblem(ObservationLikelihood(line, y), merge(scalar_priors, (sigma = fixed_sigma,)))
    lo, hi = reference_vector(fixtures["sampled_noise_regression"]["sigma_bounds"], "sigma_bounds", 2)
    sampled_noise = BayesianProblem(ObservationLikelihood(line, y), merge(scalar_priors, (sigma = Uniform(lo, hi),)))

    @testset "pointwise prior, likelihood and linked Jacobian" begin
        # The model Bilby samples reproduces the Python Bilby densities.
        model = Bilby.turing_model(fixed_noise)
        points = reference_rows(regression["points"], "points", 2)
        for (index, point) in enumerate(points)
            θ = (θ = (slope = point[1], intercept = point[2]),)
            test_logpdf_match(logprior(model, θ), regression["log_prior"][index])
            test_logpdf_match(loglikelihood(model, θ), regression["log_likelihood"][index])
        end
        # Without constrained parameters the linked density is the log joint itself.
        linked = LogDensityFunction(model, DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll())
        @test LogDensityProblems.dimension(linked) == 2
        @test LogDensityProblems.logdensity(linked, points[3]) ≈ log_joint(fixed_noise, points[3])

        fixture = fixtures["sampled_noise_regression"]
        model = Bilby.turing_model(sampled_noise)
        linked = LogDensityFunction(model, DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll())
        @test LogDensityProblems.dimension(linked) == 3
        points = reference_rows(fixture["points"], "points", 3)
        classes = fixture["point_classifications"]
        for (index, point) in enumerate(points)
            slope, intercept, sigma = point
            θ = (θ = (slope = slope, intercept = intercept, sigma = sigma),)
            test_logpdf_match(logprior(model, θ), fixture["log_prior"][index])
            test_logpdf_match(loglikelihood(model, θ), fixture["log_likelihood"][index])
            classes[index] == "valid" || continue
            # The noise level is sampled as the logit of its position in the prior interval.
            position = (sigma - lo) / (hi - lo)
            log_jacobian = log(hi - lo) + log(position) + log1p(-position)
            expected = fixture["log_prior"][index] + fixture["log_likelihood"][index] + log_jacobian
            unconstrained = [slope, intercept, log(position) - log1p(-position)]
            @test isapprox(LogDensityProblems.logdensity(linked, unconstrained), expected; atol = 1e-9, rtol = 1e-10)
        end
    end

    @testset "fixed noise against the analytic posterior" begin
        result = sample_nuts(fixed_noise; seed = 20261207)
        @test divergences(result) == 0
        truth_mean = reference_vector(regression["posterior_mean"], "posterior_mean", 2)
        truth_cov = reference_rows(regression["posterior_covariance"], "posterior_covariance", 2, 2)
        posterior = result.posterior
        check_coordinate(result, @varname(θ.slope), posterior.parameters.slope, truth_mean[1], sqrt(truth_cov[1][1]))
        check_coordinate(
            result, @varname(θ.intercept), posterior.parameters.intercept, truth_mean[2], sqrt(truth_cov[2][2]),
        )

        # The result keeps the native chain, its draw axes and the fixed parameter.
        chain = result.native
        @test chain isa Turing.VNChain
        total = MCMC.draws * MCMC.chains
        @test length(posterior) == total
        @test sampled_names(result) == (:slope, :intercept)
        @test fixed_names(result) == (:sigma,)
        @test coordinate_names(result) == ["slope", "intercept"]
        @test Bilby.Tables.schema(posterior).names ==
              (:slope, :intercept, :sigma, :log_likelihood, :log_prior, :chain, :iteration)
        @test all(==(fixed_sigma), posterior.parameters.sigma)
        @test posterior.parameters.slope == vec(collect(chain[@varname(θ.slope)]))
        @test posterior.chain == repeat(1:MCMC.chains; inner = MCMC.draws)
        @test posterior.iteration == repeat((MCMC.adapts + 1):(MCMC.adapts + MCMC.draws); outer = MCMC.chains)
        @test posterior.iteration == repeat(collect(FlexiChains.iter_indices(chain)); outer = MCMC.chains)

        # Bilby's physical prior and likelihood agree with the values Turing recorded.
        @test posterior.log_prior ≈ vec(collect(chain[:logprior]))
        @test posterior.log_likelihood == vec(collect(chain[:loglikelihood]))
        for row in (1, MCMC.draws + 1, total)
            @test posterior.log_likelihood[row] ≈ log_likelihood(fixed_noise, posterior[row])
            @test posterior.log_prior[row] == log_prior(fixed_noise, posterior[row])
        end

        # MCMC provides no evidence, and says so.
        @test result.weighted === nothing
        @test ismissing(result.evidence.log_evidence) && ismissing(result.evidence.log_evidence_err)
        @test_throws CapabilityError run_sampler(fixed_noise; sampler = nuts(), require = :evidence)

        provenance = result.provenance
        @test provenance.sampler == "Turing.Inference.NUTS"
        @test provenance.seed == 20261207
        @test provenance.settings.draws == MCMC.draws && provenance.settings.chains == MCMC.chains
        @test !provenance.likelihood_ratio
    end

    @testset "sampled noise against quadrature" begin
        # The posterior of the noise level piles up against the lower prior bound,
        # where the default target acceptance of 0.8 leaves divergent transitions.
        result = sample_nuts(sampled_noise; seed = 20261208, target_acceptance = 0.95)
        @test divergences(result) == 0
        truth_mean, truth_std = sampled_noise_truth(design, y, prior_mean, Diagonal(prior_std .^ 2), lo, hi)
        posterior = result.posterior
        @test fixed_names(result) == ()
        @test all(sigma -> lo < sigma < hi, posterior.parameters.sigma)
        check_coordinate(result, @varname(θ.slope), posterior.parameters.slope, truth_mean[1], truth_std[1])
        check_coordinate(result, @varname(θ.intercept), posterior.parameters.intercept, truth_mean[2], truth_std[2])
        check_coordinate(result, @varname(θ.sigma), posterior.parameters.sigma, truth_mean[3], truth_std[3])
    end

    @testset "correlated prior against the analytic posterior" begin
        covariance = [1.5625 0.6; 0.6 0.5625]
        problem = BayesianProblem(
            ObservationLikelihood(θ -> MvNormal(design * θ.coefficients, θ.sigma^2 * I), y),
            (coefficients = MvNormal(prior_mean, covariance), sigma = fixed_sigma),
        )
        result = sample_nuts(problem; seed = 20261209)
        @test divergences(result) == 0
        truth_mean, truth_cov = conjugate_posterior(design, y, fixed_sigma, prior_mean, covariance)
        coefficients = result.posterior.parameters.coefficients
        @test coefficients isa Vector{Vector{Float64}}
        @test coordinate_names(result) == ["coefficients[1]", "coefficients[2]"]
        for index in 1:2
            check_coordinate(
                result, @varname(θ.coefficients[index]), getindex.(coefficients, index),
                truth_mean[index], sqrt(truth_cov[index, index]),
            )
        end
    end

    @testset "Turing model with a dependent prior" begin
        model = triangle(θ -> log(θ.x))
        result = run_sampler(
            model;
            sampler = nuts(), seed = 20261210, draws = MCMC.draws, chains = MCMC.chains,
            progress = false, verbose = false,
        )
        @test divergences(result) == 0
        posterior = result.posterior
        @test sampled_names(result) == (:x, :y)
        @test fixed_names(result) == ()
        @test coordinate_names(result) == ["x", "y"]
        @test all(0 .< posterior.parameters.y .< posterior.parameters.x .< 1)
        # The posterior density is 2x on the triangle 0 < y < x < 1.
        check_coordinate(result, @varname(x), posterior.parameters.x, 2 / 3, sqrt(1 / 18))
        check_coordinate(result, @varname(y), posterior.parameters.y, 1 / 3, sqrt(1 / 18))

        # The prior of y given x is 1/x, and the Bilby likelihood entered through @addlogprob!.
        @test posterior.log_prior ≈ -log.(posterior.parameters.x)
        @test posterior.log_likelihood ≈ log.(posterior.parameters.x)
        @test posterior.chain == repeat(1:MCMC.chains; inner = MCMC.draws)
        @test result.native isa Turing.VNChain
        @test ismissing(result.evidence.log_noise_evidence)
    end

    @testset "gradient-free route for a foreign likelihood" begin
        observations = [0.8, 1.9, 1.4, 0.3, 1.1]
        problem = BayesianProblem(ForeignGaussian(observations), (mu = Normal(0.0, 2.0),))
        @test log_likelihood(problem, (mu = 1.0,)) ≈ -sum(abs2, observations .- 1.0) / 2
        @test_throws r"needs gradients, but the likelihood is not differentiable" run_sampler(
            problem; sampler = nuts(),
        )

        result = run_sampler(
            problem;
            sampler = MH(), seed = 20261211, draws = 4 * MCMC.draws, chains = MCMC.chains,
            progress = false, verbose = false,
        )
        @test result.provenance.sampler == "Turing.Inference.MH"
        precision = 1 / 2.0^2 + length(observations)
        check_coordinate(
            result, @varname(θ.mu), result.posterior.parameters.mu, sum(observations) / precision, sqrt(1 / precision),
        )
    end

    @testset "result contract" begin
        settings = (sampler = nuts(), draws = 50, chains = 2, progress = false, verbose = false)
        first_run = run_sampler(sampled_noise; settings..., seed = 5)
        second_run = run_sampler(sampled_noise; settings..., seed = 5)
        other_run = run_sampler(sampled_noise; settings..., seed = 6)
        @test second_run.posterior.parameters == first_run.posterior.parameters
        @test second_run.posterior.log_likelihood == first_run.posterior.log_likelihood
        @test other_run.posterior.parameters != first_run.posterior.parameters
        replay = run_sampler(sampled_noise; settings..., rng = copy(first_run.provenance.initial_rng))
        @test replay.posterior.parameters == first_run.posterior.parameters

        # Array-valued and scalar variables of a native Turing model.
        vectors = run_sampler(vector_model(); settings..., seed = 7)
        @test sampled_names(vectors) == (:offsets, :scale)
        @test coordinate_names(vectors) == ["offsets[1]", "offsets[2]", "scale"]
        @test vectors.posterior.parameters.offsets isa Vector{Vector{Float64}}
        @test vectors.posterior.log_likelihood == zeros(100)
        row = vectors.posterior[3]
        @test vectors.posterior.log_prior[3] ≈
              logpdf(MvNormal([1.0, -1.0], I), row.offsets) + logpdf(Exponential(2.0), row.scale)

        @test capabilities(nuts()).requires_gradient
        @test !capabilities(MH()).requires_gradient
        @test_throws r"chain_type cannot be set" run_sampler(sampled_noise; settings..., chain_type = Any)
        @test_throws r"draws and chains must be positive" run_sampler(sampled_noise; settings..., draws = 0)
        @test_throws r"no Bilby sampler backend is defined for .*HMC" run_sampler(
            sampled_noise; sampler = HMC(0.1, 5),
        )
        @test_throws r"has no sampled parameters" Bilby.turing_model(BayesianProblem(θ -> 0.0, (x = 1.0,)))
        counted = BayesianProblem(θ -> 0.0, (rate = Gamma(2.0, 1.0), count = Poisson(3.0)))
        @test_throws r"does not accept the discrete parameters" run_sampler(counted; sampler = MH())
    end
end
