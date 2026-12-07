# First generic release gate: the same likelihood and normalized prior through
# NUTS, NestedSamplers and BAT's nested sampling.

using BAT: EllipsoidalNestedSampling
import HDF5
using NestedSamplers: Nested
using Turing: NUTS

# Predeclared margins for one run of each backend: the posterior moments in
# units of the true posterior standard deviation, and the evidence in units of
# the reported evidence error.
const GATE = SUITE == "statistical" ? (moments = 0.1, evidence = 3.0) : (moments = 0.25, evidence = 5.0)

function gate_results(problem; seed)
    ellipsoidal = EllipsoidalNestedSampling(; num_live_points = NESTED.live, dlogz = NESTED.dlogz)
    return (
        nuts = run_sampler(
            problem;
            sampler = NUTS(MCMC.adapts, 0.8), seed, draws = MCMC.draws, chains = MCMC.chains,
            progress = false, verbose = false,
        ),
        nested = run_sampler(problem; sampler = Nested(cube_dimension(problem), NESTED.live), seed, dlogz = NESTED.dlogz),
        bat = quiet(() -> run_sampler(problem; sampler = ellipsoidal, seed)),
    )
end

# Each monitor is a label, a function of the parameter point, and its true
# posterior mean and standard deviation.
function check_gate(problem, log_evidence, monitors; seed)
    results = gate_results(problem; seed)
    for (label, f, truth_mean, truth_std) in monitors
        moments = map(results) do result
            draws = [f(result.posterior[row]) for row in 1:length(result.posterior)]
            (mean = mean(draws), std = std(draws))
        end
        for backend in keys(results)
            @test abs(moments[backend].mean - truth_mean) <= GATE.moments * truth_std
            @test abs(moments[backend].std / truth_std - 1) <= GATE.moments
        end
        for (one, other) in ((:nuts, :nested), (:nuts, :bat), (:nested, :bat))
            @test abs(moments[one].mean - moments[other].mean) <= GATE.moments * truth_std
            @test abs(moments[one].std / moments[other].std - 1) <= GATE.moments
        end
    end

    # The nested backends agree with the true evidence and with each other.
    nested, bat = results.nested.evidence, results.bat.evidence
    @test abs(nested.log_evidence - log_evidence) <= GATE.evidence * nested.log_evidence_err
    @test abs(bat.log_evidence - log_evidence) <= GATE.evidence * bat.log_evidence_err
    @test abs(nested.log_evidence - bat.log_evidence) <=
          GATE.evidence * hypot(nested.log_evidence_err, bat.log_evidence_err)
    @test ismissing(results.nuts.evidence.log_evidence)

    # Every backend reports the likelihood and the normalized prior of the problem.
    for result in results, row in (1, length(result.posterior))
        point = result.posterior[row]
        @test keys(point) == parameter_names(problem)
        @test result.posterior.log_likelihood[row] ≈ log_likelihood(problem, point)
        @test result.posterior.log_prior[row] ≈ log_prior(problem, point)
    end

    # The result of every backend is read back from a file as it was written.
    mktempdir() do directory
        for (backend, result) in pairs(results)
            loaded = load_result(save_result(joinpath(directory, "$backend.h5"), result))
            @test same_result(result, loaded)
            @test loaded.provenance.seed === seed && loaded.native === nothing
        end
    end
    return results
end

@testset "Release gate ($SUITE)" begin
    data = regression_fixture()

    @testset "analytic Gaussian" begin
        results = check_gate(fixed_noise_problem(data), data.log_evidence, [
            ("slope", θ -> θ.slope, data.posterior_mean[1], data.posterior_std[1]),
            ("intercept", θ -> θ.intercept, data.posterior_mean[2], data.posterior_std[2]),
        ]; seed = 20261351)
        @test all(result -> all(==(data.sigma), result.posterior.parameters.sigma), results)
    end

    @testset "correlated Gaussian prior" begin
        covariance = [1.5625 0.6; 0.6 0.5625]
        problem = correlated_problem(data, covariance)
        truth_mean, truth_cov = conjugate_posterior(data.design, data.y, data.sigma, data.prior_mean, covariance)
        log_evidence = conjugate_log_evidence(data.design, data.y, data.sigma, data.prior_mean, covariance)
        results = check_gate(problem, log_evidence, [
            ("coefficients[1]", θ -> θ.coefficients[1], truth_mean[1], sqrt(truth_cov[1, 1])),
            ("coefficients[2]", θ -> θ.coefficients[2], truth_mean[2], sqrt(truth_cov[2, 2])),
        ]; seed = 20261352)
        # The posterior correlation of the coefficients agrees as well.
        truth = truth_cov[1, 2] / sqrt(truth_cov[1, 1] * truth_cov[2, 2])
        for result in results
            coefficients = result.posterior.parameters.coefficients
            @test abs(cor(first.(coefficients), last.(coefficients)) - truth) <= GATE.moments
        end
    end

    @testset "priors outside the gate" begin
        # Turing samples independent priors. A conditional prior goes to the nested backends.
        triangle = BayesianProblem(θ -> log(θ.x), ConditionalPrior(x = Beta(2, 1), y = θ -> Uniform(0, θ.x)))
        @test_throws r"the Turing model of a problem needs an IndependentPrior, found a ConditionalPrior" run_sampler(
            triangle; sampler = NUTS(50, 0.8), draws = 10,
        )
    end
end
