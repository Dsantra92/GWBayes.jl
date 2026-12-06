# Budgets and checks shared by the sampler tests.

# Predeclared MCMC budgets. The statistical suite decides equivalence with the 95%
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

# Predeclared nested sampling budgets. The statistical suite runs every case
# over a fixed set of seeds with one stopping rule, and requires the 95%
# interval of the mean evidence error to lie within the margin. It uses 1000
# live points, the default of Python Bilby. With 500 the sampled-noise
# regression showed a mean evidence error of -0.07 ± 0.04, too close to the
# margin to decide. At most `failures` of the runs of a case may end in an
# error of the sampler. The smoke suite runs one seed and compares it with its
# own reported uncertainty.
const NESTED = if SUITE == "statistical"
    (seeds = 20261301:20261320, live = 1_000, dlogz = 0.05, evidence_margin = 0.1, mean_margin = 0.05,
     failures = 0.05)
else
    (seeds = 20261301:20261301, live = 400, dlogz = 0.1, evidence_margin = Inf, mean_margin = 0.25,
     failures = 0.0)
end

# Posterior expectation of `f` from the weighted samples of a result.
function weighted_mean(result, f)
    weighted = result.weighted
    return sum(exp(weighted.log_weight[row]) * f(weighted[row]) for row in 1:length(weighted))
end

# Run one case over the predeclared seeds and compare the evidence and the
# monitored posterior means with their true values. `run` samples the case with
# one seed. Each monitor is a label, a function of the parameter point, and its
# true posterior mean and standard deviation.
function check_nested_case(run, name, log_evidence, monitors)
    results = SamplingResult[]
    failures = 0
    for seed in NESTED.seeds
        try
            push!(results, run(seed))
        catch error
            SUITE == "statistical" && !(error isa InterruptException) || rethrow()
            failures += 1
        end
    end
    @test failures <= NESTED.failures * length(NESTED.seeds)
    isempty(results) && return results

    deviation = [result.evidence.log_evidence for result in results] .- log_evidence
    reported = [result.evidence.log_evidence_err for result in results]
    @test all(error -> error > 0, reported)
    if length(results) > 1
        bias = mean(deviation)
        interval = 1.96 * std(deviation) / sqrt(length(deviation))
        @test abs(bias) + interval <= NESTED.evidence_margin
        covered = count(abs.(deviation) .<= reported)
        @info "nested evidence over $(length(results)) seeds" case = name bias interval scatter = std(deviation) mean_reported_error = mean(reported) coverage_68 = "$covered of $(length(results))"
    else
        @test abs(only(deviation)) <= 5 * only(reported)
    end

    for (label, f, truth_mean, truth_std) in monitors
        estimates = [weighted_mean(result, f) for result in results]
        interval = length(estimates) > 1 ? 1.96 * std(estimates) / sqrt(length(estimates)) : 0.0
        @test abs(mean(estimates) - truth_mean) + interval <= NESTED.mean_margin * truth_std
        # The equally weighted posterior draws describe the same posterior.
        draws = reduce(vcat, [[f(result.posterior[row]) for row in 1:length(result.posterior)] for result in results])
        @test abs(mean(draws) - truth_mean) <= 0.25 * truth_std
        @test abs(std(draws) / truth_std - 1) <= 0.25
    end
    return results
end

# BAT's nested sampling prints progress that it has no setting to turn off.
quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)

# The regression of the Python Bilby fixtures with its conjugate results.
function regression_fixture()
    fixtures = read_python_reference_profile(joinpath(PYTHON_REFERENCE_ROOT, "stable"), "stable")
    regression = fixtures["gaussian_regression"]
    x = reference_vector(regression["x"], "x")
    posterior_covariance = reference_rows(regression["posterior_covariance"], "posterior_covariance", 2, 2)
    return (;
        fixtures, x,
        y = reference_vector(regression["y"], "y", length(x)),
        design = hcat(x, ones(length(x))),
        prior_mean = reference_vector(regression["prior_mean"], "prior_mean", 2),
        prior_std = reference_vector(regression["prior_std"], "prior_std", 2),
        sigma = reference_number(regression["sigma"], "sigma"),
        posterior_mean = reference_vector(regression["posterior_mean"], "posterior_mean", 2),
        posterior_std = [sqrt(posterior_covariance[1][1]), sqrt(posterior_covariance[2][2])],
        log_evidence = reference_number(regression["log_evidence"], "log_evidence"),
    )
end

# The regression with independent Gaussian priors and known noise.
function fixed_noise_problem(data)
    line(θ) = MvNormal(θ.slope .* data.x .+ θ.intercept, θ.sigma^2 * I)
    prior = (
        slope = Normal(data.prior_mean[1], data.prior_std[1]),
        intercept = Normal(data.prior_mean[2], data.prior_std[2]),
        sigma = data.sigma,
    )
    return BayesianProblem(ObservationLikelihood(line, data.y), prior)
end

# The same regression with one correlated Gaussian prior on both coefficients.
function correlated_problem(data, covariance)
    line(θ) = MvNormal(data.design * θ.coefficients, θ.sigma^2 * I)
    return BayesianProblem(
        ObservationLikelihood(line, data.y), (coefficients = MvNormal(data.prior_mean, covariance), sigma = data.sigma),
    )
end
