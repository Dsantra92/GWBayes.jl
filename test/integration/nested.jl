using NestedSamplers: NestedSamplers, Nested, NestedModel

function sample_nested(problem; seed, live = NESTED.live, settings...)
    return run_sampler(problem; sampler = Nested(cube_dimension(problem), live), seed, dlogz = NESTED.dlogz, settings...)
end

function check_nested(name, problem, log_evidence, monitors)
    return check_nested_case(seed -> sample_nested(problem; seed), name, log_evidence, monitors)
end

@testset "Nested sampling ($SUITE)" begin
    extension = Base.get_extension(GWBayes, :GWBayesNestedSamplersExt)
    @test extension isa Module
    @test isempty(Test.detect_ambiguities(GWBayes, extension))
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

    @testset "regression with fixed noise" begin
        truth_mean = reference_vector(regression["posterior_mean"], "posterior_mean", 2)
        truth_cov = reference_rows(regression["posterior_covariance"], "posterior_covariance", 2, 2)
        log_evidence = reference_number(regression["log_evidence"], "log_evidence")
        # The Python Bilby evidence agrees with the conjugate result.
        @test log_evidence ≈ conjugate_log_evidence(design, y, fixed_sigma, prior_mean, Diagonal(prior_std .^ 2))
        check_nested("regression with fixed noise", fixed_noise, log_evidence, [
            ("slope", θ -> θ.slope, truth_mean[1], sqrt(truth_cov[1][1])),
            ("intercept", θ -> θ.intercept, truth_mean[2], sqrt(truth_cov[2][2])),
        ])
    end

    @testset "regression with sampled noise" begin
        lo, hi = reference_vector(fixtures["sampled_noise_regression"]["sigma_bounds"], "sigma_bounds", 2)
        problem = BayesianProblem(ObservationLikelihood(line, y), merge(scalar_priors, (sigma = Uniform(lo, hi),)))
        truth = sampled_noise_truth(design, y, prior_mean, Diagonal(prior_std .^ 2), lo, hi)
        check_nested("regression with sampled noise", problem, truth.log_evidence, [
            ("slope", θ -> θ.slope, truth.mean[1], truth.std[1]),
            ("intercept", θ -> θ.intercept, truth.mean[2], truth.std[2]),
            ("sigma", θ -> θ.sigma, truth.mean[3], truth.std[3]),
        ])
    end

    @testset "truncated and uniform marginals" begin
        gaussian = fixtures["scalar_and_correlated_gaussian_prior"]
        mu = reference_number(gaussian["scalar_mu"], "scalar_mu")
        sigma = reference_number(gaussian["scalar_sigma"], "scalar_sigma")
        lo, hi = reference_vector(gaussian["scalar_bounds"], "scalar_bounds", 2)
        truncated_prior = truncated(Normal(mu, sigma), lo, hi)
        uniform_prior = Uniform(-2.0, 3.0)
        problem = BayesianProblem(
            θ -> logpdf(Normal(θ.s, 0.4), 0.9) + logpdf(Normal(θ.t, 0.6), 1.1),
            (s = truncated_prior, t = uniform_prior),
        )
        s_truth = scalar_truth(truncated_prior, s -> pdf(Normal(s, 0.4), 0.9), lo, hi)
        t_truth = scalar_truth(uniform_prior, t -> pdf(Normal(t, 0.6), 1.1), -2.0, 3.0)
        results = check_nested(
            "truncated and uniform marginals", problem, s_truth.log_evidence + t_truth.log_evidence,
            [("s", θ -> θ.s, s_truth.mean, s_truth.std), ("t", θ -> θ.t, t_truth.mean, t_truth.std)],
        )
        @test all(result -> all(s -> lo <= s <= hi, result.weighted.parameters.s), results)
        @test all(result -> all(t -> -2 <= t <= 3, result.weighted.parameters.t), results)
    end

    @testset "correlated Gaussian prior" begin
        covariance = [1.5625 0.6; 0.6 0.5625]
        problem = BayesianProblem(
            ObservationLikelihood(θ -> MvNormal(design * θ.coefficients, θ.sigma^2 * I), y),
            (coefficients = MvNormal(prior_mean, covariance), sigma = fixed_sigma),
        )
        truth_mean, truth_cov = conjugate_posterior(design, y, fixed_sigma, prior_mean, covariance)
        log_evidence = conjugate_log_evidence(design, y, fixed_sigma, prior_mean, covariance)
        results = check_nested("correlated Gaussian prior", problem, log_evidence, [
            ("coefficients[1]", θ -> θ.coefficients[1], truth_mean[1], sqrt(truth_cov[1, 1])),
            ("coefficients[2]", θ -> θ.coefficients[2], truth_mean[2], sqrt(truth_cov[2, 2])),
        ])
        @test first(results).posterior.parameters.coefficients isa Vector{Vector{Float64}}
        @test coordinate_names(first(results)) == ["coefficients[1]", "coefficients[2]"]
    end

    @testset "Dirichlet prior" begin
        concentration = [1.5, 2.0, 0.7]
        counts = [5, 3, 2]
        problem = BayesianProblem(θ -> logpdf(Multinomial(sum(counts), θ.w), counts), (w = Dirichlet(concentration),))
        posterior = Dirichlet(concentration .+ counts)
        log_evidence = logpdf(DirichletMultinomial(sum(counts), concentration), counts)
        results = check_nested("Dirichlet prior", problem, log_evidence, [
            ("w[$k]", θ -> θ.w[k], mean(posterior)[k], sqrt(var(posterior)[k])) for k in 1:3
        ])
        # Three weights are sampled from two unit-cube coordinates.
        result = first(results)
        @test dimension(problem) == 3
        @test size(result.native.cube, 2) == cube_dimension(problem) == 2
        @test all(w -> sum(w) ≈ 1, result.weighted.parameters.w)
        @test coordinate_names(result) == ["w[1]", "w[2]", "w[3]"]
    end

    @testset "conditional priors" begin
        conditional = fixtures["nested_conditional_prior"]
        expected(name) = reference_number(conditional[name], name)
        # A flat marginal with a flat conditional, with the likelihood L = x.
        flat = BayesianProblem(θ -> log(θ.x), ConditionalPrior(x = Uniform(0, 1), y = θ -> Uniform(0, θ.x)))
        results = check_nested("flat conditional", flat, log(expected("analytic_evidence_L_equals_x")), [
            ("x", θ -> θ.x, 2 / 3, sqrt(1 / 18)), ("y", θ -> θ.y, 1 / 3, sqrt(1 / 18)),
        ])
        @test all(result -> all(θ -> 0 <= θ.y <= θ.x <= 1, (result.weighted[row] for row in 1:length(result.weighted))), results)

        # The uniform prior on the same triangle is a different prior.
        triangle = BayesianProblem(θ -> log(θ.x), ConditionalPrior(x = Beta(2, 1), y = θ -> Uniform(0, θ.x)))
        truth_mean = reference_vector(
            conditional["uniform_triangle_posterior_mean_L_equals_x"], "uniform_triangle_posterior_mean_L_equals_x", 2,
        )
        check_nested("uniform triangle", triangle, log(expected("uniform_triangle_evidence_L_equals_x")), [
            ("x", θ -> θ.x, truth_mean[1], sqrt(3 / 80)), ("y", θ -> θ.y, truth_mean[2], sqrt(19 / 320)),
        ])
    end

    @testset "normalized and masked half box" begin
        half_box = fixtures["half_box_constraint"]
        lo, hi = reference_vector(half_box["x_constraint_bounds"], "x_constraint_bounds", 2)
        expected(name) = reference_number(half_box[name], name)
        monitors = [("x", θ -> θ.x, 1 / 3, sqrt(1 / 72))]
        # The normalized half box as an explicit transform, with the likelihood L = 2x.
        normalized = BayesianProblem(θ -> log(2θ.x), (x = Uniform(lo, hi), y = Uniform(0, 1)))
        results = check_nested(
            "normalized half box", normalized, log(expected("analytic_linear_2x_evidence_normalized")), monitors,
        )
        @test all(result -> result.native.excluded == 0, results)
        @test all(result -> result.evidence.log_evidence == result.native.log_evidence, results)

        # The unit box with the same region cut out by the likelihood. Half of
        # the starting points are excluded, and the evidence accounts for them.
        masked = BayesianProblem(θ -> lo < θ.x < hi ? log(2θ.x) : -Inf, (x = Uniform(0, 1), y = Uniform(0, 1)))
        truth = log(expected("analytic_linear_2x_evidence_masked"))
        results = check_nested("masked half box", masked, truth, monitors)
        for result in results
            excluded = result.native.excluded
            live = NESTED.live
            @test 0.35 * live < excluded < 0.65 * live
            @test result.evidence.log_evidence ≈ result.native.log_evidence + excluded / live + log1p(-excluded / live)
            @test result.evidence.log_evidence_err > result.native.log_evidence_err
            @test count(==(-Inf), result.weighted.log_likelihood) == excluded
            @test all(isfinite, result.posterior.log_likelihood)
        end
        if length(results) > 1
            # Without the correction the evidence is biased by about 0.19.
            raw_bias = mean(result.native.log_evidence for result in results) - truth
            @test 0.1 < raw_bias < 0.3
        end
    end

    @testset "result contract" begin
        problem = BayesianProblem(
            ObservationLikelihood(line, y), merge(scalar_priors, (sigma = fixed_sigma,)); noise_log_likelihood = -20.0,
        )
        settings = (sampler = Nested(2, 200), dlogz = 0.2)
        result = run_sampler(problem; settings..., seed = 31, label = "nested", require = (:evidence, :evidence_error, :weighted_samples))
        posterior, weighted = result.posterior, result.weighted
        @test GWBayes.Tables.schema(weighted).names == (:slope, :intercept, :sigma, :log_likelihood, :log_prior, :log_weight)
        @test GWBayes.Tables.schema(posterior).names ==
              (:slope, :intercept, :sigma, :log_likelihood, :log_prior, :chain, :iteration)
        @test sampled_names(result) == (:slope, :intercept)
        @test fixed_names(result) == (:sigma,)
        @test all(==(fixed_sigma), weighted.parameters.sigma)
        @test sum(exp, weighted.log_weight) ≈ 1

        # The posterior is a rejection sample of the weighted rows, and its
        # iteration column names the weighted row of each draw.
        rows = posterior.iteration
        @test issorted(rows) && allunique(rows)
        @test 0 < length(posterior) < length(weighted)
        @test all(==(1), posterior.chain)
        @test posterior.parameters.slope == weighted.parameters.slope[rows]
        @test posterior.log_likelihood == weighted.log_likelihood[rows]
        @test posterior.log_prior == weighted.log_prior[rows]
        @test argmax(weighted.log_weight) in rows
        for row in (1, length(weighted) ÷ 2, length(weighted))
            @test weighted.log_likelihood[row] ≈ log_likelihood(problem, weighted[row])
            @test weighted.log_prior[row] == log_prior(problem, weighted[row])
        end

        # Step data, weights, evidence and its uncertainty as NestedSamplers reported them.
        native = result.native
        @test keys(native) == (:cube, :log_likelihood, :log_weight, :log_evidence, :log_evidence_err, :excluded, :state)
        @test size(native.cube) == (length(weighted), 2)
        @test all(u -> 0 <= u <= 1, native.cube)
        @test from_unit_cube(problem, native.cube[7, :]) == weighted[7]
        @test native.log_likelihood == weighted.log_likelihood
        @test native.log_weight .- native.log_evidence ≈ weighted.log_weight
        @test issorted(native.log_likelihood[1:(length(weighted) - 200)])
        @test native.state.it == length(weighted)
        @test result.evidence.log_evidence == native.log_evidence
        @test result.evidence.log_evidence_err == native.log_evidence_err
        @test result.evidence.log_noise_evidence == -20.0
        @test result.evidence.log_bayes_factor ≈ native.log_evidence + 20.0

        # The same run through NestedSamplers alone gives the same weights and evidence.
        model = NestedModel(u -> log_likelihood(problem, from_unit_cube(problem, u)), identity)
        chain, state = NestedSamplers.StatsBase.sample(
            Xoshiro(31), model, Nested(2, 200); dlogz = 0.2, chain_type = Array, progress = false,
        )
        @test chain[:, 1:2] == native.cube
        @test chain[:, 3] ≈ exp.(weighted.log_weight)
        @test state.logz == native.log_evidence
        @test state.logzerr == native.log_evidence_err

        provenance = result.provenance
        @test provenance.sampler == "NestedSamplers.Nested"
        @test provenance.settings == (dlogz = 0.2,)
        @test provenance.seed == 31 && provenance.label == "nested"
        @test provenance.likelihood_evaluations > length(weighted)
        @test !provenance.likelihood_ratio

        repeat = run_sampler(problem; settings..., seed = 31)
        @test repeat.weighted.parameters == weighted.parameters
        @test repeat.posterior.iteration == rows
        @test repeat.evidence == result.evidence
        other = run_sampler(problem; settings..., seed = 32)
        @test other.evidence.log_evidence != result.evidence.log_evidence
        replay = run_sampler(problem; settings..., rng = copy(provenance.initial_rng))
        @test replay.posterior.parameters == posterior.parameters
        # Iteration and call limits stop a run early.
        short = run_sampler(problem; settings..., seed = 31, maxiter = 300)
        @test length(short.weighted) == 500

        @test capabilities(Nested(2, 200)) == SamplerCapabilities(;
            input = :likelihood, evidence = true, evidence_error = true, weighted_samples = true, state_export = true,
        )
        @test_throws r"built for 3 dimensions, but the prior takes 2 unit-cube coordinates" run_sampler(
            problem; sampler = Nested(3, 200),
        )
        @test_throws r"chain_type cannot be set" run_sampler(problem; settings..., chain_type = Array)
        @test_throws r"add_live cannot be set" run_sampler(problem; settings..., add_live = false)
        @test_throws r"log likelihood is NaN at \(x = " run_sampler(
            BayesianProblem(θ -> NaN, (x = Uniform(0, 1),)); sampler = Nested(1, 50),
        )
        @test_throws r"log likelihood is Inf" run_sampler(
            BayesianProblem(θ -> Inf, (x = Uniform(0, 1),)); sampler = Nested(1, 50),
        )

        # Priors without a unit-cube transform and discrete parameters are capability gaps.
        box = (x = Uniform(0, 1), y = Uniform(0, 1))
        constrained = BayesianProblem(θ -> 0.0, ConstrainedPrior(box, θ -> θ.x < 0.5; acceptance = 0.5))
        gap = try
            run_sampler(constrained; sampler = Nested(2, 50))
        catch error
            error
        end
        @test gap isa CapabilityError && gap.capability === :input
        @test occursin("constrained prior is a mask that has no unit-cube transform", sprint(showerror, gap))
        wide = BayesianProblem(θ -> 0.0, (m = MvTDist(3.0, zeros(2), Matrix(1.0I, 2, 2)),))
        @test_throws r"the priors of \(:m,\) have no unit-cube transform" run_sampler(wide; sampler = Nested(2, 50))
        counted = BayesianProblem(θ -> 0.0, (n = Poisson(3.0), rate = Gamma(2.0, 1.0)))
        @test_throws r"does not accept the discrete parameters \(:n,\)" run_sampler(counted; sampler = Nested(2, 50))
        @test_throws r"Nested cannot sample a .*NamedTuple" run_sampler((likelihood = sum,); sampler = Nested(3, 50))
    end
end
