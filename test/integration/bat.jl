using BAT: BAT, EllipsoidalNestedSampling
import NestedSamplers

function sample_bat(problem; seed, live = NESTED.live, dlogz = NESTED.dlogz)
    algorithm = EllipsoidalNestedSampling(; num_live_points = live, dlogz)
    return quiet(() -> run_sampler(problem; sampler = algorithm, seed))
end

check_bat(name, problem, log_evidence, monitors) =
    check_nested_case(seed -> sample_bat(problem; seed), "BAT: $name", log_evidence, monitors)

# BAT's transform from the unit cube to the sampled parameters of a prior.
bat_cube_transform(prior) = BAT.inverse(BAT.DistributionTransform(Uniform, GWBayes.bat_prior(prior)))

@testset "BAT workflow ($SUITE)" begin
    extension = Base.get_extension(GWBayes, :GWBayesBATExt)
    @test extension isa Module
    @test isempty(Test.detect_ambiguities(GWBayes, extension))
    data = regression_fixture()
    fixed_noise = fixed_noise_problem(data)
    rng = Xoshiro(20261341)

    @testset "priors and unit-cube transport" begin
        prior = IndependentPrior(
            slope = Normal(0.25, 1.25), scale = truncated(Normal(1.0, 0.5), 0.2, 2.5), rate = Gamma(2.0, 1.5),
            ab = MvNormal([0.4, -0.2], [1.5625 0.6; 0.6 0.5625]),
            pair = product_distribution([Uniform(-1, 2), Normal(0.5, 2.0)]),
            w = Dirichlet([1.5, 2.0, 0.7]), k = 2.5, label = "fixed",
        )
        sampled = (:slope, :scale, :rate, :ab, :pair, :w)
        bat = GWBayes.bat_prior(prior)
        # Fixed parameters, numeric or not, stay out of the BAT prior.
        @test keys(rand(rng, bat)) == sampled_names(prior) == sampled
        @test GWBayes.bat_prior(BayesianProblem(θ -> 0.0, prior)) == bat
        transform = bat_cube_transform(prior)
        @test cube_dimension(prior) == 9
        for _ in 1:25
            u = rand(rng, 9)
            core = from_unit_cube(prior, u)
            # BAT breaks the Dirichlet stick from the other end, which mirrors its coordinates.
            point, logabsdet = BAT.with_logabsdet_jacobian(transform, vcat(u[1:7], 1 .- u[8:9]))
            @test keys(point) == sampled
            @test all(name -> point[name] ≈ core[name], sampled)
            @test logabsdet ≈ -log_prior(prior, core)
            @test logpdf(bat, point) ≈ log_prior(prior, core)
        end

        conditional = ConditionalPrior(
            x = Uniform(0, 1), k = 2.0, y = θ -> Uniform(0, θ.x), z = Normal(0, 1), w = θ -> Normal(θ.z, θ.k),
        )
        bat = GWBayes.bat_prior(conditional)
        # The unconditional parameters come first in the BAT prior.
        @test keys(rand(rng, bat)) == (:x, :z, :y, :w)
        transform = bat_cube_transform(conditional)
        for _ in 1:25
            u = rand(rng, 4)
            core = from_unit_cube(conditional, u)
            point = transform(u[[1, 3, 2, 4]])
            @test all(name -> point[name] ≈ core[name], (:x, :y, :z, :w))
            @test logpdf(bat, point) ≈ log_prior(conditional, core)
        end
        # A conditional prior that depends on fixed parameters only is unconditional for BAT.
        scaled = GWBayes.bat_prior(ConditionalPrior(k = 2.0, y = θ -> Uniform(0, θ.k)))
        @test logpdf(scaled, (y = 1.5,)) ≈ -log(2)

        # BAT has one conditional level. The core transform has no such limit.
        three = ConditionalPrior(x = Uniform(0, 1), y = θ -> Uniform(0, θ.x), z = θ -> Normal(θ.y, 1))
        @test_throws r"BAT's distbind takes one conditional level" GWBayes.bat_prior(three)
        @test from_unit_cube(three, [0.5, 0.5, 0.5]) == (x = 0.5, y = 0.25, z = 0.25)
        box = (x = Uniform(0, 1), y = Uniform(0, 1))
        constrained = ConstrainedPrior(box, θ -> θ.x < 0.5; acceptance = 0.5)
        @test_throws r"constrained prior is a mask that has no BAT form" GWBayes.bat_prior(constrained)
        @test_throws r"no sampled parameters" GWBayes.bat_prior(IndependentPrior(k = 1.0))
    end

    @testset "posterior measure" begin
        posterior = GWBayes.bat_posterior(fixed_noise)
        for _ in 1:10
            θ = rand(rng, fixed_noise.prior)
            point = NamedTuple{sampled_names(fixed_noise)}(θ)
            @test BAT.DensityInterface.logdensityof(posterior, point) ≈ log_joint(fixed_noise, θ)
        end
        broken = GWBayes.bat_posterior(BayesianProblem(θ -> NaN, (x = Uniform(0, 1),)))
        @test_throws r"log likelihood is NaN at \(x = 0.5,\)" BAT.DensityInterface.logdensityof(broken, (x = 0.5,))
    end

    @testset "regression with fixed noise" begin
        check_bat("regression with fixed noise", fixed_noise, data.log_evidence, [
            ("slope", θ -> θ.slope, data.posterior_mean[1], data.posterior_std[1]),
            ("intercept", θ -> θ.intercept, data.posterior_mean[2], data.posterior_std[2]),
        ])
    end

    @testset "correlated Gaussian prior" begin
        covariance = [1.5625 0.6; 0.6 0.5625]
        problem = correlated_problem(data, covariance)
        truth_mean, truth_cov = conjugate_posterior(data.design, data.y, data.sigma, data.prior_mean, covariance)
        log_evidence = conjugate_log_evidence(data.design, data.y, data.sigma, data.prior_mean, covariance)
        results = check_bat("correlated Gaussian prior", problem, log_evidence, [
            ("coefficients[1]", θ -> θ.coefficients[1], truth_mean[1], sqrt(truth_cov[1, 1])),
            ("coefficients[2]", θ -> θ.coefficients[2], truth_mean[2], sqrt(truth_cov[2, 2])),
        ])
        @test first(results).posterior.parameters.coefficients isa Vector{Vector{Float64}}
    end

    @testset "Dirichlet prior" begin
        concentration = [1.5, 2.0, 0.7]
        counts = [5, 3, 2]
        problem = BayesianProblem(θ -> logpdf(Multinomial(sum(counts), θ.w), counts), (w = Dirichlet(concentration),))
        posterior = Dirichlet(concentration .+ counts)
        log_evidence = logpdf(DirichletMultinomial(sum(counts), concentration), counts)
        results = check_bat("Dirichlet prior", problem, log_evidence, [
            ("w[$k]", θ -> θ.w[k], mean(posterior)[k], sqrt(var(posterior)[k])) for k in 1:3
        ])
        @test all(w -> sum(w) ≈ 1, first(results).weighted.parameters.w)
    end

    @testset "conditional prior" begin
        conditional = data.fixtures["nested_conditional_prior"]
        triangle = BayesianProblem(θ -> log(θ.x), ConditionalPrior(x = Beta(2, 1), y = θ -> Uniform(0, θ.x)))
        truth_mean = reference_vector(
            conditional["uniform_triangle_posterior_mean_L_equals_x"], "uniform_triangle_posterior_mean_L_equals_x", 2,
        )
        log_evidence = log(reference_number(
            conditional["uniform_triangle_evidence_L_equals_x"], "uniform_triangle_evidence_L_equals_x",
        ))
        results = check_bat("uniform triangle", triangle, log_evidence, [
            ("x", θ -> θ.x, truth_mean[1], sqrt(3 / 80)), ("y", θ -> θ.y, truth_mean[2], sqrt(19 / 320)),
        ])
        @test all(θ -> 0 <= θ.y <= θ.x <= 1, (first(results).weighted[row] for row in 1:length(first(results).weighted)))
    end

    @testset "masked half box" begin
        half_box = data.fixtures["half_box_constraint"]
        lo, hi = reference_vector(half_box["x_constraint_bounds"], "x_constraint_bounds", 2)
        truth = log(reference_number(
            half_box["analytic_linear_2x_evidence_masked"], "analytic_linear_2x_evidence_masked",
        ))
        masked = BayesianProblem(θ -> lo < θ.x < hi ? log(2θ.x) : -Inf, (x = Uniform(0, 1), y = Uniform(0, 1)))
        results = check_bat("masked half box", masked, truth, [("x", θ -> θ.x, 1 / 3, sqrt(1 / 72))])
        for result in results
            excluded = count(==(-Inf), result.weighted.log_likelihood)
            reported = result.native.evalinfo.result.state
            @test 0.35 * NESTED.live < excluded < 0.65 * NESTED.live
            @test result.evidence.log_evidence ≈ reported.logz + excluded / NESTED.live + log1p(-excluded / NESTED.live)
            @test result.evidence.log_evidence_err > reported.logzerr
            @test all(isfinite, result.posterior.log_likelihood)
        end
    end

    @testset "result contract" begin
        problem = BayesianProblem(fixed_noise.likelihood, fixed_noise.prior; noise_log_likelihood = -20.0)
        algorithm = EllipsoidalNestedSampling(num_live_points = 200, dlogz = 0.2)
        sample(; settings...) = quiet(() -> run_sampler(problem; sampler = algorithm, settings...))
        result = sample(seed = 31, label = "bat", require = (:evidence, :evidence_error, :weighted_samples))
        posterior, weighted = result.posterior, result.weighted
        @test GWBayes.Tables.schema(weighted).names == (:slope, :intercept, :sigma, :log_likelihood, :log_prior, :log_weight)
        @test GWBayes.Tables.schema(posterior).names ==
              (:slope, :intercept, :sigma, :log_likelihood, :log_prior, :chain, :iteration)
        @test all(==(data.sigma), weighted.parameters.sigma)
        @test sum(exp, weighted.log_weight) ≈ 1

        rows = posterior.iteration
        @test issorted(rows) && allunique(rows)
        @test 0 < length(posterior) < length(weighted)
        @test all(==(1), posterior.chain)
        @test posterior.parameters.slope == weighted.parameters.slope[rows]
        @test posterior.log_likelihood == weighted.log_likelihood[rows]
        for row in (1, length(weighted) ÷ 2, length(weighted))
            @test weighted.log_likelihood[row] ≈ log_likelihood(problem, weighted[row])
            @test weighted.log_prior[row] == log_prior(problem, weighted[row])
        end

        # The native result is BAT's evaluated measure, with its samples and evidence.
        native = result.native
        samples = BAT.samplesof(native)
        state = native.evalinfo.result.state
        @test length(samples) == length(weighted) == state.it
        @test [θ.slope for θ in samples.v] == weighted.parameters.slope
        @test samples.weight ≈ exp.(weighted.log_weight)
        @test samples.logd ≈ weighted.log_likelihood .+ weighted.log_prior
        @test result.evidence.log_evidence == state.logz
        @test result.evidence.log_evidence_err == state.logzerr
        @test result.evidence.log_bayes_factor ≈ state.logz + 20.0

        provenance = result.provenance
        @test provenance.sampler == "BAT.EllipsoidalNestedSampling"
        @test provenance.seed == 31 && provenance.label == "bat"
        # BAT evaluates every sample a second time.
        @test provenance.likelihood_evaluations > 2 * length(weighted)

        repeat = sample(seed = 31)
        @test repeat.weighted.parameters == weighted.parameters
        @test repeat.posterior.iteration == rows
        @test repeat.evidence == result.evidence
        @test sample(seed = 32).evidence.log_evidence != result.evidence.log_evidence
        @test sample(rng = copy(provenance.initial_rng)).posterior.parameters == posterior.parameters

        @test capabilities(algorithm) == SamplerCapabilities(;
            input = :likelihood, evidence = true, evidence_error = true, weighted_samples = true,
        )
        @test_throws r"takes its settings in the algorithm, EllipsoidalNestedSampling\(; ...\), found dlogz" sample(
            dlogz = 0.1,
        )
        box = (x = Uniform(0, 1), y = Uniform(0, 1))
        constrained = BayesianProblem(θ -> 0.0, ConstrainedPrior(box, θ -> θ.x < 0.5; acceptance = 0.5))
        gap = try
            run_sampler(constrained; sampler = algorithm)
        catch error
            error
        end
        @test gap isa CapabilityError && gap.capability === :input
        wide = BayesianProblem(θ -> 0.0, (m = MvTDist(3.0, zeros(2), Matrix(1.0I, 2, 2)),))
        @test_throws r"the priors of \(:m,\) have no unit-cube transform" run_sampler(wide; sampler = algorithm)
        counted = BayesianProblem(θ -> 0.0, (n = Poisson(3.0), rate = Gamma(2.0, 1.0)))
        @test_throws r"does not accept the discrete parameters \(:n,\)" run_sampler(counted; sampler = algorithm)
        three = ConditionalPrior(x = Uniform(0, 1), y = θ -> Uniform(0, θ.x), z = θ -> Normal(θ.y, 1))
        @test_throws r"BAT's distbind takes one conditional level" run_sampler(
            BayesianProblem(θ -> 0.0, three); sampler = algorithm,
        )
    end
end
