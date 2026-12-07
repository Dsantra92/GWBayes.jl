using Distributions
using LinearAlgebra: I
using Random: Xoshiro

struct ReferencedLikelihood
    offset::Float64
end
GWBayes.log_likelihood(likelihood::ReferencedLikelihood, θ::NamedTuple) = likelihood.offset - θ.x^2 / 2
GWBayes.noise_log_likelihood(likelihood::ReferencedLikelihood) = likelihood.offset - 8.0

function test_reference_density(actual, expected)
    @test actual isa Real
    test_logpdf_match(actual, expected)
end

function regression_prior(fixture, sigma)
    prior_mean = reference_vector(fixture["prior_mean"], "prior_mean", 2)
    prior_std = reference_vector(fixture["prior_std"], "prior_std", 2)
    return (
        slope = Normal(prior_mean[1], prior_std[1]),
        intercept = Normal(prior_mean[2], prior_std[2]),
        sigma = sigma,
    )
end

function regression_problems(fixture, sigma)
    x = reference_vector(fixture["x"], "x")
    y = reference_vector(fixture["y"], "y", length(x))
    prior = regression_prior(fixture, sigma)
    line(θ) = MvNormal(θ.slope .* x .+ θ.intercept, θ.sigma^2 * I)
    pointwise(θ) = sum(logpdf.(Normal.(θ.slope .* x .+ θ.intercept, θ.sigma), y))
    return (BayesianProblem(ObservationLikelihood(line, y), prior), BayesianProblem(pointwise, prior))
end

function check_regression_contract(fixture)
    sigma = reference_number(fixture["sigma"], "sigma")
    points = reference_rows(fixture["points"], "points", 2)
    ref_ll = reference_vector(fixture["log_likelihood"], "log_likelihood", length(points))
    ref_lp = reference_vector(fixture["log_prior"], "log_prior", length(points))

    for problem in regression_problems(fixture, sigma)
        @test sampled_names(problem) == (:slope, :intercept)
        @test fixed_names(problem) == (:sigma,)
        @test ismissing(noise_log_likelihood(problem))
        for (index, point) in enumerate(points)
            θ = (slope = point[1], intercept = point[2])
            test_reference_density(log_likelihood(problem, θ), ref_ll[index])
            test_reference_density(log_likelihood(problem, point), ref_ll[index])
            test_reference_density(log_prior(problem, θ), ref_lp[index])
            test_reference_density(log_prior(problem, point), ref_lp[index])
            test_reference_density(log_joint(problem, θ), ref_ll[index] + ref_lp[index])
            @test ismissing(log_likelihood_ratio(problem, θ))
        end
    end
end

function check_sampled_noise_contract(fixture)
    bounds = reference_vector(fixture["sigma_bounds"], "sigma_bounds", 2)
    points = reference_rows(fixture["points"], "points", 3)
    ref_ll = reference_vector(fixture["log_likelihood"], "log_likelihood", length(points))
    ref_lp = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)

    for problem in regression_problems(fixture, Uniform(bounds[1], bounds[2]))
        @test sampled_names(problem) == (:slope, :intercept, :sigma)
        @test fixed_names(problem) == ()
        for (index, point) in enumerate(points)
            θ = (slope = point[1], intercept = point[2], sigma = point[3])
            test_reference_density(log_likelihood(problem, θ), ref_ll[index])
            test_reference_density(log_prior(problem, θ), ref_lp[index])
            test_reference_density(log_joint(problem, point), ref_ll[index] + ref_lp[index])
        end
    end

    # The likelihood is not evaluated where the prior density is zero.
    calls = Ref(0)
    counted(θ) = (calls[] += 1; 0.0)
    problem = BayesianProblem(counted, regression_prior(fixture, Uniform(bounds[1], bounds[2])))
    @test log_joint(problem, (slope = 0.0, intercept = 0.0, sigma = bounds[2] + 1)) == -Inf
    @test calls[] == 0
    @test isfinite(log_joint(problem, (slope = 0.0, intercept = 0.0, sigma = bounds[2])))
    @test calls[] == 1
end

function check_gaussian_prior_contract(fixture)
    lo, hi = reference_vector(fixture["scalar_bounds"], "scalar_bounds", 2)
    scalar = IndependentPrior(
        s = truncated(Normal(fixture["scalar_mu"], fixture["scalar_sigma"]), lo, hi),
    )
    scalar_points = reference_vector(fixture["scalar_points"], "scalar_points")
    scalar_ref = reference_vector(
        fixture["scalar_log_prior"], "scalar_log_prior", length(scalar_points); allow_inf = true,
    )
    for (value, expected) in zip(scalar_points, scalar_ref)
        test_reference_density(log_prior(scalar, (s = value,)), expected)
    end

    mean = reference_vector(fixture["mv_mean"], "mv_mean", 2)
    covariance = permutedims(hcat(reference_rows(fixture["mv_covariance"], "mv_covariance", 2, 2)...))
    points = reference_rows(fixture["mv_points"], "mv_points", 2)
    expected = reference_vector(fixture["mv_log_prior"], "mv_log_prior", length(points))

    # An array-valued parameter with a correlated Gaussian prior.
    correlated = IndependentPrior(ab = MvNormal(mean, covariance))
    @test dimension(correlated) == 2
    @test coordinate_names(correlated) == ["ab[1]", "ab[2]"]
    # The same density as a multivariate likelihood of a fixed observation.
    centered = BayesianProblem(
        ObservationLikelihood(θ -> MvNormal(θ.center, covariance), mean),
        (center = MvNormal(zeros(2), 4.0 * I),),
    )
    for (point, reference) in zip(points, expected)
        test_reference_density(log_prior(correlated, (ab = point,)), reference)
        test_reference_density(log_prior(correlated, point), reference)
        test_reference_density(log_likelihood(centered, (center = point,)), reference)
        test_reference_density(log_likelihood(centered, point), reference)
    end
end

function check_dirichlet_contract(fixture)
    prior = IndependentPrior(w = Dirichlet(3, 1.0))
    @test dimension(prior) == 3
    points = reference_rows(fixture["points"], "points", 2)
    expected = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)
    for ((w0, w1), reference) in zip(points, expected)
        test_reference_density(log_prior(prior, (w = [w0, w1, 1 - w0 - w1],)), reference)
    end
end

function check_mixture_contract(fixture)
    lo, hi = reference_vector(fixture["bounds"], "bounds", 2)
    weights = reference_vector(fixture["weights"], "weights", 2)
    means = reference_rows(fixture["means"], "means", 2, 2)
    stds = reference_vector(fixture["stds"], "stds", 2)
    points = reference_rows(fixture["points"], "points", 2)
    ref_ll = reference_vector(fixture["log_likelihood"], "log_likelihood", length(points))
    ref_lp = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)

    mixture = MixtureModel([MvNormal(means[k], stds[k]^2 * I) for k in 1:2], weights)
    scalars = BayesianProblem(θ -> logpdf(mixture, [θ.x, θ.y]), (x = Uniform(lo, hi), y = Uniform(lo, hi)))
    vector = BayesianProblem(
        θ -> logpdf(mixture, θ.position),
        (position = product_distribution([Uniform(lo, hi), Uniform(lo, hi)]),),
    )
    for (index, point) in enumerate(points)
        test_reference_density(log_likelihood(scalars, (x = point[1], y = point[2])), ref_ll[index])
        test_reference_density(log_prior(scalars, point), ref_lp[index])
        test_reference_density(log_likelihood(vector, (position = point,)), ref_ll[index])
        test_reference_density(log_prior(vector, (position = point,)), ref_lp[index])
    end
end

@testset "Problem contracts" begin
    @testset "Python Bilby densities: $profile" for profile in ("stable", "main")
        fixtures = read_python_reference_profile(joinpath(PYTHON_REFERENCE_ROOT, profile), profile)
        @testset "gaussian_regression" begin
            check_regression_contract(fixtures["gaussian_regression"])
        end
        @testset "sampled_noise_regression" begin
            check_sampled_noise_contract(fixtures["sampled_noise_regression"])
        end
        @testset "scalar_and_correlated_gaussian_prior" begin
            check_gaussian_prior_contract(fixtures["scalar_and_correlated_gaussian_prior"])
        end
        @testset "dirichlet_prior" begin
            check_dirichlet_contract(fixtures["dirichlet_prior"])
        end
        @testset "gaussian_mixture" begin
            check_mixture_contract(fixtures["gaussian_mixture"])
        end
    end

    @testset "Poisson counts" begin
        counts = [3, 0, 7, 2, 5]
        exposure = [1.0, 0.5, 2.0, 1.0, 1.5]
        # Python Bilby's PoissonLikelihood sums -rate + y log(rate) - log(y!).
        analytic(rates) = sum(-rate + k * log(rate) - log(factorial(k)) for (k, rate) in zip(counts, rates))
        prior = (rate = Gamma(2.0, 1.5),)
        scaled = BayesianProblem(
            ObservationLikelihood(θ -> product_distribution(Poisson.(θ.rate .* exposure)), counts), prior,
        )
        independent = BayesianProblem(ObservationLikelihood(θ -> Poisson(θ.rate), counts), prior)
        for rate in (0.4, 1.0, 2.75, 9.0)
            θ = (rate = rate,)
            @test isapprox(log_likelihood(scaled, θ), analytic(rate .* exposure); atol = 1e-10, rtol = 1e-10)
            @test isapprox(log_likelihood(independent, θ), analytic(fill(rate, 5)); atol = 1e-10, rtol = 1e-10)
            @test isapprox(log_prior(scaled, θ), log(rate) - rate / 1.5 - 2 * log(1.5); atol = 1e-10, rtol = 1e-10)
        end
        @test log_prior(scaled, (rate = -1.0,)) == -Inf
        unsupported = BayesianProblem(ObservationLikelihood(θ -> Poisson(θ.rate), [2, -1]), prior)
        @test log_likelihood(unsupported, (rate = 1.0,)) == -Inf
    end

    @testset "noise reference and likelihood ratio" begin
        template = [0.5, -1.0, 2.0, 1.5]
        observations = [0.75, -0.5, 1.25, 2.0]
        sigma = 0.8
        signal(θ) = MvNormal(θ.amplitude .* template, sigma^2 * I)
        noise = MvNormal(zeros(4), sigma^2 * I)
        prior = (amplitude = Uniform(-2, 2),)
        problem = BayesianProblem(ObservationLikelihood(signal, observations; noise), prior)

        expected_noise = sum(normal_logpdf.(observations, sigma))
        @test isapprox(noise_log_likelihood(problem), expected_noise; atol = 1e-10, rtol = 1e-10)
        for amplitude in (-1.5, 0.3, 1.0)
            θ = (amplitude = amplitude,)
            expected_ratio = (2 * amplitude * sum(observations .* template) - amplitude^2 * sum(abs2, template)) /
                             (2 * sigma^2)
            @test isapprox(log_likelihood_ratio(problem, θ), expected_ratio; atol = 1e-10, rtol = 1e-10)
            @test isapprox(log_likelihood(problem, θ), expected_noise + expected_ratio; atol = 1e-10, rtol = 1e-10)
            @test log_likelihood_ratio(problem, [amplitude]) == log_likelihood_ratio(problem, θ)
        end
        # A vanishing signal is the reference hypothesis.
        @test isapprox(log_likelihood_ratio(problem, (amplitude = 0.0,)), 0.0; atol = 1e-12)

        undefined = BayesianProblem(ObservationLikelihood(signal, observations), prior)
        @test ismissing(noise_log_likelihood(undefined))
        @test ismissing(log_likelihood_ratio(undefined, (amplitude = 1.0,)))
        @test isfinite(log_likelihood(undefined, (amplitude = 1.0,)))

        @test noise_log_likelihood(BayesianProblem(θ -> 0.0, prior; noise_log_likelihood = -3)) === -3.0
        @test ismissing(noise_log_likelihood(
            BayesianProblem(ObservationLikelihood(signal, observations; noise), prior; noise_log_likelihood = missing),
        ))
        @test_throws r"finite or `missing`" BayesianProblem(θ -> 0.0, prior; noise_log_likelihood = NaN)
        @test_throws r"finite or `missing`" BayesianProblem(θ -> 0.0, prior; noise_log_likelihood = -Inf)
        @test_throws r"real number or `missing`" BayesianProblem(θ -> 0.0, prior; noise_log_likelihood = "none")
        @test_throws r"noise must be a distribution" ObservationLikelihood(signal, observations; noise = 0.0)

        typed = BayesianProblem(ReferencedLikelihood(2.5), (x = Normal(),))
        @test noise_log_likelihood(typed) === -5.5
        @test log_likelihood(typed, (x = 2.0,)) === 0.5
        @test log_likelihood_ratio(typed, (x = 2.0,)) === 6.0
    end

    @testset "likelihood return values" begin
        prior = (x = Normal(),)
        @test_throws r"ObservationLikelihood\(model, observations\)" log_likelihood(
            BayesianProblem(θ -> Normal(θ.x, 1.0), prior), (x = 0.0,),
        )
        @test_throws r"must return a real log likelihood" log_likelihood(
            BayesianProblem(θ -> "invalid", prior), (x = 0.0,),
        )
        @test_throws r"must return a distribution" log_likelihood(
            BayesianProblem(ObservationLikelihood(θ -> θ.x, [1.0]), prior), (x = 0.0,),
        )
        @test GWBayes.is_differentiable(BayesianProblem(θ -> 0.0, prior))
    end

    @testset "named parameters and sample order" begin
        prior = IndependentPrior(
            amplitude = Normal(1.0, 2.0),
            offsets = MvNormal(zeros(2), 4.0 * I),
            count = Poisson(3.0),
            mixing = MatrixNormal(zeros(2, 2), Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2)),
            template = [1.0, 2.0, 3.0],
            scale = Dirac(2.5),
        )
        @test prior === IndependentPrior(prior.entries)
        @test parameter_names(prior) == (:amplitude, :offsets, :count, :mixing, :template, :scale)
        @test sampled_names(prior) == (:amplitude, :offsets, :count, :mixing)
        @test fixed_names(prior) == (:template, :scale)
        @test dimension(prior) == 8
        @test coordinate_names(prior) == [
            "amplitude", "offsets[1]", "offsets[2]", "count",
            "mixing[1,1]", "mixing[2,1]", "mixing[1,2]", "mixing[2,2]",
        ]

        θ = (
            amplitude = 0.5, offsets = [1.0, -2.0], count = 4, mixing = [0.1 0.3; 0.2 0.4],
            template = [1.0, 2.0, 3.0], scale = 2.5,
        )
        flat = GWBayes.flatten(prior, θ)
        @test flat == [0.5, 1.0, -2.0, 4.0, 0.1, 0.2, 0.3, 0.4]
        restored = @inferred GWBayes.unflatten(prior, flat)
        @test restored == θ
        @test restored.count isa Int
        @test restored.template === prior.entries.template
        @test restored.scale === 2.5
        @test_throws DimensionMismatch GWBayes.unflatten(prior, flat[1:7])
        @test_throws InexactError GWBayes.unflatten(prior, [0.5, 1.0, -2.0, 4.5, 0.1, 0.2, 0.3, 0.4])

        expected = logpdf(Normal(1.0, 2.0), 0.5) + logpdf(MvNormal(zeros(2), 4.0 * I), [1.0, -2.0]) +
                   logpdf(Poisson(3.0), 4) + logpdf(prior.entries.mixing, θ.mixing)
        @test (@inferred log_prior(prior, θ)) ≈ expected
        @test log_prior(prior, flat) ≈ expected

        # Fixed parameters may be omitted, and names may come in any order.
        sampled = (mixing = θ.mixing, count = 4, offsets = [1.0, -2.0], amplitude = 0.5)
        @test log_prior(prior, sampled) ≈ expected
        @test GWBayes.flatten(prior, sampled) == flat
        @test_throws r"missing sampled parameter count" log_prior(prior, Base.structdiff(sampled, (count = 0,)))
        @test_throws r"unknown parameter extra" log_prior(prior, merge(sampled, (extra = 1.0,)))
        @test_throws r"parameter scale is fixed at 2.5" log_prior(prior, merge(θ, (scale = 3.0,)))
        @test_throws r"parameter template is fixed" log_prior(prior, merge(sampled, (template = [1.0, 2.0],)))
        @test_throws DimensionMismatch log_prior(prior, merge(θ, (offsets = [1.0, 2.0, 3.0],)))
        @test_throws r"expected a value with size \(2,\)" log_prior(prior, merge(θ, (offsets = 1.0,)))
        @test_throws DimensionMismatch GWBayes.flatten(prior, merge(θ, (mixing = [0.1 0.2],)))

        problem = BayesianProblem(θ -> θ.scale * sum(θ.template) + θ.amplitude, prior)
        @test parameter_names(problem) == parameter_names(prior)
        @test dimension(problem) == 8
        @test coordinate_names(problem) == coordinate_names(prior)
        @test log_likelihood(problem, sampled) == 15.5
        @test log_likelihood(problem, flat) == 15.5
        @test GWBayes.unflatten(problem, GWBayes.flatten(problem, sampled)) == θ

        draw = rand(Xoshiro(7), prior)
        @test draw == rand(Xoshiro(7), prior)
        @test keys(draw) == parameter_names(prior)
        @test draw.template === prior.entries.template
        @test isfinite(log_prior(prior, draw))
        @test keys(rand(prior)) == parameter_names(prior)

        @test_throws r"at least one parameter" IndependentPrior()
        @test_throws r"log_prior is reserved" IndependentPrior(log_prior = Normal())
        @test_throws r"unsupported prior" IndependentPrior(factor = LKJCholesky(2, 1.0))
        @test occursin("scale = 2.5 (fixed)", sprint(show, MIME"text/plain"(), prior))
        @test sprint(show, prior) == "IndependentPrior(amplitude, offsets, count, mixing, template, scale)"
    end
end
