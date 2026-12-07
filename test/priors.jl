using Distributions
using LinearAlgebra: I, cholesky, dot, logabsdet
using Random: Xoshiro
using Statistics: cov, mean

# Log absolute Jacobian determinant of `f` at `u` by central differences.
function finite_difference_logabsdet(f, u; step = 1e-6)
    n = length(u)
    jacobian = zeros(n, n)
    for column in 1:n
        forward = copy(u)
        backward = copy(u)
        forward[column] += step
        backward[column] -= step
        jacobian[:, column] = (f(forward) - f(backward)) / (2step)
    end
    return first(logabsdet(jacobian))
end

# Midpoints of `n` equal cells of the unit interval.
midpoints(n) = ((1:n) .- 0.5) ./ n

# Integral of `f` over the unit square by the midpoint rule.
function unit_square_integral(f, n)
    grid = midpoints(n)
    return sum(f(a, b) for a in grid, b in grid) / n^2
end

# The same integral with the first coordinate substituted by its square root,
# which removes a square-root singularity of `f` at zero.
smooth_unit_square_integral(f, n) = unit_square_integral((t, b) -> 2t * f(t^2, b), n)

function check_gaussian_transforms(fixture)
    mu = reference_number(fixture["scalar_mu"], "scalar_mu")
    sigma = reference_number(fixture["scalar_sigma"], "scalar_sigma")
    lo, hi = reference_vector(fixture["scalar_bounds"], "scalar_bounds", 2)
    scalar = IndependentPrior(s = truncated(Normal(mu, sigma), lo, hi))
    cube = reference_vector(fixture["scalar_cube_points"], "scalar_cube_points")
    rescaled = reference_vector(fixture["scalar_rescaled"], "scalar_rescaled", length(cube))
    for (u, expected) in zip(cube, rescaled)
        @test isapprox(from_unit_cube(scalar, [u]).s, expected; atol = 1e-10, rtol = 1e-10)
        0 < u < 1 && @test to_unit_cube(scalar, (s = expected,)) ≈ [u]
    end

    center = reference_vector(fixture["mv_mean"], "mv_mean", 2)
    covariance = reduce(hcat, reference_rows(fixture["mv_covariance"], "mv_covariance", 2, 2))
    correlated = IndependentPrior(ab = MvNormal(center, covariance))
    factor = cholesky(covariance).L
    cube = reference_rows(fixture["mv_cube_points"], "mv_cube_points", 2)
    rescaled = reference_rows(fixture["mv_rescaled"], "mv_rescaled", 2, length(cube))
    for (u, python_value) in zip(cube, rescaled)
        value = from_unit_cube(correlated, u).ab
        @test value ≈ center + factor * quantile.(Normal(), u)
        @test to_unit_cube(correlated, (ab = value,)) ≈ u
        # Python Bilby rotates with an eigenbasis instead of the Cholesky factor.
        # Both maps place the point at the same distance from the mean.
        distance(x) = dot(x - center, covariance \ (x - center))
        @test distance(value) ≈ distance(python_value) atol = 1e-9
        @test log_prior(correlated, (ab = value,)) ≈ log_prior(correlated, (ab = python_value,)) atol = 1e-9
    end
end

function check_dirichlet_transform(fixture)
    prior = IndependentPrior(w = Dirichlet(3, 1.0))
    @test dimension(prior) == 3
    @test cube_dimension(prior) == 2
    cube = reference_rows(fixture["cube_points"], "cube_points", 2)
    rescaled = reference_rows(fixture["rescaled"], "rescaled", 2, length(cube))
    for (u, expected) in zip(cube, rescaled)
        value = from_unit_cube(prior, u).w
        @test isapprox(value[1:2], expected; atol = 1e-10, rtol = 1e-10)
        @test sum(value) ≈ 1
        @test to_unit_cube(prior, (w = value,)) ≈ u
    end
end

function check_conditional_prior(fixture)
    prior = ConditionalPrior(x = Uniform(0, 1), y = θ -> Uniform(0, θ.x))
    points = reference_rows(fixture["points"], "points", 2)
    expected = reference_vector(fixture["log_prior"], "log_prior", length(points); allow_inf = true)
    for ((x, y), reference) in zip(points, expected)
        test_logpdf_match(log_prior(prior, (x = x, y = y)), reference)
        test_logpdf_match(log_prior(prior, [x, y]), reference)
    end
    cube = reference_rows(fixture["cube_points"], "cube_points", 2)
    rescaled = reference_rows(fixture["rescaled"], "rescaled", 2, length(cube))
    for (u, expected_point) in zip(cube, rescaled)
        point = from_unit_cube(prior, u)
        @test isapprox([point.x, point.y], expected_point; atol = 1e-10, rtol = 1e-10)
        @test to_unit_cube(prior, point) ≈ u
    end

    # Evidence for the likelihood L = x, integrated over the unit cube. The flat
    # marginal with a flat conditional differs from the uniform triangle.
    likelihood(prior) = (a, b) -> from_unit_cube(prior, [a, b]).x
    @test unit_square_integral(likelihood(prior), 200) ≈
          reference_number(fixture["analytic_evidence_L_equals_x"], "analytic_evidence_L_equals_x") atol = 1e-9

    triangle = ConditionalPrior(x = Beta(2, 1), y = θ -> Uniform(0, θ.x))
    @test log_prior(triangle, (x = 0.8, y = 0.4)) ≈ log(2)
    @test log_prior(triangle, (x = 0.3, y = 0.1)) ≈ log(2)
    @test log_prior(triangle, (x = 0.4, y = 0.8)) == -Inf
    evidence = smooth_unit_square_integral(likelihood(triangle), 200)
    @test isapprox(
        evidence,
        reference_number(fixture["uniform_triangle_evidence_L_equals_x"], "uniform_triangle_evidence_L_equals_x");
        atol = 1e-4,
    )
    posterior_mean = map((:x, :y)) do name
        weighted = (a, b) -> (point = from_unit_cube(triangle, [a, b]); point.x * point[name])
        smooth_unit_square_integral(weighted, 200) / evidence
    end
    expected_mean = reference_vector(
        fixture["uniform_triangle_posterior_mean_L_equals_x"], "uniform_triangle_posterior_mean_L_equals_x", 2,
    )
    @test isapprox(collect(posterior_mean), expected_mean; atol = 1e-4)

    # The unit box masked to the triangle integrates to its acceptance times
    # the evidence under the normalized triangle.
    box = (x = Uniform(0, 1), y = Uniform(0, 1))
    mask = ConstrainedPrior(box, θ -> θ.y < θ.x; acceptance = nothing)
    masked = unit_square_integral((x, y) -> exp(log_prior(mask, (x = x, y = y))) * x, 1_000)
    @test isapprox(masked, 1 / 3; atol = 5e-4)
    @test isapprox(masked, 0.5 * evidence; atol = 5e-4)
end

function check_half_box(fixture)
    lo, hi = reference_vector(fixture["x_constraint_bounds"], "x_constraint_bounds", 2)
    box = (x = Uniform(0, 1), y = Uniform(0, 1))
    # Python Bilby's Constraint excludes its bounds.
    inside(θ) = lo < θ.x < hi
    normalized = ConstrainedPrior(box, inside; acceptance = hi - lo)
    mask = ConstrainedPrior(box, inside; acceptance = nothing)
    points = reference_rows(fixture["points"], "points", 2)
    count = length(points)
    reference_normalized = reference_vector(fixture["log_prior_normalized"], "log_prior_normalized", count; allow_inf = true)
    reference_mask = reference_vector(fixture["log_prior_unnormalized"], "log_prior_unnormalized", count; allow_inf = true)
    for (index, (x, y)) in enumerate(points)
        test_logpdf_match(log_prior(normalized, (x = x, y = y)), reference_normalized[index])
        test_logpdf_match(log_prior(mask, (x = x, y = y)), reference_mask[index])
        test_logpdf_match(log_prior(mask, [x, y]), reference_mask[index])
    end

    # Direct integrals of the unit likelihood and of L = 2x against each prior.
    density(prior) = (x, y) -> exp(log_prior(prior, (x = x, y = y)))
    integral(prior, likelihood) = unit_square_integral((x, y) -> density(prior)(x, y) * likelihood(x), 400)
    expected(name) = reference_number(fixture[name], name)
    @test integral(normalized, x -> 1.0) ≈ expected("analytic_unit_likelihood_evidence_normalized")
    @test integral(mask, x -> 1.0) ≈ expected("analytic_unit_likelihood_evidence_masked")
    @test integral(normalized, x -> 2x) ≈ expected("analytic_linear_2x_evidence_normalized")
    @test integral(mask, x -> 2x) ≈ expected("analytic_linear_2x_evidence_masked")
    # The acceptance converts between the two measures.
    @test integral(mask, x -> 2x) ≈ normalized.acceptance * integral(normalized, x -> 2x)

    # The same normalized half box written as an explicit transform.
    explicit = IndependentPrior(x = Uniform(lo, hi), y = Uniform(0, 1))
    @test unit_square_integral((a, b) -> 2 * from_unit_cube(explicit, [a, b]).x, 400) ≈
          expected("analytic_linear_2x_evidence_normalized")
    for (x, y) in points[1:2]
        @test log_prior(explicit, (x = x, y = y)) ≈ log_prior(normalized, (x = x, y = y))
    end
end

@testset "Prior transforms and structure" begin
    @testset "Python Bilby transforms: $profile" for profile in ("stable", "main")
        fixtures = read_python_reference_profile(joinpath(PYTHON_REFERENCE_ROOT, profile), profile)
        @testset "scalar_and_correlated_gaussian_prior" begin
            check_gaussian_transforms(fixtures["scalar_and_correlated_gaussian_prior"])
        end
        @testset "dirichlet_prior" begin
            check_dirichlet_transform(fixtures["dirichlet_prior"])
        end
        @testset "nested_conditional_prior" begin
            check_conditional_prior(fixtures["nested_conditional_prior"])
        end
        @testset "half_box_constraint" begin
            check_half_box(fixtures["half_box_constraint"])
        end
    end

    @testset "unit-cube transform" begin
        prior = IndependentPrior(
            s = truncated(Normal(0.5, 1.25), -1, 2),
            ab = MvNormal([0.5, -0.25], [1.0 0.6; 0.6 1.5]),
            w = Dirichlet([1.5, 2.0, 0.7]),
            k = 2.5,
            g = product_distribution(fill(Uniform(0, 2), 2, 2)),
            pair = product_distribution([Exponential(2.0), Normal(1.0, 3.0)]),
        )
        # Fixed parameters take no coordinates and the Dirichlet takes one less.
        @test dimension(prior) == 12
        @test cube_dimension(prior) == 11
        @test GWBayes.has_cube_transform(prior)
        u = [0.25, 0.3, 0.75, 0.2, 0.55, 0.1, 0.2, 0.3, 0.4, 0.6, 0.85]
        point = @inferred from_unit_cube(prior, u)
        @test keys(point) == parameter_names(prior)
        @test point.k === 2.5
        @test point.s == quantile(truncated(Normal(0.5, 1.25), -1, 2), 0.25)
        @test point.g == [0.2 0.6; 0.4 0.8]
        @test point.pair == [quantile(Exponential(2.0), 0.6), quantile(Normal(1.0, 3.0), 0.85)]
        @test sum(point.w) ≈ 1
        @test isfinite(log_prior(prior, point))
        @test to_unit_cube(prior, point) ≈ u
        @test to_unit_cube(prior, Base.structdiff(point, (k = 0,))) ≈ u

        # Uniform coordinates give the prior density: the Jacobian of the
        # transform is the inverse of the density at the transformed point.
        free(θ) = vcat(θ.s, θ.ab, θ.w[1:2], vec(θ.g), θ.pair)
        for coordinates in (u, fill(0.5, 11), [0.9, 0.1, 0.6, 0.7, 0.2, 0.5, 0.5, 0.95, 0.05, 0.3, 0.4])
            jacobian = finite_difference_logabsdet(v -> free(from_unit_cube(prior, v)), coordinates)
            @test jacobian ≈ -log_prior(prior, from_unit_cube(prior, coordinates)) atol = 1e-5
        end

        # Moments of the transformed uniform draws.
        correlated = IndependentPrior(ab = MvNormal([0.5, -0.25], [1.0 0.6; 0.6 1.5]), w = Dirichlet([1.5, 2.0, 0.7]))
        rng = Xoshiro(20261212)
        draws = [from_unit_cube(correlated, rand(rng, 4)) for _ in 1:400_000]
        vectors = reduce(hcat, [draw.ab for draw in draws])
        @test isapprox(vec(mean(vectors; dims = 2)), [0.5, -0.25]; atol = 0.01)
        @test isapprox(cov(vectors; dims = 2), [1.0 0.6; 0.6 1.5]; rtol = 0.02)
        weights = reduce(hcat, [draw.w for draw in draws])
        @test isapprox(vec(mean(weights; dims = 2)), mean(Dirichlet([1.5, 2.0, 0.7])); atol = 0.002)
        @test isapprox(cov(weights; dims = 2), cov(Dirichlet([1.5, 2.0, 0.7])); atol = 0.002)

        # The corners of the cube map to the ends of the support.
        bounded = IndependentPrior(a = Uniform(-1, 3), b = Normal())
        @test from_unit_cube(bounded, [0.0, 0.0]) == (a = -1.0, b = -Inf)
        @test from_unit_cube(bounded, [1.0, 1.0]) == (a = 3.0, b = Inf)

        @test_throws DimensionMismatch from_unit_cube(prior, u[1:10])
        @test_throws DomainError from_unit_cube(bounded, [0.5, 1.5])
        @test_throws DomainError from_unit_cube(bounded, [-0.1, 0.5])
        @test_throws DomainError from_unit_cube(bounded, [NaN, 0.5])
        @test_throws DimensionMismatch to_unit_cube(correlated, (ab = [0.0, 0.0, 0.0], w = [0.2, 0.3, 0.5]))

        # Discrete parameters transform by their quantiles and have no inverse.
        counted = IndependentPrior(n = Poisson(3.0), rate = Gamma(2.0, 1.0))
        @test from_unit_cube(counted, [0.5, 0.5]).n === 3
        @test_throws r"discrete Poisson parameter has no unit-cube coordinates" to_unit_cube(counted, (n = 3, rate = 1.0))

        # Array-valued distributions without a transform are named.
        wide = IndependentPrior(x = Normal(), m = MvTDist(3.0, zeros(2), Matrix(1.0I, 2, 2)))
        @test !GWBayes.has_cube_transform(wide)
        @test_throws r"no unit-cube transform is defined for a prior of type GenericMvTDist" cube_dimension(wide)
        @test_throws r"no unit-cube transform" from_unit_cube(wide, [0.5, 0.5, 0.5])
        @test_throws r"no unit-cube transform" to_unit_cube(wide, (x = 0.0, m = [0.0, 0.0]))

        problem = BayesianProblem(θ -> -θ.b^2, bounded)
        @test cube_dimension(problem) == 2
        @test from_unit_cube(problem, [0.25, 0.5]) == (a = 0.0, b = 0.0)
        @test to_unit_cube(problem, (a = 0.0, b = 0.0)) ≈ [0.25, 0.5]
    end

    @testset "conditional priors" begin
        prior = ConditionalPrior(
            scale = 2.0,
            x = Beta(2, 1),
            y = θ -> Uniform(0, θ.x),
            offsets = θ -> MvNormal([θ.x, θ.y], θ.scale^2 * I),
            z = θ -> Normal(sum(θ.offsets), 0.5 + θ.y),
        )
        @test parameter_names(prior) == (:scale, :x, :y, :offsets, :z)
        @test sampled_names(prior) == (:x, :y, :offsets, :z)
        @test fixed_names(prior) == (:scale,)
        @test dimension(prior) == 5
        @test cube_dimension(prior) == 5
        @test coordinate_names(prior) == ["x", "y", "offsets[1]", "offsets[2]", "z"]
        @test GWBayes.has_cube_transform(prior)

        point = (scale = 2.0, x = 0.8, y = 0.3, offsets = [1.0, -0.5], z = 0.25)
        expected = logpdf(Beta(2, 1), 0.8) + logpdf(Uniform(0, 0.8), 0.3) +
                   logpdf(MvNormal([0.8, 0.3], 4.0 * I), [1.0, -0.5]) + logpdf(Normal(0.5, 0.8), 0.25)
        @test (@inferred log_prior(prior, point)) ≈ expected
        @test log_prior(prior, Base.structdiff(point, (scale = 0,))) ≈ expected
        @test log_prior(prior, GWBayes.flatten(prior, point)) ≈ expected
        @test GWBayes.unflatten(prior, [0.8, 0.3, 1.0, -0.5, 0.25]) == point
        # Outside the support of an earlier parameter, later priors are not built.
        @test log_prior(prior, merge(point, (x = -0.5,))) == -Inf
        @test log_prior(prior, merge(point, (y = 0.9,))) == -Inf
        @test_throws r"parameter scale is fixed at 2.0" log_prior(prior, merge(point, (scale = 1.0,)))
        @test_throws r"missing sampled parameter z" log_prior(prior, Base.structdiff(point, (z = 0,)))

        u = [0.36, 0.5, 0.2, 0.9, 0.7]
        transformed = @inferred from_unit_cube(prior, u)
        @test transformed.scale === 2.0
        @test transformed.x ≈ 0.6
        @test transformed.y ≈ 0.3
        @test transformed.offsets ≈ [0.6, 0.3] + 2.0 * quantile.(Normal(), [0.2, 0.9])
        @test transformed.z ≈ quantile(Normal(sum(transformed.offsets), 0.8), 0.7)
        @test to_unit_cube(prior, transformed) ≈ u
        free(θ) = vcat(θ.x, θ.y, θ.offsets, θ.z)
        for coordinates in (u, [0.9, 0.1, 0.5, 0.5, 0.25])
            jacobian = finite_difference_logabsdet(v -> free(from_unit_cube(prior, v)), coordinates)
            @test jacobian ≈ -log_prior(prior, from_unit_cube(prior, coordinates)) atol = 1e-5
        end

        draw = @inferred rand(Xoshiro(3), prior)
        @test draw == rand(Xoshiro(3), prior)
        @test keys(draw) == parameter_names(prior)
        @test 0 < draw.y < draw.x < 1
        @test isfinite(log_prior(prior, draw))
        @test rand(prior) isa NamedTuple

        # Sample tables and problems accept a conditional prior.
        samples = Samples(prior, [0.8 0.3 1.0 -0.5 0.25; 0.5 0.1 0.0 0.0 1.0])
        @test samples[1] == point
        @test samples.parameters.scale == [2.0, 2.0]
        problem = BayesianProblem(θ -> log(θ.x), prior)
        @test log_joint(problem, point) ≈ expected + log(0.8)
        @test log_joint(problem, merge(point, (y = 0.9,))) == -Inf
        @test dimension(problem) == 5
        @test from_unit_cube(problem, u) == transformed

        @test sprint(show, prior) == "ConditionalPrior(scale, x, y, offsets, z)"
        text = sprint(show, MIME"text/plain"(), prior)
        @test occursin("ConditionalPrior with 5 parameters (dimension 5)", text)
        @test occursin("scale = 2.0 (fixed)", text)
        @test occursin("(conditional, shown at a central point)", text)

        # A conditional entry must keep its layout.
        @test_throws r"conditional prior of y must return a distribution" ConditionalPrior(
            x = Uniform(0, 1), y = θ -> θ.x,
        )
        resized = ConditionalPrior(n = Uniform(0, 1), v = θ -> MvNormal(zeros(θ.n < 0.75 ? 2 : 3), I))
        @test from_unit_cube(resized, [0.5, 0.5, 0.5]).v == [0.0, 0.0]
        @test_throws r"conditional prior of v changed size from \(2,\) to \(3,\)" from_unit_cube(
            resized, [0.9, 0.5, 0.5],
        )
        switching = ConditionalPrior(n = Uniform(0, 1), v = θ -> θ.n < 0.75 ? Normal() : Poisson(2.0))
        @test_throws r"changed between a continuous and a discrete" log_prior(switching, (n = 0.9, v = 1.0))
        @test_throws r"at least one parameter" ConditionalPrior((;))
        @test_throws r"log_prior is reserved" ConditionalPrior(x = Normal(), log_prior = θ -> Normal(θ.x, 1))
        # A Dirac entry fixes its parameter, and an entry may ignore the earlier ones.
        plain = ConditionalPrior(a = Dirac(1.5), b = Normal(), c = θ -> Exponential(θ.a))
        @test fixed_names(plain) == (:a,)
        @test from_unit_cube(plain, [0.5, 0.5]) == (a = 1.5, b = 0.0, c = quantile(Exponential(1.5), 0.5))
    end

    @testset "constrained priors" begin
        box = (x = Uniform(0, 1), y = Uniform(0, 1))
        below(θ) = θ.y < θ.x
        normalized = ConstrainedPrior(box, below; acceptance = 0.5)
        mask = ConstrainedPrior(IndependentPrior(box), below; acceptance = nothing)
        @test normalized.prior isa IndependentPrior
        @test parameter_names(normalized) == (:x, :y)
        @test sampled_names(normalized) == (:x, :y)
        @test dimension(normalized) == 2
        @test coordinate_names(normalized) == ["x", "y"]
        @test log_prior(normalized, (x = 0.8, y = 0.4)) ≈ log(2)
        @test log_prior(mask, (x = 0.8, y = 0.4)) == 0.0
        @test log_prior(normalized, (x = 0.4, y = 0.8)) == -Inf
        @test log_prior(normalized, [0.8, 0.4]) ≈ log(2)
        @test (@inferred log_prior(normalized, (x = 0.8, y = 0.4))) isa Float64
        # The constraint is only asked inside the support of the prior.
        guarded = ConstrainedPrior(box, θ -> (0 <= θ.x <= 1 || error("outside")) && below(θ); acceptance = 0.5)
        @test log_prior(guarded, (x = 1.5, y = 0.4)) == -Inf

        rng = Xoshiro(11)
        draws = [rand(rng, normalized) for _ in 1:2_000]
        @test all(below, draws)
        @test isapprox(mean(draw.x for draw in draws), 2 / 3; atol = 0.03)
        @test rand(Xoshiro(5), normalized) == rand(Xoshiro(5), normalized)
        @test rand(normalized) isa NamedTuple

        estimate = estimate_acceptance(Xoshiro(12), box, below; draws = 200_000)
        @test estimate.acceptance_err ≈ sqrt(estimate.acceptance * (1 - estimate.acceptance) / 200_000)
        @test abs(estimate.acceptance - 0.5) < 5 * estimate.acceptance_err
        @test estimate == estimate_acceptance(Xoshiro(12), IndependentPrior(box), below; draws = 200_000)
        estimated = ConstrainedPrior(box, below; estimate...)
        @test estimated.acceptance == estimate.acceptance
        @test estimated.acceptance_err == estimate.acceptance_err
        @test log_prior(estimated, (x = 0.8, y = 0.4)) ≈ -log(estimate.acceptance)
        @test estimate_acceptance(box, θ -> true; draws = 10) == (acceptance = 1.0, acceptance_err = 0.0)
        @test_throws r"none of 50 prior draws satisfied" estimate_acceptance(Xoshiro(1), box, θ -> false; draws = 50)
        @test_throws r"draws must be positive" estimate_acceptance(box, below; draws = 0)

        # A constraint on a conditional prior, and a problem with a constrained prior.
        conditional = ConditionalPrior(x = Uniform(0, 1), y = θ -> Uniform(0, θ.x))
        upper = ConstrainedPrior(conditional, θ -> θ.x > 0.5; acceptance = 0.5)
        @test log_prior(upper, (x = 0.8, y = 0.4)) ≈ -log(0.8) + log(2)
        @test log_prior(upper, (x = 0.4, y = 0.2)) == -Inf
        @test rand(Xoshiro(2), upper).x > 0.5
        evaluations = Ref(0)
        problem = BayesianProblem(θ -> (evaluations[] += 1; -θ.x), normalized)
        @test log_joint(problem, (x = 0.8, y = 0.4)) ≈ log(2) - 0.8
        @test log_joint(problem, (x = 0.4, y = 0.8)) == -Inf
        @test evaluations[] == 1
        @test Samples(normalized, [0.8 0.4; 0.6 0.1]).parameters.x == [0.8, 0.6]

        # A mask has no transform from the unit cube.
        @test !GWBayes.has_cube_transform(normalized)
        @test !GWBayes.has_cube_transform(problem)
        @test_throws r"constrained prior is a mask that has no unit-cube transform" from_unit_cube(normalized, [0.5, 0.5])
        @test_throws r"no unit-cube transform" cube_dimension(normalized)
        @test_throws r"no unit-cube transform" to_unit_cube(normalized, (x = 0.8, y = 0.4))

        @test sprint(show, normalized) == "ConstrainedPrior(IndependentPrior(x, y), normalized with acceptance 0.5)"
        @test sprint(show, mask) == "ConstrainedPrior(IndependentPrior(x, y), unnormalized mask)"
        @test occursin("normalized with acceptance 0.5 ± 0.01", sprint(show, ConstrainedPrior(box, below; acceptance = 0.5, acceptance_err = 0.01)))
        @test startswith(sprint(show, MIME"text/plain"(), mask), "ConstrainedPrior, unnormalized mask\nIndependentPrior with 2 parameters")

        @test_throws UndefKeywordError ConstrainedPrior(box, below)
        @test_throws r"acceptance must be a probability" ConstrainedPrior(box, below; acceptance = 0.0)
        @test_throws r"acceptance must be a probability" ConstrainedPrior(box, below; acceptance = 1.5)
        @test_throws r"acceptance must be a probability" ConstrainedPrior(box, below; acceptance = :estimate)
        @test_throws r"acceptance_err must be finite and non-negative" ConstrainedPrior(
            box, below; acceptance = 0.5, acceptance_err = -0.1,
        )
        @test_throws r"acceptance_err needs an acceptance" ConstrainedPrior(
            box, below; acceptance = nothing, acceptance_err = 0.1,
        )
        @test_throws r"applies to an IndependentPrior or a ConditionalPrior" ConstrainedPrior(
            normalized, below; acceptance = 0.5,
        )
        @test_throws r"constraint must return true or false" log_prior(
            ConstrainedPrior(box, θ -> θ.x; acceptance = 0.5), (x = 0.8, y = 0.4),
        )
        @test_throws r"no prior draw satisfied the constraint" rand(ConstrainedPrior(box, θ -> false; acceptance = nothing))
    end

    @testset "rejection resampling" begin
        log_weights = log.([0.05, 0.4, 0.0, 0.2, 0.35])
        rows = GWBayes.rejection_resample(Xoshiro(1), log_weights)
        @test rows == GWBayes.rejection_resample(Xoshiro(1), log_weights)
        @test issorted(rows) && allunique(rows)
        @test 2 in rows
        @test !(3 in rows)
        # Shifting the log weights changes nothing, and equal weights keep every row.
        @test GWBayes.rejection_resample(Xoshiro(1), log_weights .+ 7.5) == rows
        @test GWBayes.rejection_resample(Xoshiro(2), fill(-3.0, 6)) == 1:6

        # Rows are kept in proportion to their weight.
        rng = Xoshiro(20261213)
        kept = zeros(Int, 5)
        for _ in 1:20_000
            kept[GWBayes.rejection_resample(rng, log_weights)] .+= 1
        end
        @test kept[2] == 20_000
        @test kept[3] == 0
        @test isapprox(kept ./ 20_000, [0.125, 1.0, 0.0, 0.5, 0.875]; atol = 0.015)

        @test_throws r"no weights to resample" GWBayes.rejection_resample(Xoshiro(1), Float64[])
        @test_throws r"must not be NaN" GWBayes.rejection_resample(Xoshiro(1), [0.0, NaN])
        @test_throws r"finite, nonzero maximum" GWBayes.rejection_resample(Xoshiro(1), [-Inf, -Inf])
    end
end
