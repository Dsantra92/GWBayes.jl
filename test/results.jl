using Distributions
using LinearAlgebra: I
import Tables

@testset "Result contracts" begin
    @testset "evidence" begin
        empty = Evidence()
        @test all(ismissing, (
            empty.log_evidence, empty.log_evidence_err, empty.log_noise_evidence, empty.log_bayes_factor,
        ))

        absolute = Evidence(log_evidence = -5.0, log_evidence_err = 0.1)
        @test absolute.log_evidence === -5.0
        @test absolute.log_evidence_err === 0.1
        @test ismissing(absolute.log_noise_evidence)
        @test ismissing(absolute.log_bayes_factor)

        # Signal evidence, noise evidence and Bayes factor determine one another.
        from_signal = Evidence(log_evidence = -5.0, log_noise_evidence = -8.0)
        from_ratio = Evidence(log_bayes_factor = 3.0, log_noise_evidence = -8.0, log_evidence_err = 0.2)
        from_both = Evidence(log_evidence = -5, log_bayes_factor = 3)
        for evidence in (from_signal, from_ratio, from_both)
            @test evidence.log_evidence === -5.0
            @test evidence.log_noise_evidence === -8.0
            @test evidence.log_bayes_factor === 3.0
        end
        @test from_ratio.log_evidence_err === 0.2
        @test Evidence(log_evidence = -5.0, log_noise_evidence = -8.0, log_bayes_factor = 3.0).log_bayes_factor === 3.0
        @test_throws r"inconsistent evidence" Evidence(
            log_evidence = -5.0, log_noise_evidence = -8.0, log_bayes_factor = 3.5,
        )

        relative = Evidence(log_bayes_factor = 3.0)
        @test ismissing(relative.log_evidence)
        noise_only = Evidence(log_noise_evidence = -8.0)
        @test ismissing(noise_only.log_evidence) && ismissing(noise_only.log_bayes_factor)

        vanishing = Evidence(log_evidence = -Inf, log_noise_evidence = -8.0)
        @test vanishing.log_bayes_factor == -Inf
        @test_throws r"cannot relate infinite" Evidence(log_evidence = -Inf, log_bayes_factor = -Inf)
        @test_throws r"must not be NaN" Evidence(log_evidence = NaN)
        @test_throws r"must not be negative" Evidence(log_evidence = -5.0, log_evidence_err = -0.1)
        @test_throws r"needs log_evidence or log_bayes_factor" Evidence(log_evidence_err = 0.1)
        @test_throws r"real number or `missing`" Evidence(log_evidence = nothing)
        @test sprint(show, absolute) ==
              "Evidence(log_evidence = -5.0, log_evidence_err = 0.1, log_noise_evidence = missing, log_bayes_factor = missing)"
    end

    @testset "weights" begin
        # A nested-sampling style trace of log likelihoods and log prior-mass weights.
        log_likelihood_trace = [-9.0, -6.5, -4.0, -2.5, -1.75, -1.5]
        log_mass = log.([0.4, 0.3, 0.15, 0.08, 0.05, 0.02])
        normalized = GWBayes.normalize_log_weights(log_likelihood_trace .+ log_mass)
        weights = exp.(normalized.log_weight)
        @test all(>=(0), weights)
        @test sum(weights) ≈ 1
        @test normalized.log_total ≈ log(sum(exp.(log_likelihood_trace) .* exp.(log_mass)))

        # A constant likelihood offset shifts the evidence and leaves the weights alone.
        for offset in (-1234.5, 0.75, 4321.0)
            shifted = GWBayes.normalize_log_weights(log_likelihood_trace .+ offset .+ log_mass)
            @test isapprox(shifted.log_total, normalized.log_total + offset; atol = 1e-9, rtol = 0)
            @test isapprox(shifted.log_weight, normalized.log_weight; atol = 1e-9, rtol = 0)
        end

        @test GWBayes.normalize_log_weights([-Inf, 0.0, -Inf]).log_weight == [-Inf, 0.0, -Inf]
        @test_throws r"no weights" GWBayes.normalize_log_weights(Float64[])
        @test_throws r"must not be NaN" GWBayes.normalize_log_weights([0.0, NaN])
        @test_throws r"finite, nonzero sum" GWBayes.normalize_log_weights([-Inf, -Inf])
        @test_throws r"finite, nonzero sum" GWBayes.normalize_log_weights([0.0, Inf])
    end

    prior = IndependentPrior(
        amplitude = Normal(),
        offsets = MvNormal(zeros(2), I),
        count = Poisson(3.0),
        template = [1.0, 2.0, 3.0],
        scale = 2.5,
    )
    draws = [0.5 1.0 -2.0 4.0; -0.25 0.0 3.0 1.0; 1.5 -1.0 0.5 0.0]

    @testset "sample tables" begin
        samples = Samples(prior, draws)
        @test length(samples) == 3
        @test parameter_names(samples) == parameter_names(prior)
        @test samples.parameters.amplitude == [0.5, -0.25, 1.5]
        @test samples.parameters.offsets == [[1.0, -2.0], [0.0, 3.0], [-1.0, 0.5]]
        @test samples.parameters.count == [4, 1, 0]
        @test eltype(samples.parameters.count) === Int
        @test all(row -> row === prior.entries.template, samples.parameters.template)
        @test samples.parameters.scale == fill(2.5, 3)
        @test samples.log_likelihood === nothing
        @test samples.log_prior === nothing
        @test samples.log_weight === nothing
        for row in 1:3
            @test samples[row] == GWBayes.unflatten(prior, draws[row, :])
        end
        @test samples[begin] == samples[1]
        @test samples[end] == samples[3]

        @test Tables.istable(samples)
        @test Tables.columnaccess(samples)
        @test Tables.schema(samples).names == (:amplitude, :offsets, :count, :template, :scale)
        @test Tables.schema(samples).types == (Float64, Vector{Float64}, Int, Vector{Float64}, Float64)
        rows = Tables.rowtable(samples)
        @test rows == [samples[row] for row in 1:3]

        # Rows given as parameter points may omit the fixed parameters.
        points = [(amplitude = draws[row, 1], offsets = draws[row, 2:3], count = Int(draws[row, 4])) for row in 1:3]
        full = Samples(
            prior, points;
            log_likelihood = [-1.0, -2, -3], log_prior = [-0.5, -Inf, -1.5], log_weight = log.([2.0, 1.0, 1.0]),
        )
        @test full.parameters == samples.parameters
        @test full.log_likelihood == [-1.0, -2.0, -3.0]
        @test full.log_prior == [-0.5, -Inf, -1.5]
        @test exp.(full.log_weight) ≈ [0.5, 0.25, 0.25]
        @test Tables.schema(full).names ==
              (:amplitude, :offsets, :count, :template, :scale, :log_likelihood, :log_prior, :log_weight)
        row = Tables.rowtable(full)[2]
        @test row.count == 1 && row.log_likelihood == -2.0 && row.log_prior == -Inf
        @test Tables.getcolumn(Tables.columns(full), :log_weight) === full.log_weight
        @test occursin("3 rows of amplitude", sprint(show, full))

        weighted_only = Samples(prior, draws; log_weight = [0.0, 0.0, 0.0])
        @test Tables.schema(weighted_only).names == (:amplitude, :offsets, :count, :template, :scale, :log_weight)

        # Draws of Markov chains carry their chain and iteration numbers.
        @test samples.chain === nothing && samples.iteration === nothing
        chained = Samples(prior, draws; log_likelihood = [-1.0, -2, -3], chain = [1, 1, 2], iteration = Int32[11, 12, 11])
        @test chained.chain == [1, 1, 2]
        @test chained.iteration == [11, 12, 11] && chained.iteration isa Vector{Int}
        @test Tables.schema(chained).names ==
              (:amplitude, :offsets, :count, :template, :scale, :log_likelihood, :chain, :iteration)
        @test Tables.schema(chained).types[end - 2:end] == (Float64, Int, Int)
        row = Tables.rowtable(chained)[3]
        @test row.chain == 2 && row.iteration == 11 && row.log_likelihood == -3.0
        @test chained[3] == samples[3]
        @test_throws r"chain and iteration columns must be given together" Samples(prior, draws; chain = [1, 1, 2])
        @test_throws r"chain and iteration columns must be given together" Samples(prior, draws; iteration = 1:3)
        @test_throws DimensionMismatch Samples(prior, draws; chain = [1, 1], iteration = [1, 2, 3])
        @test_throws r"column iteration must be a vector of integers" Samples(
            prior, draws; chain = [1, 1, 2], iteration = [1.0, 2.0, 1.0],
        )
        @test_throws r"chain is reserved" Samples((chain = [1.0],))
        @test_throws r"iteration is reserved" IndependentPrior(iteration = Normal())

        @test_throws DimensionMismatch Samples(prior, draws[:, 1:3])
        @test_throws r"missing sampled parameter count" Samples(prior, [(amplitude = 0.0, offsets = [0.0, 0.0])])
        @test_throws DimensionMismatch Samples(prior, draws; log_likelihood = [-1.0, -2.0])
        @test_throws r"must not contain NaN" Samples(prior, draws; log_prior = [-1.0, NaN, -2.0])
        @test_throws r"vector of real numbers" Samples(prior, draws; log_weight = "uniform")
        @test_throws r"finite, nonzero sum" Samples(prior, draws; log_weight = fill(-Inf, 3))
        @test_throws DimensionMismatch Samples((a = [1.0, 2.0], b = [1.0]))
        @test_throws r"must be a vector" Samples((a = 1.0,))
        @test_throws r"log_weight is reserved" Samples((log_weight = [1.0],))
        @test_throws r"at least one parameter column" Samples((;))
    end

    @testset "result" begin
        posterior = Samples(prior, draws; log_likelihood = [-1.0, -2.0, -3.0])
        weighted = Samples(prior, draws; log_weight = [0.0, -1.0, -2.0])
        provenance = GWBayes.Provenance(sampler = "reader")
        @test provenance.settings == (;)
        @test ismissing(provenance.seed) && ismissing(provenance.rng_type)
        @test provenance.initial_rng === nothing
        @test ismissing(provenance.likelihood_evaluations) && ismissing(provenance.sampling_time)
        @test provenance.julia_version == VERSION
        @test provenance.gwbayes_version == v"0.1.0"

        result = SamplingResult(;
            posterior, weighted, provenance,
            sampled_names = sampled_names(prior), fixed_names = fixed_names(prior),
            coordinate_names = coordinate_names(prior), native = :chain,
        )
        @test result.posterior === posterior
        @test result.weighted === weighted
        @test result.native === :chain
        @test parameter_names(result) == parameter_names(prior)
        @test sampled_names(result) == (:amplitude, :offsets, :count)
        @test fixed_names(result) == (:template, :scale)
        @test coordinate_names(result) == ["amplitude", "offsets[1]", "offsets[2]", "count"]
        @test ismissing(result.evidence.log_evidence)
        summary = sprint(show, MIME"text/plain"(), result)
        @test occursin("posterior: 3 draws of amplitude, offsets, count (fixed: template, scale)", summary)
        @test occursin("weighted: 3 samples", summary)
        @test sprint(show, result) == "SamplingResult(reader, 3 posterior draws)"

        minimal = SamplingResult(; posterior = Samples((x = [1.0, 2.0],)), sampled_names = [:x], provenance)
        @test minimal.weighted === nothing
        @test minimal.native === nothing
        @test fixed_names(minimal) == ()
        @test coordinate_names(minimal) == ["x"]

        @test_throws r"must partition the parameter columns" SamplingResult(;
            posterior, provenance, sampled_names = (:amplitude, :offsets),
        )
        @test_throws r"must partition the parameter columns" SamplingResult(;
            posterior, provenance, sampled_names = parameter_names(prior), fixed_names = (:scale,),
        )
        @test_throws r"cannot carry log_weight" SamplingResult(;
            posterior = weighted, provenance,
            sampled_names = sampled_names(prior), fixed_names = fixed_names(prior),
        )
        @test_throws r"need a log_weight column" SamplingResult(;
            posterior, weighted = posterior, provenance,
            sampled_names = sampled_names(prior), fixed_names = fixed_names(prior),
        )
        @test_throws r"must have the parameter columns" SamplingResult(;
            posterior, weighted = Samples((x = [1.0],); log_weight = [0.0]), provenance,
            sampled_names = sampled_names(prior), fixed_names = fixed_names(prior),
        )
    end

    @testset "derived columns" begin
        posterior = Samples(
            (a = [1.0, 2.0], b = [3.0, 4.0], c = [5.0, 5.0]);
            log_likelihood = [-1.0, -2.0], log_prior = [-0.5, -0.25], chain = [1, 1], iteration = [7, 8],
        )
        weighted = Samples(
            (a = [1.0, 2.0, 3.0], b = [3.0, 4.0, 5.0], c = fill(5.0, 3));
            log_likelihood = [-1.0, -2.0, -3.0], log_weight = [-0.1, -1.3, -2.9],
        )
        provenance = GWBayes.Provenance(sampler = "reader")
        evidence = Evidence(log_evidence = -5.0, log_evidence_err = 0.1)
        result = SamplingResult(;
            posterior, weighted, evidence, provenance, sampled_names = (:a, :b), fixed_names = (:c,), native = :chain,
        )
        @test derived_names(result) == ()

        # Each function sees the row with the columns that earlier functions added.
        extended = add_derived(result; total = θ -> θ.a + θ.b, scaled = θ -> θ.total * θ.c, pair = θ -> [θ.a, θ.b])
        @test derived_names(extended) == (:total, :scaled, :pair)
        @test parameter_names(extended) == (:a, :b, :c, :total, :scaled, :pair)
        @test sampled_names(extended) == (:a, :b) && fixed_names(extended) == (:c,)
        @test coordinate_names(extended) == ["a", "b"]
        @test extended.posterior.parameters.total == [4.0, 6.0]
        @test extended.posterior.parameters.scaled == [20.0, 30.0]
        @test extended.posterior.parameters.pair == [[1.0, 3.0], [2.0, 4.0]]
        @test extended.posterior[2] == (a = 2.0, b = 4.0, c = 5.0, total = 6.0, scaled = 30.0, pair = [2.0, 4.0])
        @test parameter_names(extended.weighted) == parameter_names(extended)
        @test extended.weighted.parameters.total == [4.0, 6.0, 8.0]
        @test extended.weighted.parameters.scaled == [20.0, 30.0, 40.0]
        # The other columns, the weights included, are kept as they are.
        @test extended.weighted.log_weight == weighted.log_weight
        @test extended.weighted.log_likelihood == weighted.log_likelihood
        @test extended.posterior.log_likelihood == [-1.0, -2.0] && extended.posterior.log_prior == [-0.5, -0.25]
        @test extended.posterior.chain == [1, 1] && extended.posterior.iteration == [7, 8]
        @test extended.evidence === evidence && extended.provenance === provenance && extended.native === :chain
        @test parameter_names(result) == (:a, :b, :c) && result.weighted === weighted
        @test Tables.columnnames(Tables.columns(extended.posterior)) ==
            (:a, :b, :c, :total, :scaled, :pair, :log_likelihood, :log_prior, :chain, :iteration)
        @test occursin(
            "posterior: 2 draws of a, b (fixed: c) (derived: total, scaled, pair)",
            sprint(show, MIME"text/plain"(), extended),
        )

        again = add_derived(extended; double = θ -> 2 * θ.total)
        @test derived_names(again) == (:total, :scaled, :pair, :double)
        @test again.weighted.parameters.double == [8.0, 12.0, 16.0]
        unweighted = SamplingResult(; posterior, provenance, sampled_names = (:a, :b), fixed_names = (:c,))
        @test add_derived(unweighted; total = θ -> θ.a + θ.b).weighted === nothing

        # Weighted samples may leave derived columns out. They then take no later ones either.
        partial = SamplingResult(;
            posterior = extended.posterior, weighted, provenance,
            sampled_names = (:a, :b), fixed_names = (:c,), derived_names = (:total, :scaled, :pair),
        )
        @test parameter_names(partial.weighted) == (:a, :b, :c)
        more = add_derived(partial; double = θ -> 2 * θ.total)
        @test parameter_names(more.weighted) == (:a, :b, :c)
        @test more.posterior.parameters.double == [8.0, 12.0]

        @test_throws "the result already has a column total" add_derived(extended; total = θ -> 0.0)
        @test_throws "the result already has a column c" add_derived(result; c = θ -> 0.0)
        @test_throws "give the derived columns as keywords" add_derived(result)
        @test_throws "parameter name log_prior is reserved for a result column" add_derived(result; log_prior = θ -> 0.0)
        @test_throws r"must partition the parameter columns" SamplingResult(;
            posterior = extended.posterior, provenance, sampled_names = (:a, :b), fixed_names = (:c,),
        )
        @test_throws r"must partition the parameter columns" SamplingResult(;
            posterior, provenance, sampled_names = (:a, :b), fixed_names = (:c,), derived_names = (:b,),
        )
        @test_throws r"may leave out derived ones only, found \(:a, :c, :total\)" SamplingResult(;
            posterior = extended.posterior, provenance,
            weighted = Samples((a = [1.0], c = [5.0], total = [4.0]); log_weight = [0.0]),
            sampled_names = (:a, :b), fixed_names = (:c,), derived_names = (:total, :scaled, :pair),
        )
        @test_throws r"must have the parameter columns" SamplingResult(;
            posterior = extended.posterior, provenance,
            weighted = Samples((b = [3.0], a = [1.0], c = [5.0]); log_weight = [0.0]),
            sampled_names = (:a, :b), fixed_names = (:c,), derived_names = (:total, :scaled, :pair),
        )
    end

    @testset "evidence with infinite values" begin
        # A value that follows exactly from the other two is accepted, as when a result is read back.
        @test Evidence(log_evidence = -3.0, log_noise_evidence = -Inf, log_bayes_factor = Inf).log_bayes_factor == Inf
        @test Evidence(log_evidence = -Inf, log_noise_evidence = -8.0, log_bayes_factor = -Inf).log_evidence == -Inf
        @test_throws r"inconsistent evidence" Evidence(log_evidence = -3.0, log_noise_evidence = -Inf, log_bayes_factor = -Inf)
        @test_throws r"inconsistent evidence" Evidence(log_evidence = Inf, log_noise_evidence = -Inf, log_bayes_factor = -Inf)
    end
end
