# The run that the checkpoint tests interrupt and continue. The test and the
# processes that it starts share this definition.

using GWBayes
using GWBayes.Distributions
using LinearAlgebra: I
using NestedSamplers: NestedSamplers, Nested

function checkpoint_case(;
        y = [-1.625, -0.25, 1.875, 2.125, 3.625], slope = Normal(0.25, 1.25), sigma = 0.5,
        sampler = () -> Nested(2, 200; proposal = NestedSamplers.Proposals.RWalk()),
    )
    x = [-1.0, 0.0, 1.5, 2.0, 3.0]
    line(θ) = MvNormal(θ.slope .* x .+ θ.intercept, θ.sigma^2 * I)
    prior = (slope = slope, intercept = Normal(0.5, 0.75), sigma = sigma)
    return (;
        problem = BayesianProblem(ObservationLikelihood(line, y), prior),
        sampler,
        seed = 20261701,
        settings = (dlogz = 0.1,),
        # A checkpoint every `interval` iterations, and an interruption at the first one from `stop` on.
        interval = 100,
        stop = 900,
    )
end
