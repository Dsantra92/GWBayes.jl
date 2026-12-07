# Analytic and quadrature results that the sampler tests compare against.

using GWBayes.Distributions
using LinearAlgebra: Diagonal, I, Symmetric
using Random: Xoshiro
using Statistics: cor, mean, std, var

# Posterior mean and covariance of the coefficients of a linear model with a
# Gaussian prior and known noise.
function conjugate_posterior(design, y, sigma, prior_mean, prior_covariance)
    precision = Symmetric(inv(prior_covariance) + design' * design / sigma^2)
    covariance = inv(precision)
    return covariance * (prior_covariance \ prior_mean + design' * y / sigma^2), covariance
end

# Log evidence of the same model: the observations are Gaussian once the
# coefficients are integrated out.
function conjugate_log_evidence(design, y, sigma, prior_mean, prior_covariance)
    marginal = Symmetric(sigma^2 * I + design * prior_covariance * design')
    return logpdf(MvNormal(design * prior_mean, marginal), y)
end

# Posterior moments and log evidence of the regression with a uniform prior on
# the noise level, by quadrature over the noise level of the conjugate results.
function sampled_noise_truth(design, y, prior_mean, prior_covariance, lo, hi)
    grid = range(lo, hi; length = 40_001)
    log_weight = [conjugate_log_evidence(design, y, sigma, prior_mean, prior_covariance) for sigma in grid]
    largest = maximum(log_weight)
    weight = exp.(log_weight .- largest)
    weight[begin] /= 2
    weight[end] /= 2
    log_evidence = largest + log(sum(weight)) - log(length(grid) - 1)
    weight ./= sum(weight)

    first_moment = zeros(3)
    second_moment = zeros(3)
    for (sigma, w) in zip(grid, weight)
        center, covariance = conjugate_posterior(design, y, sigma, prior_mean, prior_covariance)
        first_moment .+= w .* [center[1], center[2], sigma]
        second_moment .+= w .* [covariance[1, 1] + center[1]^2, covariance[2, 2] + center[2]^2, sigma^2]
    end
    return (mean = first_moment, std = sqrt.(second_moment .- first_moment .^ 2), log_evidence = log_evidence)
end

# Evidence, posterior mean and posterior standard deviation of one parameter
# with prior density `prior` and likelihood `likelihood` on `[lo, hi]`.
function scalar_truth(prior, likelihood, lo, hi; cells = 200_000)
    grid = range(lo, hi; length = cells + 1)
    weight = [pdf(prior, value) * likelihood(value) for value in grid]
    weight[begin] /= 2
    weight[end] /= 2
    evidence = sum(weight) * step(grid)
    center = sum(weight .* grid) * step(grid) / evidence
    spread = sqrt(sum(weight .* (grid .- center) .^ 2) * step(grid) / evidence)
    return (; log_evidence = log(evidence), mean = center, std = spread)
end
