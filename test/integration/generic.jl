# Integration tests for the optional sampler backends.
#
# Run from the repository root after installing the locked environment:
#
#     julia --startup-file=no --project=test/environments/generic \
#         test/integration/generic.jl --suite smoke
#
# `--suite smoke` runs short chains with loose margins. `--suite statistical`
# runs the predeclared multi-chain qualification with tight margins.

using Bilby
using Test

const SUITE = let
    position = findfirst(==("--suite"), ARGS)
    suite = position === nothing ? "smoke" : get(ARGS, position + 1, "")
    suite in ("smoke", "statistical") ||
        error("Usage: generic.jl [--suite smoke|statistical], found suite $(repr(suite))")
    suite
end

# The fixture reader also verifies the cached Python Bilby fixtures.
include(joinpath(@__DIR__, "..", "python_reference.jl"))
include("turing.jl")
