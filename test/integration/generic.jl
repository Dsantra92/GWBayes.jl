# Integration tests for the optional sampler backends.
#
# Run from the repository root after installing the locked environment:
#
#     julia --startup-file=no --project=test/environments/generic \
#         test/integration/generic.jl --suite smoke
#
# `--suite smoke` runs short runs with loose margins. `--suite statistical`
# runs the predeclared multi-chain and multi-seed qualification with tight
# margins. `--only turing,nested` limits the run to the named test groups, out of
# turing, nested, bat, gate, storage and checkpoint.

using GWBayes
using Test

const GROUPS = ("turing", "nested", "bat", "gate", "storage", "checkpoint")

function option(name, default)
    position = findfirst(==(name), ARGS)
    return position === nothing ? default : get(ARGS, position + 1, "")
end

const SUITE = option("--suite", "smoke")
const SELECTED = Tuple(split(option("--only", join(GROUPS, ",")), ","))
SUITE in ("smoke", "statistical") && !isempty(SELECTED) && all(in(GROUPS), SELECTED) || error(
    "Usage: generic.jl [--suite smoke|statistical] [--only $(join(GROUPS, ","))], found $(join(ARGS, " "))",
)

# The fixture reader also verifies the cached Python Bilby fixtures.
include(joinpath(@__DIR__, "..", "python_reference.jl"))
include(joinpath(@__DIR__, "..", "result_helpers.jl"))
include("analytic.jl")
include("common.jl")
for group in GROUPS
    group in SELECTED && include("$group.jl")
end
