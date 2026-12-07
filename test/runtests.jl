using GWBayes
using Test

@testset "GWBayes package" begin
    @test nameof(GWBayes) === :GWBayes
    @test Base.PkgId(GWBayes).uuid == Base.UUID("a856380d-28d0-4c9e-967b-3eae64fe5535")
    @test isempty(Test.detect_ambiguities(GWBayes))
    @test isempty(Test.detect_unbound_args(GWBayes))
end

include("python_reference.jl")
include("problem.jl")
include("priors.jl")
include("results.jl")
include("samplers.jl")
include("json.jl")
include("storage.jl")
include("checkpoints.jl")
include("python_results.jl")
