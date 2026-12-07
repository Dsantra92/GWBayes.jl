using Bilby
using Test

@testset "Bilby package" begin
    @test nameof(Bilby) === :Bilby
    @test Base.PkgId(Bilby).uuid == Base.UUID("a856380d-28d0-4c9e-967b-3eae64fe5535")
    @test isempty(Test.detect_ambiguities(Bilby))
    @test isempty(Test.detect_unbound_args(Bilby))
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
