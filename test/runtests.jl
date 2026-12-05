using Bilby
using Test

@testset "Bilby package" begin
    @test nameof(Bilby) === :Bilby
    @test Base.PkgId(Bilby).uuid == Base.UUID("a856380d-28d0-4c9e-967b-3eae64fe5535")
end

include("python_reference.jl")
