import Pkg
import TOML

function instantiate_env(env)
    root = realpath(joinpath(@__DIR__, ".."))
    project = joinpath(env, "Project.toml")
    manifest = joinpath(env, "Manifest.toml")
    isfile(project) && isfile(manifest) || error("Expected a locked environment in $env")
    lock = read(manifest, String)
    metadata = TOML.parse(lock)
    julia_version = VersionNumber(metadata["julia_version"])
    VERSION == julia_version || error("Use Julia $julia_version to reproduce $env")
    # Julia can prefer a version-specific manifest over Manifest.toml.
    any(f -> f != "Manifest.toml" && occursin(r"^(Julia)?Manifest.*\.toml$", f),
        readdir(env)) && error("Ambiguous manifest in $env")
    Pkg.activate(env)
    realpath(Base.active_project()) == realpath(project) || error("Unexpected project")
    Pkg.is_manifest_current(env) === true || error("Stale manifest in $env")

    bilby = only(metadata["deps"]["Bilby"])
    checkout = TOML.parsefile(joinpath(root, "Project.toml"))
    bilby["uuid"] == checkout["uuid"] && bilby["version"] == checkout["version"] ||
        error("Manifest does not match this Bilby checkout")
    isabspath(bilby["path"]) && error("Expected a relative Bilby source path")
    realpath(joinpath(env, bilby["path"])) == root || error("Unexpected Bilby source")

    Pkg.instantiate(; julia_version_strict=true)
    read(manifest, String) == lock || error("Manifest changed during installation")
    realpath(Base.find_package("Bilby")) == realpath(joinpath(root, "src", "Bilby.jl")) ||
        error("Bilby does not load from this checkout")
    Pkg.status()
end

length(ARGS) == 1 || error("Usage: julia validation/instantiate_env.jl ENV_DIRECTORY")
instantiate_env(realpath(only(ARGS)))
