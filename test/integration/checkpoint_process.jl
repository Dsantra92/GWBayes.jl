# One stage of the test that interrupts a run in one process and continues it
# in another:
#
#     checkpoint_process.jl interrupt|resume <checkpoint file> <result file>
#
# `interrupt` kills its own process, without any cleanup, as soon as a
# checkpoint from the stop iteration of the case on is in place. `resume`
# continues the run from the checkpoint and saves the result.

using GWBayes
import HDF5

include(joinpath(@__DIR__, "checkpoint_case.jl"))

function kill_this_process()
    Sys.iswindows() ? ccall(:_exit, Cvoid, (Cint,), 9) : ccall(:kill, Cint, (Cint, Cint), getpid(), 9)
    sleep(60)
    error("the process survived its own kill signal")
end

function main(mode, checkpoint, output)
    case = checkpoint_case()
    callback = mode == "interrupt" ? (path, iteration) -> iteration >= case.stop && kill_this_process() : nothing
    plan = GWBayes.CheckpointPlan(checkpoint; iterations = case.interval, seconds = Inf, callback)
    result = run_sampler(case.problem; sampler = case.sampler(), seed = case.seed, checkpoint = plan, case.settings...)
    mode == "resume" || error("the run finished before it was interrupted")
    save_result(output, result)
    return nothing
end

main(ARGS...)
