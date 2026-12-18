"""Loads the GLM-5.3-Flash lens engine once and runs the jobs it is given, one after the other.

    HF_HOME=/root/hf /root/venv-glm-lens/bin/python glm_lens_worker.py [--root /workspace]
    /root/venv-glm-lens/bin/python glm_lens_worker.py wait [--root /workspace] [<job name> ...]

Start it as a pod job (readouts/podrun.py job), which runs it detached with a log; loading the model takes about
2.5 minutes, and the first calls compile kernels for 1 to 2 minutes more.

A job is a file <root>/in/glm_lens/jobs/<name>.json: {"handler": <a function of glm_lens_handlers.py>, ...its
arguments}. The jobs run in the order of their names. What the worker writes is under <root>/out/glm_lens/, which
the driver's fetch copies to the host:
  jobs/<name>.running   while the job runs
  jobs/<name>.done      {"seconds", "result": what the handler returned, "job": the job as it was read}
  jobs/<name>.failed    the traceback
  engine_info.json      what was loaded (the model class, dtypes, the device map, GPU memory)
  ENGINE_READY          the seconds the engine took to load; ENGINE_FAILED: the traceback when it did not load
  worker.pid            the worker's process id
  WORKER_ENDED          why the worker ended: the STOP file, or a CUDA error in a job
A job that has a .done or a .failed file is not run again: give a second attempt another name. The worker ends when
<root>/in/glm_lens/STOP exists (it finishes the running job first); a worker that starts removes a STOP file that
an earlier one was ended with. glm_lens_handlers.py is imported anew for every job, so a handler can be corrected
without loading the model again; the engine's own code is not.

A CUDA error ends the worker (exit status 1) after the job's .failed file is written: such an error leaves the
process's CUDA state unusable, so every job after it would fail too and would need a new name. The jobs that are
left run when a new worker is started. A new worker holds no policy; a job that reads with one loads it from the
policy's folder on the pod (glm_lens_handlers.weights_of).

wait: returns when every job file (or every job named) has a .done or .failed file, or when no worker is running
that could get there. Exit status 0 only if there is a job and every one of them is done, and, for a job that
names its output and the rows it expects ("out", "expect_rows"), the output file has that many lines; otherwise 1,
with the jobs that failed, are missing or are short. Run it as a pod job and wait for that job with the driver, before the outputs are fetched
and the pod is released.
"""
import argparse, glob, importlib, json, os, sys, time, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def pending(jobs_in, jobs_out):
    """The job files that have neither a .done nor a .failed file, in the order of their names."""
    names = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{jobs_in}/*.json"))
    return [n for n in names if not any(os.path.exists(f"{jobs_out}/{n}{s}") for s in (".done", ".failed"))]


def cuda_error(e):
    """Whether an exception is a CUDA error after which the process cannot go on (not: out of memory)."""
    return "CUDA error" in str(e) or type(e).__name__ == "AcceleratorError"


def run_job(eng, handlers, name, jobs_in, jobs_out, log=log):
    """Runs one job with the engine and writes its .done or .failed file. Returns the exception when the job
    failed with a CUDA error, else None."""
    job = json.load(open(f"{jobs_in}/{name}.json"))
    running = f"{jobs_out}/{name}.running"
    open(running, "w").write(str(time.time()))
    log(f"job {name} starts: {json.dumps(job)[:300]}")
    t = time.time()
    try:
        importlib.reload(handlers)
        res = getattr(handlers, job["handler"])(eng, job, log)
        done = {"seconds": round(time.time() - t, 1), "result": res, "job": job}
        json.dump(done, open(f"{jobs_out}/{name}.done", "w"), indent=1)
        log(f"job {name} done in {time.time() - t:.1f} s: {json.dumps(res)[:600]}")
    except Exception as e:
        open(f"{jobs_out}/{name}.failed", "w").write(traceback.format_exc())
        log(f"job {name} FAILED:\n{traceback.format_exc()}")
        return e if cuda_error(e) else None
    finally:
        os.remove(running)
    return None


def serve(eng, handlers, root, poll=3.0, log=log):
    """Runs the pending jobs until <root>/in/glm_lens/STOP exists or a job fails with a CUDA error. Returns why it
    ended ("stop" or "cuda_error"), which it also writes to WORKER_ENDED."""
    jobs_in, jobs_out = f"{root}/in/glm_lens/jobs", f"{root}/out/glm_lens/jobs"
    ended = f"{root}/out/glm_lens/WORKER_ENDED"
    while not os.path.exists(f"{root}/in/glm_lens/STOP"):
        todo = pending(jobs_in, jobs_out)
        if not todo:
            time.sleep(poll); continue
        error = run_job(eng, handlers, todo[0], jobs_in, jobs_out, log)
        if error is not None:
            left = pending(jobs_in, jobs_out)
            why = f"cuda_error in job {todo[0]}: {type(error).__name__}; {len(left)} jobs left: {left[:20]}\n"
            open(ended, "w").write(why)
            log(f"a CUDA error in job {todo[0]}: the worker ends; {len(left)} jobs are left for a new worker")
            return "cuda_error"
    open(ended, "w").write("stop\n")
    log("STOP found: the worker ends")
    return "stop"


def clear_stale(root):
    """Removes what an earlier worker left: its .running files, its engine markers and the STOP file it was ended
    with. The driver starts one worker at a time (a job whose name is still running is refused)."""
    out = f"{root}/out/glm_lens"
    markers = ("ENGINE_READY", "ENGINE_FAILED", "WORKER_ENDED", "worker.pid")
    stale = glob.glob(f"{out}/jobs/*.running") + [f"{out}/{m}" for m in markers]
    for path in stale + [f"{root}/in/glm_lens/STOP"]:
        if os.path.exists(path): os.remove(path)


def worker_runs(root):
    """Whether the worker whose pid file is there is a running process."""
    try:
        os.kill(int(open(f"{root}/out/glm_lens/worker.pid").read()), 0)
    except (OSError, ValueError):
        return False
    return True


def job_problems(root, names=None):
    """(the jobs that are neither done nor failed, {job: what is wrong with it}) for the job files, or for the jobs
    named. A job is right when it has a .done file and, if it names "out" and "expect_rows", its output file has
    that many lines."""
    jobs_in, jobs_out = f"{root}/in/glm_lens/jobs", f"{root}/out/glm_lens/jobs"
    names = names or sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{jobs_in}/*.json"))
    open_jobs, wrong = [], {}
    for name in names:
        if not os.path.exists(f"{jobs_in}/{name}.json"):
            wrong[name] = "no such job file"
        elif os.path.exists(f"{jobs_out}/{name}.failed"):
            wrong[name] = "failed"
        elif not os.path.exists(f"{jobs_out}/{name}.done"):
            open_jobs.append(name)
        else:
            job = json.load(open(f"{jobs_in}/{name}.json"))
            if job.get("out") and job.get("expect_rows") is not None:
                rows = sum(1 for _ in open(job["out"])) if os.path.exists(job["out"]) else None
                if rows != job["expect_rows"]:
                    wrong[name] = f"{job['out']} has {rows} rows, the job expects {job['expect_rows']}"
    return open_jobs, wrong


def wait(root, names=None, poll=5.0, log=log):
    """Blocks until no job is open, or no worker runs that could finish the open ones. Returns the exit status
    (1 also when there is no job file to wait for: the jobs were not put on the pod)."""
    if not names and not glob.glob(f"{root}/in/glm_lens/jobs/*.json"):
        log("there is no job file to wait for")
        return 1
    while True:
        open_jobs, wrong = job_problems(root, names)
        if not open_jobs:
            break
        if not worker_runs(root):
            # looked at once more: the worker may have finished the last job and ended between the two looks
            open_jobs, wrong = job_problems(root, names)
            break
        time.sleep(poll)
    for name in open_jobs:
        wrong[name] = "not run: no worker is running"
    for name, what in sorted(wrong.items()):
        log(f"job {name}: {what}")
    log(f"{'all jobs are done and whole' if not wrong else f'{len(wrong)} jobs are not right'}")
    return 1 if wrong else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", nargs="?", choices=["serve", "wait"], default="serve")
    ap.add_argument("names", nargs="*", help="wait: the jobs to wait for (default: every job file)")
    ap.add_argument("--root", default="/workspace", help="the folder of in/ and out/ on the pod")
    a = ap.parse_args(argv)
    if a.command == "wait":
        return wait(a.root, a.names)
    out = f"{a.root}/out/glm_lens"
    os.makedirs(f"{a.root}/in/glm_lens/jobs", exist_ok=True); os.makedirs(f"{out}/jobs", exist_ok=True)
    clear_stale(a.root)
    open(f"{out}/worker.pid", "w").write(str(os.getpid()))
    import glm_lens_engine as E
    t0 = time.time()
    try:
        eng = E.Engine(log=log)
    except Exception:
        open(f"{out}/ENGINE_FAILED", "w").write(traceback.format_exc()); raise
    json.dump(eng.info, open(f"{out}/engine_info.json", "w"), indent=1)
    open(f"{out}/ENGINE_READY", "w").write(str(round(time.time() - t0, 1)))
    import glm_lens_handlers
    return 0 if serve(eng, glm_lens_handlers, a.root) == "stop" else 1


if __name__ == "__main__":
    sys.exit(main())
