"""Sequential GPU job queue with a resource watcher, for a shared server.

    nohup python scripts/job_queue.py runs/queue/jobs.json > runs/queue/queue.log 2>&1 &

jobs.json is a list of {"name", "cmd", "needs": [paths that must exist first], "gpu_gb": free VRAM required to
start, "max_rss_gb": kill the job's own process tree above this RSS, "timeout_min"}. Jobs run one at a time in
order; each one's stdout/stderr goes to runs/queue/<name>.log and its status to runs/queue/status.json. A job that
fails or is killed is recorded and the queue moves on. The watcher only ever signals processes this queue started
(the job's own process group). The jobs file is re-read before every job, so jobs can be appended while it runs.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "runs" / os.environ.get("QUEUE_NAME", "queue")  # separate name -> independent queue


def now():
    return time.strftime("%H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def free_vram_gb() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.split()[0]
        return float(out) / 1024
    except Exception:
        return 0.0


def tree_rss_gb(p: psutil.Process) -> float:
    try:
        procs = [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0.0
    tot = 0
    for q in procs:
        try:
            tot += q.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return tot / 2**30


def load_status():
    sp = QDIR / "status.json"
    return json.load(open(sp)) if sp.exists() else {}


def save_status(st):
    tmp = QDIR / "status.json.tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    tmp.rename(QDIR / "status.json")


def run_job(job, st):
    name = job["name"]
    st[name] = dict(state="waiting", cmd=job["cmd"], since=now())
    save_status(st)
    # 1. prerequisites
    for need in job.get("needs", []):
        while not (ROOT / need).exists():
            time.sleep(30)
    # 2. free VRAM (other services on the GPU come and go)
    need_gb = float(job.get("gpu_gb", 0))
    waited = 0
    while need_gb and free_vram_gb() < need_gb + 1.0:
        if waited % 600 == 0:
            log(f"{name}: waiting for {need_gb:.0f} GB free VRAM (now {free_vram_gb():.1f} GB)")
        time.sleep(30)
        waited += 30
    # 3. run under the watcher
    lp = QDIR / f"{name}.log"
    log(f"START {name}: {job['cmd']}")
    st[name] = dict(state="running", cmd=job["cmd"], start=now(), log=str(lp.relative_to(ROOT)))
    save_status(st)
    t0 = time.time()
    with open(lp, "w") as fo:
        proc = subprocess.Popen(["bash", "-c", job["cmd"]], cwd=ROOT, stdout=fo, stderr=subprocess.STDOUT,
                                start_new_session=True)
    ps = psutil.Process(proc.pid)
    max_rss, peak, reason = float(job.get("max_rss_gb", 40)), 0.0, None
    timeout = float(job.get("timeout_min", 240)) * 60
    while proc.poll() is None:
        rss = tree_rss_gb(ps)
        peak = max(peak, rss)
        if rss > max_rss:
            reason = f"RSS {rss:.1f} GB > limit {max_rss:.0f} GB"
        elif time.time() - t0 > timeout:
            reason = f"timeout after {timeout / 60:.0f} min"
        if reason:
            log(f"KILL {name}: {reason}")
            os.killpg(proc.pid, signal.SIGTERM)
            for _ in range(20):
                if proc.poll() is not None:
                    break
                time.sleep(1)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            break
        time.sleep(2)
    rc = proc.wait()
    mins = (time.time() - t0) / 60
    state = "killed" if reason else ("done" if rc == 0 else "failed")
    st[name] = dict(state=state, rc=rc, reason=reason, minutes=round(mins, 1), peak_rss_gb=round(peak, 1),
                    cmd=job["cmd"], end=now(), log=str(lp.relative_to(ROOT)))
    save_status(st)
    log(f"{state.upper()} {name} rc={rc} in {mins:.1f} min, peak RSS {peak:.1f} GB")


def main():
    jobs_path = Path(sys.argv[1])
    QDIR.mkdir(parents=True, exist_ok=True)
    (QDIR / "queue.pid").write_text(str(os.getpid()))
    st = load_status()
    log(f"queue started (pid {os.getpid()}), jobs file {jobs_path}")
    while True:
        jobs = json.load(open(jobs_path))
        pending = [j for j in jobs if st.get(j["name"], {}).get("state") not in ("done", "failed", "killed")]
        if not pending:
            break
        run_job(pending[0], st)
    log("queue finished")
    (QDIR / "QUEUE_DONE").write_text(now())


if __name__ == "__main__":
    main()
