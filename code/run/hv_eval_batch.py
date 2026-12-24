"""Schedule fresh unified episodes, up to 8 x 10, from a verified code snapshot on the GPU server.

Run from the snapshot parent with hv_eval_one.sh, jobs.json and logs/ in cwd.
PAUSE prevents new starts. STOP drains existing episodes. Restarting skips all
existing run directories, including failures. Each GPU has its own SAM 3 server.
With max_active set to 7, create allow_eight only for an approved stability trial.
"""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE = Path.cwd()
sys.path[:0] = [str(BASE / "code/dev"), str(BASE / "code/RPent")]
from hv_one_explore import ROOT, health, healthy, now, save  # noqa: E402
from hv_pickup_stats import TASKS  # noqa: E402

# Keep the original six slot IDs for live jobs and the offline audit. Each GPU
# can host a second client, independently of the limit for the whole batch.
SLOTS = (0, 1, 2, 3, 2, 3, 0, 1)
SHARED_MIB = 42500
END = {"complete", "incomplete", "incomplete_call_flow"}
LOGS = BASE / "logs"
PUBLISH = ROOT / "outputs/behavior_mem/harness" / BASE.name
CHILDREN = {}


def work(name):
    return BASE.with_name(f"{BASE.name}-{name}")


def manifest():
    jobs = json.loads(Path("jobs.json").read_text())
    expected = {f"t{k:02d}-i{i:02d}": dict(task=task, instance=i) for k, task in TASKS.items() for i in range(10)}
    # jobs.json may list any part of the 8 x 10 grid (user 12/19: three instances per task).
    if not jobs or any(expected.get(name) != spec for name, spec in jobs.items()):
        raise ValueError("Expected public_test instances 0..9 of the eight tasks")
    return jobs


def process(name, marker):
    pidfile = LOGS / f"{name}.pid"
    if not pidfile.exists():
        return None
    pid = int(pidfile.read_text())
    proc = Path(f"/proc/{pid}")
    try:
        if os.fsencode(marker) in (proc / "cmdline").read_bytes().split(b"\0"):
            return pid
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def launch(name, args, **env):
    with (LOGS / f"{name}.log").open("ab") as out:
        child = subprocess.Popen(args, env=dict(os.environ, **env), stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=out, start_new_session=True)
    CHILDREN[name] = child
    (LOGS / f"{name}.pid").write_text(f"{child.pid}\n")
    print(now(), "start", name, child.pid, flush=True)


def address(gpu):
    return BASE / f"sam{gpu}.sock"


def service(gpu):
    sock = address(gpu)
    name = f"sam{gpu}"
    if not process(name, sock):
        if sock.is_socket():
            sock.unlink()
        b = ROOT.parent
        launch(name, [b / "miniconda3/envs/sam3/bin/python", "-B", "-u", BASE / "code/dev/hv_sam3.py",
                      "--checkpoint", b / "checkpoints/sam3/sam3.pt", "--socket", sock],
               CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH="")
    for _ in range(120):
        # /proc can briefly expose an empty cmdline while a newly spawned interpreter starts.
        child = CHILDREN.get(name)
        if (child.poll() is not None if child is not None else not process(name, sock)):
            raise RuntimeError(f"{name} exited during startup")
        if sock.is_socket():
            return sock
        time.sleep(5)
    raise TimeoutError(name)


def capacity():
    path = BASE / "max_active"
    limit = int(path.read_text()) if path.is_file() else 6
    if not 1 <= limit <= len(SLOTS):
        raise ValueError(f"Invalid max_active: {limit}")
    return limit


def select_slot(data, busy):
    if len(busy) >= capacity() or not healthy(data):
        return None
    used = {SLOTS[s] for s in busy}
    order = sorted(enumerate(SLOTS), key=lambda pair: (pair[1] in used, -data["gpu"][pair[1]][0]))
    for slot, gpu in order:
        if slot in busy:
            continue
        free, util = data["gpu"][gpu]
        shared = process(f"sam{gpu}", address(gpu))
        if free >= (SHARED_MIB if shared else 62000) and util < 45:
            return slot
    return None


def ramp(active, data, trial):
    """Require three healthy minutes with the same seven planners making progress."""
    permit = BASE / "allow_eight"
    if len(active) != 7 or capacity() != 7 or not permit.exists() or not healthy(data):
        return None
    if any(data["gpu"][g][0] < 6000 for g in set(SLOTS)):
        return None
    files = {name: work(name) / "run/sessions/session_001/scene/commits.jsonl" for name in active}
    if not all(f.is_file() for f in files.values()):
        return None
    sizes = {name: path.stat().st_size for name, path in files.items()}
    if trial is None or sizes.keys() != trial[1].keys():
        print(now(), "seven running, checking progress", active, flush=True)
        return time.monotonic(), sizes
    start, initial = trial
    if time.monotonic() - start < 180 or any(sizes[k] <= initial[k] for k in sizes):
        return trial
    save(BASE / "seven_verified.json", dict(time=now(), initial=initial, final=sizes, health=data))
    save(BASE / "max_active", 8)
    permit.unlink()
    print(now(), "seven stable, capacity 8", flush=True)
    return None


def recycle_idle(gpu, busy, blocked):
    """Discard the batch's cached SAM allocations only between clients on a constrained GPU."""
    if gpu not in blocked or any(SLOTS[s] == gpu for s in busy):
        return False
    blocked.discard(gpu)
    name = f"sam{gpu}"
    pid = process(name, address(gpu))
    if pid:
        print(now(), "recycle idle SAM", gpu, pid, flush=True)
        os.kill(pid, signal.SIGTERM)
        for _ in range(45):
            if not process(name, address(gpu)):
                break
            time.sleep(1)
        return True
    return False


def read_status(name, spec):
    folder = work(name)
    path = folder / "status.json"
    if not folder.exists() and not (LOGS / f"{name}.pid").exists():
        return {"stage": "queued"}
    result = json.loads(path.read_text()) if path.exists() else {"stage": "starting"}
    if path.exists():
        keys = dict(**spec, seed=0, split="public_test", effort=os.getenv("HV_EFFORT", "high"), unified=True,
                    operation_memory=True,
                    handoff_stats=True, perception="sam3", frame_recall="committed", attempts=1)
        if any(result.get(k) != v for k, v in keys.items()):
            raise ValueError(f"Unexpected run configuration in {name}")
    if result["stage"] not in END and not process(name, folder):
        pid = LOGS / f"{name}.pid"
        if not pid.exists() or time.time() - pid.stat().st_mtime > 30:
            raise RuntimeError(f"Lost worker {name}, inspect logs before continuing")
    return result


def schedule(jobs):
    previous = None
    trial = None
    blocked = set()
    while True:
        if previous is not None:
            time.sleep(20)
        for key, p in list(CHILDREN.items()):
            if p.poll() is not None:
                print(now(), "exit", key, p.returncode, flush=True)
                del CHILDREN[key]
        records = {k: read_status(k, v) for k, v in jobs.items()}
        stages = {k: r["stage"] for k, r in records.items()}
        active = [k for k, v in stages.items() if v not in END and v != "queued"]
        pending = [k for k, v in stages.items() if v == "queued"]
        if stages != previous:
            print(now(), "pending", len(pending), "active", active, flush=True)
            previous = stages
            save(BASE / "stages.json", stages)
        if not active and (not pending or Path("STOP").exists()):
            break
        if (not pending or Path("STOP").exists() or Path("PAUSE").exists()
                or any(stages[k] != "exploring" for k in active)):
            trial = None
            continue
        if any(stages[k] == "incomplete" and not (LOGS / f"{k}.checked").exists() for k in jobs):
            trial = None
            continue
        busy = {int((LOGS / f"{k}.slot").read_text()) for k in active}
        if len(active) >= capacity() and not (len(active) == 7 and (BASE / "allow_eight").exists()):
            trial = None
            continue
        data = health(BASE)
        trial = ramp(active, data, trial)
        used = [SLOTS[s] for s in busy]
        blocked.update(g for g in used if used.count(g) == 1 and data["gpu"][g][0] < SHARED_MIB)
        slot = select_slot(data, busy)
        if slot is None:
            continue
        gpu = SLOTS[slot]
        if recycle_idle(gpu, busy, blocked):
            continue  # Recheck cold-start headroom before loading a fresh service.
        sock = service(gpu)
        if len(active) >= capacity() or Path("STOP").exists() or Path("PAUSE").exists():
            continue
        name = pending[0]
        spec = jobs[name]
        if work(name).exists() or (PUBLISH.parent / work(name).name).exists():
            raise FileExistsError(name)
        (LOGS / f"{name}.slot").write_text(str(slot))
        print(now(), name, "gpu", gpu, "slot", slot, "load", data["load"], flush=True)
        launch(name, ["bash", "hv_eval_one.sh", spec["task"], str(spec["instance"]), str(gpu), str(slot), name, sock])
    for gpu in set(SLOTS):
        pid = process(f"sam{gpu}", address(gpu))
        if pid:
            os.kill(pid, signal.SIGTERM)
    print(now(), "drained", flush=True)


if __name__ == "__main__":
    with open("batch.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(["sha256sum", "--quiet", "-c", "worker.sha256", "snapshot.sha256"], check=True)
        schedule(manifest())
