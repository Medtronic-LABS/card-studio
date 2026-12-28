"""One heavy training job at a time, whoever starts it: Studio's Train button (server.py) or the retraining loop (retrain_loop.py).

The lock is a file, studio/runs/.train.lock, holding the pid that owns the job. A lock whose pid is no longer alive is stale and is
taken over, so a crashed job never blocks the next one."""
import json, os, time
from pathlib import Path

LOCK = Path(__file__).resolve().parent / "runs" / ".train.lock"


def _alive(pid):
    try: os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError): return False
    return True


def holder():
    """{pid, owner, started} of the job that holds the lock, or None (no lock, or a stale one)."""
    try: rec = json.loads(LOCK.read_text())
    except (OSError, ValueError): return None
    return rec if _alive(rec.get("pid")) else None


def acquire(owner, pid=None):
    """Take the lock for `pid` (this process by default). -> True, or False when a live job holds it."""
    if holder() is not None: return False
    LOCK.parent.mkdir(parents=True, exist_ok=True); tmp = LOCK.with_suffix(".lock.tmp")
    tmp.write_text(json.dumps({"pid": pid or os.getpid(), "owner": owner, "started": time.strftime("%Y-%m-%d %H:%M")})); tmp.replace(LOCK)
    return True


def release(pid=None):
    """Drop the lock if `pid` (this process by default) holds it."""
    try: rec = json.loads(LOCK.read_text())
    except (OSError, ValueError): return
    if rec.get("pid") == (pid or os.getpid()): LOCK.unlink(missing_ok=True)
