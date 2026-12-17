"""A small machine sampler for training runs: CPU, RAM, process memory (with child processes) and Apple GPU memory every few seconds,
written to <run>/system.json so studio/mlflow_sync.py can show it on the run's System metrics tab. Needs psutil; without it nothing is
recorded and nothing fails."""
import json, threading, time
from pathlib import Path


class SysMon:
    def __init__(self, out, every=5.0):
        self.out, self.every, self.rows, self.stop_ = Path(out), every, [], threading.Event(); self.t0 = time.time()
        self.th = threading.Thread(target=self._loop, daemon=True)

    def sample(self):
        import psutil
        vm = psutil.virtual_memory(); pr = psutil.Process()
        rss = pr.memory_info().rss + sum(c.memory_info().rss for c in pr.children(recursive=True) if c.is_running())
        r = {"t": round(time.time() - self.t0, 1), "cpu_utilization_percentage": psutil.cpu_percent(None), "system_memory_usage_megabytes": round(vm.used / 2 ** 20, 1),
             "system_memory_usage_percentage": vm.percent, "process_memory_rss_megabytes": round(rss / 2 ** 20, 1), "process_threads": pr.num_threads()}
        try:
            import sys
            if "torch" in sys.modules:
                import torch
                if torch.backends.mps.is_available():
                    r["gpu_0_memory_allocated_megabytes"] = round(torch.mps.current_allocated_memory() / 2 ** 20, 1)
                    r["gpu_0_memory_driver_megabytes"] = round(torch.mps.driver_allocated_memory() / 2 ** 20, 1)
        except Exception: pass
        return r

    def _loop(self):
        try:
            import psutil; psutil.cpu_percent(None)
        except ImportError: return
        n = 0
        while not self.stop_.wait(self.every):
            try: self.rows.append(self.sample())
            except Exception: continue
            n += 1
            if n % 12 == 0: self.save()                                                   # a long run keeps what it has so far

    def save(self):
        if self.rows and self.out.parent.is_dir():
            tmp = self.out.with_suffix(".tmp"); tmp.write_text(json.dumps({"every_seconds": self.every, "rows": self.rows})); tmp.replace(self.out)

    def __enter__(self): self.th.start(); return self

    def __exit__(self, *a): self.stop_.set(); self.th.join(2); self.save()
