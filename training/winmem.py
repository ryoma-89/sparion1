"""Windows の GPU メモリ（専用 / 共有）をプロセス単位で監視する。

WDDM は VRAM が足りないと OOM にせず共有 GPU メモリ（システム RAM）へ退避し、学習が大幅に遅くなる。
NVML の memory.used では区別できないため、Windows のパフォーマンスカウンタ
"\\GPU Process Memory(pid_<pid>_*)\\{Dedicated,Shared} Usage" と "\\GPU Adapter Memory(*)\\..." を
バックグラウンドスレッドで定期取得する（1 回 ~1.4 秒かかるため学習ループは止めない）。管理者権限は不要。
"""
from __future__ import annotations

import os
import subprocess
import threading
import time

PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$c = Get-Counter -Counter '\GPU Process Memory(pid_{pid}_*)\Shared Usage','\GPU Process Memory(pid_{pid}_*)\Dedicated Usage','\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage'
foreach ($s in $c.CounterSamples) { "{0}`t{1}" -f $s.Path, [int64]$s.CookedValue }
"""


def read_counters(pid: int) -> dict | None:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", PS.replace("{pid}", str(pid))],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return None
    r = {"proc_shared": 0, "proc_dedicated": 0, "adapter_dedicated": 0, "adapter_shared": 0}
    found = False
    for line in out.splitlines():
        if "\t" not in line:
            continue
        path, val = line.rsplit("\t", 1)
        path, v = path.lower(), int(val)
        if "gpu process memory" in path:
            found = True
            if path.endswith("shared usage"):
                r["proc_shared"] += v
            elif path.endswith("dedicated usage"):
                r["proc_dedicated"] += v
        elif "gpu adapter memory" in path:  # 複数アダプタ（iGPU 等）の合計ではなく最大のものを採用
            if path.endswith("dedicated usage"):
                r["adapter_dedicated"] = max(r["adapter_dedicated"], v)
            elif path.endswith("shared usage"):
                r["adapter_shared"] = max(r["adapter_shared"], v)
    if not found:
        return None
    return {k: v / 1e9 for k, v in r.items()}


class WinGpuMem:
    """latest に {proc_shared, proc_dedicated, adapter_dedicated, adapter_shared}（GB）と取得時刻を保持。"""

    def __init__(self, interval: float = 15.0, pid: int | None = None):
        self.pid = pid or os.getpid()
        self.interval = interval
        self.latest: dict | None = None
        self.history: list[dict] = []
        self._stop = threading.Event()
        self.enabled = os.name == "nt"
        if self.enabled:
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()

    def _loop(self):
        while not self._stop.is_set():
            r = read_counters(self.pid)
            if r is not None:
                r["t"] = time.time()
                self.latest = r
                self.history = (self.history + [r])[-20:]
            self._stop.wait(self.interval)

    def spilled(self, threshold_gb: float, n: int = 2) -> bool:
        """直近 n 回の取得でプロセスの共有使用量が閾値を超えている。"""
        h = self.history[-n:]
        return len(h) >= n and all(x["proc_shared"] > threshold_gb for x in h)

    def stop(self):
        self._stop.set()


if __name__ == "__main__":
    import sys
    print(read_counters(int(sys.argv[1]) if len(sys.argv) > 1 else os.getpid()))
