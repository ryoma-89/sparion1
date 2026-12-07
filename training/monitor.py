"""GPU 監視 (NVML)。取得失敗時は None を返し学習は継続する。"""
from __future__ import annotations


class GpuMonitor:
    def __init__(self, index: int = 0):
        self.h = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            self.h = None

    def read(self):
        if self.h is None:
            return None
        nv = self.nv
        try:
            mem = nv.nvmlDeviceGetMemoryInfo(self.h)
            extra = {}
            try:  # 速度低下の原因分類用（取得できない環境では省略）
                extra["sm_clock"] = nv.nvmlDeviceGetClockInfo(self.h, nv.NVML_CLOCK_SM)
                extra["throttle"] = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(self.h))
            except Exception:
                pass
            return {
                **extra,
                "temp": nv.nvmlDeviceGetTemperature(self.h, nv.NVML_TEMPERATURE_GPU),
                "power": nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0,
                "util": nv.nvmlDeviceGetUtilizationRates(self.h).gpu,
                "mem_used_gb": mem.used / 1e9,
                "mem_total_gb": mem.total / 1e9,
            }
        except Exception:
            return None
