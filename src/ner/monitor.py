"""Background VRAM / RAM peak sampler.

Use as a context manager around a benchmark run:

    with ResourceMonitor() as mon:
        ... do work ...
    mon.summary()  # dict with peak_vram_mb, peak_ram_mb, samples
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import psutil

try:
    import pynvml  # type: ignore
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    _NVML_OK = False


@dataclass
class ResourceSample:
    t: float
    vram_mb: float
    ram_mb: float


@dataclass
class ResourceMonitor:
    interval_s: float = 0.2
    device_index: int = 0

    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    samples: list[ResourceSample] = field(default_factory=list, init=False)
    _start_t: float = field(default=0.0, init=False)

    def __enter__(self) -> "ResourceMonitor":
        self._start_t = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _read_vram_mb(self) -> float:
        if not _NVML_OK:
            return 0.0
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.used / (1024 * 1024)
        except Exception:
            return 0.0

    def _run(self) -> None:
        process = psutil.Process()
        while not self._stop.is_set():
            try:
                ram_mb = process.memory_info().rss / (1024 * 1024)
            except Exception:
                ram_mb = 0.0
            self.samples.append(
                ResourceSample(
                    t=time.perf_counter() - self._start_t,
                    vram_mb=self._read_vram_mb(),
                    ram_mb=ram_mb,
                )
            )
            self._stop.wait(self.interval_s)

    def summary(self) -> dict:
        if not self.samples:
            return {"peak_vram_mb": 0.0, "peak_ram_mb": 0.0, "n_samples": 0}
        peak_vram = max(s.vram_mb for s in self.samples)
        peak_ram = max(s.ram_mb for s in self.samples)
        avg_vram = sum(s.vram_mb for s in self.samples) / len(self.samples)
        return {
            "peak_vram_mb": round(peak_vram, 1),
            "peak_ram_mb": round(peak_ram, 1),
            "avg_vram_mb": round(avg_vram, 1),
            "n_samples": len(self.samples),
        }
