"""Hardware probing, live VRAM/RAM peak tracking, and tok/s telemetry."""

from __future__ import annotations

import ctypes
import os
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None


@dataclass(slots=True)
class HardwareSnapshot:
    """Point-in-time GPU and system RAM telemetry."""

    timestamp: float
    gpu_name: str
    vram_total_mib: float
    vram_used_mib: float
    vram_free_mib: float
    gpu_util_pct: float
    gpu_temp_c: Optional[float]
    ram_total_mib: float
    ram_used_mib: float
    ram_free_mib: float
    process_ram_mib: float
    cpu_cores: int
    has_gpu: bool = True

    @property
    def vram_used_pct(self) -> float:
        return (self.vram_used_mib / self.vram_total_mib * 100.0) if self.vram_total_mib > 0 else 0.0

    @property
    def ram_used_pct(self) -> float:
        return (self.ram_used_mib / self.ram_total_mib * 100.0) if self.ram_total_mib > 0 else 0.0


def _query_windows_ram_mib() -> tuple[float, float, float]:
    """Fallback Windows RAM query using GlobalMemoryStatusEx."""

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
    total = stat.ullTotalPhys / (1024 * 1024)
    free = stat.ullAvailPhys / (1024 * 1024)
    return total, total - free, free


def probe_ram() -> tuple[float, float, float, float]:
    """Return (total_mib, used_mib, free_mib, process_rss_mib)."""
    if psutil is not None:
        vm = psutil.virtual_memory()
        proc_rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        total = vm.total / (1024 * 1024)
        free = vm.available / (1024 * 1024)
        used = total - free
        return total, used, free, proc_rss
    if os.name == "nt":
        total, used, free = _query_windows_ram_mib()
        return total, used, free, 0.0
    return 16384.0, 8192.0, 8192.0, 0.0


def probe_gpu() -> tuple[bool, str, float, float, float, float, Optional[float]]:
    """Query NVIDIA GPU via nvidia-smi. Returns (has_gpu, name, total, used, free, util%, tempC)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return False, "CPU Only", 0.0, 0.0, 0.0, 0.0, None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        total = float(parts[1])
        used = float(parts[2])
        free = float(parts[3])
        util = float(parts[4]) if parts[4] not in ("", "[N/A]") else 0.0
        temp = float(parts[5]) if len(parts) > 5 and parts[5] not in ("", "[N/A]") else None
        return True, name, total, used, free, util, temp
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
        return False, "CPU Only", 0.0, 0.0, 0.0, 0.0, None


def capture_hardware_snapshot() -> HardwareSnapshot:
    """Capture a full hardware snapshot (GPU + RAM + CPU)."""
    has_gpu, gpu_name, v_tot, v_used, v_free, gpu_util, gpu_temp = probe_gpu()
    r_tot, r_used, r_free, proc_rss = probe_ram()
    return HardwareSnapshot(
        timestamp=time.perf_counter(),
        gpu_name=gpu_name,
        vram_total_mib=v_tot,
        vram_used_mib=v_used,
        vram_free_mib=v_free,
        gpu_util_pct=gpu_util,
        gpu_temp_c=gpu_temp,
        ram_total_mib=r_tot,
        ram_used_mib=r_used,
        ram_free_mib=r_free,
        process_ram_mib=proc_rss,
        cpu_cores=os.cpu_count() or 4,
        has_gpu=has_gpu,
    )


@dataclass
class TokenMetrics:
    """Tracks prompt eval, TTFT, live EMA tok/s, and decode throughput."""

    prompt_tokens: int = 0
    generated_tokens: int = 0
    start_time: float = field(default_factory=time.perf_counter)
    first_token_time: Optional[float] = None
    last_token_time: Optional[float] = None
    ema_tok_s: float = 0.0
    _recent_times: deque[float] = field(default_factory=lambda: deque(maxlen=24))

    def start(self, prompt_tokens: int) -> None:
        now = time.perf_counter()
        self.prompt_tokens = prompt_tokens
        self.generated_tokens = 0
        self.start_time = now
        self.first_token_time = None
        self.last_token_time = None
        self.ema_tok_s = 0.0
        self._recent_times.clear()

    def record_token(self) -> None:
        now = time.perf_counter()
        if self.first_token_time is None:
            self.first_token_time = now
        self.generated_tokens += 1
        self._recent_times.append(now)
        if len(self._recent_times) >= 2:
            span = self._recent_times[-1] - self._recent_times[0]
            if span > 0:
                inst = (len(self._recent_times) - 1) / span
                self.ema_tok_s = inst if self.ema_tok_s == 0.0 else (0.35 * inst + 0.65 * self.ema_tok_s)
        self.last_token_time = now

    @property
    def ttft_ms(self) -> float:
        if self.first_token_time is None:
            return 0.0
        return (self.first_token_time - self.start_time) * 1000.0

    @property
    def prompt_tok_s(self) -> float:
        if self.first_token_time is None or self.prompt_tokens <= 0:
            return 0.0
        dt = self.first_token_time - self.start_time
        return self.prompt_tokens / dt if dt > 0 else 0.0

    @property
    def decode_tok_s(self) -> float:
        if self.first_token_time is None or self.last_token_time is None or self.generated_tokens <= 1:
            return self.ema_tok_s
        dt = self.last_token_time - self.first_token_time
        return (self.generated_tokens - 1) / dt if dt > 0 else self.ema_tok_s

    @property
    def live_tok_s(self) -> float:
        return self.ema_tok_s if self.ema_tok_s > 0 else self.decode_tok_s


class TelemetrySession:
    """Non-blocking background sampler for peak VRAM/RAM and live hardware stats."""

    def __init__(self, sample_interval_s: float = 0.25, simulated_vram_delta_mib: float = 0.0, simulated_ram_delta_mib: float = 0.0) -> None:
        self.sample_interval_s = sample_interval_s
        self.simulated_vram_delta_mib = simulated_vram_delta_mib
        self.simulated_ram_delta_mib = simulated_ram_delta_mib
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.baseline = capture_hardware_snapshot()
        self.latest = self.baseline
        self.peak_vram_mib = self.baseline.vram_used_mib + simulated_vram_delta_mib
        self.peak_ram_mib = self.baseline.ram_used_mib + simulated_ram_delta_mib
        self.peak_process_ram_mib = self.baseline.process_ram_mib

    def __enter__(self) -> "TelemetrySession":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="fireweb-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def set_simulated_footprint(self, vram_mib: float, ram_mib: float) -> None:
        with self._lock:
            self.simulated_vram_delta_mib = vram_mib
            self.simulated_ram_delta_mib = ram_mib
            self.peak_vram_mib = max(self.peak_vram_mib, self.latest.vram_used_mib + vram_mib)
            self.peak_ram_mib = max(self.peak_ram_mib, self.latest.ram_used_mib + ram_mib)

    def _run(self) -> None:
        while not self._stop_event.wait(self.sample_interval_s):
            snap = capture_hardware_snapshot()
            with self._lock:
                self.latest = snap
                eff_vram = snap.vram_used_mib + self.simulated_vram_delta_mib
                eff_ram = snap.ram_used_mib + self.simulated_ram_delta_mib
                if snap.vram_total_mib > 0:
                    eff_vram = min(eff_vram, snap.vram_total_mib)
                self.peak_vram_mib = max(self.peak_vram_mib, eff_vram)
                self.peak_ram_mib = max(self.peak_ram_mib, eff_ram)
                self.peak_process_ram_mib = max(self.peak_process_ram_mib, snap.process_ram_mib)

    def snapshot(self) -> tuple[HardwareSnapshot, float, float]:
        """Return (latest_snapshot, peak_vram_mib, peak_ram_mib)."""
        with self._lock:
            return self.latest, self.peak_vram_mib, self.peak_ram_mib
