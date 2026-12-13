"""Hardware resource, stage latency, FLOP/DSP accounting, and power/energy telemetry.

Never fabricates TDP-based power estimates. Records the exact telemetry backend(s) used:
- `external_wall_meter` (user-supplied whole-machine AC wattage trace or average watts)
- `rapl` (Linux `/sys/class/powercap/intel-rapl*/energy_uj` hardware energy counters)
- `nvml` (`pynvml` NVIDIA GPU energy/power counters)
- `nvidia_smi` (`nvidia-smi` NVIDIA GPU power/utilization/memory polling)
- `unavailable` (when no hardware power counter or external meter is present)
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn


def collect_hardware_manifest() -> dict[str, Any]:
    """Return machine, OS, CPU, RAM, and accelerator driver/device metadata."""
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "os": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "logical_cpu_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(vm.total / (1024.0 ** 3), 3),
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_devices": [],
        "nvidia_driver_version": None,
    }
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            info["gpu_devices"].append({
                "index": idx,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024.0 ** 3), 3),
                "capability": f"{props.major}.{props.minor}",
            })
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            ).strip()
            if out:
                info["nvidia_driver_version"] = out.splitlines()[0].strip()
        except Exception:
            pass
    return info


def estimate_ref_c_h1b_model_macs(
    model: nn.Module,
    n_time: int = 640,
    n_eeg_ch: int = 6,
    n_candidates: int = 4,
    n_audio_bands: int = 8,
) -> dict[str, Any]:
    """Compute exact forward-pass MACs and FLOPs (2 * MACs) for frozen H1b RefCAADModel per 10s window.

    Uses PyTorch forward hooks on `nn.Conv1d` and `nn.Linear` plus analytical accounting for
    time-centred Pearson correlation in `SegmentedCouplingHead`.
    """
    conv_linear_macs = 0
    layer_breakdown: list[dict[str, Any]] = []
    handles = []

    def _conv1d_hook(mod: nn.Conv1d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal conv_linear_macs
        # out: (B, C_out, L_out)
        bsz, c_out, l_out = out.shape
        k_size = mod.kernel_size[0]
        c_in_per_grp = mod.in_channels // mod.groups
        macs = int(bsz * c_out * l_out * c_in_per_grp * k_size)
        conv_linear_macs += macs
        layer_breakdown.append({"type": "Conv1d", "out_shape": list(out.shape), "macs": macs})

    def _linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal conv_linear_macs
        n_elems = int(out.numel() // max(1, mod.out_features))
        macs = int(n_elems * mod.in_features * mod.out_features)
        conv_linear_macs += macs
        layer_breakdown.append({"type": "Linear", "out_shape": list(out.shape), "macs": macs})

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(_conv1d_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))

    was_training = model.training
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    try:
        model.eval()
        with torch.inference_mode():
            eeg = torch.zeros((1, n_time, n_eeg_ch), device=dev, dtype=dtype)
            aud = [torch.zeros((1, n_time, n_audio_bands), device=dev, dtype=dtype) for _ in range(n_candidates)]
            perm = torch.arange(n_candidates, device=dev, dtype=torch.long).unsqueeze(0)
            out = model(eeg=eeg, audio=aud, spk_of_slot=perm)
            t_crop = int(out["cropped_seq_len"])
            d_common = int(getattr(model, "D_common", 16))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    # Pearson correlation ops across n_candidates * n_audio_bands: mean, norm, dot over t_crop * d_common
    n_corr_calls = n_candidates * max(1, n_audio_bands)
    pearson_macs = int(n_corr_calls * 3 * t_crop * d_common)
    total_macs = int(conv_linear_macs + pearson_macs)
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "n_total_params": int(n_params),
        "conv_linear_macs_per_window": int(conv_linear_macs),
        "pearson_coupling_macs_per_window": int(pearson_macs),
        "total_model_macs_per_window": total_macs,
        "total_model_flops_per_window": int(2 * total_macs),
        "cropped_seq_len": t_crop,
    }


def estimate_dsp_ops_per_10s_window(
    eeg_fs_raw: int = 500,
    audio_fs_raw: int = 16_000,
    target_fs: int = 64,
    window_sec: float = 10.0,
    n_eeg_ch: int = 6,
    n_candidates: int = 4,
    n_gammatone_ch: int = 28,
    n_audio_bands: int = 8,
) -> dict[str, Any]:
    """Analytical DSP operation count estimate for 10s of 6ch EEG + 4x 16 kHz audio.

    Reported strictly separately from neural-network MACs/FLOPs.
    """
    n_eeg_samp = int(round(window_sec * eeg_fs_raw))
    n_aud_samp = int(round(window_sec * audio_fs_raw))
    n_64_samp = int(round(window_sec * target_fs))

    # 1. EEG: 60 Hz biquad notch filtfilt (2 passes * 5 MACs) + 4th-order bandpass sosfiltfilt (4 sections * 2 passes * 5 MACs)
    eeg_filter_macs = n_eeg_samp * n_eeg_ch * (2 * 5 + 4 * 2 * 5)
    # Polyphase resample 500 -> 64 (up=16, down=125, ~20 taps/phase)
    eeg_resample_macs = n_eeg_samp * n_eeg_ch * 20

    # 2. Audio: 4 speakers * [28 Gammatone 4-biquad SOS (4*5 MACs) + power compress + 8-band 4th-order LP sosfiltfilt (2*2*5 MACs)]
    gt_bandpass_macs = n_candidates * n_aud_samp * n_gammatone_ch * (4 * 5)
    gt_lp_resample_macs = n_candidates * n_aud_samp * n_audio_bands * (2 * 2 * 5 + 16)

    # 3. Window transform: 4 candidates * 8 bands * [rFFT + irFFT of length 640 (~5 * N * log2(N) ops) + argsort qmatch]
    fft_ops = int(n_candidates * n_audio_bands * 2 * 5 * n_64_samp * np.log2(max(2, n_64_samp)))
    qmatch_comp_ops = int(n_candidates * n_audio_bands * n_64_samp * np.log2(max(2, n_64_samp)))

    total_dsp_ops = int(
        eeg_filter_macs + eeg_resample_macs + gt_bandpass_macs + gt_lp_resample_macs + fft_ops + qmatch_comp_ops
    )
    return {
        "eeg_filter_macs": int(eeg_filter_macs),
        "eeg_resample_macs": int(eeg_resample_macs),
        "gammatone_bandpass_macs": int(gt_bandpass_macs),
        "audio_lp_resample_macs": int(gt_lp_resample_macs),
        "modeq_fft_ops": int(fft_ops),
        "qmatch_sort_ops": int(qmatch_comp_ops),
        "total_estimated_dsp_ops_per_10s": total_dsp_ops,
    }


def _discover_rapl_files() -> list[Path]:
    root = Path("/sys/class/powercap")
    if not root.exists():
        return []
    files: list[Path] = []
    for p in sorted(root.glob("intel-rapl:*")):
        # Top-level package domains (avoid double-counting subzones like intel-rapl:0:0)
        if p.name.count(":") == 1:
            e_file = p / "energy_uj"
            if e_file.exists() and os.access(e_file, os.R_OK):
                files.append(e_file)
    return files


def _read_rapl_joules(files: list[Path]) -> float | None:
    if not files:
        return None
    total_uj = 0
    try:
        for f in files:
            total_uj += int(f.read_text(encoding="utf-8").strip())
        return total_uj * 1e-6
    except Exception:
        return None


class ResourceAndPowerMonitor:
    """Background monitor for CPU, RAM, GPU utilization/VRAM, and hardware/external power."""

    def __init__(
        self,
        poll_interval_sec: float = 0.2,
        idle_power_watts: float | None = None,
        external_active_watts: float | None = None,
        electricity_rate_inr_per_kwh: float | None = None,
    ) -> None:
        self.poll_interval_sec = max(0.05, float(poll_interval_sec))
        self.idle_power_watts = float(idle_power_watts) if idle_power_watts is not None else None
        self.external_active_watts = float(external_active_watts) if external_active_watts is not None else None
        self.electricity_rate_inr_per_kwh = (
            float(electricity_rate_inr_per_kwh) if electricity_rate_inr_per_kwh is not None else None
        )

        self._proc = psutil.Process(os.getpid())
        self._child_procs: dict[tuple[int, float], psutil.Process] = {}
        self._rapl_files = _discover_rapl_files()
        self._nvml_handles: list[Any] = []
        self._have_nvml = False
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            for idx in range(pynvml.nvmlDeviceGetCount()):
                self._nvml_handles.append(pynvml.nvmlDeviceGetHandleByIndex(idx))
            if self._nvml_handles:
                self._have_nvml = True
        except Exception:
            self._have_nvml = False

        self._smi_path = None if self._have_nvml else shutil.which("nvidia-smi")
        self.samples: list[dict[str, Any]] = []
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0_wall = 0.0
        self._t1_wall = 0.0
        self._cpu_t0 = 0.0
        self._cpu_t1 = 0.0
        self._rapl_j0: float | None = None
        self._rapl_j1: float | None = None

    def _poll_gpu(self) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None, float | None]:
        """Return `(gpu_power_w, gpu_util_pct, gpu_mem_mb, gpu_mem_util_pct, gpu_temp_c, gpu_sm_clock_mhz, gpu_mem_clock_mhz)`."""
        if self._have_nvml:
            import pynvml  # type: ignore

            tot_w, utils, mems, m_utils, temps, sm_clks, mem_clks = 0.0, [], 0.0, [], [], [], []
            has_w = False
            for h in self._nvml_handles:
                try:
                    tot_w += pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                    has_w = True
                except Exception:
                    pass
                try:
                    ur = pynvml.nvmlDeviceGetUtilizationRates(h)
                    utils.append(float(ur.gpu))
                    m_utils.append(float(ur.memory))
                except Exception:
                    pass
                try:
                    mems += pynvml.nvmlDeviceGetMemoryInfo(h).used / (1024.0 ** 2)
                except Exception:
                    pass
                try:
                    temps.append(float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)))
                except Exception:
                    pass
                try:
                    sm_clks.append(float(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)))
                    mem_clks.append(float(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)))
                except Exception:
                    pass
            return (
                tot_w if has_w else None,
                float(np.mean(utils)) if utils else None,
                mems if mems > 0 else None,
                float(np.mean(m_utils)) if m_utils else None,
                float(np.max(temps)) if temps else None,
                float(np.mean(sm_clks)) if sm_clks else None,
                float(np.mean(mem_clks)) if mem_clks else None,
            )

        if self._smi_path:
            try:
                out = subprocess.check_output(
                    [
                        self._smi_path,
                        "--query-gpu=power.draw,utilization.gpu,memory.used,utilization.memory,temperature.gpu,clocks.current.sm,clocks.current.memory",
                        "--format=csv,noheader,nounits",
                    ],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2.0,
                ).strip()
                if out:
                    tot_w, utils, mems, m_utils, temps, sm_clks, mem_clks = 0.0, [], 0.0, [], [], [], []
                    has_w = False
                    for line in out.splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 3:
                            if parts[0] not in ("N/A", "[N/A]", ""):
                                tot_w += float(parts[0])
                                has_w = True
                            if parts[1] not in ("N/A", "[N/A]", ""):
                                utils.append(float(parts[1]))
                            if parts[2] not in ("N/A", "[N/A]", ""):
                                mems += float(parts[2])
                        if len(parts) >= 7:
                            if parts[3] not in ("N/A", "[N/A]", ""):
                                m_utils.append(float(parts[3]))
                            if parts[4] not in ("N/A", "[N/A]", ""):
                                temps.append(float(parts[4]))
                            if parts[5] not in ("N/A", "[N/A]", ""):
                                sm_clks.append(float(parts[5]))
                            if parts[6] not in ("N/A", "[N/A]", ""):
                                mem_clks.append(float(parts[6]))
                    return (
                        tot_w if has_w else None,
                        float(np.mean(utils)) if utils else None,
                        mems if mems > 0 else None,
                        float(np.mean(m_utils)) if m_utils else None,
                        float(np.max(temps)) if temps else None,
                        float(np.mean(sm_clks)) if sm_clks else None,
                        float(np.mean(mem_clks)) if mem_clks else None,
                    )
            except Exception:
                pass

        if torch.cuda.is_available():
            mem_mb = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / (1024.0 ** 2)
            return None, None, float(mem_mb), None, None, None, None
        return None, None, None, None, None, None, None

    def _record_once(self, last_rapl: list[tuple[float, float | None]]) -> None:
        now = time.perf_counter()
        rel_t = now - self._t0_wall
        sys_cpu = psutil.cpu_percent(interval=None)
        proc_cpu = self._proc.cpu_percent(interval=None)
        rss_mb = self._proc.memory_info().rss / (1024.0 ** 2)
        child_cpu = 0.0
        child_rss_mb = 0.0
        try:
            active_keys: set[tuple[int, float]] = set()
            for ch in self._proc.children(recursive=True):
                try:
                    key = (ch.pid, ch.create_time())
                    active_keys.add(key)
                    cached_ch = self._child_procs.get(key)
                    if cached_ch is None:
                        ch.cpu_percent(interval=None)
                        self._child_procs[key] = ch
                    else:
                        child_cpu += cached_ch.cpu_percent(interval=None)
                    child_rss_mb += ch.memory_info().rss / (1024.0 ** 2)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self._child_procs = {k: v for k, v in self._child_procs.items() if k in active_keys}
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        tree_cpu = proc_cpu + child_cpu
        tree_rss_mb = rss_mb + child_rss_mb
        per_core = psutil.cpu_percent(interval=None, percpu=True)
        max_core_cpu = float(max(per_core)) if per_core else float(sys_cpu)
        try:
            n_threads = int(self._proc.num_threads())
        except Exception:
            n_threads = 1
        uss_mb: float | None = None
        try:
            uss_val = getattr(self._proc.memory_full_info(), "uss", None)
            if uss_val is not None:
                uss_mb = float(uss_val) / (1024.0 ** 2)
        except Exception:
            uss_mb = None

        gpu_w, gpu_util, gpu_mem_mb, gpu_mutil, gpu_temp, gpu_sm_clk, gpu_mem_clk = self._poll_gpu()

        rapl_j = _read_rapl_joules(self._rapl_files)
        cpu_pkg_w: float | None = None
        if rapl_j is not None and last_rapl[0][1] is not None:
            dt = max(1e-6, now - last_rapl[0][0])
            dj = rapl_j - last_rapl[0][1]
            if dj >= 0.0:
                cpu_pkg_w = dj / dt
        last_rapl[0] = (now, rapl_j)

        ext_w = self.external_active_watts
        # Primary power hierarchy: external whole-machine meter > (RAPL + GPU) > RAPL > GPU > None
        if ext_w is not None:
            total_w: float | None = ext_w
        elif cpu_pkg_w is not None and gpu_w is not None:
            total_w = cpu_pkg_w + gpu_w
        elif cpu_pkg_w is not None:
            total_w = cpu_pkg_w
        elif gpu_w is not None:
            total_w = gpu_w
        else:
            total_w = None

        self.samples.append({
            "elapsed_sec": round(rel_t, 4),
            "sys_cpu_pct": round(float(sys_cpu), 2),
            "max_core_cpu_pct": round(max_core_cpu, 2),
            "proc_cpu_pct": round(float(proc_cpu), 2),
            "proc_threads": n_threads,
            "proc_rss_mb": round(float(rss_mb), 2),
            "proc_uss_mb": round(float(uss_mb), 2) if uss_mb is not None else "",
            "tree_cpu_pct": round(float(tree_cpu), 2),
            "tree_rss_mb": round(float(tree_rss_mb), 2),
            "gpu_util_pct": round(float(gpu_util), 2) if gpu_util is not None else "",
            "gpu_mem_util_pct": round(float(gpu_mutil), 2) if gpu_mutil is not None else "",
            "gpu_mem_mb": round(float(gpu_mem_mb), 2) if gpu_mem_mb is not None else "",
            "gpu_temp_c": round(float(gpu_temp), 1) if gpu_temp is not None else "",
            "gpu_sm_clock_mhz": round(float(gpu_sm_clk), 1) if gpu_sm_clk is not None else "",
            "gpu_mem_clock_mhz": round(float(gpu_mem_clk), 1) if gpu_mem_clk is not None else "",
            "cpu_pkg_power_w": round(float(cpu_pkg_w), 3) if cpu_pkg_w is not None else "",
            "gpu_power_w": round(float(gpu_w), 3) if gpu_w is not None else "",
            "external_wall_power_w": round(float(ext_w), 3) if ext_w is not None else "",
            "total_measured_power_w": round(float(total_w), 3) if total_w is not None else "",
        })

    def latest_sample(self) -> dict[str, Any] | None:
        """Return most recent telemetry sample snapshot if available."""
        return dict(self.samples[-1]) if self.samples else None

    def _loop(self) -> None:
        last_rapl: list[tuple[float, float | None]] = [(self._t0_wall, self._rapl_j0)]
        while not self._stop_evt.is_set():
            self._record_once(last_rapl)
            self._stop_evt.wait(self.poll_interval_sec)

    def start(self) -> "ResourceAndPowerMonitor":
        self.samples = []
        psutil.cpu_percent(interval=None)
        self._proc.cpu_percent(interval=None)
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(idx)
        ct = self._proc.cpu_times()
        children_u = getattr(ct, "children_user", 0.0) or 0.0
        children_s = getattr(ct, "children_system", 0.0) or 0.0
        self._cpu_t0 = float(ct.user + ct.system + children_u + children_s)
        self._t0_wall = time.perf_counter()
        self._rapl_j0 = _read_rapl_joules(self._rapl_files)
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="ResourcePowerMonitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._t1_wall = time.perf_counter()
        ct = self._proc.cpu_times()
        children_u = getattr(ct, "children_user", 0.0) or 0.0
        children_s = getattr(ct, "children_system", 0.0) or 0.0
        self._cpu_t1 = float(ct.user + ct.system + children_u + children_s)
        self._rapl_j1 = _read_rapl_joules(self._rapl_files)
        if not self.samples:
            self._record_once([(self._t0_wall, self._rapl_j0)])

    def __enter__(self) -> "ResourceAndPowerMonitor":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def summarize(self, n_predictions: int, n_trials_30s: float | None = None) -> dict[str, Any]:
        """Compute utilization, memory, and integrated energy/cost summary."""
        wall_sec = max(1e-6, self._t1_wall - self._t0_wall)
        cpu_sec = max(0.0, self._cpu_t1 - self._cpu_t0)

        sys_cpus = [float(s["sys_cpu_pct"]) for s in self.samples]
        proc_cpus = [float(s["proc_cpu_pct"]) for s in self.samples]
        rss_vals = [float(s["proc_rss_mb"]) for s in self.samples]
        tree_cpus = [float(s.get("tree_cpu_pct", s["proc_cpu_pct"])) for s in self.samples]
        tree_rss_vals = [float(s.get("tree_rss_mb", s["proc_rss_mb"])) for s in self.samples]
        gpu_utils = [float(s["gpu_util_pct"]) for s in self.samples if s["gpu_util_pct"] != ""]
        gpu_mems = [float(s["gpu_mem_mb"]) for s in self.samples if s["gpu_mem_mb"] != ""]

        torch_peak_vram_mb = (
            sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / (1024.0 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
        torch_peak_reserved_mb = (
            sum(torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())) / (1024.0 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
        uss_vals = [float(s["proc_uss_mb"]) for s in self.samples if s.get("proc_uss_mb", "") != ""]
        max_core_cpus = [float(s.get("max_core_cpu_pct", s["sys_cpu_pct"])) for s in self.samples]
        thread_vals = [int(s.get("proc_threads", 1)) for s in self.samples]
        gpu_mutils = [float(s["gpu_mem_util_pct"]) for s in self.samples if s.get("gpu_mem_util_pct", "") != ""]
        gpu_temps = [float(s["gpu_temp_c"]) for s in self.samples if s.get("gpu_temp_c", "") != ""]
        gpu_sm_clks = [float(s["gpu_sm_clock_mhz"]) for s in self.samples if s.get("gpu_sm_clock_mhz", "") != ""]
        gpu_mem_clks = [float(s["gpu_mem_clock_mhz"]) for s in self.samples if s.get("gpu_mem_clock_mhz", "") != ""]

        backends: list[str] = []
        if self.external_active_watts is not None:
            backends.append("external_wall_meter")
        if self._rapl_j0 is not None and self._rapl_j1 is not None and self._rapl_j1 >= self._rapl_j0:
            backends.append("rapl")
        if any(s["gpu_power_w"] != "" for s in self.samples):
            backends.append("nvml" if self._have_nvml else "nvidia_smi")
        if not backends:
            backends.append("unavailable")

        # Trapezoidal integration of total_measured_power_w (or exact RAPL delta when RAPL is sole source)
        ts = [float(s["elapsed_sec"]) for s in self.samples if s["total_measured_power_w"] != ""]
        ps = [float(s["total_measured_power_w"]) for s in self.samples if s["total_measured_power_w"] != ""]

        active_energy_j: float | None = None
        if self.external_active_watts is not None:
            active_energy_j = self.external_active_watts * wall_sec
        elif len(ts) >= 2:
            e_trap = float(np.trapezoid(ps, ts)) if hasattr(np, "trapezoid") else float(np.trapz(ps, ts))
            # Extrapolate across full wall_sec using mean power over sampled span
            p_mean_sampled = e_trap / max(1e-6, ts[-1] - ts[0])
            active_energy_j = p_mean_sampled * wall_sec
        elif "rapl" in backends and self._rapl_j0 is not None and self._rapl_j1 is not None:
            active_energy_j = float(self._rapl_j1 - self._rapl_j0)
        elif len(ps) == 1:
            active_energy_j = ps[0] * wall_sec

        if "external_wall_meter" in backends:
            power_scope = "whole_machine_wall"
        elif "rapl" in backends and any(b in backends for b in ("nvml", "nvidia_smi")):
            power_scope = "cpu_package_plus_gpu_device"
        elif "rapl" in backends:
            power_scope = "cpu_package_only"
        elif any(b in backends for b in ("nvml", "nvidia_smi")):
            power_scope = "gpu_device_only_NOT_whole_system"
        else:
            power_scope = "unavailable"
        avg_power_w = (active_energy_j / wall_sec) if active_energy_j is not None else None
        active_kwh = (active_energy_j / 3.6e6) if active_energy_j is not None else None

        inc_energy_j: float | None = None
        if active_energy_j is not None and self.idle_power_watts is not None:
            inc_energy_j = active_energy_j - self.idle_power_watts * wall_sec

        ref_e_j = inc_energy_j if inc_energy_j is not None else active_energy_j
        e_per_pred_j = (ref_e_j / n_predictions) if (ref_e_j is not None and n_predictions > 0) else None
        n_tr = n_trials_30s if (n_trials_30s and n_trials_30s > 0) else (n_predictions / 5.0 if n_predictions > 0 else 0.0)
        e_per_trial_j = (ref_e_j / n_tr) if (ref_e_j is not None and n_tr > 0) else None
        # At 1 prediction per 5s real-time cadence -> 720 predictions/hour, 17,280 predictions/day
        e_per_hour_kwh = ((e_per_pred_j * 720.0) / 3.6e6) if e_per_pred_j is not None else None
        e_per_day_kwh = (e_per_hour_kwh * 24.0) if e_per_hour_kwh is not None else None

        cost_run_inr = (
            active_kwh * self.electricity_rate_inr_per_kwh
            if (active_kwh is not None and self.electricity_rate_inr_per_kwh is not None)
            else None
        )
        cost_day_inr = (
            e_per_day_kwh * self.electricity_rate_inr_per_kwh
            if (e_per_day_kwh is not None and self.electricity_rate_inr_per_kwh is not None)
            else None
        )

        return {
            "wall_time_sec": round(wall_sec, 4),
            "process_cpu_time_sec": round(cpu_sec, 4),
            "n_telemetry_samples": len(self.samples),
            "sys_cpu_pct_avg": round(float(np.mean(sys_cpus)), 2) if sys_cpus else 0.0,
            "sys_cpu_pct_peak": round(float(np.max(sys_cpus)), 2) if sys_cpus else 0.0,
            "proc_cpu_pct_avg": round(float(np.mean(proc_cpus)), 2) if proc_cpus else 0.0,
            "proc_cpu_pct_peak": round(float(np.max(proc_cpus)), 2) if proc_cpus else 0.0,
            "proc_ram_mb_avg": round(float(np.mean(rss_vals)), 2) if rss_vals else 0.0,
            "proc_ram_mb_peak": round(float(np.max(rss_vals)), 2) if rss_vals else 0.0,
            "tree_cpu_pct_avg": round(float(np.mean(tree_cpus)), 2) if tree_cpus else 0.0,
            "tree_cpu_pct_peak": round(float(np.max(tree_cpus)), 2) if tree_cpus else 0.0,
            "tree_ram_mb_avg": round(float(np.mean(tree_rss_vals)), 2) if tree_rss_vals else 0.0,
            "tree_ram_mb_peak": round(float(np.max(tree_rss_vals)), 2) if tree_rss_vals else 0.0,
            "gpu_util_pct_avg": round(float(np.mean(gpu_utils)), 2) if gpu_utils else None,
            "gpu_util_pct_peak": round(float(np.max(gpu_utils)), 2) if gpu_utils else None,
            "gpu_mem_mb_avg": round(float(np.mean(gpu_mems)), 2) if gpu_mems else None,
            "gpu_mem_mb_peak": round(float(np.max(gpu_mems)), 2) if gpu_mems else None,
            "gpu_mem_util_pct_avg": round(float(np.mean(gpu_mutils)), 2) if gpu_mutils else None,
            "gpu_mem_util_pct_peak": round(float(np.max(gpu_mutils)), 2) if gpu_mutils else None,
            "gpu_temp_c_peak": round(float(np.max(gpu_temps)), 1) if gpu_temps else None,
            "gpu_sm_clock_mhz_avg": round(float(np.mean(gpu_sm_clks)), 1) if gpu_sm_clks else None,
            "gpu_mem_clock_mhz_avg": round(float(np.mean(gpu_mem_clks)), 1) if gpu_mem_clks else None,
            "max_core_cpu_pct_peak": round(float(np.max(max_core_cpus)), 2) if max_core_cpus else 0.0,
            "proc_threads_peak": int(max(thread_vals)) if thread_vals else 1,
            "proc_uss_mb_avg": round(float(np.mean(uss_vals)), 2) if uss_vals else None,
            "proc_uss_mb_peak": round(float(np.max(uss_vals)), 2) if uss_vals else None,
            "torch_cuda_peak_allocated_mb": round(float(torch_peak_vram_mb), 2),
            "torch_cuda_peak_reserved_mb": round(float(torch_peak_reserved_mb), 2),
            "power_backends_used": backends,
            "power_scope": power_scope,
            "idle_power_watts": self.idle_power_watts,
            "avg_measured_power_watts": round(avg_power_w, 4) if avg_power_w is not None else None,
            "total_active_energy_joules": round(active_energy_j, 4) if active_energy_j is not None else None,
            "total_active_energy_kwh": active_kwh,
            "incremental_energy_joules": round(inc_energy_j, 4) if inc_energy_j is not None else None,
            "energy_basis_for_per_prediction": "incremental" if inc_energy_j is not None else (
                "total_active" if active_energy_j is not None else "unavailable"
            ),
            "energy_per_prediction_joules": round(e_per_pred_j, 6) if e_per_pred_j is not None else None,
            "energy_per_30s_trial_joules": round(e_per_trial_j, 6) if e_per_trial_j is not None else None,
            "projected_realtime_kwh_per_hour": e_per_hour_kwh,
            "projected_realtime_kwh_per_day": e_per_day_kwh,
            "electricity_rate_inr_per_kwh": self.electricity_rate_inr_per_kwh,
            "measured_run_cost_inr": cost_run_inr,
            "projected_realtime_cost_inr_per_day": cost_day_inr,
        }
