"""Geometric StageBudget preflight & macOS VM-pressure memory guard for MAGI-2."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
import re
import subprocess
import threading
from typing import Any, Callable

from .config import TokenLayout

GIB = 1024**3
EXTRAPOLATION_EXTRA_MARGIN_GIB = 6.0
DEFAULT_OS_SAFETY_MARGIN_GIB = 12.0
DEFAULT_MIN_AVAILABLE_GIB = 12.0

# Measured MAGI-2 Preview component footprints (Apple M5 Max 128 GB, MLX 0.32.5)
MAGI2_STAGE_WEIGHT_GIB: dict[str, float] = {
    "qwen35_27b_ssd_window": 1.80,   # Streaming BF16 per-layer window (5.88 GiB peak total)
    "qwen35_27b_mlx_4bit": 15.00,    # Resident MLX 4-bit Qwen3.5-27B
    "preview_dit_nvfp4": 66.896,     # 9.942 GiB non-expert BF16/F32 + 56.954 GiB NVFP4 routed experts
    "preview_dit_gs64": 63.33,       # Affine 4-bit gs=64 estimate
    "preview_dit_gs128": 60.167,     # Stage B v2 measured affine 4-bit gs=128
    "turbo_vae": 1.9 / 1.073741824,  # 1.9 GB (~1.770 GiB)
    "wan22_vae": 4.85,               # Full Wan2.2 VAE
    "audio_vae": 4.9 / 1.073741824,  # 4.9 GB (~4.563 GiB)
}


class MemoryGuardError(RuntimeError):
    """Raised when macOS VM pressure is elevated or free memory falls below safety floor."""


@dataclass(frozen=True)
class StageBudget:
    """Single lifecycle stage memory budget."""

    stage: str
    process_group: str
    weights_gib: float
    workspace_gib: float
    overhead_gib: float
    gpu_peak_gib: float
    system_peak_gib: float
    active: bool = True
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "process_group": self.process_group,
            "weights_gib": round(self.weights_gib, 3),
            "workspace_gib": round(self.workspace_gib, 3),
            "overhead_gib": round(self.overhead_gib, 3),
            "gpu_peak_gib": round(self.gpu_peak_gib, 3),
            "system_peak_gib": round(self.system_peak_gib, 3),
            "active": self.active,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class Magi2GeometrySummary:
    """Token geometry summary for a MAGI-2 Preview run."""

    width: int
    height: int
    num_frames_lat: int
    lat_h: int
    lat_w: int
    dit_video_tokens: int
    dit_audio_tokens: int
    dit_text_tokens: int
    ref_tokens: int
    dit_seq_tokens: int
    final_pixels: int


@dataclass(frozen=True)
class Magi2MemoryEstimate:
    """Staged lifecycle peak estimate (max across sequentially unloaded stages)."""

    route: str
    dit_quant: str
    geometry: Magi2GeometrySummary
    stages: list[StageBudget]
    gpu_peak_gib: float
    system_peak_gib: float
    os_safety_margin_gib: float
    required_available_gib: float
    calibration_status: str  # "calibrated" | "extrapolated"
    extrapolation_reasons: list[str] = field(default_factory=list)
    peak_stage: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "dit_quant": self.dit_quant,
            "geometry": asdict(self.geometry),
            "stages": [s.as_dict() for s in self.stages],
            "peak_stage": self.peak_stage,
            "gpu_peak_gib": round(self.gpu_peak_gib, 2),
            "system_peak_gib": round(self.system_peak_gib, 2),
            "os_safety_margin_gib": round(self.os_safety_margin_gib, 2),
            "required_available_gib": round(self.required_available_gib, 2),
            "calibration_status": self.calibration_status,
            "extrapolation_reasons": list(self.extrapolation_reasons),
        }


def compute_magi2_geometry(
    *,
    width: int = 896,
    height: int = 512,
    num_frames_lat: int = 32,
    num_audio_tokens: int = 250,
    num_text_tokens: int = 456,
    ref_tokens: int = 0,
    layout: TokenLayout | None = None,
) -> Magi2GeometrySummary:
    """Compute MAGI-2 Preview DiT sequence geometry from dimensions or TokenLayout."""
    if layout is not None:
        width = layout.width
        height = layout.height
        num_frames_lat = layout.num_frames_lat
        lat_h = layout.lat_h
        lat_w = layout.lat_w
        num_audio_tokens = layout.num_audio_tokens
    else:
        lat_h = max(1, int(height) // 16)
        lat_w = max(1, int(width) // 16)

    n_vid = int(num_frames_lat) * int(lat_h) * int(lat_w)
    seq_tokens = n_vid + int(num_audio_tokens) + int(num_text_tokens) + int(ref_tokens)
    return Magi2GeometrySummary(
        width=int(width),
        height=int(height),
        num_frames_lat=int(num_frames_lat),
        lat_h=int(lat_h),
        lat_w=int(lat_w),
        dit_video_tokens=n_vid,
        dit_audio_tokens=int(num_audio_tokens),
        dit_text_tokens=int(num_text_tokens),
        ref_tokens=int(ref_tokens),
        dit_seq_tokens=seq_tokens,
        final_pixels=int(width) * int(height),
    )


def dit_workspace_gib(
    seq_tokens: int,
    *,
    sparse_attn: bool = True,
    chunk_mlp: bool = True,
    mlp_rows: int = 8192,
    ref_tokens: int = 0,
    num_frames_lat: int = 32,
) -> float:
    """DiT activation workspace estimate for MAGI-2 Preview."""
    base_state_gib = seq_tokens * 32_768 / GIB
    eff_rows = min(seq_tokens, mlp_rows) if chunk_mlp else seq_tokens
    mlp_gib = eff_rows * 98_304 / GIB
    if sparse_attn:
        attn_gib = seq_tokens * 42_000 / GIB
    else:
        attn_gib = (seq_tokens * 120_000) / GIB + 0.00028 * ((seq_tokens / 1000.0) ** 2)
    approx_frames = max(5, (int(num_frames_lat) - 1) * 8 + 1)
    temporal_gib = 0.004 * max(0, approx_frames - 22)
    ws = 0.65 + base_state_gib + mlp_gib + attn_gib + temporal_gib
    if ref_tokens > 4500:
        ws += (ref_tokens - 4500) * 165_000 / GIB
    return ws


def check_extrapolation(
    geom: Magi2GeometrySummary,
    *,
    ref_count: int = 0,
) -> list[str]:
    """Identify dimensions or durations beyond empirically calibrated 540p (896x512, 32 lat) baseline."""
    reasons: list[str] = []
    if geom.final_pixels > 896 * 512:
        reasons.append(
            f"Resolution {geom.width}x{geom.height} exceeds calibrated 540p (896x512) Preview baseline"
        )
    if geom.num_frames_lat > 32:
        reasons.append(
            f"Latent frames {geom.num_frames_lat} exceeds calibrated 10s (32 lat frames) baseline"
        )
    if ref_count > 5:
        reasons.append(f"Reference image count {ref_count} exceeds calibrated <=5 baseline")
    return reasons


def estimate_magi2_memory(
    *,
    layout: TokenLayout | None = None,
    width: int = 896,
    height: int = 512,
    num_frames_lat: int = 32,
    num_audio_tokens: int = 250,
    num_text_tokens: int = 456,
    ref_tokens: int = 0,
    ref_count: int = 0,
    dit_quant: str = "nvfp4",
    sparse_attn: bool = True,
    chunk_mlp: bool = True,
    mlp_rows: int = 8192,
    text_encoder_mode: str = "ssd_bf16",
    use_turbo_vae: bool = True,
    stage: str | None = None,
    route: str = "t2va",
) -> Magi2MemoryEstimate:
    """Compute staged lifecycle peak memory across Qwen3.5-27B -> Preview DiT -> TurboVAE + Audio VAE.

    Stages are sequentially unloaded; peak memory equals ``max`` over active stages,
    never the sum across unloaded stages.
    """
    geom = compute_magi2_geometry(
        width=width,
        height=height,
        num_frames_lat=num_frames_lat,
        num_audio_tokens=num_audio_tokens,
        num_text_tokens=num_text_tokens,
        ref_tokens=ref_tokens,
        layout=layout,
    )

    quant_key = dit_quant.lower().strip()
    if quant_key in ("nvfp4", "nvfp4_gs16"):
        dit_weights_gib = MAGI2_STAGE_WEIGHT_GIB["preview_dit_nvfp4"]  # 66.896 GiB
    elif quant_key in ("gs128", "affine4_gs128"):
        dit_weights_gib = MAGI2_STAGE_WEIGHT_GIB["preview_dit_gs128"]  # 60.167 GiB
    elif quant_key in ("gs64", "affine4_gs64"):
        dit_weights_gib = MAGI2_STAGE_WEIGHT_GIB["preview_dit_gs64"]   # 63.330 GiB
    else:
        raise ValueError(f"Unsupported dit_quant={dit_quant!r}")

    stages: list[StageBudget] = []

    # Stage 1: Qwen3.5-27B Text Encoder (sequentially unloaded before DiT load)
    if stage in (None, "text_encode"):
        if text_encoder_mode == "mlx_4bit":
            te_w = MAGI2_STAGE_WEIGHT_GIB["qwen35_27b_mlx_4bit"]
            te_ws = 1.50
            te_gpu = te_w + te_ws
            te_oh = 3.50
            te_note = "Qwen3.5-27B MLX 4-bit resident -> unloaded before DiT"
        else:
            te_w = MAGI2_STAGE_WEIGHT_GIB["qwen35_27b_ssd_window"]
            te_ws = 5.88 - te_w  # Matches measured 5.88 GiB SSD streaming peak
            te_gpu = 5.88
            te_oh = 3.00
            te_note = "Qwen3.5-27B SSD layer-streaming BF16 (5.88 GiB measured) -> unloaded before DiT"
        stages.append(
            StageBudget(
                stage="qwen35_text_encode",
                process_group="text_encoder",
                weights_gib=te_w,
                workspace_gib=te_ws,
                overhead_gib=te_oh,
                gpu_peak_gib=te_gpu,
                system_peak_gib=te_gpu + te_oh,
                notes=te_note,
            )
        )

    # Stage 2: MAGI-2 Preview DiT (40 layers resident, 60.2-67 GiB + activation workspace)
    if stage in (None, "dit", "sample"):
        ws = dit_workspace_gib(
            geom.dit_seq_tokens,
            sparse_attn=sparse_attn,
            chunk_mlp=chunk_mlp,
            mlp_rows=mlp_rows,
            ref_tokens=geom.ref_dit_tokens if hasattr(geom, "ref_dit_tokens") else ref_tokens,
            num_frames_lat=geom.num_frames_lat,
        )
        dit_gpu = dit_weights_gib + ws
        dit_oh = 4.50
        stages.append(
            StageBudget(
                stage="preview_dit",
                process_group="dit_40l",
                weights_gib=dit_weights_gib,
                workspace_gib=ws,
                overhead_gib=dit_oh,
                gpu_peak_gib=dit_gpu,
                system_peak_gib=dit_gpu + dit_oh,
                notes=f"40L Preview DiT ({dit_quant}, sparse_attn={sparse_attn}, S={geom.dit_seq_tokens})",
            )
        )

    # Stage 3: TurboVAE (1.9 GB) + Stable Audio Open VAE (4.9 GB) after DiT unload
    if stage in (None, "vae", "decode"):
        v_vae_w = MAGI2_STAGE_WEIGHT_GIB["turbo_vae"] if use_turbo_vae else MAGI2_STAGE_WEIGHT_GIB["wan22_vae"]
        a_vae_w = MAGI2_STAGE_WEIGHT_GIB["audio_vae"]
        vae_weights = v_vae_w + a_vae_w
        vae_ws = 1.50 + 1.20 * (geom.final_pixels / float(896 * 512))
        vae_gpu = vae_weights + vae_ws
        vae_oh = 2.50
        stages.append(
            StageBudget(
                stage="vae_decode",
                process_group="vae_decoders",
                weights_gib=vae_weights,
                workspace_gib=vae_ws,
                overhead_gib=vae_oh,
                gpu_peak_gib=vae_gpu,
                system_peak_gib=vae_gpu + vae_oh,
                notes=f"{'TurboVAE' if use_turbo_vae else 'Wan2.2_VAE'} + Stable Audio Open VAE",
            )
        )

    active = [s for s in stages if s.active]
    if not active:
        raise ValueError(f"No active lifecycle stages computed for stage={stage!r}")

    peak_gpu_stage = max(active, key=lambda s: s.gpu_peak_gib)
    peak_sys_stage = max(active, key=lambda s: s.system_peak_gib)

    extrap_reasons = check_extrapolation(geom, ref_count=ref_count)
    margin = DEFAULT_OS_SAFETY_MARGIN_GIB + (EXTRAPOLATION_EXTRA_MARGIN_GIB if extrap_reasons else 0.0)
    cal_status = "extrapolated" if extrap_reasons else "calibrated"

    return Magi2MemoryEstimate(
        route=route,
        dit_quant=dit_quant,
        geometry=geom,
        stages=stages,
        gpu_peak_gib=peak_gpu_stage.gpu_peak_gib,
        system_peak_gib=peak_sys_stage.system_peak_gib,
        os_safety_margin_gib=margin,
        required_available_gib=peak_sys_stage.system_peak_gib + margin,
        calibration_status=cal_status,
        extrapolation_reasons=extrap_reasons,
        peak_stage=peak_sys_stage.stage,
    )


def _read_sysctl_int(key: str, default: int = -1) -> int:
    for cmd in ("/usr/sbin/sysctl", "sysctl"):
        try:
            out = subprocess.check_output([cmd, "-n", key], text=True, timeout=2.0)
            return int(out.strip())
        except OSError:
            continue
        except Exception:
            return default
    return default


def read_vm_pressure() -> int:
    """Read kern.memorystatus_vm_pressure_level (1=normal, 2=warn, 4=critical)."""
    val = _read_sysctl_int("kern.memorystatus_vm_pressure_level", default=1)
    return 1 if val < 0 else val


def read_iogpu_wired_limit_mb() -> int:
    """Read iogpu.wired_limit_mb sysctl."""
    return _read_sysctl_int("iogpu.wired_limit_mb", default=-1)


def read_hw_mem_gib() -> float:
    """Read total unified memory (hw.memsize) in GiB."""
    b = _read_sysctl_int("hw.memsize", default=0)
    return float(b) / GIB if b > 0 else -1.0


def read_available_gib() -> float:
    """Read available unified memory (free + inactive + purgeable + speculative) in GiB."""
    try:
        vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=2.0)
        m_ps = re.search(r"page size of (\d+) bytes", vm)
        ps = int(m_ps.group(1)) if m_ps else 16384
        vals = {k: int(v) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.", vm, re.M)}
        pages = (
            vals.get("Pages free", 0)
            + vals.get("Pages inactive", 0)
            + vals.get("Pages purgeable", 0)
            + vals.get("Pages speculative", 0)
        )
        return pages * ps / GIB
    except Exception:
        return -1.0


def sample_memory() -> tuple[int, float]:
    """Return (kern.memorystatus_vm_pressure_level, available_gib)."""
    return read_vm_pressure(), read_available_gib()


def preflight_check(
    *,
    required_gib: float | None = None,
    estimate: Magi2MemoryEstimate | None = None,
    label: str = "MAGI-2 Preview",
    skip_env: str = "MAGI2_SKIP_PRESSURE_CHECK",
    probe: Callable[[], tuple[int, float]] | None = None,
) -> dict[str, Any]:
    """Verify macOS pressure == 1 and available unified memory >= required_gib."""
    req = float(required_gib) if required_gib is not None else (
        float(estimate.required_available_gib) if estimate is not None else DEFAULT_MIN_AVAILABLE_GIB
    )
    if probe is None and os.environ.get(skip_env) == "1":
        return {
            "skipped": True,
            "pressure": 1,
            "available_gib": -1.0,
            "required_gib": round(req, 2),
            "label": label,
        }

    pressure, available_gib = (probe or sample_memory)()
    if int(pressure) != 1:
        raise MemoryGuardError(
            f"macOS VM pressure elevated (level={pressure}) before starting {label}."
        )
    if available_gib >= 0.0 and available_gib < req:
        raise MemoryGuardError(
            f"Available unified memory {available_gib:.2f} GiB is below {label} threshold {req:.2f} GiB."
        )
    return {
        "skipped": False,
        "pressure": int(pressure),
        "available_gib": round(float(available_gib), 2),
        "required_gib": round(req, 2),
        "label": label,
    }


class RuntimeMemoryWatchdog:
    """Background macOS VM-pressure & free-memory watchdog."""

    def __init__(
        self,
        *,
        on_trip: Callable[[str], None],
        label: str = "magi2",
        min_available_gib: float = DEFAULT_MIN_AVAILABLE_GIB,
        interval_s: float = 0.5,
        consecutive_limit: int = 2,
        probe: Callable[[], tuple[int, float]] | None = None,
    ) -> None:
        self.on_trip = on_trip
        self.label = label
        self.min_available_gib = float(min_available_gib)
        self.interval_s = max(0.02, float(interval_s))
        self.consecutive_limit = max(1, int(consecutive_limit))
        self.probe = probe
        self.tripped = False
        self.trip_reason = ""
        self.min_available_gib_seen: float | None = None
        self.max_pressure_seen: int = 1
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "RuntimeMemoryWatchdog":
        if self.probe is None and os.environ.get("MAGI2_SKIP_RUNTIME_WATCHDOG") == "1":
            return self
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name=f"magi2-mem-wd-{self.label}"
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "RuntimeMemoryWatchdog":
        return self.start()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()

    def _run(self) -> None:
        sampler = self.probe or sample_memory
        strikes = 0
        while not self._stop.wait(self.interval_s):
            try:
                pressure, available_gib = sampler()
            except Exception:
                continue
            self.max_pressure_seen = max(self.max_pressure_seen, int(pressure))
            if available_gib >= 0.0:
                self.min_available_gib_seen = (
                    available_gib
                    if self.min_available_gib_seen is None
                    else min(self.min_available_gib_seen, available_gib)
                )
            breached = int(pressure) != 1 or (0.0 <= float(available_gib) < self.min_available_gib)
            if not breached:
                strikes = 0
                continue
            strikes += 1
            if strikes >= self.consecutive_limit:
                self.tripped = True
                self.trip_reason = (
                    f"{self.label} runtime memory watchdog tripped "
                    f"(pressure={int(pressure)}, available={float(available_gib):.2f} GiB < "
                    f"min={self.min_available_gib:.2f} GiB)."
                )
                try:
                    self.on_trip(self.trip_reason)
                except Exception:
                    pass
                return
