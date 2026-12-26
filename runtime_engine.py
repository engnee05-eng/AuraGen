"""Hardware-Aware AI Inference Engine for AuraGen / AuraResolve.

Detects CPU cores, total/free RAM, CUDA/NVIDIA GPU presence, and optional
remote GPU-hosted Ollama configuration (with explicit consent gate).
Automatically selects the safest, most cost-effective execution mode:
  - local_lightweight : qwen2.5:0.5b (2-core / CPU-only / low-RAM default)
  - local_quality     : qwen2.5:1.5b (complex problems when RAM & budget allow)
  - remote_gpu        : optional REMOTE_OLLAMA_URL (ONLY when configured + consented)
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Literal, Optional

ExecutionMode = Literal["local_lightweight", "local_quality", "remote_gpu"]


@dataclass(frozen=True)
class HardwareProfile:
    cpu_logical: int
    total_ram_gb: float
    free_ram_gb: float
    has_nvidia_gpu: bool
    gpu_name: Optional[str]
    remote_configured: bool
    remote_consented: bool

    def to_dict(self) -> dict:
        return {
            "cpu_logical": self.cpu_logical,
            "total_ram_gb": round(self.total_ram_gb, 2),
            "free_ram_gb": round(self.free_ram_gb, 2),
            "has_nvidia_gpu": self.has_nvidia_gpu,
            "gpu_name": self.gpu_name,
            "remote_configured": self.remote_configured,
            "remote_consented": self.remote_consented,
        }


def _get_ram_gb() -> tuple[float, float]:
    """Return (total_gb, free_gb) without external dependencies."""
    if os.name == "nt":
        try:
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = _MEMSTAT()
            stat.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024.0 ** 3
                return stat.ullTotalPhys / gb, stat.ullAvailPhys / gb
        except Exception:
            pass
    try:
        meminfo = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = float(parts[1]) / (1024.0 ** 2)
        return meminfo.get("MemTotal", 8.0), meminfo.get("MemAvailable", 4.0)
    except Exception:
        return 8.0, 4.0


def _detect_nvidia_gpu() -> tuple[bool, Optional[str]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False, None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            timeout=3,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return True, out.splitlines()[0].strip()
    except Exception:
        pass
    return False, None


def _is_secure_remote_url(url: str) -> bool:
    """Require HTTPS for non-localhost remote GPU endpoints to protect data in transit."""
    lower = (url or "").strip().lower()
    if lower.startswith("https://"):
        return True
    if lower.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
        return True
    return False


def get_remote_auth_headers() -> dict[str, str]:
    """Build optional Bearer auth header for remote GPU-hosted Ollama servers."""
    api_key = os.getenv("REMOTE_OLLAMA_API_KEY", "").strip()
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def detect_hardware(
    remote_url: Optional[str] = None,
    remote_consent: bool = False,
) -> HardwareProfile:
    total_gb, free_gb = _get_ram_gb()
    has_gpu, gpu_name = _detect_nvidia_gpu()
    clean_remote = (remote_url or os.getenv("REMOTE_OLLAMA_URL", "")).strip()
    consented = bool(remote_consent or os.getenv("REMOTE_INFERENCE_CONSENT", "false").lower() in ("1", "true", "yes"))
    return HardwareProfile(
        cpu_logical=max(1, os.cpu_count() or 1),
        total_ram_gb=total_gb,
        free_ram_gb=free_gb,
        has_nvidia_gpu=has_gpu,
        gpu_name=gpu_name,
        remote_configured=bool(clean_remote and _is_secure_remote_url(clean_remote)),
        remote_consented=consented,
    )


@dataclass(frozen=True)
class ExecutionPlan:
    mode: ExecutionMode
    model: str
    fallback_model: str
    base_url: str
    num_ctx: int
    num_predict: int
    num_thread: int
    timeout_s: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "model": self.model,
            "fallback_model": self.fallback_model,
            "base_url": self.base_url,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "num_thread": self.num_thread,
            "timeout_s": self.timeout_s,
            "reason": self.reason,
        }


def select_execution_plan(
    hw: HardwareProfile,
    local_ollama_url: str = "http://127.0.0.1:11434",
    remote_ollama_url: Optional[str] = None,
    complexity: float = 0.5,
    confidence: float = 0.8,
    latency_budget_s: float = 30.0,
    forced_mode: Optional[ExecutionMode] = None,
) -> ExecutionPlan:
    """Choose the best execution mode honoring hardware limits, consent, and complexity."""
    r_url = (remote_ollama_url or os.getenv("REMOTE_OLLAMA_URL", "")).strip()
    threads = max(1, min(4, hw.cpu_logical))

    def _remote_plan(reason: str) -> ExecutionPlan:
        return ExecutionPlan(
            mode="remote_gpu",
            model=os.getenv("REMOTE_OLLAMA_MODEL", "qwen2.5:3b").strip() or "qwen2.5:3b",
            fallback_model="qwen2.5:1.5b",
            base_url=r_url.rstrip("/"),
            num_ctx=1024,
            num_predict=180,
            num_thread=threads,
            timeout_s=min(25.0, max(8.0, latency_budget_s)),
            reason=reason,
        )

    def _quality_plan(reason: str) -> ExecutionPlan:
        return ExecutionPlan(
            mode="local_quality",
            model="qwen2.5:1.5b",
            fallback_model="qwen2.5:0.5b",
            base_url=local_ollama_url.rstrip("/"),
            num_ctx=768 if hw.has_nvidia_gpu else 512,
            num_predict=140,
            num_thread=threads,
            timeout_s=45.0 if not hw.has_nvidia_gpu else 20.0,
            reason=reason,
        )

    def _light_plan(reason: str) -> ExecutionPlan:
        return ExecutionPlan(
            mode="local_lightweight",
            model="qwen2.5:0.5b",
            fallback_model="qwen2.5:1.5b",
            base_url=local_ollama_url.rstrip("/"),
            num_ctx=512,
            num_predict=115,
            num_thread=threads,
            timeout_s=35.0,
            reason=reason,
        )

    if forced_mode == "remote_gpu" and hw.remote_configured and hw.remote_consented and r_url:
        return _remote_plan("Explicit remote_gpu mode with user consent.")
    if forced_mode == "local_quality":
        return _quality_plan("Explicit local_quality mode.")
    if forced_mode == "local_lightweight":
        return _light_plan("Explicit local_lightweight mode.")

    # Automatic hardware-aware routing
    if hw.remote_configured and hw.remote_consented and r_url and (complexity >= 0.65 or confidence < 0.65):
        return _remote_plan("Consented remote GPU selected for complex/low-confidence diagnosis.")
    if hw.has_nvidia_gpu and hw.free_ram_gb >= 2.5:
        return _quality_plan("Local NVIDIA GPU detected with ample free RAM.")
    if complexity >= 0.78 and confidence < 0.62 and hw.free_ram_gb >= 3.2 and latency_budget_s >= 30.0:
        return _quality_plan("Complex low-confidence case escalated to qwen2.5:1.5b (RAM & budget permit).")
    return _light_plan("CPU-only/resource-constrained default: qwen2.5:0.5b for fastest Phase 2 turnaround.")
