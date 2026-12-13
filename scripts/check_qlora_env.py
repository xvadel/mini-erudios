"""Verify QLoRA training environment readiness without modifying dependencies (M10.3)."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from typing import Any

REQUIRED_PACKAGES = [
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "bitsandbytes",
    "datasets",
]


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_smi_gpu() -> tuple[str | None, int | None]:
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None, None
        first = out.splitlines()[0].split(",")
        name = first[0].strip()
        vram_mib = int(float(first[1].strip()))
        return name, vram_mib
    except Exception:
        return None, None


def check_environment() -> dict[str, Any]:
    """Collect Python, PyTorch/CUDA, GPU VRAM, and QLoRA package versions."""
    packages = {pkg: _pkg_version(pkg) for pkg in REQUIRED_PACKAGES}
    torch_version = packages["torch"]
    cuda_available = False
    gpu_name: str | None = None
    total_vram_mib: int | None = None

    if torch_version is not None:
        try:
            import torch  # type: ignore[import-not-found]

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                total_vram_mib = int(props.total_memory // (1024 * 1024))
        except Exception:
            cuda_available = False

    if gpu_name is None:
        gpu_name, total_vram_mib = _nvidia_smi_gpu()

    missing = [pkg for pkg, ver in packages.items() if ver is None]
    ready = (not missing) and cuda_available and (total_vram_mib or 0) >= 5500
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "total_vram_mib": total_vram_mib,
        "packages": packages,
        "missing_packages": missing,
        "ready_for_qlora_smoke_test": ready,
    }


def main() -> None:
    print(json.dumps(check_environment(), indent=2))


if __name__ == "__main__":
    main()
