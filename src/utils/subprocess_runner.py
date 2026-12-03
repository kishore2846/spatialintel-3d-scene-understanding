"""Cross-platform subprocess execution and Nerfstudio runtime patch builders."""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Dict, List, Optional

from .logger import get_logger

logger = get_logger("utils.subprocess_runner")


def find_executable(name: str) -> str:
    """Locate an executable on PATH or raise FileNotFoundError."""
    resolved = shutil.which(name)
    if resolved is None:
        raise FileNotFoundError(
            f"Required executable '{name}' not found on PATH."
        )
    return resolved


def run_cmd(
    cmd: List[str],
    desc: str,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
) -> None:
    """Execute a subprocess command without shell=True and stream output."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    logger.info(f"[{desc}] Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, env=merged_env, cwd=cwd, check=True)
    except subprocess.CalledProcessError as exc:
        logger.error(f"[{desc}] Command failed with exit code {exc.returncode}")
        raise SystemExit(exc.returncode) from exc


def build_nerf_runner(entrypoint_import: str, include_mediapy: bool = False) -> str:
    """
    Build a Python -c bootstrap snippet for Nerfstudio CLI entrypoints.

    Preserves runtime compatibility patches for:
      - PyTorch 2.4+ ``weights_only=True`` default during checkpoint loading.
      - Windows ``cp1252`` stdout encoding issues with Rich/Nerfstudio progress bars.
      - Optional Windows ``mediapy`` ``WinError 87`` empty-environment Popen bug
        and dynamic ``ffmpeg`` discovery via ``shutil.which``.
    """
    lines = [
        "import os, sys, warnings, torch",
        "os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '0'",
        "if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')",
        "warnings.filterwarnings('ignore', category=FutureWarning)",
        "_old_load = torch.load",
        "torch.load = lambda *a, **k: _old_load(*a, **{**k, 'weights_only': False})",
    ]
    if include_mediapy:
        lines.extend(
            [
                "import shutil, subprocess",
                "_old_popen = subprocess.Popen",
                "subprocess.Popen = lambda *a, **k: _old_popen(*a, **{**k, 'env': None} if k.get('env') == {} else k)",
                "import mediapy",
                "_ffmpeg = shutil.which('ffmpeg')",
                "if _ffmpeg: mediapy.set_ffmpeg(_ffmpeg)",
            ]
        )
    lines.extend(
        [
            entrypoint_import,
            "sys.argv=sys.argv[1:]; entrypoint()",
        ]
    )
    return "; ".join(lines)
