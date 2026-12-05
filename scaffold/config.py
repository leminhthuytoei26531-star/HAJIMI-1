"""Load local MiniArm settings from the environment and the root .env file.

Copy .env.example to .env to choose the arm and camera serial ports and
enable or disable simulated motion.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_env()

OPERATOR_NAME = os.environ.get("OPERATOR_NAME", "").strip()
GROUP = os.environ.get("GROUP", "group1").strip()
ARM_PORT = os.environ.get("ARM_PORT", "").strip()
ARM_SIM = os.environ.get("ARM_SIM", "1") == "1"


def operator_slug() -> str:
    """Return a filename-friendly version of the configured name."""
    return re.sub(r"[^a-z0-9]+", "_", OPERATOR_NAME.lower()).strip("_") or "noname"


def group_slug() -> str:
    return re.sub(r"[^a-z0-9]+", "_", GROUP.lower()).strip("_") or "group"
