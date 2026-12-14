"""Marine_Visdock: 基于 MuJoCo 的波浪扰动下无人船特权强化学习自主靠泊控制."""

from pathlib import Path

__version__ = "0.1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT_ROOT / "assets"
CONFIGS_DIR = PROJECT_ROOT / "configs"
RUNS_DIR = PROJECT_ROOT / "runs"
PAPER_DIR = PROJECT_ROOT / "paper"

__all__ = [
    "__version__",
    "PROJECT_ROOT",
    "ASSETS_DIR",
    "CONFIGS_DIR",
    "RUNS_DIR",
    "PAPER_DIR",
]
