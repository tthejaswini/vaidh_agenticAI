"""VAIDH Agentic AI shared core package."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = Path(
    os.environ.get("VAIDH_DATA_DIR", str(PROJECT_ROOT / "VAIDH_Agentic_AI_Data_230"))
)
