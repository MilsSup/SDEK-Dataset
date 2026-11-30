"""Project entry point for the existing v11 safe generator."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    runpy.run_path(str(ROOT / "work" / "evaluation_v11" / "generate_safe.py"), run_name="__main__")
