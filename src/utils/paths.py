"""
src/utils/paths.py
------------------
Centralised path resolution for the OpenADMET project.
Import this module at the top of every notebook or script:

    from src.utils.paths import ROOT, DATA_DIR, MODEL_DIR, PRED_DIR
"""
from pathlib import Path


def _find_project_root(marker: str = "README.md") -> Path:
    """Walk up from the caller's location until the project root marker is found."""
    current = Path(__file__).resolve().parent
    for parent in [current, *current.parents]:
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(
        f"Could not find project root (looked for '{marker}' starting from {current})"
    )


ROOT: Path = _find_project_root()

DATA_DIR: Path  = ROOT / "data" / "raw"
PRED_DIR: Path  = ROOT / "data" / "predictions"
MODEL_DIR: Path = ROOT / "models"
NB_DIR: Path    = ROOT / "notebooks"


if __name__ == "__main__":
    print(f"ROOT      : {ROOT}")
    print(f"DATA_DIR  : {DATA_DIR}")
    print(f"PRED_DIR  : {PRED_DIR}")
    print(f"MODEL_DIR : {MODEL_DIR}")
