"""Run Experiment 6: Rare-Event Estimation via Subset Simulation (Direct MC vs. Rev MMA vs. NonRev Lifted MMA)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tailrisk.experiment6 import run  # noqa: E402

if __name__ == "__main__":
    run(ROOT, progress=True)
