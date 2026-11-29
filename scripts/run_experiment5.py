"""Run Experiment 5: Finite-State Reversible vs. Non-Reversible Markov Chains."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tailrisk.experiment5 import run  # noqa: E402

if __name__ == "__main__":
    run(ROOT, progress=True)
