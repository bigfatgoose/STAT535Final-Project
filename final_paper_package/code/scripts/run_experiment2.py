"""Run only approved Experiment 2."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from tailrisk.experiment2 import run

if __name__ == '__main__':
    run(ROOT, progress=True)
