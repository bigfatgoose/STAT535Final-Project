"""Reproduce only the approved Experiment 1; never launch Experiment 2."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".matplotlib"))
sys.path.insert(0, str(ROOT/"src"))
from tailrisk.experiment1 import run

if __name__ == "__main__":
    manifest = run(ROOT)
    print(json.dumps({"status": manifest["status"], "experiment": 1,
                      "artifacts": len(manifest["artifacts_sha256"]),
                      "wall_seconds": manifest["wall_seconds"]}, indent=2))
