"""Reproduce the supplementary date-alignment audit; do not fit any model."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tailrisk.calendar_audit import run

if __name__ == '__main__':
    print(json.dumps(run(ROOT), indent=2, ensure_ascii=False))
