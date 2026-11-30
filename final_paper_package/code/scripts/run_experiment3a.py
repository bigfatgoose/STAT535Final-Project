"""Run the explicitly authorized GARCH-Copula and time variation comparison."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tailrisk.experiment3a import run
if __name__=='__main__': run(ROOT,progress=True)
