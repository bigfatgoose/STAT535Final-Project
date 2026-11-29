"""Idempotently append Experiment 6 allowlist entries to the repository .gitignore."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITIGNORE = ROOT / ".gitignore"

BLOCK = """
# Experiment 6: Subset Simulation rare-event estimation (Direct MC vs. Rev MMA vs. NonRev Lifted MMA)
!/reports/experiment6/
!/reports/figures/experiment6/
!/reports/tables/experiment6/
!/reports/experiment6/EXPERIMENT6_REPORT.md
!/reports/experiment6/results.json
!/reports/experiment6/run_manifest.json
!/reports/experiment6/unit_tests.txt
!/reports/experiment6/validation.json
!/reports/figures/experiment6/analytical_step_size_rmse.png
!/reports/figures/experiment6/financial_drawdown_comparison.png
!/reports/figures/experiment6/financial_heavy_tail_comparison.png
!/reports/figures/experiment6/efficiency_frontier.png
!/reports/tables/experiment6/analytical_comparison.csv
!/reports/tables/experiment6/step_size_sensitivity.csv
!/reports/tables/experiment6/financial_drawdown_comparison.csv
!/reports/tables/experiment6/financial_heavy_tail_comparison.csv
!/reports/tables/experiment6/invariance_audit.csv
"""


def main() -> None:
    if not GITIGNORE.exists():
        raise FileNotFoundError(f"Missing {GITIGNORE}. Run from the STAT535Final-Project root.")
    current = GITIGNORE.read_text(encoding="utf-8")
    if "!/reports/experiment6/" in current:
        print(".gitignore already contains Experiment 6 allowlist entries; no change needed.")
        return
    updated = current.rstrip() + "\n" + BLOCK.lstrip()
    GITIGNORE.write_text(updated, encoding="utf-8")
    print("Appended Experiment 6 allowlist entries to .gitignore.")


if __name__ == "__main__":
    main()
