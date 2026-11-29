"""Idempotently append Experiment 5 allowlist entries to the repository .gitignore."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITIGNORE = ROOT / ".gitignore"

BLOCK = """
# Experiment 5: Finite-state reversible vs. non-reversible Markov chain theory
!/reports/experiment5/
!/reports/figures/experiment5/
!/reports/tables/experiment5/
!/reports/experiment5/EXPERIMENT5_REPORT.md
!/reports/experiment5/results.json
!/reports/experiment5/run_manifest.json
!/reports/experiment5/unit_tests.txt
!/reports/experiment5/validation.json
!/reports/figures/experiment5/gamma_sensitivity.png
!/reports/figures/experiment5/state_space_scaling.png
!/reports/figures/experiment5/chain_length_convergence.png
!/reports/tables/experiment5/primary_summary.csv
!/reports/tables/experiment5/gamma_sweep.csv
!/reports/tables/experiment5/n_scaling.csv
!/reports/tables/experiment5/t_convergence.csv
"""


def main() -> None:
    if not GITIGNORE.exists():
        raise FileNotFoundError(f"Missing {GITIGNORE}. Run from the STAT535Final-Project root.")
    current = GITIGNORE.read_text(encoding="utf-8")
    if "!/reports/experiment5/" in current:
        print(".gitignore already contains Experiment 5 allowlist entries; no change needed.")
        return
    updated = current.rstrip() + "\n" + BLOCK.lstrip()
    GITIGNORE.write_text(updated, encoding="utf-8")
    print("Appended Experiment 5 allowlist entries to .gitignore.")


if __name__ == "__main__":
    main()
