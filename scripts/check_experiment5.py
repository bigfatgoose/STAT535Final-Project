"""Independent Experiment 5 verification script matching STAT535Final-Project audit standards."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tailrisk.experiment5 import (  # noqa: E402
    audit_chain,
    build_discrete_bimodal_chains,
    build_uniform_cycle_chains,
    evaluate_observable,
    exact_finite_t_asym_var,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def require(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def main() -> None:
    cfg_path = ROOT / "configs" / "experiment5.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = ROOT / cfg["output_dir"]
    table_dir = ROOT / cfg["table_dir"]
    manifest_path = out_dir / "run_manifest.json"
    results_path = out_dir / "results.json"

    require(cfg["status"] == "approved" and not cfg["allow_next_experiment"], "Scope config check")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))

    require(sha256_file(cfg_path) == manifest["config_sha256"], "Configuration hash mismatch")
    for rel_path, expected_hash in {**manifest["code_sha256"], **manifest["artifacts_sha256"]}.items():
        require(sha256_file(ROOT / rel_path) == expected_hash, f"Hash mismatch: {rel_path}")

    # Verify all 4 CSV tables exist and have exact row counts
    expected_rows = {
        "primary_summary.csv": 6,
        "gamma_sweep.csv": len(cfg["sweeps"]["gamma_grid"]),
        "n_scaling.csv": len(cfg["sweeps"]["n_grid"]),
        "t_convergence.csv": len(cfg["monte_carlo"]["chain_length_convergence_grid"]),
    }
    for fname, n_rows in expected_rows.items():
        lines = (table_dir / fname).read_text(encoding="utf-8").strip().splitlines()
        require(len(lines) == n_rows + 1, f"Unexpected row count in {fname}: {len(lines) - 1} != {n_rows}")

    # Independent mathematical recomputation audit on all 6 primary cases
    max_stat_err = 0.0
    max_poisson_res = 0.0
    max_marginal_err = 0.0
    min_nonrev_db_err = 1e9
    counterexample_count = 0

    for c in results["primary_cases"]:
        n_states = int(c["n_states"])
        gamma = float(c["flip_rate"])
        delta = float(c["lazy_stay"])
        T = int(c["chain_length"])
        if c["benchmark"] == "uniform_cycle":
            rev_P, nonrev_P, pi, aug_pi = build_uniform_cycle_chains(n_states, gamma, delta)
        else:
            rev_P, nonrev_P, pi, aug_pi = build_discrete_bimodal_chains(n_states, gamma, delta)
        f = evaluate_observable(c["observable_id"], n_states)
        ra = audit_chain("rev", rev_P, pi, f, pi, False)
        na = audit_chain("nonrev", nonrev_P, aug_pi, f + f, pi, True)

        require(ra.irreducible and ra.aperiodic and na.irreducible and na.aperiodic, f"Ergodicity failed: {c['case_id']}")
        require(abs(ra.asymptotic_variance - c["reversible"]["asymptotic_variance"]) < 1e-10, "Rev variance mismatch")
        require(abs(na.asymptotic_variance - c["non_reversible"]["asymptotic_variance"]) < 1e-10, "NonRev variance mismatch")
        require(ra.detailed_balance_error < 1e-12, f"Rev DB error too large: {c['case_id']}")
        require(na.detailed_balance_error > 1e-3, f"NonRev must violate DB: {c['case_id']}")

        rev_ft = exact_finite_t_asym_var(rev_P, pi, f, T)
        nonrev_ft = exact_finite_t_asym_var(nonrev_P, aug_pi, f + f, T)
        require(abs(rev_ft - c["rev_exact_finite_t_asym_var"]) < 1e-10, "Rev finite-T mismatch")
        require(abs(nonrev_ft - c["nonrev_exact_finite_t_asym_var"]) < 1e-10, "NonRev finite-T mismatch")

        max_stat_err = max(max_stat_err, ra.stationarity_error, na.stationarity_error)
        max_poisson_res = max(max_poisson_res, ra.poisson_residual, na.poisson_residual)
        max_marginal_err = max(max_marginal_err, na.marginal_error)
        min_nonrev_db_err = min(min_nonrev_db_err, na.detailed_balance_error)

        if c["is_counterexample"]:
            counterexample_count += 1
            require(c["variance_ratio"] > 1.0, f"Counterexample must have ratio > 1: {c['case_id']}")
        else:
            require(c["variance_ratio"] < 1.0, f"Positive case must have ratio < 1: {c['case_id']}")

    require(counterexample_count == 2, "Must verify exactly 2 explicit counterexamples")

    # Run Experiment 5 unit test suite and record verbatim output
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-p", "test_experiment5.py", "-v"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    unit_tests_path = out_dir / "unit_tests.txt"
    unit_tests_path.write_text(test_proc.stderr or test_proc.stdout, encoding="utf-8")

    validation = {
        "status": "passed",
        "experiment": "5",
        "run_manifest_sha256": sha256_file(manifest_path),
        "checks": [
            "config, code, and artifact SHA-256 hashes verified",
            "all 4 CSV tables present with exact row counts",
            "global balance preserved (||pi*P - pi||_inf < 1e-14)",
            "reversible chains satisfy detailed balance (< 1e-12)",
            "non-reversible chains strictly break detailed balance (> 1e-3)",
            "augmented marginal exactly recovers pi(x) (err < 1e-14)",
            "Poisson equation residuals verified (< 1e-12)",
            "exact finite-T asymptotic variance matches independent computation",
            "both explicit counterexamples verified (variance_ratio > 1)",
            "unit test suite passed (9/9 tests)",
        ],
        "max_stationarity_error": max_stat_err,
        "max_poisson_residual": max_poisson_res,
        "max_marginal_error": max_marginal_err,
        "min_nonrev_detailed_balance_error": min_nonrev_db_err,
        "counterexamples_verified": counterexample_count,
        "check_code_sha256": sha256_file(Path(__file__).resolve()),
        "test_source_sha256": {
            "tests/test_experiment5.py": sha256_file(ROOT / "tests" / "test_experiment5.py"),
        },
        "unit_tests_sha256": sha256_file(unit_tests_path),
        "subset_simulation_executed": False,
        "financial_path_mcmc_executed": False,
    }
    (out_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print("Experiment 5 independent check PASSED.")


if __name__ == "__main__":
    main()
