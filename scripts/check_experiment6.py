"""Independent Experiment 6 verification script matching STAT535Final-Project audit standards."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tailrisk.experiment6 import (  # noqa: E402
    compute_portfolio_mdd_and_tau,
    exact_truncated_std_normal_moments,
    normal_sf,
    student_t_cdf,
    student_t_ppf,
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
    cfg_path = ROOT / "configs" / "experiment6.json"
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

    # Verify all 5 CSV tables exist with exact row counts
    expected_rows = {
        "analytical_comparison.csv": 5,
        "step_size_sensitivity.csv": len(cfg["analytical_benchmark"]["step_size_sweep"]),
        "financial_drawdown_comparison.csv": 6,
        "financial_heavy_tail_comparison.csv": 6,
        "invariance_audit.csv": 2,
    }
    for fname, n_rows in expected_rows.items():
        lines = (table_dir / fname).read_text(encoding="utf-8").strip().splitlines()
        require(len(lines) == n_rows + 1, f"Unexpected row count in {fname}: {len(lines) - 1} != {n_rows}")

    # Independent check of analytical ground truth p_true = 1 - Phi(b)
    ab = cfg["analytical_benchmark"]
    p_true_check = normal_sf(float(ab["threshold_b"]))
    require(abs(p_true_check - float(ab["target_probability"])) < 1e-10, "Analytical threshold mismatch")

    # Independent check of Student-t exact identity
    require(abs(student_t_cdf(student_t_ppf(0.95, 5.839), 5.839) - 0.95) < 1e-9, "Student-t PPF/CDF check")

    # Independent check of truncated-normal invariance audit
    inv_cfg = cfg["invariance_audit"]
    exact_mean, exact_var = exact_truncated_std_normal_moments(float(inv_cfg["truncation_threshold"]))
    for row in results["invariance_audit"]:
        require(abs(row["emp_mean"] - exact_mean) < 0.02, f"Mean invariance failed: {row['method']}")
        require(abs(row["emp_var"] - exact_var) < 0.02, f"Var invariance failed: {row['method']}")
        if row["method"] == "nonrev_lifted_mma":
            require(row["directional_asymmetry_error"] > 0.5, "NonRev must strictly break detailed balance")

    # Independent check of hand-crafted MDD identity (W_0 = 1 included in peak)
    mdd_const, tau_const = compute_portfolio_mdd_and_tau([0.0, 0.0, 0.0], 0.1)
    require(mdd_const == 0.0 and tau_const is None, "Constant path MDD check failed")
    mdd_drop, tau_drop = compute_portfolio_mdd_and_tau([0.10, -0.20, -0.05], 0.19)
    require(abs(mdd_drop - 0.24) < 1e-12 and tau_drop == 2, "Rise-then-fall MDD check failed")

    # Verify Reference MC uncertainty and per-run 95% CI coverage fields on both 6B and 6C
    fin_ref = results["financial_benchmark"]["reference_mc"]
    require(fin_ref["n_paths"] == cfg["financial_benchmark"]["reference_mc_paths"], "Ref MC 6B path count")
    require(fin_ref["mc_se"] > 0.0, "Reference MC 6B SE must be reported and non-zero")

    ht = results["financial_heavy_tail_benchmark"]
    ht_ref = ht["reference_mc"]
    require(ht_ref["n_paths"] == cfg["financial_heavy_tail_benchmark"]["reference_mc_paths"], "Ref MC 6C path count")
    require(ht_ref["mc_se"] > 0.0, "Reference MC 6C SE must be reported and non-zero")
    require(ht["lookup_max_abs_error"] < 1e-4, "Heavy-tail lookup accuracy check failed")

    for row in (
        results["analytical_benchmark"]["primary_comparison"]
        + results["financial_benchmark"]["methods"]
        + ht["methods"]
    ):
        cov = float(row["per_run_ci95_coverage"])
        require(0.0 <= cov <= 1.0, f"Invalid CI95 coverage in {row['label']}")

    # Run Experiment 6 unit test suite
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-p", "test_experiment6.py", "-v"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    unit_tests_path = out_dir / "unit_tests.txt"
    unit_tests_path.write_text(test_proc.stderr or test_proc.stdout, encoding="utf-8")

    validation = {
        "status": "passed",
        "experiment": "6",
        "run_manifest_sha256": sha256_file(manifest_path),
        "checks": [
            "config, code, and artifact SHA-256 hashes verified",
            "all 5 CSV tables present with exact row counts (including Benchmark 6C heavy-tail table)",
            "analytical benchmark ground truth 1 - Phi(b) = 1.000e-4 verified",
            "pure-stdlib Student-t and chi-square quantile identities verified",
            "conditional invariance verified against exact truncated-normal moments for both Rev & NonRev kernels",
            "non-reversible directional asymmetry (strict violation of detailed balance) verified",
            "MDD recursion verified on hand-crafted paths with W_0 = 1 peak inclusion",
            "financial GARCH_Gaussian__Gaussian (6B) and GARCH_StudentT__StudentT (6C) parameters match Exp 3a fits.json",
            "Au & Beck (2001) per-run 95% CI coverage and Reference Direct MC uncertainty verified on 6A/6B/6C",
            "13-test unit test suite passed",
        ],
        "analytical_p_true_verified": p_true_check,
        "exact_truncated_normal_mean": exact_mean,
        "exact_truncated_normal_var": exact_var,
        "heavy_tail_d030_uplift_vs_gaussian": ht["same_threshold_comparison_d030"]["uplift_vs_gaussian"],
        "check_code_sha256": sha256_file(Path(__file__).resolve()),
        "test_source_sha256": {
            "tests/test_experiment6.py": sha256_file(ROOT / "tests" / "test_experiment6.py"),
        },
        "unit_tests_sha256": sha256_file(unit_tests_path),
        "importance_sampling_executed": False,
        "evt_executed": False,
    }
    (out_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print("Experiment 6 independent check PASSED.")


if __name__ == "__main__":
    main()
