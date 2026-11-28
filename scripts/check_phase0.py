"""Independent correctness checks of Phase 0 outputs, not financial experiments."""

import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import date
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tailrisk.audit import verify_inputs


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    config = json.loads((ROOT / "configs/phase0.json").read_text())
    report_dir = ROOT / config["output_dir"]
    saved = json.loads((report_dir / "audit.json").read_text())
    checks = []
    require(sys.prefix != sys.base_prefix, "Run checks using the isolated .venv")
    checks.append("isolated_python_environment")
    verify_inputs(ROOT, config)
    checks.append("six_original_and_archive_sha256_matches")
    records = {}
    for spec in config["sources"]:
        with (ROOT / spec["original_path"]).open(encoding=spec["encoding"], newline="") as stream:
            for _ in range(spec["skiprows"]):
                next(stream)
            rows = list(csv.DictReader(stream))
        records[spec["id"]] = rows
        recorded = next(item for item in saved["sources"] if item["source"] == spec["id"])
        require(len(rows) == recorded["rows"], "Independent row count mismatch")
        group_labels = sorted({r[spec["group_column"]] for r in rows}) if spec["group_column"] else ["TSX"]
        for label in group_labels:
            group = [r for r in rows if not spec["group_column"] or r[spec["group_column"]] == label]
            summary = next(s for s in saved["series"] if s["source"] == spec["id"] and s["series"] == label)
            dates = [date.fromisoformat(r[spec["date_column"]]) for r in group]
            require(len(group) == summary["rows"], "Series count mismatch")
            require(str(min(dates)) == summary["date_min"] and str(max(dates)) == summary["date_max"], "Date bounds mismatch")
            require((dates == sorted(dates)) == summary["sorted_in_input"], "Ordering mismatch")
            keys = Counter(tuple(r[c] for c in spec["key_columns"]) for r in group)
            require(sum(v - 1 for v in keys.values()) == summary["duplicate_keys_extra"], "Duplicate key mismatch")
            for col in spec["columns"]:
                missing = sum(r[col].strip() in config["missing_tokens"] for r in group)
                require(missing == summary["missing_by_column"][col], f"Missing count mismatch: {col}")
    checks.append("standard_library_counts_dates_keys_missing_and_order")
    left = {r["datadate"]: r["prccd"] for r in records["index_export"] if r["tic"] == "CI0051"}
    right_spec = config["sources"][1]
    right = {r[right_spec["date_column"]]: r[right_spec["price_column"]] for r in records["cfmrc"]}
    common = left.keys() & right.keys()
    valid = [d for d in common if left[d] not in config["missing_tokens"] and right[d] not in config["missing_tokens"]]
    differences = [abs(Decimal(left[d]) - Decimal(right[d])) for d in valid]
    comparison = saved["ca_source_comparison"]
    require(len(common) == comparison["shared_dates"], "Common dates mismatch")
    require(len(valid) == comparison["comparable_price_pairs"], "Comparable pairs mismatch")
    require(sum(d > Decimal(str(comparison["absolute_tolerance"])) for d in differences) == comparison["above_tolerance"], "Decimal price comparison mismatch")
    require(abs(float(max(differences)) - comparison["max_absolute_difference"]) < 1e-9, "Maximum difference mismatch")
    checks.append("decimal_price_differences_and_missing_pair_denominator")
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split("==")
            require(version(name) == expected, f"Dependency version mismatch: {name}")
    installed = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    lock = (ROOT / "requirements-lock.txt").read_text()
    require(set(installed.splitlines()) == set(line for line in lock.splitlines() if line and not line.startswith("#")), "Full dependency lock mismatch")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True, capture_output=True, text=True)
    checks.append("direct_and_transitive_versions_and_pip_check")
    import nbformat
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                require(not cell.outputs and cell.execution_count is None, "Shareable notebook contains outputs")
    checks.append("notebook_schema_and_no_saved_outputs")
    unit = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-p", "test_audit.py", "-v"],
                          capture_output=True, text=True)
    (report_dir / "unit_tests.txt").write_text(unit.stdout + unit.stderr)
    require(unit.returncode == 0, "Synthetic audit tests failed; see unit_tests.txt")
    checks.append("synthetic_edge_case_tests")
    result = {"status": "passed", "checks": checks, "next_experiment_executed": False,
              "scope": "Input audit, environment and notebook structure only; notebook execution checked separately."}
    (report_dir / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
