"""Independently check real-data outputs and synthetic Experiment 1 edge cases."""

import csv
import json
import math
import re
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"tests")]
from tailrisk.audit import sha256, verify_inputs
from reference_math import (reference_acf, reference_arch, reference_ljungbox, reference_holm,
                            reference_moments, reference_pearson, reference_ranks)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    config = json.loads((ROOT/"configs/experiment1.json").read_text())
    source = json.loads((ROOT/"configs/phase0.json").read_text())
    output = ROOT/config["output_dir"]
    manifest = json.loads((output/"run_manifest.json").read_text())
    require(Path(sys.prefix).resolve() == (ROOT/".venv").resolve(), "Use project .venv")
    require(config["status"] == "approved" and not config["allow_next_experiment"], "Wrong scope")
    require(sha256(ROOT/"configs/experiment1.json") == manifest["config_sha256"], "Config changed since run")
    require(sha256(ROOT/"requirements-lock.txt") == manifest["requirements_lock_sha256"], "Dependency lock changed")
    require(verify_inputs(ROOT, source) == manifest["input_integrity"], "Input manifest mismatch")
    for name, expected in {**manifest["code_sha256"], **manifest["artifacts_sha256"]}.items():
        require(sha256(ROOT/name) == expected, f"Changed artifact or code: {name}")
    installed = subprocess.check_output([sys.executable,"-m","pip","freeze","--all"], text=True)
    locked = (ROOT/"requirements-lock.txt").read_text()
    require(set(installed.splitlines()) == set(locked.splitlines()), "Installed versions differ from lock")
    subprocess.run([sys.executable,"-m","pip","check"],check=True,capture_output=True,text=True)
    checks = ["authorization_scope", "input_code_config_artifact_hashes", "locked_environment"]
    read = lambda folder,name: pd.read_csv(ROOT/config[folder]/name, float_precision="round_trip")
    native = read("processed_dir", "native_returns.csv")
    joint = read("processed_dir", "joint_returns.csv")
    trace = read("interim_dir", "cleaning_trace.csv")
    flow = read("table_dir", "sample_flow.csv").set_index("market")
    expected_by_market, counts = {}, {}
    for market, selection in [("US",config["primary_us"]),("CA",config["primary_ca"])]:
        spec = next(s for s in source["sources"] if s["id"] == selection["source"])
        with (ROOT/spec["original_path"]).open(encoding=spec["encoding"], newline="") as stream:
            for _ in range(spec["skiprows"]):
                next(stream)
            rows = [(i, r) for i,r in enumerate(csv.DictReader(stream), start=spec["skiprows"]+2)
                    if "ticker" not in selection or r["tic"] == selection["ticker"]]
        rows.sort(key=lambda item: date.fromisoformat(item[1][spec["date_column"]]))
        dates = [r[spec["date_column"]] for _,r in rows]
        require(len(dates) == len(set(dates)), "Duplicate source key")
        expected = {}
        for (start_line, prev), (end_line, current) in zip(rows[:-1],rows[1:]):
            first, last = prev[spec["date_column"]], current[spec["date_column"]]
            # This project's selected primary sources have no invalid prices.
            # The synthetic tests below separately cover missing and weekend data.
            p0,p1 = Decimal(prev[selection["price_column"]]), Decimal(current[selection["price_column"]])
            require(p0.is_finite() and p1.is_finite() and p0>0 and p1>0, "Invalid primary price")
            require(date.fromisoformat(first).weekday()<5 and date.fromisoformat(last).weekday()<5, "Unverified weekend primary observation")
            expected[(first,last)] = {"simple_return":float(p1/p0-1), "log_return":math.log(float(p1))-math.log(float(p0)),
                                      "start_source_line":start_line, "end_source_line":end_line}
        expected_by_market[market] = expected
        counts[market] = len(rows)
        subset = native.loc[native.market.eq(market)]
        require(len(subset)==len(expected), "Native return count mismatch")
        require(len(trace.loc[trace.market.eq(market)])==len(rows), "Source rows lost in trace")
        for row in subset.itertuples():
            e = expected[(row.interval_start,row.interval_end)]
            for key in ["simple_return","log_return"]:
                np.testing.assert_allclose(getattr(row,key),e[key],rtol=1e-10,atol=4e-15)
            require(row.start_source_line==e["start_source_line"] and row.end_source_line==e["end_source_line"], "Source row provenance mismatch")
        f = flow.loc[market]
        require(f.selected_price_rows==len(rows) and f.valid_native_returns==len(expected), "Flow count mismatch")
        require(f.selected_price_rows==f.first_rows_without_return+f.other_invalid_returns+f.valid_native_returns, "Price flow does not reconcile")
        require(f.valid_native_returns==f.joint_paired_returns+f.unmatched_end_dates+f.mismatched_start_dates, "Joint flow does not reconcile")
    checks.append("all_source_adjacent_returns_against_csv_decimal_and_math_log")
    expected_keys = expected_by_market["US"].keys() & expected_by_market["CA"].keys()
    require(set(zip(joint.interval_start,joint.interval_end))==expected_keys, "Joint interval keys mismatch")
    require(len(joint)==len(expected_keys), "Joint duplicates")
    for row in joint.itertuples():
        for market in ["US","CA"]:
            e = expected_by_market[market][(row.interval_start,row.interval_end)]
            np.testing.assert_allclose(getattr(row,f"simple_return_{market}"),e["simple_return"],atol=4e-15,rtol=1e-10)
    np.testing.assert_allclose(np.expm1(native.log_return),native.simple_return,atol=5e-15,rtol=1e-12)
    checks.extend(["both_endpoint_joint_key_intersection_and_flow", "simple_log_identity"])

    describe = read("table_dir","descriptive_stats.csv")
    start = max(native.groupby("market").interval_start.min())
    end = min(native.groupby("market").interval_end.max())
    for row in describe.itertuples():
        group = native.loc[native.market.eq(row.market)]
        if row.sample == "native_common_calendar_span":
            group = group.loc[group.interval_start.ge(start) & group.interval_end.le(end)]
        x = group[row.return_type].to_numpy()
        require(row.n==len(x), "Descriptive n mismatch")
        np.testing.assert_allclose([row.mean,row.std_ddof1,row.skew_bias_corrected,row.excess_kurtosis_bias_corrected], reference_moments(x), rtol=1e-11,atol=1e-12)
        for q in config["quantiles"]:
            expected = np.interp((len(x)-1)*q, np.arange(len(x)),np.sort(x))
            actual = describe.loc[(describe.market==row.market)&(describe["sample"]==row.sample)&(describe.return_type==row.return_type),f"q_{q:.2f}"].iloc[0]
            np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-15)
    checks.append("descriptive_central_moments_and_linear_quantiles")
    correlations = read("table_dir","correlations.csv")
    for row in correlations.itertuples():
        x,y = joint[f"{row.return_type}_US"].to_numpy(),joint[f"{row.return_type}_CA"].to_numpy()
        if row.method=="spearman":
            x,y = reference_ranks(x),reference_ranks(y)
        np.testing.assert_allclose(row.correlation,reference_pearson(x,y),atol=1e-12)
    checks.append("pearson_and_tie_aware_spearman_reference")
    acfs = read("table_dir","acf.csv")
    tests = read("table_dir","diagnostics.csv")
    require(len(tests)==18, "Wrong pre-specified test family size")
    max_stat_error = 0.
    for (market, transform), group in acfs.groupby(["market","transform"]):
        x = native.loc[native.market.eq(market),"log_return"].to_numpy()
        values = x if transform=="log_return" else (x-x.mean())**2
        np.testing.assert_allclose(group.acf,reference_acf(values,config["acf_max_lag"]),atol=2e-12)
    for row in tests.itertuples():
        x = native.loc[native.market.eq(row.market),"log_return"].to_numpy()
        if row.test=="ARCH-LM":
            stat,p,n_eff = reference_arch(x,row.lag,config["arch_lm_ddof"])
            require(row.n_eff==n_eff, "ARCH effective n mismatch")
        else:
            values = x if row.transform=="log_return" else (x-x.mean())**2
            stat,p = reference_ljungbox(values,row.lag)
        max_stat_error = max(max_stat_error,abs(stat-row.statistic))
        np.testing.assert_allclose(row.statistic,stat,rtol=2e-10,atol=5e-9)
        np.testing.assert_allclose(row.p_raw,p,rtol=2e-8,atol=0)
    np.testing.assert_allclose(tests.p_holm_18,reference_holm(tests.p_raw.tolist()),rtol=1e-12,atol=0)
    require(np.array_equal(tests.reject_holm_005.to_numpy(),tests.p_holm_18.to_numpy()<=.05), "Holm decisions mismatch")
    checks.append("independent_acf_ljungbox_arch_regression_and_holm")
    split = json.loads((output/"future_split_candidate.json").read_text())
    require(split["train_n"]+split["test_n"]==len(joint), "Split count mismatch")
    require(joint.future_split_candidate.tolist()==["train_candidate"]*split["train_n"]+["test_candidate"]*split["test_n"], "Split reordered")
    require(joint.interval_end.iloc[split["train_n"]-1]<=joint.interval_start.iloc[split["train_n"]], "Split overlaps return intervals")
    require(not split["strict_blind_holdout"], "Full-sample EDA must not claim blind holdout")
    checks.append("chronological_candidate_split_and_disclosure")
    unit = subprocess.run([sys.executable,"-W","error::RuntimeWarning","-m","unittest","discover","-s",str(ROOT/"tests"),"-v"],capture_output=True,text=True)
    (output/"unit_tests.txt").write_text(unit.stdout+unit.stderr)
    require(unit.returncode==0, "Unit test failure or runtime warning; see unit_tests.txt")
    test_count = int(re.search(r"Ran (\d+) tests",unit.stderr).group(1))
    checks.append("synthetic_tests_runtime_warnings_are_errors")
    require(verify_inputs(ROOT,source)==manifest["input_integrity"], "Inputs changed during verification")
    result = {"status":"passed", "experiment":1, "checks":checks,
              "input_hash_checks":len(manifest["input_integrity"]), "joint_n":len(joint),
              "native_n":{m:len(v) for m,v in expected_by_market.items()},
              "max_independent_statistic_absolute_error":max_stat_error,
              "unit_tests":test_count, "run_manifest_sha256":sha256(output/"run_manifest.json"),
              "verification_code_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/"tests/reference_math.py",ROOT/"tests/test_eda.py"]},
              "next_experiment_executed":False,
              "notebook_execution":"See notebook_validation.json; not inferred from these checks."}
    (output/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
