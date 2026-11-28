"""Experiment 1: traceable returns and descriptive/time-dependence diagnostics.

No parametric return distribution, Copula, GARCH, or Monte Carlo is fitted here.
ARCH-LM uses its prescribed auxiliary linear regression, not a volatility model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import acf

from .audit import audit_project, read_source


def native_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """R_t=P_t/P_(t-1)-1, r_t=log(P_t/P_(t-1)), on adjacent SOURCE records.

    Sort a copy, retaining every row. A missing price blocks BOTH adjacent
    returns; never drop a price before differencing. Weekend observations are
    retained but flagged as unverified, never silently treated as trading days.
    Non-consecutive calendar dates can be normal closures, so no gap cutoff is
    used without an independently supplied exchange calendar.
    """
    if prices.market.nunique() != 1 or prices.date.isna().any():
        raise ValueError("Provide one market with valid dates")
    if prices.date.duplicated().any():
        raise ValueError("Duplicate date keys require a source decision")
    out = prices.sort_values("date", kind="stable").reset_index(drop=True).copy()
    out["interval_start"] = out.date.shift(1)
    out["interval_end"] = out.date
    out["start_source_line"] = out.source_line.shift(1).astype("Int64")
    out["end_source_line"] = out.source_line.astype("Int64")
    out["start_price"] = out.price.shift(1)
    out["end_price"] = out.price
    out["calendar_days"] = (out.interval_end - out.interval_start).dt.days.astype("Int64")
    current_ok = np.isfinite(out.price) & out.price.gt(0)
    previous_ok = np.isfinite(out.start_price) & out.start_price.gt(0)
    weekend = out.interval_end.dt.dayofweek.ge(5) | out.interval_start.dt.dayofweek.ge(5)
    reasons = []
    for i in range(len(out)):
        flags = []
        if i == 0:
            flags.append("first_observation_no_predecessor")
        if not current_ok.iloc[i]:
            flags.append("current_price_missing_or_invalid")
        if i > 0 and not previous_ok.iloc[i]:
            flags.append("previous_price_missing_or_invalid")
        if weekend.iloc[i]:
            flags.append("unverified_weekend_endpoint")
        reasons.append(";".join(flags) or "included")
    out["return_status"] = reasons
    out["native_included"] = out.return_status.eq("included")
    out["simple_return"] = np.nan
    out["log_return"] = np.nan
    valid = out.native_included
    ratio = out.loc[valid, "end_price"] / out.loc[valid, "start_price"]
    out.loc[valid, "simple_return"] = ratio - 1.0
    out.loc[valid, "log_return"] = np.log(ratio)
    if not np.isfinite(out.loc[valid, ["simple_return", "log_return"]].to_numpy()).all():
        raise ValueError("Return overflow: inspect source, do not silently discard")
    return out


def align_intervals(us: pd.DataFrame, ca: pd.DataFrame) -> pd.DataFrame:
    """Joint daily sample requires BOTH interval endpoints to agree.

    This is a sample for contemporaneous dependence, not a continuous wealth
    path. Excluded intervals can leave gaps between consecutive paired rows.
    """
    keys = ["interval_start", "interval_end"]
    return us.loc[us.native_included].merge(
        ca.loc[ca.native_included], on=keys, how="inner", suffixes=("_US", "_CA"),
        validate="one_to_one").sort_values(keys).reset_index(drop=True)


def describe_returns(native: pd.DataFrame, config: dict, common_start, common_end) -> pd.DataFrame:
    """Daily units; std uses n-1, skew/kurtosis are bias-corrected, Fisher excess."""
    rows = []
    for market, group in native.groupby("market"):
        for sample, selected in [
            ("native_full", group),
            ("native_common_calendar_span", group.loc[
                group.interval_start.ge(common_start) & group.interval_end.le(common_end)]),
        ]:
            for kind in ["simple_return", "log_return"]:
                x = selected[kind].to_numpy(float)
                quantiles = np.quantile(x, config["quantiles"], method=config["quantile_method"])
                row = {"market": market, "sample": sample, "return_type": kind, "n": len(x),
                       "interval_start_min": str(selected.interval_start.min().date()),
                       "interval_end_max": str(selected.interval_end.max().date()),
                       "mean": float(x.mean()), "std_ddof1": float(x.std(ddof=1)),
                       "skew_bias_corrected": float(stats.skew(x, bias=config["skew_bias"])),
                       "excess_kurtosis_bias_corrected": float(stats.kurtosis(
                           x, fisher=config["kurtosis_fisher"], bias=config["kurtosis_bias"])),
                       "minimum": float(x.min()), "maximum": float(x.max()),
                       "zero_returns": int(np.count_nonzero(x == 0))}
                row.update({f"q_{q:.2f}": float(v) for q, v in zip(config["quantiles"], quantiles)})
                rows.append(row)
    return pd.DataFrame(rows)


def dependence_tables(native: pd.DataFrame, config: dict):
    """18 pre-specified tests; Holm correction is applied to the whole family.

    For ARCH-LM, e_t=r_t-r_bar. Regress e_t² on an intercept and m lags,
    giving n_eff=n-m and LM=(n_eff-ddof)*R_aux², here ddof=1.
    The asymptotic chi-square reference is approximate under heavy tails.
    """
    test_rows, acf_rows = [], []
    for market, group in native.groupby("market"):
        x = group.log_return.to_numpy(float)
        if len(x) <= 2 * max(config["diagnostic_lags"]) + 1 or not np.isfinite(x).all():
            raise ValueError("Insufficient or invalid diagnostic sample")
        centered = x - x.mean()
        for transform, values in [("log_return", x), ("centered_log_return_squared", centered**2)]:
            correlations = acf(values, nlags=config["acf_max_lag"], fft=True,
                               adjusted=False, missing="raise")
            for lag, value in enumerate(correlations):
                acf_rows.append({"market": market, "sample": "native_full", "transform": transform,
                                 "n": len(x), "lag": lag, "acf": float(value),
                                 "iid_reference_halfwidth": float(stats.norm.ppf(.975) / np.sqrt(len(x)))})
            lb = acorr_ljungbox(values, lags=config["diagnostic_lags"],
                               model_df=config["ljung_box_model_df"], return_df=True)
            for lag, row in lb.iterrows():
                test_rows.append({"market": market, "sample": "native_full", "test": "Ljung-Box",
                                  "transform": transform, "lag": int(lag), "n": len(x), "n_eff": len(x),
                                  "reference_df": int(lag)-config["ljung_box_model_df"],
                                  "estimated_parameter_ddof": config["ljung_box_model_df"],
                                  "statistic": float(row.lb_stat), "p_raw": float(row.lb_pvalue)})
        for lag in config["diagnostic_lags"]:
            lm, p, _, _ = het_arch(centered, nlags=lag, ddof=config["arch_lm_ddof"])
            test_rows.append({"market": market, "sample": "native_full", "test": "ARCH-LM",
                              "transform": "centered_log_return", "lag": lag, "n": len(x), "n_eff": len(x)-lag,
                              "reference_df": lag, "estimated_parameter_ddof": config["arch_lm_ddof"],
                              "statistic": float(lm), "p_raw": float(p)})
    tests = pd.DataFrame(test_rows)
    if len(tests) != 18 or not np.isfinite(tests[["statistic", "p_raw"]].to_numpy()).all():
        raise ValueError("The pre-specified 18-test family is not complete")
    reject, adjusted, _, _ = multipletests(tests.p_raw.to_numpy(), alpha=config["significance_level"], method="holm")
    tests["p_holm_18"] = adjusted
    tests["reject_holm_005"] = reject
    tests["raw_p_underflow_to_zero"] = tests.p_raw.eq(0)
    return pd.DataFrame(acf_rows), tests


def prepare_analysis(root: Path, config: dict, source_config: dict) -> dict:
    """Read, derive and analyze in memory. Writing is handled by the runner."""
    if config["status"] != "approved" or config["experiment"] != 1 or config["allow_next_experiment"]:
        raise ValueError("Experiment 1 authorization/configuration is required")
    if config["fill_missing"] or config["winsorize"]:
        raise ValueError("Filling or winsorizing is outside the approved design")
    audit = audit_project(root, source_config)
    raw_sources = {}
    for spec in source_config["sources"]:
        raw_sources[spec["id"]] = read_source(root/spec["raw_path"], spec, source_config["missing_tokens"])
    primary, backup = {}, None
    for market, selection in [("US", config["primary_us"]), ("CA", config["primary_ca"]),
                              ("CA_reference", config["ca_crosscheck"])]:
        spec = next(s for s in source_config["sources"] if s["id"] == selection["source"])
        raw, typed, _, _, lines = raw_sources[spec["id"]]
        select = typed.tic.eq(selection["ticker"]) if "ticker" in selection else pd.Series(True, index=typed.index)
        frame = pd.DataFrame({
            "source_file": spec["raw_path"], "source_sha256": spec["sha256"],
            "source_line": lines.loc[select].astype("int64"), "market": market,
            "source_series": selection.get("ticker", "TSX"),
            "source_column": selection["price_column"],
            "date_raw": raw.loc[select, spec["date_column"]],
            "date": typed.loc[select, spec["date_column"]],
            "price_raw": raw.loc[select, selection["price_column"]],
            "price": typed.loc[select, selection["price_column"]].astype(float),
        }).reset_index(drop=True)
        if market == "CA_reference":
            backup = frame.sort_values("date", kind="stable").reset_index(drop=True)
            backup["missing_price"] = backup.price.isna()
            backup["weekend_record"] = backup.date.dt.dayofweek.ge(5)
        else:
            primary[market] = native_returns(frame)
    joint = align_intervals(primary["US"], primary["CA"])
    flow, traces = [], []
    for market, table in primary.items():
        # Diagnostics may not compress missing interior observations into lags.
        if not table.native_included.iloc[1:].all():
            raise ValueError(f"Unresolved primary data gaps in {market}; define contiguous diagnostic segments first")
        keys = set(zip(joint.interval_start, joint.interval_end))
        other = primary["CA" if market == "US" else "US"]
        other_ends = set(other.loc[other.native_included, "interval_end"])
        joint_flags, reasons = [], []
        for row in table.itertuples():
            included = (row.interval_start, row.interval_end) in keys
            joint_flags.append(included)
            reasons.append("included" if included else (
                "no_valid_native_return" if not row.native_included else (
                    "end_date_not_shared" if row.interval_end not in other_ends else "start_date_mismatch")))
        table["joint_included"] = joint_flags
        table["joint_status"] = reasons
        traces.append(table)
        flow.append({"market": market, "selected_price_rows": len(table), "sorted_price_rows": len(table),
                     "first_rows_without_return": int(table.return_status.str.contains("first_observation").sum()),
                     "other_invalid_returns": int((~table.native_included).sum())-1,
                     "valid_native_returns": int(table.native_included.sum()), "joint_paired_returns": len(joint),
                     "unmatched_end_dates": reasons.count("end_date_not_shared"),
                     "mismatched_start_dates": reasons.count("start_date_mismatch"),
                     "price_rows_deleted": 0, "price_values_filled": 0, "extreme_returns_removed": 0})
    trace = pd.concat(traces, ignore_index=True)
    native = trace.loc[trace.native_included].copy().reset_index(drop=True)
    common_start = max(t.date.min() for t in primary.values())
    common_end = min(t.date.max() for t in primary.values())
    descriptions = describe_returns(native, config, common_start, common_end)
    acfs, diagnostics = dependence_tables(native, config)
    correlations = []
    for kind in ["simple_return", "log_return"]:
        for method in ["pearson", "spearman"]:
            correlations.append({"sample": "both_endpoints_matched", "return_type": kind, "method": method,
                                 "n": len(joint), "correlation": float(joint[f"{kind}_US"].corr(joint[f"{kind}_CA"], method=method))})
    extremes = []
    for market, group in native.groupby("market"):
        ordered = group.sort_values(["log_return", "interval_end"], kind="stable")
        for tail, selected in [("lower", ordered.head(config["extreme_rows_per_tail"])),
                               ("upper", ordered.tail(config["extreme_rows_per_tail"]))]:
            chosen = selected.copy()
            chosen["tail"] = tail
            extremes.append(chosen)
    intervals = native.groupby(["market", "calendar_days"]).size().rename("count").reset_index()
    common_prices = primary["US"][["date", "price", "source_line"]].merge(
        primary["CA"][["date", "price", "source_line"]], on="date", validate="one_to_one", suffixes=("_US", "_CA"))
    split_at = int(np.floor(config["future_train_fraction"]*len(joint)))
    joint["future_split_candidate"] = np.where(np.arange(len(joint)) < split_at, "train_candidate", "test_candidate")
    # All data are viewed in this EDA: this is not an untouched test set.
    split = {"basis": "both_endpoints_matched_joint_sample", "train_n": split_at, "test_n": len(joint)-split_at,
             "train_last_interval_end": str(joint.interval_end.iloc[split_at-1].date()),
             "test_first_interval_start": str(joint.interval_start.iloc[split_at].date()),
             "test_first_interval_end": str(joint.interval_end.iloc[split_at].date()),
             "chronological_no_shuffle": True, "strict_blind_holdout": False,
             "warning": "Full-sample EDA has viewed this candidate test period; future path samples need their own approved split."}
    return {"audit": audit, "trace": trace, "native": native, "joint": joint, "backup": backup,
            "common_prices": common_prices, "flow": pd.DataFrame(flow), "descriptive": descriptions,
            "acf": acfs, "diagnostics": diagnostics, "correlations": pd.DataFrame(correlations),
            "extremes": pd.concat(extremes, ignore_index=True), "intervals": intervals, "split": split}
