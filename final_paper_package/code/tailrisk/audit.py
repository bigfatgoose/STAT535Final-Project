"""Read-only input audit; no return estimation, statistical fitting or simulation.

CSV has no intrinsic dtypes: retain raw strings, then inspect explicit typed views.
Missing rates are M_j/n. Duplicate counts exclude the first occurrence. Price
disagreement means |P_A - P_B| > tolerance, on finite matched observations only.
It is an audit flag, not a rule for deleting or replacing a source observation.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    """Hash file bytes without changing or re-encoding the input."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(root: Path, config: dict) -> list[dict]:
    """Fail rather than accept a changed source or silently update its baseline."""
    records = []
    for spec in [*config["sources"], config["proposal"]]:
        for field in ("original_path", "raw_path"):
            path = root / spec[field]
            actual = sha256(path)
            if actual != spec["sha256"]:
                raise ValueError(f"Input hash mismatch: {spec[field]}")
            records.append({"path": spec[field], "bytes": path.stat().st_size,
                            "sha256": actual, "matches_baseline": True})
    return records


def read_source(path: Path, spec: dict, missing_tokens: list[str]):
    """Validate physical records and preserve raw tokens before numeric parsing.

    Malformed records and unexpected headers are errors, never skipped. Whitespace
    normalization applies only to the typed audit view; raw text stays untouched.
    """
    payload = path.read_bytes()
    text = payload.decode(spec["encoding"], errors="strict")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    preamble = [next(reader) for _ in range(spec["skiprows"])]
    if "preamble" in spec and preamble != [[spec["preamble"]]]:
        raise ValueError(f"Unexpected preamble: {path.name}")
    header = next(reader)
    if header != spec["columns"]:
        raise ValueError(f"Unexpected columns: {path.name}: {header}")
    rows, lines = [], []
    for row in reader:
        if len(row) != len(header):
            raise ValueError(f"Malformed CSV record ending at line {reader.line_num}")
        rows.append(row)
        lines.append(reader.line_num)
    raw = pd.read_csv(io.StringIO(text), skiprows=spec["skiprows"],
                      dtype="string", keep_default_na=False, na_filter=False)
    # Independent parser comparison prevents a parser silently losing a record.
    if raw.values.tolist() != rows:
        raise ValueError("csv.reader and pandas disagree on source records")
    typed = raw.copy()
    profiles = []
    for col in header:
        tokens = raw[col].str.strip()
        missing = tokens.isin(missing_tokens)
        nonempty = tokens.mask(missing)
        if col == spec["date_column"]:
            typed[col] = pd.to_datetime(nonempty, format="%Y-%m-%d", errors="coerce")
            # Require the stated source format rather than accepting loose dates.
            strict = tokens.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
            typed[col] = typed[col].mask(~strict & ~missing)
        elif col in spec["numeric_columns"]:
            typed[col] = pd.to_numeric(nonempty, errors="coerce")
        else:
            typed[col] = nonempty.astype("string")
        invalid = ~missing & typed[col].isna()
        nonfinite = 0
        if col in spec["numeric_columns"]:
            values = typed[col].to_numpy(dtype=float, na_value=np.nan)
            nonfinite = int(np.isinf(values).sum())
        profiles.append({
            "source": spec["id"], "column": col, "raw_dtype": "string",
            "parsed_dtype": str(typed[col].dtype), "rows": len(raw),
            "missing": int(missing.sum()), "missing_rate": float(missing.mean()),
            "missing_tokens_seen": json.dumps(tokens[missing].value_counts().to_dict()),
            "invalid_nonmissing_tokens": int(invalid.sum()), "infinite": nonfinite,
            "whitespace_cells": int(raw[col].ne(tokens).sum()),
        })
    metadata = {
        "source": spec["id"], "rows": len(raw), "columns": len(header),
        "encoding": "UTF-8 compatible; ASCII is also valid UTF-8",
        "utf8_bom": payload.startswith(b"\xef\xbb\xbf"), "delimiter": ",",
        "crlf_count": payload.count(b"\r\n"), "lf_count": payload.count(b"\n"),
        "header_line": spec["skiprows"] + 1, "preamble": preamble,
        "duplicate_raw_rows_extra": int(raw.duplicated().sum()),
        "duplicate_parsed_keys_extra": int(typed.duplicated(spec["key_columns"]).sum()),
        "missing_key_rows": int(typed[spec["key_columns"]].isna().any(axis=1).sum()),
        "parser_agreement": True,
    }
    return raw, typed, pd.DataFrame(profiles), metadata, pd.Series(lines, index=raw.index)


def summarize_series(raw: pd.DataFrame, frame: pd.DataFrame, spec: dict):
    """Audit chronology inside each market; never assume file order is time order."""
    groups = (frame.groupby(spec["group_column"], sort=True, dropna=False)
              if spec["group_column"] else [("TSX", frame)])
    result = []
    for label, group in groups:
        dates = group[spec["date_column"]]
        ordered = group.sort_values(spec["date_column"])
        gaps = ordered[spec["date_column"]].diff().dt.days
        price = group[spec["price_column"]]
        record = {
            "source": spec["id"], "series": str(label),
            "market": spec["markets"].get(str(label), "UNMAPPED"), "rows": len(group),
            "date_min": str(dates.min().date()), "date_max": str(dates.max().date()),
            "sorted_in_input": bool(dates.is_monotonic_increasing),
            "backward_date_steps": int(dates.diff().lt(pd.Timedelta(0)).sum()),
            "weekend_rows": int(dates.dt.dayofweek.ge(5).sum()),
            "max_observed_date_gap_days": int(gaps.max()) if gaps.notna().any() else None,
            "duplicate_raw_rows_extra": int(raw.loc[group.index].duplicated().sum()),
            "duplicate_keys_extra": int(group.duplicated(spec["key_columns"]).sum()),
            "missing_prices": int(price.isna().sum()),
            "nonpositive_prices": int(price.le(0).sum()),
            "price_min": float(price.min()), "price_max": float(price.max()),
            "missing_by_column": {c: int(group[c].isna().sum()) for c in group.columns},
            "identifiers": {c: sorted(group[c].dropna().astype(str).unique().tolist())
                            for c in spec["identifier_columns"]},
        }
        if "prchd" in group:
            record["close_outside_reported_low_high"] = int(
                ((group.prccd < group.prcld) | (group.prccd > group.prchd)).sum())
            record["high_below_low"] = int((group.prchd < group.prcld).sum())
        if spec["id"] == "cfmrc":
            rel = ordered[spec["numeric_columns"][0]]
            record["relative_trade_day_nonunit_steps"] = int(rel.diff().dropna().ne(1).sum())
        result.append(record)
    return result


def compare_prices(left: pd.DataFrame, right: pd.DataFrame, tolerance: float):
    """Compare dates and prices; nonfinite pairs are not comparable or equal."""
    merged = left.merge(right, on="date", how="outer", validate="one_to_one",
                        suffixes=("_export", "_cfmrc"), indicator=True).sort_values("date")
    finite = np.isfinite(merged.price_export) & np.isfinite(merged.price_cfmrc)
    matched = merged["_merge"].eq("both")
    merged["comparable"] = matched & finite
    merged["absolute_difference"] = (merged.price_export - merged.price_cfmrc).abs()
    merged["above_tolerance"] = merged.comparable & merged.absolute_difference.gt(tolerance)
    stats = {
        "shared_dates": int(matched.sum()), "comparable_price_pairs": int(merged.comparable.sum()),
        "shared_dates_with_unavailable_price": int((matched & ~finite).sum()),
        "above_tolerance": int(merged.above_tolerance.sum()), "absolute_tolerance": tolerance,
        "max_absolute_difference": float(merged.loc[merged.comparable, "absolute_difference"].max()),
    }
    return stats, merged


def audit_project(root: Path, config: dict) -> dict:
    """Return auditable summaries and local detail tables without touching inputs."""
    if config["phase"] != "phase0" or config["allow_model_fitting"] or config["allow_next_experiment"]:
        raise ValueError("This entry point is restricted to the authorized Phase 0 audit")
    before = verify_inputs(root, config)
    frames, profiles, metadata, series, missing_rows, flags = {}, [], [], [], [], []
    for spec in config["sources"]:
        raw, typed, profile, info, lines = read_source(
            root / spec["raw_path"], spec, config["missing_tokens"])
        if profile.invalid_nonmissing_tokens.sum() or profile.infinite.sum() or info["missing_key_rows"]:
            raise ValueError(f"Invalid typed values or missing keys in {spec['id']}; inspect source")
        if info["duplicate_parsed_keys_extra"]:
            raise ValueError(f"Ambiguous date keys in {spec['id']}; no automatic deduplication")
        frames[spec["id"]] = typed
        profiles.append(profile)
        metadata.append(info)
        series.extend(summarize_series(raw, typed, spec))
        absent = typed[spec["price_column"]].isna()
        selected = raw.loc[absent, spec["key_columns"]].copy()
        selected.insert(0, "source", spec["id"])
        selected.insert(1, "source_line", lines[absent])
        missing_rows.append(selected)
        # Keep anomalous source records visible with provenance; never repair them.
        date_col = spec["date_column"]
        flag_masks = {"weekend_date": typed[date_col].dt.dayofweek.ge(5), "missing_price": absent}
        for col in spec["positive_columns"]:
            flag_masks[f"nonpositive:{col}"] = typed[col].le(0).fillna(False)
        for reason, mask in flag_masks.items():
            for idx in typed.index[mask]:
                flags.append({"source": spec["id"], "source_line": int(lines[idx]),
                              "date": raw.at[idx, date_col],
                              "series": raw.at[idx, spec["group_column"]] if spec["group_column"] else "TSX",
                              "reason": reason, "raw_price": raw.at[idx, spec["price_column"]]})
    export, cfmrc = frames["index_export"], frames["cfmrc"]
    ca = export.loc[export.tic.eq("CI0051"), ["datadate", "prccd"]].copy()
    ca.columns = ["date", "price"]
    ca2 = cfmrc.iloc[:, [0, 2]].copy()
    ca2.columns = ["date", "price"]
    comparison, detail = compare_prices(ca, ca2, config["price_comparison_absolute_tolerance"])
    us = export.loc[export.tic.eq("I0003"), ["datadate", "prccd"]].copy()
    us.columns = ["date", "price"]
    calendars, calendar_details = [], []
    for name, candidate in [("CA_export", ca), ("CA_cfmrc", ca2)]:
        begin, end = max(us.date.min(), candidate.date.min()), min(us.date.max(), candidate.date.max())
        us_dates = set(us.loc[us.date.between(begin, end), "date"])
        ca_dates = set(candidate.loc[candidate.date.between(begin, end), "date"])
        valid_us = set(us.loc[us.price.notna() & us.date.between(begin, end), "date"])
        valid_ca = set(candidate.loc[candidate.price.notna() & candidate.date.between(begin, end), "date"])
        calendars.append({"pair": f"US_export__{name}", "overlap_start": str(begin.date()),
                          "overlap_end": str(end.date()), "common_record_dates": len(us_dates & ca_dates),
                          "common_nonmissing_price_dates": len(valid_us & valid_ca),
                          "us_only_dates_in_overlap": len(us_dates - ca_dates),
                          "ca_only_dates_in_overlap": len(ca_dates - us_dates)})
        for side, dates in [("US_only", us_dates - ca_dates), ("CA_only", ca_dates - us_dates)]:
            calendar_details.extend({"pair": name, "side": side, "date": str(d.date())}
                                    for d in sorted(dates))
    after = verify_inputs(root, config)
    if before != after:
        raise ValueError("Input changed during audit")
    return {"summary": {"phase": "phase0", "sources": metadata, "series": series,
                        "ca_source_comparison": comparison, "calendars": calendars,
                        "input_integrity": before},
            "columns": pd.concat(profiles, ignore_index=True),
            "comparison": detail, "calendar_detail": pd.DataFrame(calendar_details),
            "missing_prices": pd.concat(missing_rows, ignore_index=True),
            "flags": pd.DataFrame(flags, columns=["source", "source_line", "date", "series", "reason", "raw_price"])}
