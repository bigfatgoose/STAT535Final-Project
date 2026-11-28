"""Run only the authorized input audit from any working directory."""

import json
import platform
import sys
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tailrisk.audit import audit_project, sha256  # noqa: E402


def main():
    config_path = ROOT / "configs/phase0.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    result = audit_project(ROOT, config)
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    (output / "audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for key, filename in [("columns", "column_audit.csv"), ("comparison", "ca_source_comparison.csv"),
                          ("calendar_detail", "calendar_differences.csv"), ("missing_prices", "missing_price_records.csv"),
                          ("flags", "flagged_records.csv")]:
        result[key].to_csv(output / filename, index=False)
    environment = {
        "run_at": datetime.now(ZoneInfo(config["timezone"])).isoformat(),
        "python": sys.version, "executable": sys.executable,
        "prefix": sys.prefix, "base_prefix": sys.base_prefix,
        "isolated_venv": sys.prefix != sys.base_prefix,
        "platform": platform.platform(), "machine": platform.machine(),
        "master_seed": config["master_seed"], "randomness_used_in_phase0": False,
        "config_sha256": sha256(config_path),
        "audit_code_sha256": sha256(ROOT / "src/tailrisk/audit.py"),
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    lines = ["# Phase 0 原始数据审计", "", "此报告由 `scripts/run_phase0.py` 生成；未计算收益率或拟合模型。",
             "原始输入和归档副本在读取前后均通过 SHA-256 校验。", "",
             "## 数据序列", "", "| 来源 / 市场 | 行数 | 日期范围 | 缺失价格 | 原始排序 |",
             "|---|---:|---|---:|---|"]
    for s in summary["series"]:
        lines.append(f"| {s['source']} / {s['series']} ({s['market']}) | {s['rows']} | "
                     f"{s['date_min']} 至 {s['date_max']} | {s['missing_prices']} | {s['sorted_in_input']} |")
    lines += ["", "## 列类型与缺失", "", "CSV 原生为文本；以下类型为显式解析后的视图，原始字符串保留。", "",
              "| 来源 | 字段 | 解析类型 | 缺失 | 缺失比例 | 非空非法值 |", "|---|---|---|---:|---:|---:|"]
    for row in result["columns"].to_dict("records"):
        lines.append(f"| {row['source']} | {row['column']} | {row['parsed_dtype']} | {row['missing']} | "
                     f"{row['missing_rate']:.2%} | {row['invalid_nonmissing_tokens']} |")
    c = summary["ca_source_comparison"]
    lines += ["", "## 加拿大价格来源比对", "",
              f"共有 {c['shared_dates']} 个共同记录日期，其中 {c['comparable_price_pairs']} 对价格均可用；"
              f"{c['shared_dates_with_unavailable_price']} 个共同日期缺少一侧价格。",
              f"采用绝对容差 {c['absolute_tolerance']} 指数点，{c['above_tolerance']} 对超出容差，"
              f"最大绝对差异 {c['max_absolute_difference']:.2f} 指数点。该容差仅用于审计标记。",
              "未决定哪个来源正确，未替换、拼接或删除差异记录。明细见 `ca_source_comparison.csv`。", "",
              "## 日期覆盖", "", "| 配对 | 重叠区间 | 共同记录日期 | 共同有效价格日期 | 仅美国 | 仅加拿大 |",
              "|---|---|---:|---:|---:|---:|"]
    for c in summary["calendars"]:
        lines.append(f"| {c['pair']} | {c['overlap_start']} 至 {c['overlap_end']} | {c['common_record_dates']} | "
                     f"{c['common_nonmissing_price_dates']} | {c['us_only_dates_in_overlap']} | {c['ca_only_dates_in_overlap']} |")
    lines += ["", "## 结构与有效性检查", ""]
    for info in summary["sources"]:
        lines.append(f"- {info['source']}: 表头第 {info['header_line']} 行；{info['rows']} 行 × {info['columns']} 列；"
                     f"额外完全重复行 {info['duplicate_raw_rows_extra']}；额外重复主键 {info['duplicate_parsed_keys_extra']}；"
                     f"缺失主键 {info['missing_key_rows']}；标准库与 pandas 全部单元格读取一致。")
    for s in summary["series"]:
        lines.append(f"- {s['source']}/{s['series']}: 逆序跳转 {s['backward_date_steps']}；周末记录 {s['weekend_rows']}；"
                     f"非正价格 {s['nonpositive_prices']}；最大观测日期间隔 {s['max_observed_date_gap_days']} 天。")
        if "close_outside_reported_low_high" in s:
            lines.append(f"  收盘价超出 high/low 范围 {s['close_outside_reported_low_high']} 条，high < low {s['high_below_low']} 条。")
    weekends = result["flags"].loc[result["flags"].reason.eq("weekend_date")]
    if not weekends.empty:
        lines += ["", "周末记录须查证来源，当前不删除："]
        for row in weekends.to_dict("records"):
            lines.append(f"- {row['source']} / {row['series']}: {row['date']}，原始第 {row['source_line']} 行，价格 {row['raw_price']}。")
    lines += ["", "## 解释边界与下一阶段", "",
              "- 文件中的指数水平不是已经计算好的收益率。指数单位、价格/总回报口径、币种和供应商定义须先确认。",
              "- CFMRC 第一行为说明，读取时显式 skiprows=1。两市场指数导出文件中的标识必须保持字符串与前导零。",
              "- 日期集合差异不等于缺失交易日；未提供完整交易日历，不能把节假日视作坏数据。",
              "- 日期交集不保证收益率的起止区间一致。下一阶段须保留区间起点并核对两市场日历。",
              "- 1980 年代起始日期、来源差异、缺失字段、全样本结构变化和无汇率数据都会限制解释。",
              "- 详细方案见 `EXPERIMENT_PLAN.md`。Experiment 1 未执行，须用户确认后开始。", ""]
    (output / "PHASE0_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "audit_complete", "output": str(output),
                      "series_count": len(summary["series"]), "input_hash_checks": len(summary["input_integrity"])}, indent=2))


if __name__ == "__main__":
    main()
