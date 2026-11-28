"""Experiment 1 orchestration, local artifacts and a Chinese research report."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .audit import sha256, verify_inputs
from .eda import prepare_analysis


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"]*len(headers)) + "|"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def p_text(value):
    return "数值下溢（不表示精确零）" if value == 0 else f"{value:.3e}"


def write_report(result, config, path):
    """All numerical claims are generated from actual tables, never placeholders."""
    joint, flow = result["joint"], result["flow"]
    ca_audit = result["audit"]["summary"]["ca_source_comparison"]
    corr = result["correlations"].loc[result["correlations"].return_type.eq("log_return")].set_index("method")
    rejected = int(result["diagnostics"].reject_holm_005.sum())
    breaks = int(joint.interval_start.iloc[1:].reset_index(drop=True).ne(
        joint.interval_end.iloc[:-1].reset_index(drop=True)).sum())
    lines = ["# Experiment 1：数据清洗与探索性统计", "",
             "范围：用户已授权的数据整理、收益构造、描述统计、同期相关、ACF、Ljung–Box 与 ARCH-LM。"
             "未拟合概率分布、Copula、GARCH 或 MCMC。正确性证据另见本目录 `validation.json` 和 `notebook_validation.json`。", "",
             "## 1. 研究问题和预设参数", "",
             "问题：两市场收益是否表现出偏态、高样本峰度、同期关联与时间依赖，从而为后续已约定模型比较提供探索性依据？",
             "美国使用 I0003/prccd，加拿大使用 CFMRC/ind1；两者按价格指数研究口径计算，未计股息和汇率。"
             "原始数据库下载凭证及确切币种元数据仍未补齐，因此结论以当前数据口径为条件。",
             "配置为 `configs/experiment1.json`；主种子 20261127。实际数据计算无随机抽样；固定子流仅用于合成正确性检查。"
             "统计检验预设滞后 5、10、20，显著性水平 0.05，18 项检验整体采用 Holm 校正。", "",
             "## 2. 数据整理和样本流", "",
             "全部原件和归档哈希在读取前后验证，分析只写派生文件。先按市场和日期稳定排序，再差分。"
             "每个端点保留来源文件、原始行号、日期和价格。主来源中没有需插补的价格，未删除价格记录、缩尾或剔除极端收益。",
             markdown_table(["市场", "价格记录", "首条无前值", "其他无效收益", "有效原生收益", "联合配对", "结束日未配对", "起始日不同"],
                 [[r.market, r.selected_price_rows, r.first_rows_without_return, r.other_invalid_returns,
                   r.valid_native_returns, r.joint_paired_returns, r.unmatched_end_dates, r.mismatched_start_dates]
                  for r in flow.itertuples()]), "",
             "上述结束日未配对计数包含两市场覆盖起始时间不同带来的记录，不可全部称为节假日差异。"
             "每市场：价格数 = 首条无前值 + 其他无效收益 + 有效原生收益；有效原生收益 = 联合配对 + 结束日未配对 + 起始日不同。",
             f"联合样本共有 {len(joint):,} 个完全匹配区间，从 {joint.interval_start.min().date()} 至 {joint.interval_end.max().date()}。"
             f"其相邻配对行之间有 {breaks} 处区间不连续，不能把该表直接连乘为完整财富路径。",
             f"加拿大备用来源仍保留 {int(result['backup'].missing_price.sum())} 个缺失价格和 "
             f"{int(result['backup'].weekend_record.sum())} 条周末记录，仅作审计；"
             f"双来源共有 {ca_audit['comparable_price_pairs']:,} 对有效价格，{ca_audit['above_tolerance']} 对差异超过 "
             f"{ca_audit['absolute_tolerance']} 指数点，最大差异 {ca_audit['max_absolute_difference']:.2f} 点。未将备用来源拼入主样本。", "",
             "## 3. 数学定义与实现", "",
             "- 简单收益：R_t=P_t/P_(t-1)-1；对数收益：r_t=log(P_t/P_(t-1))，满足 expm1(r_t)=R_t。",
             "- 单市场使用原生观测序列的相邻价格；缺失价会阻断两侧收益，不先删缺失再差分。无完整交易所日历，不能独立证明所有交易日期均已覆盖。",
             "- 联合收益以 (interval_start, interval_end) 为双键匹配。另存共同价格端点表供未来获准的路径构造参考，本实验没有构造或评估回撤。",
             "- 均值为样本平均，标准差分母为 n-1；偏度与 Fisher 超额峰度采用偏差校正；分位数使用线性插值。所有计算以小数为单位。",
             "- ACF(k)=Σ_(t=k+1)^n(x_t-x̄)(x_(t-k)-x̄)/Σ_(t=1)^n(x_t-x̄)^2，使用 adjusted=False。",
             "- Ljung–Box：Q(m)=n(n+2)Σ_(k=1)^m ACF(k)^2/(n-k)，model_df=0，参考自由度 m。H0 为前 m 阶自相关均为零。",
             "- 对 e_t=r_t-r̄ 的平方作 ARCH 辅助回归：e_t²=a+Σ_(k=1)^m b_k e_(t-k)²+u_t。"
             "H0 为 b_1=...=b_m=0。n_eff=n-m，采用 ddof=1，LM=(n_eff-1)R_aux²，参考自由度 m。此步骤不是 GARCH 拟合。", "",
             "## 4. 描述统计", "", "以下为各市场完整原生样本的对数收益。日均值和标准差以百分比显示；偏度、超额峰度无单位。"]
    for sample, title in [("native_full", "完整原生样本"), ("native_common_calendar_span", "相同日历覆盖范围的补充描述（各自原生日历）")]:
        selected = result["descriptive"].loc[result["descriptive"]["sample"].eq(sample) & result["descriptive"].return_type.eq("log_return")]
        lines += ["", f"### {title}", "", markdown_table(
            ["市场", "n", "区间起点至终点", "均值 %", "标准差 %", "偏度", "超额峰度", "1%分位 %", "99%分位 %"],
            [[r.market, r.n, f"{r.interval_start_min} 至 {r.interval_end_max}", f"{100*r.mean:.4f}",
              f"{100*r.std_ddof1:.4f}", f"{r.skew_bias_corrected:.3f}", f"{r.excess_kurtosis_bias_corrected:.3f}",
              f"{100*selected.loc[idx, 'q_0.01']:.3f}", f"{100*selected.loc[idx, 'q_0.99']:.3f}"]
             for idx, r in zip(selected.index, selected.itertuples())])]
    lines += ["", "完整原生样本的加拿大历史更长，因此另列共同日历覆盖范围，避免把时期差异误认为纯粹的市场差异。"
              "该补充表不增加统计检验；简单收益及所有预设分位数见 `descriptive_stats.csv`。",
              "样本负偏度和较高超额峰度提示左侧极端变动及非正态形态，支持后续比较 Gaussian/Student-t 的研究动机。"
              "样本峰度不是总体尾部指数，也不能证明 Student-t 正确；条件异方差和结构变化也可能产生高峰度。", "",
              "### 极端观测（保留，未用于删除规则）", ""]
    tails = []
    for market, g in result["native"].groupby("market"):
        for label, idx in [("最小", g.simple_return.idxmin()), ("最大", g.simple_return.idxmax())]:
            row = g.loc[idx]
            tails.append([market, label, f"{row.interval_start.date()} → {row.interval_end.date()}",
                          f"{100*row.simple_return:.3f}%", row.end_source_line])
    lines += [markdown_table(["市场", "简单收益", "实际区间", "数值", "原始终点行号"], tails), "",
              "这些日期和值来自本地记录，未用外部新闻进行事件归因。", "",
              "## 5. 同期关联", "",
              markdown_table(["收益类型", "方法", "n", "相关系数"],
                             [[r.return_type, r.method, r.n, f"{r.correlation:.6f}"] for r in result["correlations"].itertuples()]), "",
              f"完全匹配区间的对数收益 Pearson 相关为 {corr.loc['pearson','correlation']:.4f}，"
              f"Spearman 相关为 {corr.loc['spearman','correlation']:.4f}，显示明显正向同期关联。"
              "Pearson 衡量线性关系，Spearman 衡量秩关系；它们不是尾部依赖系数，也不说明因果关系。"
              "简单和对数收益是严格单调变换，因此 Spearman 相同是预期性质。", "",
              "## 6. 时间依赖与检验", "",
              markdown_table(["市场", "检验", "输入", "m", "有效 n", "统计量", "原始 p", "Holm p", "拒绝 H0"],
                  [[r.market, r.test, r.transform, r.lag, r.n_eff, f"{r.statistic:.3f}",
                    p_text(r.p_raw), p_text(r.p_holm_18), "是" if r.reject_holm_005 else "否"]
                   for r in result["diagnostics"].itertuples()]), "",
              f"在预设的 18 项检验中，{rejected} 项在 Holm 校正后低于 0.05。"
              "数值下溢只表示计算得到的尾概率极小，不能写成数学上 p=0。"]
    for market in ["US", "CA"]:
        values = result["acf"].loc[result["acf"].market.eq(market) & result["acf"].lag.gt(0)]
        r = values.loc[values["transform"].eq("log_return")]
        s = values.loc[values["transform"].eq("centered_log_return_squared")]
        lines.append(f"- {market}: 收益一阶 ACF={r.loc[r.lag.eq(1),'acf'].iloc[0]:.4f}，"
                     f"1–20 阶最大绝对 ACF={r.acf.abs().max():.4f}；中心化收益平方一阶 ACF={s.loc[s.lag.eq(1),'acf'].iloc[0]:.4f}。")
    lines += ["", "必须结合效应大小解释显著性：大样本可能检出较小的收益自相关。收益平方的依赖和 ARCH-LM 拒绝结果"
              "为波动聚集提供探索性证据，但不能据此认定某个 GARCH 模型正确。Ljung–Box 和 ARCH-LM 的常规渐近参考分布"
              "依赖条件，厚尾、异方差、长期非平稳会影响 p 值的准确性；Holm 处理多重比较，不能修复单项检验的近似失效。", "",
              "## 7. 图形", "",
              "![收益时序](../figures/experiment1/01_return_series.png)", "",
              "![经验分布](../figures/experiment1/02_empirical_distributions.png)", "",
              "![同期散点](../figures/experiment1/03_joint_scatter.png)", "",
              "![ACF](../figures/experiment1/04_autocorrelation.png)", "",
              "图中使用英文标签以避免本机中文字体缺失；横轴为原生观测步或标注的实际日期。ACF 虚线仅为 IID 参考带，"
              "不是厚尾稳健或多重比较校正的置信带。所有图均保留完整观测范围，没有截除真实尾部值。", "",
              "## 8. 未来时间划分与复现", "",
              f"仅为后续建模记录候选划分：联合区间前 {result['split']['train_n']:,} 条为训练候选，后 "
              f"{result['split']['test_n']:,} 条为评估候选。训练结束日 {result['split']['train_last_interval_end']}，"
              f"评估首区间 {result['split']['test_first_interval_start']} 至 {result['split']['test_first_interval_end']}。",
              "本次 EDA 已查看全样本，包括候选评估期，因此不能宣称它是完全未触及的盲测集。没有在它上面拟合或选择模型。"
              "若后续采用共同端点路径，须按已批准方案重新明确路径连续性和训练边界，不能直接沿用有间断的联合收益表。", "",
              "在项目根目录执行：", "", "```bash", ".venv/bin/python scripts/run_experiment1.py",
              ".venv/bin/python scripts/check_experiment1.py", ".venv/bin/python scripts/execute_experiment1_notebook.py", "```", "",
              "输入哈希、配置与代码哈希、包版本、运行时间和生成文件哈希在 `run_manifest.json`；"
              "派生数据在 `data/interim/experiment1/`、`data/processed/experiment1/`，统计表在 `reports/tables/experiment1/`。", "",
              "## 9. 局限性和口试要点", "",
              "1. 价格收益不含股息，本币数据未计汇率，不代表实际跨币种投资者的总回报。",
              "2. 相同日历起止日期不保证两市场完全相同的收盘时刻；没有完整交易所日历，未知缺失日期仍可能未被发现。",
              "3. 加拿大来源冲突未消除，备用序列周末记录未修正；保留真实记录不等于独立证明其数值正确。",
              "4. 长期样本跨多个时期，统计量是混合时期的描述，不能自动视作未来稳定参数。",
              "5. 样本峰度、相关系数和 ARCH 检验不构成特定边缘分布、Copula 或 GARCH 的有效性证明。",
              "6. 联合匹配减少样本，可能改变可比区间的组成；未配对记录仍保留在原生日历分析中。", "",
              "口试可依次回答：为何先排序再差分；为何缺失阻断两侧收益；简单和对数收益如何转换；"
              "为何联合分析要匹配两个端点；收益自相关与平方收益自相关有什么区别；为何小 p 值不等于大效应；"
              "为何高样本峰度不能直接选定 Student-t；为何候选评估期不能称作盲测。", "",
              "**本实验结束后停止，等待用户确认 Experiment 2。**", "",
              "方法接口：[Ljung–Box](https://www.statsmodels.org/v0.14.4/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html)、"
              "[ARCH-LM](https://www.statsmodels.org/v0.14.4/generated/statsmodels.stats.diagnostic.het_arch.html)、"
              "[ACF](https://www.statsmodels.org/v0.14.4/generated/statsmodels.tsa.stattools.acf.html)。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(root: Path, return_results: bool = False):
    started = time.perf_counter()
    config_file, source_file = root/"configs/experiment1.json", root/"configs/phase0.json"
    config = json.loads(config_file.read_text())
    source_config = json.loads(source_file.read_text())
    if Path(sys.prefix).resolve() != (root/".venv").resolve():
        raise RuntimeError("Use the project .venv")
    result = prepare_analysis(root, config, source_config)
    dirs = {key: root/config[key] for key in ["output_dir", "table_dir", "figure_dir", "processed_dir", "interim_dir"]}
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    artifacts = []
    def save(frame, directory, name):
        path = dirs[directory]/name
        frame.to_csv(path, index=False, float_format="%.17g", date_format="%Y-%m-%d")
        artifacts.append(path)
    for key, name in [("trace", "cleaning_trace.csv"), ("backup", "ca_reference_prices.csv")]:
        save(result[key], "interim_dir", name)
    save(result["audit"]["comparison"], "interim_dir", "ca_source_comparison.csv")
    save(result["audit"]["calendar_detail"], "interim_dir", "source_calendar_differences.csv")
    save(result["audit"]["flags"], "interim_dir", "source_flagged_records.csv")
    for key, name in [("native", "native_returns.csv"), ("joint", "joint_returns.csv"), ("common_prices", "common_price_endpoints.csv")]:
        save(result[key], "processed_dir", name)
    for key, name in [("flow", "sample_flow.csv"), ("descriptive", "descriptive_stats.csv"),
                      ("correlations", "correlations.csv"), ("acf", "acf.csv"), ("diagnostics", "diagnostics.csv"),
                      ("extremes", "extreme_observations.csv"), ("intervals", "calendar_interval_counts.csv")]:
        save(result[key], "table_dir", name)
    for name, value in [("future_split_candidate.json", result["split"]), ("source_audit.json", result["audit"]["summary"])]:
        path = dirs["output_dir"]/name
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
        artifacts.append(path)
    from .eda_plots import make_figures
    artifacts.extend(make_figures(result, config, dirs["figure_dir"]))
    report = dirs["output_dir"]/"EXPERIMENT1_REPORT.md"
    write_report(result, config, report)
    artifacts.append(report)
    integrity = verify_inputs(root, source_config)
    code_files = [*sorted((root/"src/tailrisk").glob("*.py")), root/"scripts/run_experiment1.py"]
    manifest = {"status": "computed", "experiment": 1,
                "run_at": datetime.now(ZoneInfo("America/Vancouver")).isoformat(),
                "wall_seconds": time.perf_counter()-started,
                "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                "master_seed": config["master_seed"], "randomness_in_empirical_analysis": False,
                "configuration": config, "input_integrity": integrity,
                "config_sha256": sha256(config_file), "source_config_sha256": sha256(source_file),
                "requirements_lock_sha256": sha256(root/"requirements-lock.txt"),
                "code_sha256": {str(p.relative_to(root)): sha256(p) for p in code_files},
                "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
                "artifacts_sha256": {str(p.relative_to(root)): sha256(p) for p in artifacts},
                "next_experiment_executed": False}
    (dirs["output_dir"]/"run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
    return (manifest, result) if return_results else manifest
