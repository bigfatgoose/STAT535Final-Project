# GitHub 上传前审阅清单

日期：2026-11-28（America/Vancouver）。目标：`bigfatgoose/STAT535Final-Project`。

**上传前核验已完成：用户审阅本清单后回复“确认”，并完成 GitHub 登录。2026-11-28 已将原先 Public 的空仓库改为 Private，设置页明确显示“currently private”；Git 认证成功，远端尚无分支。下列 121 个文件获准上传，原始数据与逐行输出继续留在本地。**

## 本次整理

- 保留全部既有实验代码、配置、源 Notebook、原始输入和实验结果的字节内容；仅调整 Git 忽略规则、项目说明和上传辅助文件。
- 直接依赖和完整锁文件沿用已验证版本；本次 pip check 通过，没有升级包。
- 原始数据、逐行派生数据及执行版 Notebook 留本地；仓库快照含无输出的 5 个源 Notebook。
- 63 份审阅结果文件包含 12 张科学图、汇总统计、拟合参数、阶段报告、历史验证证据和 1 份教师讨论 Word 文档。图表仍是来源数据的派生展示，仅拟上传至私有仓库，不代表有公开分发许可。
- 历史隐私检查、报告 README 和运行清单可能描述当时“全部结果本地保存”的规则；保持原文件不变。当前发布范围以本清单及根 README 为准。
- Word 材料是实验二结束时的历史进展稿；当前进展以 Experiment 3a 报告为准。

## 文件数量与体积

初始目录：27,375 文件，551,488,084 字节（约 526 MiB）；其中虚拟环境 27,192 文件，506,040,971 字节。最大本地文件为 `data/interim/experiment1/cleaning_trace.csv`，7,535,396 字节（约 7.19 MiB）。初始没有任何超过 50 MiB 的文件。

GitHub 对单文件超过 50 MiB 提醒，超过 100 MiB 阻止；网页上传另有 25 MiB 限制。依据：[GitHub 官方说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。本项目不需要 Git LFS。

准备提交 **121 个文件**。分类如下（根目录含说明、环境锁和忽略规则）：

| 目录 | 文件数 |
| --- | ---: |
| `(root)` | 7 |
| `configs` | 6 |
| `data` | 2 |
| `docs` | 4 |
| `notebooks` | 5 |
| `reports` | 64 |
| `scripts` | 16 |
| `src` | 12 |
| `tests` | 5 |

## 明确排除，全部保留在本地

- `.venv/`、Python/Jupyter/Matplotlib 缓存、编译文件、临时文件、`.Rhistory`、Office `~$` 锁文件。
- 根目录两份原始 CSV、`Project Proposal.pdf`、`data/raw/` 原件副本、`docs/source/` 提案副本。
- `data/interim/` 和 `data/processed/` 全部逐行清洗、价格、收益、方差和残差数据。
- 所有 `*.executed.ipynb`；源 Notebook 保留且不改写。
- 逐区间评分 `reports/tables/experiment2/interval_log_scores.csv` 和 `reports/tables/experiment3a/interval_log_scores.csv`。
- `reports/tables/experiment1/extreme_observations.csv`，以及原始记录、缺失价格、日历和来源差异明细。
- 未在下列允许清单出现的其他报告/审计文件，安装日志、本机环境记录、历史隐私/图形检查及本次本地预检备份。
- `.env*`、私钥、凭据文件等；没有发现并允许提交此类文件。模式扫描不能保证识别所有形式的敏感信息。

逐文件排除明细（包含环境文件）保存在本地 `reports/github_preflight/excluded_files.txt`，不会提交。`reports/github_preflight/protected_before.json` 保存整理前的保护对象哈希。

## 准备提交的完整路径

```text
.gitignore
.python-version
AGENTS.md
EXPERIMENT_PLAN.md
README.md
configs/calendar_audit.json
configs/experiment1.json
configs/experiment1_proposed.json
configs/experiment2.json
configs/experiment3a.json
configs/phase0.json
data/README.md
data/raw/README.md
docs/DATA_DICTIONARY.md
docs/DECISIONS.md
docs/GITHUB_UPLOAD_REVIEW.md
docs/source/README.md
notebooks/00_project_initialization.ipynb
notebooks/01_data_cleaning_eda.ipynb
notebooks/02_marginals_and_copulas.ipynb
notebooks/03a_garch_copula_diagnostics.ipynb
notebooks/EXPERIMENT_TEMPLATE.ipynb
reports/README.md
reports/calendar_audit/CALENDAR_AUDIT_REPORT.md
reports/calendar_audit/duration_counts.csv
reports/calendar_audit/interval_patterns.csv
reports/calendar_audit/monthly_counts.csv
reports/calendar_audit/summary.json
reports/calendar_audit/validation.json
reports/calendar_audit/yearly_counts.csv
reports/experiment1/EXPERIMENT1_REPORT.md
reports/experiment1/future_split_candidate.json
reports/experiment1/notebook_validation.json
reports/experiment1/run_manifest.json
reports/experiment1/unit_tests.txt
reports/experiment1/validation.json
reports/experiment2/EXPERIMENT2_REPORT.md
reports/experiment2/fits.json
reports/experiment2/notebook_validation.json
reports/experiment2/run_manifest.json
reports/experiment2/sample_split.json
reports/experiment2/unit_tests.txt
reports/experiment2/validation.json
reports/experiment3a/EXPERIMENT3A_REPORT.md
reports/experiment3a/fits.json
reports/experiment3a/notebook_validation.json
reports/experiment3a/run_manifest.json
reports/experiment3a/unit_tests.txt
reports/experiment3a/validation.json
reports/figures/experiment1/01_return_series.png
reports/figures/experiment1/02_empirical_distributions.png
reports/figures/experiment1/03_joint_scatter.png
reports/figures/experiment1/04_autocorrelation.png
reports/figures/experiment2/evaluation_scores.png
reports/figures/experiment2/finite_tail_comparison.png
reports/figures/experiment2/qq_evaluation.png
reports/figures/experiment2/qq_train.png
reports/figures/experiment3a/conditional_volatility.png
reports/figures/experiment3a/evaluation_scores.png
reports/figures/experiment3a/predictive_tail_calibration.png
reports/figures/experiment3a/rolling_dependence.png
reports/meeting_notes/project_progress_for_instructor_2026-11-27.docx
reports/phase0/PHASE0_AUDIT.md
reports/phase0/column_audit.csv
reports/phase0/notebook_validation.json
reports/phase0/unit_tests.txt
reports/phase0/validation.json
reports/tables/experiment1/acf.csv
reports/tables/experiment1/calendar_interval_counts.csv
reports/tables/experiment1/correlations.csv
reports/tables/experiment1/descriptive_stats.csv
reports/tables/experiment1/diagnostics.csv
reports/tables/experiment1/sample_flow.csv
reports/tables/experiment2/alignment_sensitivity.csv
reports/tables/experiment2/empirical_finite_tails.csv
reports/tables/experiment2/joint_models.csv
reports/tables/experiment2/margin_fits.csv
reports/tables/experiment2/model_finite_tails.csv
reports/tables/experiment3a/empirical_rank_tails.csv
reports/tables/experiment3a/garch_parameters.csv
reports/tables/experiment3a/joint_models.csv
reports/tables/experiment3a/model_finite_tails.csv
reports/tables/experiment3a/predictive_tail_calibration.csv
reports/tables/experiment3a/residual_diagnostics.csv
reports/tables/experiment3a/rolling_dependence.csv
reports/tables/experiment3a/time_blocks.csv
requirements-lock.txt
requirements.txt
scripts/audit_calendar_alignment.py
scripts/build_experiment2_notebook.py
scripts/build_experiment3a_notebook.py
scripts/check_experiment1.py
scripts/check_experiment2.py
scripts/check_experiment3a.py
scripts/check_git_snapshot.py
scripts/check_phase0.py
scripts/execute_experiment1_notebook.py
scripts/execute_experiment2_notebook.py
scripts/execute_experiment3a_notebook.py
scripts/execute_phase0_notebook.py
scripts/run_experiment1.py
scripts/run_experiment2.py
scripts/run_experiment3a.py
scripts/run_phase0.py
src/tailrisk/__init__.py
src/tailrisk/audit.py
src/tailrisk/calendar_audit.py
src/tailrisk/distributions.py
src/tailrisk/eda.py
src/tailrisk/eda_plots.py
src/tailrisk/experiment1.py
src/tailrisk/experiment2.py
src/tailrisk/experiment2_outputs.py
src/tailrisk/experiment3a.py
src/tailrisk/experiment3a_outputs.py
src/tailrisk/garch.py
tests/reference_math.py
tests/test_audit.py
tests/test_distributions.py
tests/test_eda.py
tests/test_garch.py
```

## 本地核对和后续上传

暂存之后运行 `python scripts/check_git_snapshot.py`：直接读取 Git index 中的 blob，检查单文件大小、原始文件内容哈希、原始/逐行数据路径、Notebook 输出、DOCX 嵌入对象及常见凭据模式。此命令不会拟合模型或上传。

本地 commit 使用用户提供的邮箱和 GitHub 用户名；邮箱会成为提交元数据，私有仓库有权限的成员可见。

后续须先确认目标 Private 状态和远端分支，避免覆盖远端已有内容。仅在用户审阅后推送；不 force push，不自动修改可见性为 Public，不上传原始数据。GitHub 整理不授权开展后续研究实验。
