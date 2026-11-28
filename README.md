# Non-Reversible Monte Carlo Methods for Joint Financial Tail-Risk Estimation

基于美国和加拿大指数历史数据，研究配置、期限、厚尾、同期与时间依赖对最大回撤风险的影响，并比较直接 Monte Carlo、可逆和非可逆条件采样方法。

**Phase 0、Experiment 1、日期对齐审计、Experiment 2 及获授权的 Experiment 3a 均已完成并通过检查。当前停在3a验收，剩余回撤/重采样比较未执行，Experiment 4–6 未获准执行。** 最新学习入口为 `notebooks/03a_garch_copula_diagnostics.ipynb`，含结果的本地执行版在 `reports/experiment3a/03a_garch_copula_diagnostics.executed.ipynb`，中文报告在 `reports/experiment3a/EXPERIMENT3A_REPORT.md`。原实验一、二结果继续保留。用户明确暂缓 Pareto。

## 项目结构

```text
STAT Final Project/
├── AGENTS.md                       # 范围、数据保护和逐实验确认规则
├── EXPERIMENT_PLAN.md              # 六个实验及 Experiment 1 详细计划
├── README.md
├── requirements.txt               # 精确固定的直接依赖
├── requirements-lock.txt          # 完整已解析环境，含间接依赖
├── .python-version                # 3.13.5
├── .gitignore
├── .venv/                         # 独立 Python 环境（本地）
├── configs/
│   ├── phase0.json                # 输入哈希、字段、种子、审计参数
│   ├── experiment1_proposed.json  # 保留的历史方案
│   ├── experiment1.json           # 保留的实验一参数
│   ├── calendar_audit.json        # 日期对齐补充审计
│   ├── experiment2.json           # 实验二参数、边界、起点、评估划分
│   └── experiment3a.json          # GARCH-Copula、时间区块与诊断参数
├── data/
│   ├── raw/                       # 原始 CSV 字节一致副本（本地）
│   ├── interim/experiment1/       # 完整清洗轨迹、来源核对与异常标记
│   ├── processed/experiment1/     # 原生收益、联合区间与共同价格端点
│   ├── processed/experiment2/     # 共同区间收益及来源、跨度和划分
│   └── processed/experiment3a/    # 条件方差、标准化残差及原区间标识
├── docs/
│   ├── source/                    # 原始提案归档（本地）
│   ├── DATA_DICTIONARY.md
│   └── DECISIONS.md
├── notebooks/
│   ├── 00_project_initialization.ipynb
│   ├── 01_data_cleaning_eda.ipynb
│   ├── 02_marginals_and_copulas.ipynb
│   ├── 03a_garch_copula_diagnostics.ipynb
│   └── EXPERIMENT_TEMPLATE.ipynb   # 无实验代码、无结果的讲解模板
├── scripts/
│   ├── run_phase0.py
│   ├── check_phase0.py
│   ├── execute_phase0_notebook.py
│   ├── run_experiment1.py
│   ├── check_experiment1.py
│   ├── execute_experiment1_notebook.py
│   ├── audit_calendar_alignment.py
│   ├── run_experiment2.py
│   ├── check_experiment2.py
│   ├── execute_experiment2_notebook.py
│   ├── run_experiment3a.py
│   ├── check_experiment3a.py
│   └── execute_experiment3a_notebook.py
├── src/tailrisk/                   # 审计、收益与 EDA、图形和报告函数
├── tests/                         # 合成边界案例和输入保护检查
└── reports/
    ├── phase0/                    # 审计表、来源差异、环境和验证记录
    ├── experiment1/               # 中文报告、运行清单、验证和本地执行版 Notebook
    ├── calendar_audit/            # 日期错位明细、计数和独立对账
    ├── experiment2/               # 六模型参数、中文报告和验证记录
    ├── experiment3a/              # GARCH-Copula报告、参数及验证
    ├── figures/experiment1/        # 四组科学图形
    ├── figures/experiment2/        # 训练/评估 Q-Q、评分和有限分位尾部
    ├── tables/experiment1/         # 描述、相关、ACF、诊断和样本流统计表
    ├── tables/experiment2/         # 边缘、联合、尾部、逐区间评分和口径敏感性
    ├── figures/experiment3a/       # 条件波动、滚动依赖、评分与校准图
    └── tables/experiment3a/        # 参数、四水平尾部、分块/滚动依赖及诊断
```

根目录原始的两份 CSV 和 `Project Proposal.pdf` 仍在原位，未移动、改写或删记录。归档副本与原件逐字节一致，由固定 SHA-256 验证。Git 版本仅包含代码、无输出源 Notebook、文档和经过清单审阅的结果；上图包含本地目录，并非每个文件都在仓库中。

## 实验设计与当前完成范围

| 阶段 | 主要内容 | 状态 |
| --- | --- | --- |
| Phase 0 | 不可变原件归档、字段与来源审计、环境固定 | 已完成 |
| Experiment 1 | 收益、描述统计、相关、ACF、Ljung–Box、ARCH-LM | 已完成，另有日期对齐审计 |
| Experiment 2 | Gaussian / Student-t / Tukey g-and-h 边缘 × Gaussian / t Copula；MLE/IFM、拟合与时间外评估 | 六个静态候选已完成 |
| Experiment 3 | 历史滚动、IID 历史重采样、IID Copula、GARCH-Copula | 仅 3a 的 GARCH-Copula 与时间变化诊断已完成；回撤路径比较待批准 |
| Experiment 4 | 权重、期限、最大回撤阈值与首次触及时间 | 未执行 |
| Experiment 5 | 平稳性、详细平衡、非可逆性、Poisson 方程与渐近方差 | 未执行 |
| Experiment 6 | Au & Beck (2001) Subset Simulation、MMA、可逆/非可逆条件采样与效率 | 未执行 |

研究主线尚未完成最终的最大回撤罕见事件估计或非可逆算法比较。Pareto/GPD、EVT、Importance Sampling、Bayesian inference 和 Vine Copula 不在当前执行范围。详细数学定义、实验参数与局限性见各 Notebook、报告及 `EXPERIMENT_PLAN.md`。

## 克隆私有仓库后

```bash
git clone https://github.com/bigfatgoose/STAT535Final-Project.git
cd STAT535Final-Project
```

此地址必须先确认已设为 **Private**。仓库中的源 Notebook 无输出；报告、63 份审阅结果文件（含 12 张 PNG）可直接阅读。完整上传清单见 `docs/GITHUB_UPLOAD_REVIEW.md`。这些派生图表仍反映来源数据，不意味着已取得公开分发许可。

完整重算需要通过许可允许的渠道取得三份原件，并恢复以下六个路径（每对必须字节一致）：

| 原件位置（项目根目录） | 归档副本位置 |
| --- | --- |
| `ilxm4iccbrpojgzs.csv` | `data/raw/ilxm4iccbrpojgzs.csv` |
| `cfmrc_pyU8OMHzpqgas1795649933_data.csv` | `data/raw/cfmrc_pyU8OMHzpqgas1795649933_data.csv` |
| `Project Proposal.pdf` | `docs/source/Project Proposal.pdf` |

预期 SHA-256 已固定在 `configs/phase0.json`。不要用相似下载替代、编辑数据来绕过哈希验证，也不要把这些原件提交到仓库。缺少原件时仍可阅读代码、Notebook 数学说明和已保存结果，但无法完整重算；部分输入完整性检查也会要求原件。

安装下述锁定环境后，复现顺序是 Phase 0 → Experiment 1 → 日期审计 → Experiment 2 → Experiment 3a。各阶段命令见下文，日期审计命令为 `python scripts/audit_calendar_alignment.py`。这些命令会重新生成本地派生数据和结果；要保留交付快照，应在另一个克隆目录重算。不会自动执行尚未批准的后续实验。

历史验证 JSON 和运行清单描述 2026-11-27 的实验快照，包含被排除文件的哈希和本机路径；它们不是新机器已验证成功的凭证。需完整重跑相应检查后才能声称复现成功。`reports/meeting_notes/` 的 Word 文档是实验二结束时的历史讨论材料，最新进展以 Experiment 3a 报告为准。

## 本机环境与启动

本机默认 `/usr/bin/python3` 是 3.9.6。项目选用已有 `/opt/anaconda3/bin/python`（3.13.5）建立 `.venv`，不继承 base 包，不修改系统或 Anaconda base。Codex 附带 Python 3.12.14 仅用于初始 PDF 阅读，不是项目执行环境。

在项目根目录打开终端：

```bash
cd "/Users/patry/Desktop/STAT Final Project"
source .venv/bin/activate
python --version
python -m pip check
python scripts/run_phase0.py
python scripts/check_phase0.py
python -m jupyterlab
```

Notebook 选择 **Python (STAT Final Project)**。内核安装在 `.venv/share/jupyter/kernels/`，不注册到全局用户环境。如果复制项目或重建 `.venv`，需重新注册内核，旧内核路径不可移植。

新机器复现（先安装相同 Python 版本，以下 `python3.13` 须实际指向 3.13.5）：

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name stat-final-project --display-name "Python (STAT Final Project)"
python -m pip check
python scripts/run_phase0.py
python scripts/check_phase0.py
python scripts/execute_phase0_notebook.py
```

完整锁定文件面向已验证的 macOS arm64 / CPython 3.13.5。其他平台可能需要新解析和验证；固定随机种子与包版本并不保证不同硬件逐位一致。`requirements.txt` 是可读的直接依赖表，`requirements-lock.txt` 记录这次实际安装的完整版本。后续确有需要才新增依赖，本阶段未加入 GARCH 等模型专用库。

## 复现与数据审计

```bash
python -m unittest discover -s tests -v
python scripts/run_phase0.py
python scripts/check_phase0.py
```

`run_phase0.py` 只读取原始文件，输出格式、类型、缺失、日期、重复、市场及价格来源对比。重复运行会更新生成的审计报告和运行时间，原始文件不会改变。审计统计本身应可完全重现。

- 原始输入和归档哈希：`configs/phase0.json`。
- 每列解析与缺失：`reports/phase0/column_audit.csv`。
- 市场汇总和日历覆盖：`reports/phase0/audit.json`。
- 加拿大双来源差异：`reports/phase0/ca_source_comparison.csv`。
- 缺失价格原始行号：`reports/phase0/missing_price_records.csv`。
- 周末与缺失等标记：`reports/phase0/flagged_records.csv`。
- 依赖与平台：`reports/phase0/environment.json`。
- 正确性复核：`reports/phase0/validation.json`。
- 干净内核执行记录：`reports/phase0/notebook_validation.json`，执行副本也仅存该目录。

所有参数集中在配置中。主种子固定为 20261127，Phase 0 不使用随机数。`experiment1_proposed.json` 仅表示建议，不能作为自动开始实验的触发器。

## Experiment 1 复现和学习

在项目虚拟环境中执行：

```bash
python scripts/run_experiment1.py
python scripts/check_experiment1.py
python scripts/execute_experiment1_notebook.py
```

前两步生成和独立核对实际结果，最后一步用新的项目内核执行 Notebook，并比较与命令行运行的 22 个研究文件是否完全一致。源 Notebook 保持无输出，带图表和结果的执行版只存于 `reports/experiment1/01_data_cleaning_eda.executed.ipynb`。Jupyter 运行需要允许本地内核进程间通信，不需要上传数据。

建议先阅读 Notebook 的收益公式和配对例子，再查看 `sample_flow.csv`、描述统计、图形和检验结果，最后阅读报告中的解释和局限性。核心函数均有数学注释；`tests/reference_math.py` 使用独立公式复核主要统计量。

- `data/interim/experiment1/cleaning_trace.csv` 保留每个价格记录、两端来源行号及是否进入原生/联合样本的原因。
- `data/processed/experiment1/native_returns.csv` 保存各市场完整原生有效收益。
- `data/processed/experiment1/joint_returns.csv` 仅用于双端点一致的同期分析，包含时间间断，不能直接作为完整财富路径。
- `data/processed/experiment1/common_price_endpoints.csv` 是未来路径构造的价格端点候选，尚未开展回撤实验。
- `reports/experiment1/run_manifest.json` 记录输入、配置、代码和产物哈希，以及版本和运行时间。
- `reports/experiment1/validation.json`、`notebook_validation.json` 分别记录独立数值验证和干净内核复现，均绑定本次运行清单哈希。重新运行分析后，需要重新验证，不能沿用旧验证文件。

全部 18 项预设检验在各自完整原生样本上计算；共同日历覆盖范围的描述表仅作补充，不额外增加检验。检验是探索性的常规渐近近似，不能据此认定具体分布或 GARCH 正确。候选后 20% 评估期已在全样本 EDA 中查看，不宣称严格盲测。

## Experiment 2 复现和学习

```bash
python scripts/run_experiment2.py
python scripts/check_experiment2.py
python scripts/execute_experiment2_notebook.py
```

拟合使用 10,367 个共同区间中的前 8,293 个，后 2,074 个仅评估。三类边缘（Gaussian、Student-t、Tukey g-and-h）分别结合 Gaussian/t Copula，共六个联合候选；各市场独立边缘参数，以 MLE + IFM 估计。源 Notebook 无输出，执行副本和许可敏感输出只保存在本地。

边缘 AIC/BIC 与联合 IFM 惩罚分数必须区分，后者不是联合 MLE 的标准 AIC/BIC。Q-Q、AD、时间外 log density 与有限分位尾部是互补证据。当前 TGH+t Copula 平均评估 log density 最高，但相对 t+t 的差距仅约 0.003/区间，而且存在尾部失配，不能据此宣称显著优越或自动选定回撤模型。评估期在 E1 已查看，不称严格盲测。

所有原始/归档哈希、区间计算、独立密度、优化和合成检查见 `reports/experiment2/validation.json`。该阶段完成时 27 个测试通过；新内核执行 10 个代码单元，14 个研究文件与脚本一致。重新运行拟合后须重新检查并执行 Notebook，不能沿用旧验证记录。

## Experiment 3a 复现和学习

```bash
python scripts/run_experiment3a.py
python scripts/check_experiment3a.py
python scripts/execute_experiment3a_notebook.py
```

本部分按用户指令先完成时间变化与 GARCH-Copula 比较，不包含历史滚动回撤、IID重采样或路径模拟。GARCH 使用现有 SciPy 透明实现，依赖锁未变化；标准化 t 创新确保单位方差，评估期只更新过去数据驱动的条件方差，不重新估计参数。

四个条件模型的评估平均 log density 均高于静态对应项，GARCH-t+t 为 7.251721，静态 t+t 为 7.095724；但模型自身预测分位数下的共同下尾次数仍超过预计，近期残差依赖较早期更强，评估残差平方也仍有依赖。较好平均似然不代表尾部或回撤概率已校准。期内秩、标准化残差与预测 PIT 的事件定义在 Notebook 和报告中分别解释。

34项项目测试通过、26个优化起点收敛无触界；独立核对包括全部方差循环、条件密度、四水平尾部、残差检验和未来数据扰动检查。新内核执行9个代码单元，16个研究产物与脚本一致。原数据及E1/E2研究结果保持不变，所有输出仅留本地。

## 数据含义与当前限制

2026-11-27 补充日期审计：运行 `python scripts/audit_calendar_alignment.py`，读取 `reports/calendar_audit/CALENDAR_AUDIT_REPORT.md`。共同覆盖期有 413 个单边价格日期，导致 390/10,367（3.76%）个原生收益起点错位，剔除后产生 373 处断点；三个计数不能混用。逐日期、逐区间、逐年明细和独立核对记录在同目录，E1 的既有结果保持不变。补充审计未拟合模型。

已有数据是指数水平，不是可直接用于模型的收益率。两市场导出含 I0003（S&P 500）和 CI0051（S&P/TSX Composite）；CFMRC 含加拿大价格指数与总回报指数。字段字典和来源问题见 `docs/DATA_DICTIONARY.md`。

加拿大两个价格来源存在差异，原导出未按时间完整排序，部分字段缺失或全空。Experiment 1 已在派生表中排序，按已批准价格口径构造收益并严格匹配起止日期，未修正或拼接来源。确切下载凭证、部分字段元数据及完整交易所日历仍待核实，未包含股息和汇率影响。

## 保密与分享

原始数据可能受数据库许可约束。`.gitignore` 排除原始数据、提案、逐行派生数据、执行版 Notebook、环境、缓存和凭据；对审阅过的报告、汇总表和图表使用逐文件允许清单。新的报告默认仍被忽略。它不会保护已被 Git 跟踪的内容，也不会自动清除 Notebook 输出。推送前运行 `python scripts/check_git_snapshot.py` 并检查暂存区和历史；不要公开原始或派生数据，除非许可明确允许且用户授权。

每个实验结束都必须进行正确性检查、说明结果与局限性，向用户汇报后等待下一步确认。GitHub 整理与上传授权不改变研究范围，禁止自动开展后续实验。
