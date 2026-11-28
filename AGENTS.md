# 研究协作规则

项目：Non-Reversible Monte Carlo Methods for Joint Financial Tail-Risk Estimation。

## 当前范围与审批

- Phase 0 与 Experiment 1 已完成并通过正确性检查。用户于 2026-11-27 同意 Experiment 2 的共同区间口径及 Gaussian、Student-t、Tukey g-and-h 边缘候选范围，同时要求先统计并重新审视日期不对齐问题。
- 日期对齐补充审计、Experiment 2 及获用户授权的 Experiment 3a（GARCH-Copula 与时间变化诊断）均已完成并通过独立检查和干净内核复现。当前停在 Experiment 3a 验收汇报，不自动扩展到剩余历史回撤/重采样比较或 Experiment 4–6。
- 用户随后明确选择“先做 GARCH-Copula，Pareto 暂缓”，本轮不拟合 Pareto/GPD，不新增 EVT。
- 每个实验均须有数学定义、方法、参数、结果、正确性检查、局限性和口试解释。完成一个实验后停止，等待用户确认下一实验。
- 后续用户明确指令优先于本文件；将阶段批准记录到 `docs/DECISIONS.md`，不得自行填写“用户已批准”。

## 研究范围

- 使用 Python 和 Jupyter Notebook；核心函数放在 `src/tailrisk/`，Notebook 用于讲解和展示。
- 按 `EXPERIMENT_PLAN.md` 开展已约定的六个实验。
- 禁止自行新增 Bayesian inference、Importance Sampling、EVT、Vine Copula 或其他研究方向。
- Phase 0 不计算收益率实验、不拟合概率分布，不实现 Copula、GARCH 或 MCMC。
- Experiment 1 可计算简单/对数收益、描述统计、相关、ACF、Ljung–Box 和 ARCH-LM 辅助回归；不得拟合概率分布、Copula、GARCH 或 MCMC。
- 用户同意在 Experiment 2 增加 Tukey g-and-h 对数收益边缘候选，保留 Gaussian/Student-t 基线和原定两种 Copula；不据此扩展其他研究方向。活动参数为 `configs/experiment2.json`；只使用训练段估计，评估段不参与优化。
- 非可逆方法不预设优于可逆方法，所有比较均需相同目标分布与透明计算预算。

## 数据完整性与许可

- 2026-11-28 用户在查看 121 个文件的包含/排除清单后明确回复“确认”，批准上传至 `bigfatgoose/STAT535Final-Project`。用户完成登录后，已将目标仓库设为 Private 并在设置页核实；允许配置该 remote 并推送已审阅的内容。这是对先前禁止擅自上传与配置 remote 的明确例外，不授权公开仓库或扩大文件范围。
- 允许清单仅覆盖审阅过的代码、无输出源 Notebook、文档、汇总结果与图表。原始/逐行派生数据、执行版 Notebook、虚拟环境及凭据留本地；新增报告默认忽略。不得因上传整理改写既有实验代码或结果。

- 根目录原始 CSV、原始提案和 `data/raw/`、`docs/source/` 中的归档均视为不可变输入。
- 不覆盖、删除、修正、重新编码原始记录。读取前后验证 SHA-256；新来源追加为新文件并更新来源记录。
- 清洗只生成派生文件，并记录规则、原始行号、保留/排除原因与样本数量变化；不得按预期结果删除或缩尾真实数据。
- 不把缺失值变为零，不擅自前向填充，不把字符串证券标识转为整数，不自动混合价格指数与总回报指数。
- 未经核实，不把字段名推测写为已证实的数据定义；来源冲突明确披露。
- 数据、含原始记录的 Notebook 输出和报告可能受数据库许可限制。不得上传到公开仓库、云端或外部服务。
- `.gitignore` 是辅助措施；分享前仍须检查暂存文件、Notebook 输出和历史记录。

## 可复现性与正确性

- 使用项目 `.venv/`，直接依赖精确固定于 `requirements.txt`，完整环境固定于 `requirements-lock.txt`。
- 参数集中于 `configs/`；固定主种子 20261127。随机实验使用 NumPy `SeedSequence` / `default_rng`，不同重复使用独立子流并记录其标识。
- 记录 Python、平台、包版本、输入哈希、配置和运行命令；不得虚构、手填或掩盖失败的结果。
- 检查应有独立依据：标准库对照计数、边界案例、解析与输入一致性等，不能仅与实现自身比较。
- Notebook 从干净内核顺序执行。输出写入 `reports/`，清洗数据写入 `data/interim/` 或 `data/processed/`。
- 不自动启动后续实验；不上传、不发布，不擅自配置 Git remote。
