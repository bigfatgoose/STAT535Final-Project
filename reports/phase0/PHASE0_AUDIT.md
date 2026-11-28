# Phase 0 原始数据审计

此报告由 `scripts/run_phase0.py` 生成；未计算收益率或拟合模型。
原始输入和归档副本在读取前后均通过 SHA-256 校验。

## 数据序列

| 来源 / 市场 | 行数 | 日期范围 | 缺失价格 | 原始排序 |
|---|---:|---|---:|---|
| index_export / CI0051 (CA) | 10660 | 1984-01-05 至 2025-12-31 | 98 | False |
| index_export / I0003 (US) | 10585 | 1983-12-30 至 2025-12-31 | 0 | False |
| cfmrc / TSX (CA) | 12074 | 1978-01-03 至 2025-12-31 | 0 | True |

## 列类型与缺失

CSV 原生为文本；以下类型为显式解析后的视图，原始字符串保留。

| 来源 | 字段 | 解析类型 | 缺失 | 缺失比例 | 非空非法值 |
|---|---|---|---:|---:|---:|
| index_export | tic | string | 0 | 0.00% | 0 |
| index_export | datadate | datetime64[ns] | 0 | 0.00% | 0 |
| index_export | gvkeyx | string | 0 | 0.00% | 0 |
| index_export | conm | string | 0 | 0.00% | 0 |
| index_export | dvpsxd | Float64 | 15227 | 71.67% | 0 |
| index_export | prccd | Float64 | 98 | 0.46% | 0 |
| index_export | prccddiv | Float64 | 11673 | 54.94% | 0 |
| index_export | prccddivn | Float64 | 21245 | 100.00% | 0 |
| index_export | prchd | Float64 | 98 | 0.46% | 0 |
| index_export | prcld | Float64 | 98 | 0.46% | 0 |
| cfmrc | trdate-Date | datetime64[ns] | 0 | 0.00% | 0 |
| cfmrc | rel_dt-Relative Trade Day Number | Int64 | 0 | 0.00% | 0 |
| cfmrc | ind1-S&P/TSX Composite Daily Price Index | Float64 | 0 | 0.00% | 0 |
| cfmrc | ind2-S&P/TSX Composite Daily Total Return Index | Float64 | 0 | 0.00% | 0 |

## 加拿大价格来源比对

共有 10560 个共同记录日期，其中 10560 对价格均可用；0 个共同日期缺少一侧价格。
采用绝对容差 0.005 指数点，196 对超出容差，最大绝对差异 326.21 指数点。该容差仅用于审计标记。
未决定哪个来源正确，未替换、拼接或删除差异记录。明细见 `ca_source_comparison.csv`。

## 日期覆盖

| 配对 | 重叠区间 | 共同记录日期 | 共同有效价格日期 | 仅美国 | 仅加拿大 |
|---|---|---:|---:|---:|---:|
| US_export__CA_export | 1984-01-05 至 2025-12-31 | 10418 | 10364 | 164 | 242 |
| US_export__CA_cfmrc | 1983-12-30 至 2025-12-31 | 10368 | 10368 | 217 | 196 |

## 结构与有效性检查

- index_export: 表头第 1 行；21245 行 × 10 列；额外完全重复行 0；额外重复主键 0；缺失主键 0；标准库与 pandas 全部单元格读取一致。
- cfmrc: 表头第 2 行；12074 行 × 4 列；额外完全重复行 0；额外重复主键 0；缺失主键 0；标准库与 pandas 全部单元格读取一致。
- index_export/CI0051: 逆序跳转 1；周末记录 2；非正价格 0；最大观测日期间隔 5 天。
  收盘价超出 high/low 范围 0 条，high < low 0 条。
- index_export/I0003: 逆序跳转 1；周末记录 0；非正价格 0；最大观测日期间隔 7 天。
  收盘价超出 high/low 范围 0 条，high < low 0 条。
- cfmrc/TSX: 逆序跳转 0；周末记录 0；非正价格 0；最大观测日期间隔 5 天。

周末记录须查证来源，当前不删除：
- index_export / CI0051: 1984-01-08，原始第 10590 行，价格 2348.55000000。
- index_export / CI0051: 1987-09-26，原始第 11535 行，价格 3908.23000000。

## 解释边界与下一阶段

- 文件中的指数水平不是已经计算好的收益率。指数单位、价格/总回报口径、币种和供应商定义须先确认。
- CFMRC 第一行为说明，读取时显式 skiprows=1。两市场指数导出文件中的标识必须保持字符串与前导零。
- 日期集合差异不等于缺失交易日；未提供完整交易日历，不能把节假日视作坏数据。
- 日期交集不保证收益率的起止区间一致。下一阶段须保留区间起点并核对两市场日历。
- 1980 年代起始日期、来源差异、缺失字段、全样本结构变化和无汇率数据都会限制解释。
- 详细方案见 `EXPERIMENT_PLAN.md`。Experiment 1 未执行，须用户确认后开始。
