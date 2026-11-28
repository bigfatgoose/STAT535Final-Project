# 原始数据字典与来源边界

以下来自本地文件实际表头和标识。未提供下载查询、数据库导出字典和许可文件，因此必须区分明确标签与推测。详细类型、缺失值和市场分组统计由 `reports/phase0/` 自动生成。

## 两市场指数导出：ilxm4iccbrpojgzs.csv

UTF-8 兼容逗号分隔文本，第一行表头，10 列。字段形式类似 Compustat 指数导出，但仅凭文件名和字段不能确认数据库/表名或下载途径。

| 字段 | 解析类型 | 含义与注意事项 |
|---|---|---|
| tic | string | I0003 / CI0051；按文件名称分别识别美国 S&P 500 和加拿大 S&P/TSX Composite |
| datadate | datetime | 源字符串 YYYY-MM-DD；没有时区和收盘时刻字段 |
| gvkeyx | string | 000003 / 000010；保留前导零，不转整数 |
| conm | string | S&P 500 Comp-Ltd / S&P/TSX Composite Index；原文不改写 |
| dvpsxd | nullable numeric | 疑似股息相关字段；正式定义和单位未核实，缺失不代表零 |
| prccd | nullable numeric | 候选收盘指数水平；价格、币种和调整口径须核实来源字典 |
| prccddiv | nullable numeric | 疑似含股息/总回报相关字段，不能只凭字段名认定是总回报指数 |
| prccddivn | nullable numeric | 全列缺失；不可用于当前研究；正式定义未核实 |
| prchd / prcld | nullable numeric | 候选日高/低指数水平，保留来源值；仅用于内部一致性审计 |

市场 US / CA 是依据指数名称增加的审计标签，原文件并没有独立 country/currency 字段。本阶段没有生成收益率或外推币种含义。

## 加拿大：cfmrc_pyU8OMHzpqgas1795649933_data.csv

第一行 `2025 CFMRC Securities - Daily Index Tables` 是说明。第二行是表头，4 列。读取使用 `skiprows=1`，但原文件不删行。

| 原列名 | 解析类型 | 文件明确标签 |
|---|---|---|
| trdate-Date | datetime | 日期 YYYY-MM-DD |
| rel_dt-Relative Trade Day Number | integer | 相对交易日序号；不是价格或收益 |
| ind1-S&P/TSX Composite Daily Price Index | numeric | S&P/TSX Composite 日价格指数 |
| ind2-S&P/TSX Composite Daily Total Return Index | numeric | S&P/TSX Composite 日总回报指数 |

市场由文件表头指定为加拿大，不能把这两列当作两个独立市场。CFMRC 官方也将价格指数和总回报指数列为不同字段：[CFMRC 数据库说明](https://www.cfmrc.org/index.php/databases/)。这只支持字段类别，不能证明本地某一天与另一来源相比哪一个正确。

## 缺失与冲突规则

- CSV 本身没有 dtype；审计先读取原始字符串，再创建可空数值和日期视图。
- 识别的缺失标记由配置明确列出；实际出现的标记、非空非法值和无穷值分别报告。空白与 0 不混同。
- 文件名不代表可信数据生成/下载日期；数据日期范围根据全部日期记录计算，不用首末行推断。
- 完全重复行和重复“市场+日期”主键分别检查；重复计数均指首条以外的额外记录。
- 加拿大价格按日期一一匹配，绝对差 >0.005 指数点标记差异，未给任何来源打“真值”标签。
- 缺少授权文本、确切下载查询、币种字段和汇率数据；公开共享前须核实许可，当前数据只留本地。
