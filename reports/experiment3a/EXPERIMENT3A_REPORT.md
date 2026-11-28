# Experiment 3a：GARCH-Copula 与依赖随时间变化的检查

本步是已授权 Experiment 3 中的时间依赖诊断与条件分布比较，不是完整的历史回撤/重采样实验。用户已明确暂缓 Pareto；未拟合 Pareto/GPD、未开展 EVT、未模拟回撤、未实现 MCMC。

## 问题与比较口径

E2 在四个预设水平的经验秩尾部对照中存在失配，但这不等同已证明任意固定跌幅或最大回撤概率被低估。本步检查：时变波动能否解释部分失配，过滤后是否仍有残差依赖，以及训练与评估时期依赖形态是否稳定。
沿用共同区间 10,367 个、训练 8,293 / 评估 2,074。不改变输入、日期规则、训练切点或收益单位。静态基线直接读取 E2 参数，未重新拟合；评估期曾被 E1/E2 查看，不能称严格盲测。
比较 Gaussian/单位方差 Student-t 创新的 GARCH(1,1)，各结合 Gaussian/t Copula 共四模型，E2 六模型保留为静态参考。TGH 没有被直接塞入 GARCH 创新：本步按照原计划聚焦 Gaussian/t 的可解释比较，避免未经验证的创新中心与方差标准化。

## 本次实际结果的解释

四个 GARCH 联合候选中，4 个评估平均 log density 高于各自静态对应模型；最高候选是 GARCH_StudentT__StudentT。这支持引入条件波动改善当前条件密度描述，但不是尾部风险已校准的证明。
扣除 GARCH-t 波动后，三个训练区块到两个评估区块的 Kendall tau 为 0.4332, 0.4584, 0.5208, 0.5277, 0.5598。近期依赖较早期更强的模式仍存在，说明只改变边缘波动不足以解释全部依赖变化；这是描述证据，没有进行结构突变检验。
GARCH-t+t 的 Copula 极限尾部系数为 0.2329，静态 t+t 为 0.3931。前者描述标准化创新，后者描述原始收益，不能把系数下降解释为组合总体风险下降。
GARCH-t 评估段的残差诊断中，12/18 项在统一 Holm 校正后仍拒绝；残差尚不能视为已验证的 IID 创新。下文预测 PIT 表还显示下尾与上尾不同方向的校准误差，应同时报告。

## 数学、初始值与估计

r_i,t=mu_i+sqrt(h_i,t) z_i,t；h_i,t=omega_i+alpha_i(r_i,t−1−mu_i)^2+beta_i h_i,t−1。创新均值零、方差一；t 创新使用 sqrt((nu−2)/nu)T_nu，nu>2。
约束 omega>0、alpha,beta>0、alpha+beta≤0.9999。初始 h_0 固定为训练样本总体方差；优化采用百分比收益，omega 随尺度平方转换，报告还原小数单位。训练过滤是回顾性的，因为初始方差来自整个训练样本；评估状态则只使用当前区间开始前已知的收益。
先以条件边缘似然拟合 GARCH，再将标准化残差按所拟合创新 CDF 转成 PIT，采用 IFM 估计 Copula。条件联合 log density = log c(U_US,t,U_CA,t)+Σ[log f_z(z_i,t)−0.5 log h_i,t]。Jacobian 不可遗漏，否则不能与 E2 的小数收益密度比较。
评估期冻结全部训练参数；根据上一期已实现收益递推本期条件方差。这是条件单步密度评价，不是把未来整条收益路径交给模型。共同步并非等长日历日；本模型在共同观测步上离散递推，不采用日历时长调整。多起点、初值、边界、窗口长度与四个尾部水平在配置中预设。

## GARCH 参数与条件密度得分

| 创新 | 市场 | mu | omega | alpha | beta | alpha+beta | nu | 触界 |
|---|---|---|---|---|---|---|---|---|
| Gaussian | US | 0.0005837 | 1.857e-06 | 0.09346 | 0.89204 | 0.98550 | — | 无 |
| Gaussian | CA | 0.0004526 | 1.312e-06 | 0.10691 | 0.87994 | 0.98684 | — | 无 |
| StudentT | US | 0.0006652 | 9.089e-07 | 0.07249 | 0.92186 | 0.99436 | 5.839 | 无 |
| StudentT | CA | 0.0005432 | 8.817e-07 | 0.08340 | 0.90621 | 0.98961 | 6.979 | 无 |

| 模型 | 训练平均 log f | 评估平均 log f | Copula rho | Copula nu | 极限尾依赖 |
|---|---|---|---|---|---|
| GARCH_Gaussian__Gaussian | 7.035079 | 7.197808 | 0.6930 | — | 0.0000 |
| GARCH_Gaussian__StudentT | 7.039458 | 7.202699 | 0.6954 | 16.593 | 0.0927 |
| GARCH_StudentT__Gaussian | 7.081802 | 7.236273 | 0.6805 | — | 0.0000 |
| GARCH_StudentT__StudentT | 7.090264 | 7.251721 | 0.6789 | 7.607 | 0.2329 |
| Static_Gaussian__Gaussian | 6.657723 | 6.719650 | 0.7340 | — | 0.0000 |
| Static_Gaussian__StudentT | 6.688113 | 6.735165 | 0.7612 | 10.292 | 0.2411 |
| Static_StudentT__Gaussian | 6.903171 | 7.057799 | 0.6938 | — | 0.0000 |
| Static_StudentT__StudentT | 6.934063 | 7.095724 | 0.6875 | 3.757 | 0.3931 |
| Static_TukeyGH__Gaussian | 6.904673 | 7.061227 | 0.6925 | — | 0.0000 |
| Static_TukeyGH__StudentT | 6.935549 | 7.098761 | 0.6872 | 3.817 | 0.3896 |

GARCH-t+t 相对静态 t+t 的评估平均 log density 差为 0.155997/区间。此评分使用同一实际收益样本，可以直接比较；没有估计该相关评分差的抽样区间，不能仅据正差声称统计显著或风险估计最优。

## 预测 PIT 校准：四个水平一起看

对每个模型，用自身的条件边缘 q 分位数定义超出事件。理论边缘超出概率为 q，理论联合概率为 C(q,q)=q×有限尾部条件概率。下表报告评估期计数；US/CA 超出频率偏离 q 表示边缘校准误差，联合偏离还涉及依赖。模型之间阈值不同，不能把计数多少直接解释为实际风险大小或当作相同事件的概率预测比赛。
| 模型 | 尾侧 | q | US次数 | CA次数 | 共同次数 | 预计共同次数 | 经验条件比率 | 模型条件概率 |
|---|---|---|---|---|---|---|---|---|
| GARCH_StudentT__StudentT | lower | 1% | 40 | 37 | 18 | 7.06 | 0.4500 | 0.3402 |
| GARCH_StudentT__StudentT | upper | 1% | 5 | 6 | 3 | 7.06 | 0.6000 | 0.3402 |
| GARCH_StudentT__StudentT | lower | 2.5% | 73 | 78 | 43 | 19.66 | 0.5890 | 0.3792 |
| GARCH_StudentT__StudentT | upper | 2.5% | 16 | 17 | 3 | 19.66 | 0.1875 | 0.3792 |
| GARCH_StudentT__StudentT | lower | 5% | 128 | 123 | 78 | 43.62 | 0.6094 | 0.4207 |
| GARCH_StudentT__StudentT | upper | 5% | 70 | 60 | 25 | 43.62 | 0.3571 | 0.4207 |
| GARCH_StudentT__StudentT | lower | 10% | 224 | 218 | 139 | 99.12 | 0.6205 | 0.4779 |
| GARCH_StudentT__StudentT | upper | 10% | 201 | 167 | 89 | 99.12 | 0.4428 | 0.4779 |
| Static_StudentT__StudentT | lower | 1% | 30 | 21 | 16 | 8.79 | 0.5333 | 0.4240 |
| Static_StudentT__StudentT | upper | 1% | 14 | 12 | 7 | 8.79 | 0.5000 | 0.4240 |
| Static_StudentT__StudentT | lower | 2.5% | 70 | 47 | 32 | 23.07 | 0.4571 | 0.4449 |
| Static_StudentT__StudentT | upper | 2.5% | 42 | 27 | 18 | 23.07 | 0.4286 | 0.4449 |
| Static_StudentT__StudentT | lower | 5% | 143 | 104 | 75 | 48.80 | 0.5245 | 0.4706 |
| Static_StudentT__StudentT | upper | 5% | 91 | 71 | 50 | 48.80 | 0.5495 | 0.4706 |
| Static_StudentT__StudentT | lower | 10% | 243 | 204 | 147 | 105.99 | 0.6049 | 0.5110 |
| Static_StudentT__StudentT | upper | 10% | 214 | 167 | 109 | 105.99 | 0.5093 | 0.5110 |

这是预测 PIT 阈值校准，与 E2 的期内秩阈值对照不同；两者都输出，不能混用。1%条件样本少，四个水平嵌套，时间依赖和模型估计影响误差；未套用 IID 二项区间或多次独立检验结论。

分母效应的实际例子：GARCH-t+t 的1%下尾，美国超出 40 次、两市场共同超出 18 次，模型预计共同 7.06 次；上尾美国仅超出 5 次、共同 3 次，模型预计共同 7.06 次。虽然上尾条件比率 3/5=0.60 大于模型条件概率 0.34，上尾联合次数却少于模型预计。故必须同时看边缘频率、联合频率与条件分母，不能只看一个条件比率就断定概率偏乐观。

## 过滤前后的秩尾部与时间变化

| 序列 | 时期 | 尾侧 | q | 共同/US尾部 | 经验条件比率 |
|---|---|---|---|---|---|
| raw | train | lower | 1% | 43/82 | 0.5244 |
| raw | train | upper | 1% | 38/82 | 0.4634 |
| raw | train | lower | 2.5% | 113/207 | 0.5459 |
| raw | train | upper | 2.5% | 96/207 | 0.4638 |
| raw | train | lower | 5% | 228/414 | 0.5507 |
| raw | train | upper | 5% | 191/414 | 0.4614 |
| raw | train | lower | 10% | 463/829 | 0.5585 |
| raw | train | upper | 10% | 415/829 | 0.5006 |
| raw | evaluation | lower | 1% | 11/20 | 0.5500 |
| raw | evaluation | upper | 1% | 11/20 | 0.5500 |
| raw | evaluation | lower | 2.5% | 32/51 | 0.6275 |
| raw | evaluation | upper | 2.5% | 29/51 | 0.5686 |
| raw | evaluation | lower | 5% | 65/103 | 0.6311 |
| raw | evaluation | upper | 5% | 59/103 | 0.5728 |
| raw | evaluation | lower | 10% | 136/207 | 0.6570 |
| raw | evaluation | upper | 10% | 119/207 | 0.5749 |
| GARCH_StudentT | train | lower | 1% | 36/82 | 0.4390 |
| GARCH_StudentT | train | upper | 1% | 23/82 | 0.2805 |
| GARCH_StudentT | train | lower | 2.5% | 95/207 | 0.4589 |
| GARCH_StudentT | train | upper | 2.5% | 62/207 | 0.2995 |
| GARCH_StudentT | train | lower | 5% | 203/414 | 0.4903 |
| GARCH_StudentT | train | upper | 5% | 144/414 | 0.3478 |
| GARCH_StudentT | train | lower | 10% | 430/829 | 0.5187 |
| GARCH_StudentT | train | upper | 10% | 392/829 | 0.4729 |
| GARCH_StudentT | evaluation | lower | 1% | 10/20 | 0.5000 |
| GARCH_StudentT | evaluation | upper | 1% | 4/20 | 0.2000 |
| GARCH_StudentT | evaluation | lower | 2.5% | 27/51 | 0.5294 |
| GARCH_StudentT | evaluation | upper | 2.5% | 15/51 | 0.2941 |
| GARCH_StudentT | evaluation | lower | 5% | 62/103 | 0.6019 |
| GARCH_StudentT | evaluation | upper | 5% | 46/103 | 0.4466 |
| GARCH_StudentT | evaluation | lower | 10% | 129/207 | 0.6232 |
| GARCH_StudentT | evaluation | upper | 10% | 104/207 | 0.5024 |

raw 表示实际收益的期内相对尾部；GARCH 残差表示相对于当时预测波动率的异常程度，事件含义不同。过滤后尾部关联变化不等于真实风险被消除。

| 序列 | 区块 | 日期 | n | Kendall tau | Spearman |
|---|---|---|---|---|---|
| raw | train_1 | 1983-12-30 至 1995-02-23 | 2765 | 0.4331 | 0.6001 |
| raw | train_2 | 1995-02-23 至 2006-05-10 | 2764 | 0.4690 | 0.6436 |
| raw | train_3 | 2006-05-10 至 2017-07-27 | 2764 | 0.5349 | 0.7107 |
| raw | evaluation_1 | 2017-07-27 至 2021-10-08 | 1037 | 0.5612 | 0.7374 |
| raw | evaluation_2 | 2021-10-08 至 2025-12-31 | 1037 | 0.5680 | 0.7534 |
| GARCH_StudentT | train_1 | 1983-12-30 至 1995-02-23 | 2765 | 0.4332 | 0.6003 |
| GARCH_StudentT | train_2 | 1995-02-23 至 2006-05-10 | 2764 | 0.4584 | 0.6369 |
| GARCH_StudentT | train_3 | 2006-05-10 至 2017-07-27 | 2764 | 0.5208 | 0.7075 |
| GARCH_StudentT | evaluation_1 | 2017-07-27 至 2021-10-08 | 1037 | 0.5277 | 0.7098 |
| GARCH_StudentT | evaluation_2 | 2021-10-08 至 2025-12-31 | 1037 | 0.5598 | 0.7458 |

另提供756共同步、每252步移动的 Kendall/Spearman/Pearson 描述曲线。窗口重叠、各区块尾部计数稀少；这不是结构突变检验，也不是时间变化 Copula 参数模型。训练段早期窗口的残差使用整段训练估计参数，标为回顾性描述。

## 残差依赖检查

收益/残差及其中心化平方的 Ljung–Box，以及 ARCH-LM，均固定5/10/20阶；全部 108 项共同做 Holm 校正。以下为拒绝数，详细效应和 p 值见 residual_diagnostics.csv。
| 序列 | 时期 | 拒绝数 | 检验数 |
|---|---|---|---|
| GARCH_Gaussian | evaluation | 6 | 18 |
| GARCH_Gaussian | train | 3 | 18 |
| GARCH_StudentT | evaluation | 12 | 18 |
| GARCH_StudentT | train | 3 | 18 |
| raw | evaluation | 18 | 18 |
| raw | train | 18 | 18 |

拟合后残差、厚尾与非平稳会影响这些常规渐近 p 值；Holm 不修复单项参考分布误差。拒绝减少不证明 IID，未拒绝也不证明模型正确。p=0 的数值输出单独标记为下溢。没有用评估期诊断结果调整参数或挑选阶数。

## 正确性、复现与限制

运行 scripts/run_experiment3a.py 后，用 scripts/check_experiment3a.py 独立核对方差循环递推、条件密度、训练/评估连续状态、过去信息约束、参数约束、标准化 t 创新、Copula 对照与尾部计数。输入哈希及 E1/E2 结果保持不变，依赖未更换。检查状态见 validation.json；干净内核复现见 notebook_validation.json。
不报告未经依赖修正的参数置信区间。GARCH(1,1) 是对称波动模型，Copula 也仍上下尾对称；时变边缘不等于时变 Copula，仍可能留下杠杆效应、依赖变化和尾部不对称等失配。这里只披露限制，不自行新增模型。
条件单步评分不能证明多周期最大回撤概率准确。价格指数缺股息、忽略汇率、共同日期监测和原始日历/来源限制继续适用。后续历史窗口、IID重采样和路径比较尚未运行，须完成本步汇报再决定。

## 图形与口试

![条件波动](../figures/experiment3a/conditional_volatility.png)

![滚动依赖](../figures/experiment3a/rolling_dependence.png)

![评估评分](../figures/experiment3a/evaluation_scores.png)

![预测阈值校准](../figures/experiment3a/predictive_tail_calibration.png)

口试顺序：先说明条件方差递推为什么只用过去收益；再说明单位方差 t 的缩放；解释条件密度的 Jacobian；区分原始收益秩尾部、残差秩尾部与预测 PIT；最后说明为何更好似然不等于更好回撤概率。
公式参考：[arch 官方 GARCH 与标准化 t 创新说明](https://arch.readthedocs.io/en/latest/univariate/univariate_volatility_modeling.html)。本项目使用现有 SciPy 自行实现透明递推，未安装 arch 包。
