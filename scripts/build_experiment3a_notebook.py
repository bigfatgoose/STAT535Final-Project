"""Create the output-free E3a teaching notebook."""
from pathlib import Path
import nbformat as nb
ROOT=Path(__file__).resolve().parents[1]
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
cells=[
md(r'''# Experiment 3a：时间变化、GARCH(1,1) 与 Copula

本步回答：E2 的尾部失配有多少与时变波动有关？过滤后同期依赖是否仍变化？

四组合：Gaussian / 单位方差 Student-t 创新 × Gaussian / Student-t Copula。与 E2 静态模型比较；只用训练段估计参数。

用户已选择暂缓 Pareto；本步不拟合 Pareto/GPD，不做 EVT 或回撤路径模拟。'''),
code('''from pathlib import Path
import json, sys, subprocess
import pandas as pd
from IPython.display import display, Image
ROOT=Path.cwd()
if ROOT.name=="notebooks": ROOT=ROOT.parent
assert (ROOT/"AGENTS.md").exists()
assert Path(sys.prefix).resolve()==(ROOT/".venv").resolve()
sys.path.insert(0,str(ROOT/"src"))
from tailrisk.experiment3a import run
config=json.loads((ROOT/"configs/experiment3a.json").read_text())
display(pd.Series({"授权":config["status"],"Pareto":config["pareto"],"种子":config["master_seed"]}))'''),
md(r'''## 1. 样本与严格使用过去信息

共同价格日期构成10,367个区间，沿用前8,293训练、后2,074评估。参数不随评估数据重新估计；但每次预测时，可以利用上一期已经发生的收益更新波动。

$$r_{i,t}=\mu_i+\sqrt{h_{i,t}}z_{i,t},\quad
h_{i,t}=\omega_i+\alpha_i(r_{i,t-1}-\mu_i)^2+\beta_i h_{i,t-1}.$$
注意 $h_t$ 中没有 $r_t$。本期实现收益只影响下一期方差。

初始方差固定为训练段总体样本方差，训练过滤为回顾性估计；评估期状态递推只使用过去信息。共同步不是等长日历日。'''),
code('''result=run(ROOT,progress=True)
tables=result["tables"]
figures=ROOT/config["figure_dir"]
output=ROOT/config["output_dir"]'''),
md(r'''## 2. 为什么必须标准化 t 创新？

普通 $T_\nu$ 的方差为 $\nu/(\nu-2)$；因此定义
$$z=\sqrt{(\nu-2)/\nu}\,T_\nu,$$
才有 $\mathrm{Var}(z)=1$，此时 $h_t$ 才能解释为条件方差。

约束 $\omega>0$、$\alpha,\beta>0$、$\alpha+\beta\le0.9999$。优化用百分比收益改善数值尺度，但报告的均值与方差参数还原至小数单位。高 $\alpha+\beta$ 表示波动冲击衰减慢，不等于模型正确。'''),
code('''display(tables["garch_parameters"])
display(Image(filename=str(figures/"conditional_volatility.png")))'''),
md(r'''## 3. 残差 Copula 与条件联合密度

先估计 GARCH，再根据创新 CDF 形成 $U_{i,t}=F_{z_i}(z_{i,t})$，固定边缘后拟合 Copula。
$$\log f(r_{US,t},r_{CA,t}\mid\mathcal F_{t-1})
=\log c(U_{US,t},U_{CA,t})+\sum_i[\log f_{z_i}(z_{i,t})-\tfrac12\log h_{i,t}].$$
Jacobian 项不可遗漏，所有模型必须在同一收益单位、同一样本上比较 log density。

这是变化的边缘波动、固定的 Copula 参数；没有引入动态 Copula 参数模型。'''),
code('''display(tables["joint_models"].sort_values("evaluation_mean_loglik",ascending=False))
display(Image(filename=str(figures/"evaluation_scores.png")))'''),
md(r'''## 4. 四个水平的预测阈值校准

对 $q=1\%,2.5\%,5\%,10\%$ 同时检查。若条件边缘正确，$U_{i,t}\le q$ 的频率应与 $q$ 相符；若联合模型也正确，两市场共同事件的预测概率为 $C(q,q)$。

这与 E2 的“各时期内部重新排秩”不同：这里的阈值由训练模型给出，GARCH 的实际收益阈值随过去波动变化。

必须同时看边缘次数、联合次数与条件比率。分母很小时，条件比率高也不代表联合事件多。不同模型的预测阈值不同，不能用次数大小直接排名真实风险。'''),
code('''cal=tables["predictive_tail_calibration"]
display(cal.loc[cal.split.eq("evaluation")&cal.model.isin(["Static_StudentT__StudentT","GARCH_StudentT__StudentT"]),
    ["model","side","q","US_count","CA_count","joint_count","expected_joint_count",
     "observed_CA_given_US","model_conditional"]])
display(Image(filename=str(figures/"predictive_tail_calibration.png")))'''),
md(r'''## 5. 原始收益与残差的期内秩尾部

原始收益尾部描述绝对收益的相对极端程度；标准化残差尾部描述相对于当时波动率的异常程度。两者不是同一事件。

过滤后 Copula 尾部系数降低，不等于组合风险降低；GARCH 将一部分变化归入条件波动，需连同未来状态递推才能讨论路径风险。'''),
code('''rank=tables["empirical_rank_tails"]
display(rank.loc[rank.series.isin(["raw","GARCH_StudentT"])&rank.split.eq("evaluation")])'''),
md(r'''## 6. 依赖是否随时间变化？

训练段分三个等长区块，评估段分两个等长区块；另用756共同步窗口、252步间隔描述 Kendall、Spearman、Pearson 的变化。每个区块四个尾部水平均保留。

窗口重叠，不能当独立样本；这不是结构突变检验。早期训练残差用整个训练段估计参数，因此是回顾性描述。'''),
code('''blocks=tables["time_blocks"]
display(blocks.drop_duplicates(["series","split","block"]).loc[
    lambda d:d.series.isin(["raw","GARCH_StudentT"]),["series","split","block","start","end","n","kendall","spearman"]])
display(Image(filename=str(figures/"rolling_dependence.png")))'''),
md(r'''## 7. GARCH 是否消除了时间依赖？

对原始收益、Gaussian-GARCH残差、t-GARCH残差及其中心化平方计算5/10/20阶 Ljung–Box 与 ARCH-LM；全部报告的108项一起进行Holm校正。

拟合后残差、厚尾与非平稳都会影响通常渐近参考分布；这里是诊断筛查，不以 p 值证明 IID。拒绝项减少也不代表尾部预测已校准。'''),
code('''diagnostics=tables["residual_diagnostics"]
display(diagnostics.groupby(["series","split","test","transform"]).reject_holm.agg(["sum","count"]))
display(diagnostics.loc[diagnostics.series.eq("GARCH_StudentT")&diagnostics.split.eq("evaluation")])'''),
md('''## 8. 独立验证

用标量循环独立重算全部方差；扰动当前及未来收益，确保当前与过去预测不变；核对单位方差t缩放、密度Jacobian、独立条件密度分解、所有四个尾部水平的积分与计数、残差检验公式、参数约束及合成样本恢复。所有原始数据和E1/E2结果保持不变。'''),
code('''completed=subprocess.run([sys.executable,str(ROOT/"scripts/check_experiment3a.py")],cwd=ROOT,capture_output=True,text=True)
if completed.returncode: raise RuntimeError(completed.stdout+completed.stderr)
validation=json.loads((output/"validation.json").read_text())
assert validation["status"]=="passed"
display(pd.Series({k:validation[k] for k in ["status","optimizer_runs","max_variance_reference_error",
    "max_density_reference_error","max_joint_score_reference_error","max_tail_integral_reference_error"]}))'''),
md('''## 结论、口试与停止点

先说明哪一项评分改善，再看边缘和联合尾部是否校准；检查残差波动是否还可预测，最后检查跨时期依赖。不能把较好的平均对数似然等同于准确的最大回撤概率。

口试重点：为什么只用过去数据；t创新如何标准化；条件密度为什么有Jacobian；期内秩与预测PIT有什么不同；为什么边缘波动变化不等于Copula参数变化。

本步不包括Historical Rolling Window、IID Historical Resampling和路径最大回撤比较，不冒充完整Experiment 3。报告本步并等待确认，Pareto继续暂缓。

参考：[arch 官方 GARCH 与 t 创新说明](https://arch.readthedocs.io/en/latest/univariate/univariate_volatility_modeling.html)。''')]
notebook=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (STAT Final Project)','language':'python','name':'stat-final-project'},'language_info':{'name':'python','version':'3.13.5'}})
for cell in notebook.cells:
    if cell.cell_type=='markdown':cell.source=cell.source.replace('\\\\','\\')
nb.validate(notebook);nb.write(notebook,ROOT/'notebooks/03a_garch_copula_diagnostics.ipynb')
print('Created output-free E3a teaching notebook.')
