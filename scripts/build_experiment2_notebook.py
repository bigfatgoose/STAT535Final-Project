"""Build the output-free teaching notebook; does not run the experiment."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md(r'''# Experiment 2：共同区间收益、边缘分布与 Copula

研究问题：边缘厚尾/偏态与同期依赖分别带来什么改善？

四个基线：Gaussian / Student-t 边缘 × Gaussian / Student-t Copula。增加 Tukey g-and-h 边缘对应两种 Copula，共六个联合模型；两市场同一家族、不同参数。

本 Notebook 从原始文件重新计算并拟合，输出仅保存在本地。完成实验二后停止，不运行 GARCH、回撤模拟或 MCMC。'''),
code('''from pathlib import Path
import json, sys, subprocess
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
assert (ROOT / "AGENTS.md").exists()
assert Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "请选择项目内核"
sys.path.insert(0, str(ROOT / "src"))
from tailrisk.experiment2 import run
config = json.loads((ROOT / "configs/experiment2.json").read_text())
display(pd.Series({"授权": config["status"], "种子": config["master_seed"],
                   "训练比例": config["train_fraction"], "联合估计": config["joint_estimator"]}))'''),
md(r'''## 1. 先对齐价格，再定义收益

令 $s_0<\cdots<s_n$ 为两个市场共同有效价格日期，
$$R_{i,k}=\frac{P_i(s_k)}{P_i(s_{k-1})}-1,\qquad r_{i,k}=\log(1+R_{i,k}).$$
区间内部单边市场的变化已包含在累计收益内。所有源记录保留，不填零、不前填、不缩尾；记录两端来源行号与每市场原生步数。

前 $\lfloor0.8n\rfloor$ 个区间训练，后段评估；不得打乱时间或用评估段重新估计参数。共同观察步有不同日历跨度，不称为等长日历日。评估期曾在 E1 被查看，因此不是严格盲测。'''),
code('''result = run(ROOT, progress=True)
frame = result["frame"]
tables = ROOT / config["table_dir"]
figures = ROOT / config["figure_dir"]
output = ROOT / config["output_dir"]'''),
code('''display(pd.Series(result["split"]))
display(frame[["interval_start", "interval_end", "calendar_days", "native_steps_US",
               "native_steps_CA", "log_return_US", "log_return_CA", "split"]].head(8))'''),
md(r'''## 2. 三类边缘：位置、尺度与尾部

- Gaussian：$X=\mu+\sigma Z$。
- Student-t：$X=\mu+sT_\nu$；$s$ 是尺度，标准差为 $s\sqrt{\nu/(\nu-2)}$（需 $\nu>2$）。对称并不要求三阶矩存在。
- Tukey g-and-h：$X=a+b\tau_{g,h}(Z)$，$Z\sim N(0,1)$，
$$\tau_{g,h}(z)=\frac{e^{gz}-1}{g}e^{hz^2/2},\qquad \tau_{0,h}(z)=ze^{hz^2/2}.$$
$g$ 控制非对称性，$h$ 控制尾部。$a,b$ 不直接等于均值和标准差。

**如何求似然？** 由单调变换反演 $z=\tau^{-1}((x-a)/b)$，再计算
$$\log f(x)=\log\phi(z)-\log b-\log\tau'_{g,h}(z).$$
实现使用数值二分反演、Jacobian 和多起点优化。这不是分位数匹配，也不是 Xu–Genton 的插值近似算法。边界与容差见配置；有限对数方差约束不意味着指数变换后收益矩存在。'''),
code('''display(result["margins"][["market", "family", "loc", "scale", "df", "g", "h",
                            "AIC_working_IID", "BIC_working_IID", "train_AD",
                            "evaluation_AD", "evaluation_mean_loglik"]])'''),
md(r'''## 3. Copula 如何把两市场连接起来？

$$f(x,y)=c(F_1(x),F_2(y))f_1(x)f_2(y).$$
IFM 第一步分别估计边缘；第二步固定边缘，用 $U=F_1(X),V=F_2(Y)$ 估计 Copula。Gaussian Copula 使用二元正态密度除以两个单变量密度；t Copula 使用相同形式的二元 t 密度比。

边缘 t 自由度与 Copula t 自由度是不同参数；$\rho$ 不是收益 Pearson 相关。有限自由度 t Copula 的 $\rho=0$ 一般仍不独立。计算保留 log-CDF 与 log-survival，避免把尾部概率裁剪掉。

边缘 AIC/BIC 来自工作 IID MLE；联合 IFM 插入似然不是联合 MLE，因此联合表中的惩罚分数明确标注 `NOT_joint_MLE_AIC/BIC`。时间依赖还限制了 IID 信息准则的理论解释。'''),
code('''display(result["models"][["model", "k_total", "rho", "df", "train_mean_loglik",
                            "evaluation_mean_loglik", "lambda_lower"]].sort_values(
                            "evaluation_mean_loglik", ascending=False))
display(Image(filename=str(figures / "evaluation_scores.png")))'''),
md(r'''## 4. Q-Q 图与 Anderson–Darling 统计量

Q-Q 图横轴为训练参数给出的理论分位数，纵轴为观测分位数；所有极端点均保留，不能把偏离对角线的点当作删样本理由。

$$A^2=-n-\frac1n\sum_{i=1}^n(2i-1)[\log F(x_{(i)})+\log(1-F(x_{(n+1-i)}))].$$
参数被估计、数据有时间依赖，所以只报告 AD 统计量，不套用已知参数的标准 p 值；不同样本量的 AD 不直接作倍数比较。'''),
code('''display(Image(filename=str(figures / "qq_train.png")))
display(Image(filename=str(figures / "qq_evaluation.png")))'''),
md(r'''## 5. 有限分位尾部与渐近尾部

$$\lambda_L=\lim_{q\downarrow0}\Pr(V\le q\mid U\le q).$$
Gaussian Copula 的非退化情况为零；t Copula 为
$$\lambda_L=\lambda_U=2T_{\nu+1}\left(-\sqrt{\frac{(\nu+1)(1-\rho)}{1+\rho}}\right).$$
有限 $q$ 时比较的是 $C(q,q)/q$，不等于极限系数。两个 Copula 家族都上下尾对称；TGH 的偏态不能改变这一 Copula 限制。

经验尾部用各时期内部的秩描述，不参与训练。必须同时看交集计数与条件分母，尤其评估段 1% 尾部只有很少观测。'''),
code('''model_tail = pd.read_csv(tables / "model_finite_tails.csv")
empirical_tail = pd.read_csv(tables / "empirical_finite_tails.csv")
display(model_tail.loc[model_tail.q.eq(.05)])
display(empirical_tail.loc[empirical_tail.q.eq(.05)])
display(Image(filename=str(figures / "finite_tail_comparison.png")))'''),
md('''## 6. 日期口径是否改变统计形态？

比较完整共同区间、严格原生匹配子集、聚合区间补集。这是描述性敏感性分析，不根据结果改变筛选规则。共同日期方案包含390个此前不能直接配对的区间；后续路径监测仍可能遗漏区间内部峰谷。'''),
code('''display(result["comparison"].loc[result["comparison"].split.eq("all")])'''),
md('''## 7. 独立正确性检查

独立读取原始 CSV，用 Decimal/math.log 复算收益；验证累计收益与原生区间相加一致；用 Brent 算法核对 TGH 二分反演，独立 Jacobian 与条件密度分解核对实际似然；检查解析极限、密度归一化、CDF/PPF、参数恢复、收敛与正定性。所有原始输入读取前后哈希不变。'''),
code('''checked = subprocess.run([sys.executable, str(ROOT / "scripts/check_experiment2.py")],
                         cwd=ROOT, capture_output=True, text=True)
if checked.returncode:
    raise RuntimeError(checked.stdout + checked.stderr)
validation = json.loads((output / "validation.json").read_text())
assert validation["status"] == "passed"
display(pd.Series({k: validation[k] for k in ["status", "optimizer_runs", "max_return_error",
                    "max_margin_reference_error", "max_joint_reference_error",
                    "max_TGH_inverse_relative_residual"]}))'''),
md('''## 8. 解释结果与限制

高平均似然不证明尾部或回撤预测正确。比较TGH与t边缘时，同时看评分差距、Q-Q图、AD和有限分位尾部。优化多起点稳定性不能代替参数抽样不确定性；这里没有给出不适用的 IID 标准误。

长样本非平稳、波动聚集、日历跨度差异、未处理汇率/股息和不完全同步收盘均保留为限制。实验二没有消除这些问题。'''),
code('''models = result["models"]
best = models.loc[models.evaluation_mean_loglik.idxmax()]
baseline = models.loc[models.model.eq("StudentT__StudentT")].iloc[0]
print("评估段最高分模型：", best.model)
print("相对 t 边缘 + t Copula 的每区间 log-score 差：",
      best.evaluation_mean_loglik - baseline.evaluation_mean_loglik)
print("差异尚无抽样区间，不能据此宣称显著优越；未自动选择后续模型。")'''),
md('''## 口试提纲与停止点

1. 为什么共同价格日期方案比直接串接被过滤收益更适合路径？
2. 如何分开解释边缘厚尾、边缘偏态和 Copula 尾部依赖？
3. IFM 两步与联合 MLE 的目标有什么不同？
4. TGH 为什么需要反演和 Jacobian，如何独立核对？
5. 为什么渐近尾部依赖为零仍可能观察到共同极端下跌？
6. 为什么评估似然最高不等于最大回撤估计最好？

本 Notebook 到此结束。先向用户汇报并获得明确确认，才开展 Experiment 3。

参考：[Xu & Genton (2015)](https://marcgenton.github.io/2015.XG.CSDA.pdf)、[SciPy multivariate_t](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.stats.multivariate_t.html)、[statsmodels StudentTCopula](https://www.statsmodels.org/v0.14.4/generated/statsmodels.distributions.copula.api.StudentTCopula.html)。''')]

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python (STAT Final Project)', 'language': 'python', 'name': 'stat-final-project'},
    'language_info': {'name': 'python', 'version': '3.13.5'}})
# Markdown uses single LaTeX backslashes; builder raw literals above are escaped
# for source readability by this normalization, not by changing mathematical text.
for cell in notebook.cells:
    if cell.cell_type == 'markdown':
        cell.source = cell.source.replace('\\\\', '\\')
nbf.validate(notebook)
nbf.write(notebook, ROOT/'notebooks/02_marginals_and_copulas.ipynb')
print('Created output-free Experiment 2 notebook.')
