"""Scientific plots and a Chinese teaching report generated from actual fits."""
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2]/'.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .distributions import margin_ppf
from .experiment1 import markdown_table


def plots(frame, fits, models, model_tail, empirical, folder):
    plt.rcParams.update({'font.size': 10, 'figure.dpi': 120, 'savefig.dpi': 160})
    for split in ['train', 'evaluation']:
        data = frame.loc[frame.split.eq(split)]
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained')
        for i, m in enumerate(['US', 'CA']):
            sample = np.sort(data[f'log_return_{m}'].to_numpy()); q = (np.arange(len(sample))+.5)/len(sample)
            for j, family in enumerate(fits['margins']):
                ax = axes[i, j]; theoretical = margin_ppf(q, fits['margins'][family][m])
                ax.scatter(100*theoretical, 100*sample, s=7, alpha=.55, rasterized=True)
                low, high = 100*min(theoretical.min(), sample.min()), 100*max(theoretical.max(), sample.max())
                ax.plot([low, high], [low, high], color='black', lw=1)
                ax.set(title=f'{m} / {family}', xlabel='Fitted quantile (log return, %)', ylabel='Observed quantile (%)')
                ax.grid(alpha=.2)
        fig.suptitle(f'{split.title()} Q-Q plots | fits use training data only | all observations retained')
        fig.savefig(folder/f'qq_{split}.png', metadata={'Software': 'STAT project E2'}); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    ordered = models.sort_values('evaluation_mean_loglik')
    ax.barh(ordered.model, ordered.evaluation_mean_loglik, color='#326ba8')
    for i, value in enumerate(ordered.evaluation_mean_loglik):
        ax.text(value+.025, i, f'{value:.4f}', va='center')
    ax.set(xlabel='Mean joint log density (natural log; decimal-return units)',
           title='Chronological evaluation scores | higher is better | IFM fits', xlim=(0, 1.13*ordered.evaluation_mean_loglik.max()))
    fig.savefig(folder/'evaluation_scores.png', metadata={'Software': 'STAT project E2'}); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained', sharey=True)
    for ax, side in zip(axes, ['lower', 'upper']):
        for model, group in model_tail.groupby('model', sort=False):
            ax.plot(group.q, group[f'{side}_conditional'], label=model, lw=1.5)
        for split, marker in [('train', 'o'), ('evaluation', 'x')]:
            e = empirical.loc[empirical.split.eq(split) & empirical.side.eq(side)]
            ax.scatter(e.q, e.CA_given_US, marker=marker, s=55, color='black', label=f'Empirical {split}', zorder=10)
        ax.set(title=f'{side.title()} tail | CA conditional on US', xlabel='Marginal tail level q', ylim=(0, 1))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Finite-level conditional exceedance probability')
    axes[1].legend(fontsize=8, loc='best')
    fig.suptitle('Symmetric copula curves vs period-specific empirical ranks (not asymptotic lambda)')
    fig.savefig(folder/'finite_tail_comparison.png', metadata={'Software': 'STAT project E2'}); plt.close(fig)


def report(frame, fits, margins, models, comparison, split, config, model_tail, empirical, path):
    best = models.loc[models.evaluation_mean_loglik.idxmax()]
    baseline = models.loc[models.model.eq('StudentT__StudentT')].iloc[0]
    fitted_tail = model_tail.loc[model_tail.model.eq('TukeyGH__StudentT') & model_tail.q.eq(.05)].iloc[0]
    observed_tail = empirical.loc[empirical.split.eq('evaluation') & empirical.side.eq('lower') & empirical.q.eq(.05)].iloc[0]
    rows = ["# Experiment 2：共同区间上的边缘与 Copula 拟合", "",
            "## 问题与范围", "",
            "比较 Gaussian/Student-t 边缘与 Gaussian/Student-t Copula 的四个基线，加上 Tukey g-and-h（TGH）边缘对应两种 Copula，共六个联合模型。两市场采用同一家族但分别估计参数。未执行 GARCH、最大回撤模拟、MCMC 或 Experiment 3。",
            "本报告数值由实际运行生成；独立检查与 Notebook 复现状态分别见 validation.json 和 notebook_validation.json，不能仅凭本报告视作已经验证。", "",
            "## 样本、定义与可复现性", "",
            "美国 I0003/prccd、加拿大 CFMRC/ind1；保留所有原始记录，不插补、不填零、不缩尾、不拼接备用来源。先取共同价格日期 s[k]，再计算 R_i,k=P_i(s[k])/P_i(s[k-1])-1，r_i,k=log(1+R_i,k)。每个区间保存端点价格、来源行号、日历跨度和各市场原生步数。",
            f"共同区间 {len(frame):,} 个，覆盖 {split['first_start']} 至 {split['last_end']}，其中 {split['aggregated_intervals']} 个聚合了至少一个市场的多个原生区间。前 {split['train_n']:,} 个训练，后 {split['evaluation_n']:,} 个评估。训练结束 {split['train_last_end']}；首个评估区间 {split['evaluation_first_start']} → {split['evaluation_first_end']}。",
            "各模型使用完全相同的样本和切点；中心/尺度仅用训练段计算。评估期已在 E1 探索性分析中查看，不能称为严格盲测。主种子 20261127，拟合和确定性积分本身不用随机数；合成正确性检查使用 SeedSequence 独立子流。依赖版本、输入和代码哈希见运行清单。", "",
            "## 数学与估计", "",
            "Gaussian：r=mu+sigma Z；Student-t：r=mu+s T_nu，s 为尺度而非标准差，标准差 s sqrt(nu/(nu−2)) 需要 nu>2。",
            "TGH：r=a+b tau_g,h(Z)，Z~N(0,1)，tau=(exp(gZ)−1)/g × exp(hZ²/2)，g=0 时取 Z exp(hZ²/2)。密度 log f(r)=log phi(z)−log b−log tau'(z)，z=tau^−1((r−a)/b)。位置 a 不必等于均值，b 不等于标准差，g 的符号控制偏态，h 控制尾部。",
            "本实现用带括区间的数值二分反演和 Jacobian 求实际密度，再多起点优化似然。不是分位数匹配，也不是 Xu–Genton 论文的插值近似似然算法。反演误差、导数、密度和极限由独立方法检验。",
            "联合密度 f(x,y)=c(F_US(x),F_CA(y)) f_US(x) f_CA(y)。Gaussian Copula 密度等于二元正态密度除以两个标准正态密度；Student-t Copula 同理使用同一 Copula 自由度。边缘 t 自由度与 Copula 自由度分别估计，不必相同。rho 是潜在相关/形状参数，不直接等于原始收益 Pearson 相关；有限自由度 t Copula 的 rho=0 不等于独立。",
            "IFM：先分别最大化边缘训练似然，再固定边缘以概率积分变换最大化 Copula 似然。使用 log-CDF 与 log-survival 避免极端概率舍入成 0/1，不任意裁剪 PIT 或删除极端记录。所有优化起点、收敛信息与参数界限保存在 fits.json/configs/experiment2.json。",
            "工作约束：边缘 t 的 nu∈[2.05,100]；TGH g∈[−2,2]、h∈[0.0001,0.49]；Copula rho∈[−0.995,0.995]，t Copula nu∈[0.5,100]。边缘约束确保有限对数收益方差；TGH 正 h 下界避免单侧支持退化，Gaussian 作为独立基线。h<1/4 才有有限四阶矩，nu>4 才有 t 的有限四阶矩，不能只因样本峰度有限就假定总体峰度存在。参数上界是预设数值搜索范围，不是经济规律。", "",
            "## 边缘参数与比较", "",
            markdown_table(['市场', '家族', '位置', '尺度', 'nu', 'g', 'h', 'AIC*', 'BIC*', '训练 AD', '评估 AD', '评估均值 log f'],
                [[r.market, r.family, f'{r.loc:.7f}', f'{r.scale:.7f}',
                  f'{r.df:.4f}' if np.isfinite(r.df) else '—', f'{r.g:.5f}' if np.isfinite(r.g) else '—',
                  f'{r.h:.5f}' if np.isfinite(r.h) else '—', f'{r.AIC_working_IID:.2f}', f'{r.BIC_working_IID:.2f}',
                  f'{r.train_AD:.3f}', f'{r.evaluation_AD:.3f}', f'{r.evaluation_mean_loglik:.5f}'] for r in margins.itertuples()]),
            "", "*边缘 AIC=2k−2ell、BIC=k log(n)−2ell，来自训练段受约束边缘 MLE。它们以独立同分布工作似然为前提；E1 已显示时间依赖，故作为描述性模型比较，不能赋予严格 IID 选模保证。密度可能大于 1，log density 为正、AIC 为负不构成错误，所有收益采用小数单位。",
            "AD=−n−(1/n)Σ(2i−1)[log F(x_(i))+log(1−F(x_(n+1−i)))]; 参数经估计且数据相关，不报告套用标准 AD 表得到的 p 值。不同样本量/时期的 AD 不直接当作优劣变化倍数。", "",
            "矩存在性也须结合参数解释：如果边缘 t 的 nu≤3，总体三阶绝对矩不存在，不能把样本偏度与其总体偏度比较；nu≤4 时总体四阶矩不存在。TGH 的 h<1/4 条件则保证四阶矩存在，但接近该边界仍会有很强尾部敏感性。",
            "## 六个联合模型", "",
            markdown_table(['边缘', 'Copula', '总参数 k', 'rho', 'Copula nu', '训练均值 log f', '评估均值 log f', '渐近下/上尾依赖'],
                [[r.margin, r.copula, r.k_total, f'{r.rho:.5f}', f'{r.df:.4f}' if np.isfinite(r.df) else '—',
                  f'{r.train_mean_loglik:.5f}', f'{r.evaluation_mean_loglik:.5f}', f'{r.lambda_lower:.5f}'] for r in models.itertuples()]),
            "", f"本次评估段最高平均联合 log density 为 **{best.model}**（{best.evaluation_mean_loglik:.5f}）。这是当前时期和评分指标的结果，不是总体最优或最大回撤估计最优的证明；没有因此自动选定后续模型。",
            f"相对于 Student-t 边缘 + Student-t Copula，最高分候选每区间平均仅提高 {best.evaluation_mean_loglik-baseline.evaluation_mean_loglik:.6f}，评估段总差 {best.evaluation_loglik-baseline.evaluation_loglik:.4f}。未对相关评分差估计抽样区间，不能将这点差异直接称为显著胜出。",
            "联合 CSV 另列 IFM 的 2k−2ell 与 k log(n)−2ell 惩罚分数，列名明确 NOT_joint_MLE_AIC/BIC。IFM 没有同时最大化所有参数，故这些分数不能冒充标准联合 MLE AIC/BIC。六模型参数数依次由两套边缘参数与一套 Copula 参数相加。", "",
            "## 尾部依赖", "",
            "lambda_L=lim_(q→0)P(V≤q|U≤q)。非退化 Gaussian Copula 的渐近 lambda_L=lambda_U=0；t Copula 为 2 T_(nu+1)(−sqrt((nu+1)(1−rho)/(1+rho)))。两个家族上下尾对称：TGH 可以改变收益边缘偏态，但不会把这个 Copula 变成上下尾依赖不对称的 Copula。",
            "在 q=0.01,0.025,0.05,0.1 另报告 C(q,q)/q，使用一维条件分布确定性积分；这与 q→0 的渐近系数不同。经验尾部按训练/评估期各自秩作描述，报告交集计数和条件分母。评估期 1% 尾部样本很少，经验比率不稳定；不构造依赖错误的 IID 二项置信区间。", "",
            f"具体失配提示：TGH+t Copula 在 q=5% 的下尾条件概率为 {fitted_tail.lower_conditional:.4f}，评估期经验秩比率为 {observed_tail.CA_given_US:.4f}（{observed_tail.joint_count}/{observed_tail.US_tail_count}）。这提示平均似然较高仍不能充分描述该评估期的共同尾部；经验阈值按评估期秩定义，不能把差值解释为已校准的固定收益阈值预测误差。",
            "## 日期口径敏感性", "",
            "下面只比较描述量，不用结果重新筛选数据。完整对照包括训练/评估分段，见 alignment_sensitivity.csv。严格原生区间是共同样本的子集，聚合组是其补集。",
            markdown_table(['市场', '样本', 'n', '标准差 %', '偏度', '超额峰度', '1%分位 %'],
                [[r.market, r.sample, r.n, f'{100*r.std:.4f}', f'{r.skew:.3f}', f'{r.excess_kurtosis:.3f}', f'{100*r.q01:.3f}']
                 for r in comparison.loc[comparison.split.eq('all')].itertuples()]), "",
            "## 正确性检查与局限性", "",
            "独立检查包括原始输入保护、Decimal 重算全部区间收益、原生收益连乘/对数相加一致性、训练切点、正定相关矩阵、独立 Brent 反演/导数/密度积分、标准库 Copula 密度对照、尾部积分和多起点稳定性；合成样本恢复另作检查。详细实际通过状态见 validation.json。",
            "多起点收敛到相同参数仅说明优化稳定，不能代替抽样不确定性。未报告 IID 参数标准误或置信区间；长期非平稳、波动聚集、混合日历跨度和模型误设均会影响参数与评分。全样本偏度主要由极端值影响，TGH g 不必呈现同等程度的负值。",
            "共同观察步不是固定日历日，后续回撤只能先解释为共同日期监测的回撤。价格指数不含股息，本币收益组合没有汇率调整；日期相同也不保证提前收市等时点完全同步。完整历史交易日历与原数据库凭证尚未补齐。对数厚尾模型指数变换后的收益矩可能不存在，不能根据有限对数方差推出有限简单收益期望。", "",
            "## 图形与口试要点", "",
            "![训练 Q-Q](../figures/experiment2/qq_train.png)", "",
            "![评估 Q-Q](../figures/experiment2/qq_evaluation.png)", "",
            "![评估评分](../figures/experiment2/evaluation_scores.png)", "",
            "![有限分位尾部依赖](../figures/experiment2/finite_tail_comparison.png)", "",
            "口试依次解释：为何先对齐价格再计算收益；边缘形状与 Copula 依赖如何分工；IFM 两步与联合 MLE 的区别；t 边缘与 t Copula 的自由度区别；TGH 的变换、反演和 Jacobian；为何 Gaussian Copula 渐近尾依赖为零仍可能有有限分位共同下跌；为何好似然不能证明好回撤预测。", "",
            "方法来源：[Xu & Genton (2015)](https://marcgenton.github.io/2015.XG.CSDA.pdf) 支持 TGH 定义、Jacobian 与数值估计背景；本项目使用直接反演。[SciPy 1.15.3 multivariate_t](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.stats.multivariate_t.html) 用于独立联合密度对照；[statsmodels StudentTCopula](https://www.statsmodels.org/v0.14.4/generated/statsmodels.distributions.copula.api.StudentTCopula.html) 用于交叉核对。", "",
            "本实验完成检查与汇报后停止，Experiment 3 尚未授权。"]
    path.write_text('\n'.join(rows)+'\n')
