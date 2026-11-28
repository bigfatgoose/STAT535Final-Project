"""Static scientific figures and a Chinese E3a report."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .experiment1 import markdown_table


def plots(frame,filtered,tables,folder):
    plt.rcParams.update({'font.size':10,'savefig.dpi':160})
    dates=pd.to_datetime(frame.interval_end);cut=dates[frame.split.eq('evaluation')].iloc[0]
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained',sharex=True)
    for ax,m in zip(axes,['US','CA']):
        ax.plot(dates,100*np.sqrt(filtered[f'StudentT_variance_{m}']),lw=.8)
        ax.axvline(cut,color='black',ls='--');ax.set(ylabel='Conditional sigma (%)',title=f'{m}: Student-t GARCH(1,1)')
        ax.grid(alpha=.2)
    fig.suptitle('Training-fit parameters; evaluation states use past observations only')
    fig.savefig(folder/'conditional_volatility.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    for name,g in tables['rolling_dependence'].groupby('series',sort=False):
        ax.plot(pd.to_datetime(g.end),g.kendall,label=name,lw=1.5)
    ax.axvline(cut,color='black',ls='--');ax.legend();ax.grid(alpha=.2)
    ax.set(title='Rolling Kendall dependence: 756 common steps, stride 252 (descriptive)',ylabel='Kendall tau',xlabel='Window end')
    fig.savefig(folder/'rolling_dependence.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    models=tables['joint_models'].sort_values('evaluation_mean_loglik')
    colors=['#326ba8' if m.startswith('GARCH') else '#aaaaaa' for m in models.model]
    ax.barh(models.model,models.evaluation_mean_loglik,color=colors)
    for i,v in enumerate(models.evaluation_mean_loglik):ax.text(v+.02,i,f'{v:.4f}',va='center')
    ax.set(xlim=(0,models.evaluation_mean_loglik.max()*1.12),xlabel='Mean joint log density in decimal-return units',
           title='Same chronological evaluation sample | blue: conditional GARCH models')
    fig.savefig(folder/'evaluation_scores.png');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    calibration=tables['predictive_tail_calibration']
    for model,color in [('Static_StudentT__StudentT','#999999'),('GARCH_StudentT__StudentT','#326ba8')]:
        for side,style in [('lower','-'),('upper','--')]:
            g=calibration.loc[calibration.model.eq(model)&calibration.split.eq('evaluation')&calibration.side.eq(side)]
            values=[g.US_rate/g.q,g.CA_rate/g.q,g.observed_joint_rate/g.model_joint_probability,
                    g.observed_CA_given_US/g.model_conditional]
            for ax,y in zip(axes.flat,values):ax.plot(100*g.q,y,style,color=color,marker='o',label=f'{model} / {side}')
    for ax,title in zip(axes.flat,['US tail frequency / nominal q','CA tail frequency / nominal q',
                                 'Joint frequency / predicted joint probability','Conditional frequency / predicted conditional probability']):
        ax.axhline(1,color='black',lw=1);ax.grid(alpha=.2);ax.set(title=title,xlabel='Nominal tail level (%)',ylabel='Calibration ratio')
    axes[1,1].legend(fontsize=7)
    fig.suptitle('Predictive PIT calibration | model-specific thresholds | evaluation sample')
    fig.savefig(folder/'predictive_tail_calibration.png');plt.close(fig)


def report(frame,tables,config,path):
    models=tables['joint_models'];margins=tables['garch_parameters'];diag=tables['residual_diagnostics']
    calibration=tables['predictive_tail_calibration'];rank=tables['empirical_rank_tails'];blocks=tables['time_blocks']
    chosen=models.loc[models.model.eq('GARCH_StudentT__StudentT')].iloc[0]
    base=models.loc[models.model.eq('Static_StudentT__StudentT')].iloc[0]
    recent=blocks.drop_duplicates(['series','split','block'])
    tg=recent.loc[recent.series.eq('GARCH_StudentT')]
    dyn=models.loc[models.model.str.startswith('GARCH_')]
    diag_t=diag.loc[diag.series.eq('GARCH_StudentT')&diag.split.eq('evaluation')]
    example=calibration.loc[calibration.model.eq('GARCH_StudentT__StudentT')&calibration.split.eq('evaluation')&calibration.q.eq(.01)]
    lo=example.loc[example.side.eq('lower')].iloc[0];hi=example.loc[example.side.eq('upper')].iloc[0]
    lines=['# Experiment 3a：GARCH-Copula 与依赖随时间变化的检查','',
        '本步是已授权 Experiment 3 中的时间依赖诊断与条件分布比较，不是完整的历史回撤/重采样实验。用户已明确暂缓 Pareto；未拟合 Pareto/GPD、未开展 EVT、未模拟回撤、未实现 MCMC。','',
        '## 问题与比较口径','',
        'E2 在四个预设水平的经验秩尾部对照中存在失配，但这不等同已证明任意固定跌幅或最大回撤概率被低估。本步检查：时变波动能否解释部分失配，过滤后是否仍有残差依赖，以及训练与评估时期依赖形态是否稳定。',
        f"沿用共同区间 {len(frame):,} 个、训练 {int(frame.split.eq('train').sum()):,} / 评估 {int(frame.split.eq('evaluation').sum()):,}。不改变输入、日期规则、训练切点或收益单位。静态基线直接读取 E2 参数，未重新拟合；评估期曾被 E1/E2 查看，不能称严格盲测。",
        '比较 Gaussian/单位方差 Student-t 创新的 GARCH(1,1)，各结合 Gaussian/t Copula 共四模型，E2 六模型保留为静态参考。TGH 没有被直接塞入 GARCH 创新：本步按照原计划聚焦 Gaussian/t 的可解释比较，避免未经验证的创新中心与方差标准化。','',
        '## 本次实际结果的解释','',
        f"四个 GARCH 联合候选中，{int(dyn.evaluation_gain_vs_matching_static.gt(0).sum())} 个评估平均 log density 高于各自静态对应模型；最高候选是 {models.loc[models.evaluation_mean_loglik.idxmax(),'model']}。这支持引入条件波动改善当前条件密度描述，但不是尾部风险已校准的证明。",
        f"扣除 GARCH-t 波动后，三个训练区块到两个评估区块的 Kendall tau 为 {', '.join(f'{v:.4f}' for v in tg.kendall)}。近期依赖较早期更强的模式仍存在，说明只改变边缘波动不足以解释全部依赖变化；这是描述证据，没有进行结构突变检验。",
        f"GARCH-t+t 的 Copula 极限尾部系数为 {chosen.lambda_limit:.4f}，静态 t+t 为 {base.lambda_limit:.4f}。前者描述标准化创新，后者描述原始收益，不能把系数下降解释为组合总体风险下降。",
        f"GARCH-t 评估段的残差诊断中，{int(diag_t.reject_holm.sum())}/{len(diag_t)} 项在统一 Holm 校正后仍拒绝；残差尚不能视为已验证的 IID 创新。下文预测 PIT 表还显示下尾与上尾不同方向的校准误差，应同时报告。",'',
        '## 数学、初始值与估计','',
        'r_i,t=mu_i+sqrt(h_i,t) z_i,t；h_i,t=omega_i+alpha_i(r_i,t−1−mu_i)^2+beta_i h_i,t−1。创新均值零、方差一；t 创新使用 sqrt((nu−2)/nu)T_nu，nu>2。',
        '约束 omega>0、alpha,beta>0、alpha+beta≤0.9999。初始 h_0 固定为训练样本总体方差；优化采用百分比收益，omega 随尺度平方转换，报告还原小数单位。训练过滤是回顾性的，因为初始方差来自整个训练样本；评估状态则只使用当前区间开始前已知的收益。',
        '先以条件边缘似然拟合 GARCH，再将标准化残差按所拟合创新 CDF 转成 PIT，采用 IFM 估计 Copula。条件联合 log density = log c(U_US,t,U_CA,t)+Σ[log f_z(z_i,t)−0.5 log h_i,t]。Jacobian 不可遗漏，否则不能与 E2 的小数收益密度比较。',
        '评估期冻结全部训练参数；根据上一期已实现收益递推本期条件方差。这是条件单步密度评价，不是把未来整条收益路径交给模型。共同步并非等长日历日；本模型在共同观测步上离散递推，不采用日历时长调整。多起点、初值、边界、窗口长度与四个尾部水平在配置中预设。','',
        '## GARCH 参数与条件密度得分','',
        markdown_table(['创新','市场','mu','omega','alpha','beta','alpha+beta','nu','触界'],
            [[r.family,r.market,f'{r.mu:.7f}',f'{r.omega:.3e}',f'{r.alpha:.5f}',f'{r.beta:.5f}',f'{r.persistence:.5f}',
              f'{r.df:.3f}' if np.isfinite(r.df) else '—',r.boundary_parameters or '无'] for r in margins.itertuples()]),'',
        markdown_table(['模型','训练平均 log f','评估平均 log f','Copula rho','Copula nu','极限尾依赖'],
            [[r.model,f'{r.train_mean_loglik:.6f}',f'{r.evaluation_mean_loglik:.6f}',f'{r.rho:.4f}',
              f'{r.df:.3f}' if np.isfinite(r.df) else '—',f'{r.lambda_limit:.4f}'] for r in models.itertuples()]),'',
        f"GARCH-t+t 相对静态 t+t 的评估平均 log density 差为 {chosen.evaluation_mean_loglik-base.evaluation_mean_loglik:.6f}/区间。此评分使用同一实际收益样本，可以直接比较；没有估计该相关评分差的抽样区间，不能仅据正差声称统计显著或风险估计最优。",'',
        '## 预测 PIT 校准：四个水平一起看','',
        '对每个模型，用自身的条件边缘 q 分位数定义超出事件。理论边缘超出概率为 q，理论联合概率为 C(q,q)=q×有限尾部条件概率。下表报告评估期计数；US/CA 超出频率偏离 q 表示边缘校准误差，联合偏离还涉及依赖。模型之间阈值不同，不能把计数多少直接解释为实际风险大小或当作相同事件的概率预测比赛。',
        markdown_table(['模型','尾侧','q','US次数','CA次数','共同次数','预计共同次数','经验条件比率','模型条件概率'],
          [[r.model,r.side,f'{100*r.q:g}%',r.US_count,r.CA_count,r.joint_count,f'{r.expected_joint_count:.2f}',
            f'{r.observed_CA_given_US:.4f}',f'{r.model_conditional:.4f}']
           for r in calibration.loc[calibration.split.eq('evaluation')&calibration.model.isin(['Static_StudentT__StudentT','GARCH_StudentT__StudentT'])].itertuples()]),'',
        '这是预测 PIT 阈值校准，与 E2 的期内秩阈值对照不同；两者都输出，不能混用。1%条件样本少，四个水平嵌套，时间依赖和模型估计影响误差；未套用 IID 二项区间或多次独立检验结论。','',
        f"分母效应的实际例子：GARCH-t+t 的1%下尾，美国超出 {lo.US_count} 次、两市场共同超出 {lo.joint_count} 次，模型预计共同 {lo.expected_joint_count:.2f} 次；上尾美国仅超出 {hi.US_count} 次、共同 {hi.joint_count} 次，模型预计共同 {hi.expected_joint_count:.2f} 次。虽然上尾条件比率 {hi.joint_count}/{hi.US_count}={hi.observed_CA_given_US:.2f} 大于模型条件概率 {hi.model_conditional:.2f}，上尾联合次数却少于模型预计。故必须同时看边缘频率、联合频率与条件分母，不能只看一个条件比率就断定概率偏乐观。",'',
        '## 过滤前后的秩尾部与时间变化','',
        markdown_table(['序列','时期','尾侧','q','共同/US尾部','经验条件比率'],
          [[r.series,r.split,r.side,f'{100*r.q:g}%',f'{r.joint_count}/{r.US_count}',f'{r.CA_given_US:.4f}']
           for r in rank.loc[rank.series.isin(['raw','GARCH_StudentT'])].itertuples()]),'',
        'raw 表示实际收益的期内相对尾部；GARCH 残差表示相对于当时预测波动率的异常程度，事件含义不同。过滤后尾部关联变化不等于真实风险被消除。','',
        markdown_table(['序列','区块','日期','n','Kendall tau','Spearman'],
          [[r.series,f'{r.split}_{r.block}',f'{r.start} 至 {r.end}',r.n,f'{r.kendall:.4f}',f'{r.spearman:.4f}']
           for r in blocks.drop_duplicates(['series','split','block']).loc[lambda t:t.series.isin(['raw','GARCH_StudentT'])].itertuples()]),'',
        '另提供756共同步、每252步移动的 Kendall/Spearman/Pearson 描述曲线。窗口重叠、各区块尾部计数稀少；这不是结构突变检验，也不是时间变化 Copula 参数模型。训练段早期窗口的残差使用整段训练估计参数，标为回顾性描述。','',
        '## 残差依赖检查','',
        f"收益/残差及其中心化平方的 Ljung–Box，以及 ARCH-LM，均固定5/10/20阶；全部 {len(diag)} 项共同做 Holm 校正。以下为拒绝数，详细效应和 p 值见 residual_diagnostics.csv。",
        markdown_table(['序列','时期','拒绝数','检验数'],
          [[name,split,int(g.reject_holm.sum()),len(g)] for (name,split),g in diag.groupby(['series','split'])]),'',
        '拟合后残差、厚尾与非平稳会影响这些常规渐近 p 值；Holm 不修复单项参考分布误差。拒绝减少不证明 IID，未拒绝也不证明模型正确。p=0 的数值输出单独标记为下溢。没有用评估期诊断结果调整参数或挑选阶数。','',
        '## 正确性、复现与限制','',
        '运行 scripts/run_experiment3a.py 后，用 scripts/check_experiment3a.py 独立核对方差循环递推、条件密度、训练/评估连续状态、过去信息约束、参数约束、标准化 t 创新、Copula 对照与尾部计数。输入哈希及 E1/E2 结果保持不变，依赖未更换。检查状态见 validation.json；干净内核复现见 notebook_validation.json。',
        '不报告未经依赖修正的参数置信区间。GARCH(1,1) 是对称波动模型，Copula 也仍上下尾对称；时变边缘不等于时变 Copula，仍可能留下杠杆效应、依赖变化和尾部不对称等失配。这里只披露限制，不自行新增模型。',
        '条件单步评分不能证明多周期最大回撤概率准确。价格指数缺股息、忽略汇率、共同日期监测和原始日历/来源限制继续适用。后续历史窗口、IID重采样和路径比较尚未运行，须完成本步汇报再决定。','',
        '## 图形与口试','',
        '![条件波动](../figures/experiment3a/conditional_volatility.png)','',
        '![滚动依赖](../figures/experiment3a/rolling_dependence.png)','',
        '![评估评分](../figures/experiment3a/evaluation_scores.png)','',
        '![预测阈值校准](../figures/experiment3a/predictive_tail_calibration.png)','',
        '口试顺序：先说明条件方差递推为什么只用过去收益；再说明单位方差 t 的缩放；解释条件密度的 Jacobian；区分原始收益秩尾部、残差秩尾部与预测 PIT；最后说明为何更好似然不等于更好回撤概率。',
        '公式参考：[arch 官方 GARCH 与标准化 t 创新说明](https://arch.readthedocs.io/en/latest/univariate/univariate_volatility_modeling.html)。本项目使用现有 SciPy 自行实现透明递推，未安装 arch 包。']
    path.write_text('\n'.join(lines)+'\n')
