"""Two-panel empirical histograms with frozen E2 Gaussian and Student-t margins."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm,t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P.parents[1]
d=pd.read_csv(R/'data/processed/experiment2/common_interval_returns.csv',float_precision='round_trip')
fits=json.loads((R/'reports/experiment2/fits.json').read_text())['margins']
assert len(d)==10367 and (d.split=='train').sum()==8293
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(10.4,3.9),sharex=True,sharey=True,layout='constrained')
colors={'US':'#347ca5','CA':'#b87548'};series=[100*d['log_return_'+m].to_numpy() for m in ['US','CA']];max_abs=np.ceil(max(np.max(abs(s)) for s in series));edges=np.linspace(-max_abs,max_abs,101);grid=np.linspace(-max_abs,max_abs,2500)
for ax,m,x in zip(axes,['US','CA'],series):
 hist,_,_=ax.hist(x,bins=edges,density=True,color=colors[m],alpha=.52,edgecolor='none',label='Empirical returns')
 g=fits['Gaussian'][m]['parameters'];st=fits['StudentT'][m]['parameters'];gpdf=norm.pdf(grid,loc=100*g['loc'],scale=100*g['scale']);tpdf=t.pdf(grid,df=st['df'],loc=100*st['loc'],scale=100*st['scale'])
 ax.plot(grid,gpdf,color='#243746',lw=1.8,label='Gaussian (train fit)');ax.plot(grid,tpdf,color='#9c3f2f',lw=1.8,ls='--',label='Student-t (train fit)')
 ax.set(title=f'({"a" if m=="US" else "b"}) {"United States" if m=="US" else "Canada"}',xlabel='Common-interval log return (%)',xlim=(-max_abs,max_abs),ylabel='Density per percentage point');ax.legend(frameon=False,fontsize=8,loc='upper right')
 assert np.isclose(sum(hist*np.diff(edges)),1) and np.isfinite(gpdf).all() and np.isfinite(tpdf).all()
fig.suptitle('Empirical returns and training-fitted marginal densities',fontsize=12)
out=P/'figures'
for ext in ['pdf','png']:
 fig.savefig(out/f'fig_us_ca_hist_gaussian_student_t.{ext}',dpi=200,bbox_inches='tight')
plt.close(fig)
(P/'eda/histogram_two_panel_metadata.json').write_text(json.dumps({'data':'data/processed/experiment2/common_interval_returns.csv','fits':'reports/experiment2/fits.json','n_all':10367,'n_train':8293,'histogram_sample':'all common-interval returns','fit_sample':'training only','bins':100,'range_percent':[-float(max_abs),float(max_abs)],'output':'figures/fig_us_ca_hist_gaussian_student_t.pdf','no_refit':True},indent=2)+'\n')
