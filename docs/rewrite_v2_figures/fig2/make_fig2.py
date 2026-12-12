from pathlib import Path
import sys,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'code/qecpareto_server/src'))
from qecpareto.code import CSSCode
from qecpareto.failure import truncated_failure
out=Path(__file__).parent
src=root/'results/week1_pilot_and_validation/validation_truncated/validation_W4.json'
d=json.loads(src.read_text()); rows=d['rows']; assert len(rows)==2000 and d['W']==4 and d['p']==.01
assert len({json.dumps(r['key']) for r in rows})==2000
maxdiff=0
for r in rows:
    n,hx,hz=r['key']; t=truncated_failure(CSSCode(n,tuple(hx),tuple(hz)),W=4)
    maxdiff=max(maxdiff,abs(t['p_hat']-r['p_hat']),abs(t['upper']-r['upper']))
assert maxdiff<1e-14
ns=sorted({r['n'] for r in rows}); stats={}; positions=[]; widths=[]
for n in ns:
    a=np.array([[r['P_D'],r['p_hat'],r['upper']] for r in rows if r['n']==n]); p,l,u=a.T
    assert len(a)==400 and np.all(p>0) and np.all(u>l)
    violations=int(np.sum((l>p+1e-14)|(p>u+1e-14)))
    positions.append((p-l)/(u-l)); widths.append((u-l)/p)
    stats[n]={'count':len(a),'violations':violations,'zero_exact':int(sum(p==0)),'position_min':float(min(positions[-1])),'position_max':float(max(positions[-1])),'median_relative_width':float(np.median(widths[-1])),'max_relative_width':float(max(widths[-1]))}
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(1,2,figsize=(7.2,3.25),layout='constrained')
rng=np.random.default_rng(20261102)
for i,(n,vals) in enumerate(zip(ns,positions),1):
    ax[0].scatter(i+rng.uniform(-.19,.19,len(vals)),vals,s=3,alpha=.24,color='#1b6969',linewidths=0)
    ax[0].text(i,1.065,'400/400',ha='center',fontsize=8)
for y in [0,1]:ax[0].axhline(y,color='0.35',lw=.7,ls='--')
ax[0].set(xticks=range(1,6),xticklabels=ns,ylim=(-.05,1.17),xlabel='Block length $n$',ylabel=r'Exact-value position $(P_D-L_W)/(U_W-L_W)$',title='(a) Numerical coverage')
bp=ax[1].boxplot(widths,tick_labels=ns,showfliers=True,whis=(0,100),widths=.5,patch_artist=True,medianprops={'color':'#9f5520','linewidth':1.3},boxprops={'facecolor':'white','edgecolor':'#1b6969'},whiskerprops={'color':'#1b6969'},capprops={'color':'#1b6969'})
ax[1].set(yscale='log',xlabel='Block length $n$',ylabel=r'Relative interval width $(U_W-L_W)/P_D$',title='(b) Resolution across codes')
ax[1].grid(axis='y',which='major',lw=.4,alpha=.25)
for ext in ['pdf','svg','png']:fig.savefig(out/f'fig2_validation_v1.{ext}',dpi=300)
summary={'source':str(src.relative_to(root)),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'W':4,'p':.01,'tolerance':1e-14,'recomputed_W4_endpoint_max_absolute_difference':maxdiff,'stats':stats,'note':'Full-enumeration P_D read from archive, not rerun; all W4 endpoints recomputed from archived code keys. No new searches.'}
(out/'validation_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
