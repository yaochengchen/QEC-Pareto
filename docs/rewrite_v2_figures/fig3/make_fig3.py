from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parents[3];out=Path(__file__).parent
paths=['results/main_signal_ablation/certified_fronts.json','results/sensitivity/night_A_n40_80k/certified_fronts.json','paper/union_fronts_n40.json']
m,e,u=[json.loads((r/p).read_text()) for p in paths]
def key(x):
 c=x['code'];return (c['n'],tuple(c['hx_int']),tuple(c['hz_int']))
assert sum(len(v['front']) for v in m.values())==477
assert [len(m[k]['front']) for k in ['n40_k2','n40_k4']]==[117,130]
assert [len(u[k]['front']) for k in ['n40_k2','n40_k4']]==[111,137]
for k in u:
 source={key(x):x for x in m[k]['front']+e[k]['front']}
 for x in u[k]['front']:
  assert key(x) in source
  assert all(x[f]==source[key(x)][f] for f in ['B_star','p_lower','p_upper'])
for d in [m,e,u]:
 for k,v in d.items():
  assert len({key(x) for x in v['front']})==len(v['front'])
  for x in v['front']:assert 0<x['p_lower']<=x['p_upper']<=1
threshold=.001
selected={}
for pool,d in [('main',m),('union',u)]:
 a=d['n40_k2']['front'];s=min((x for x in a if x['p_upper']<=threshold),key=lambda x:(x['B_star'],x['p_upper'],key(x)))
 selected[pool]={'B_star':s['B_star'],'L':s['p_lower'],'U':s['p_upper'],'code_key':key(s),'cheaper_min_L':min(x['p_lower'] for x in a if x['B_star']<s['B_star'])}
assert selected['main']['B_star']==139 and selected['union']['B_star']==135
assert selected['main']['cheaper_min_L']>threshold
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,3,figsize=(7.2,3.15),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.13]})
teal='#1b6969';orange='#9f5520'
def plot(ax,a,color,marker,open=False,scale=1,label=None,ms=3):
 x=np.array([v['B_star'] for v in a]);l=np.array([v['p_lower'] for v in a])*scale;h=np.array([v['p_upper'] for v in a])*scale
 ax.errorbar(x,(l+h)/2,yerr=(h-l)/2,fmt=marker,ms=ms,mfc='white' if open else color,mec=color,ecolor=color,mew=.65,elinewidth=.75,capsize=1.2,label=label,linestyle='none')
for ax,k,title in zip(axs[:2],['n20_k2','n40_k2'],['(a) Main menu: $(20,2)$','(b) Main menu: $(40,2)$']):
 plot(ax,m[k]['front'],teal,'o');ax.set(yscale='log',xlabel=r'Check weight $B_*$',title=title);ax.grid(axis='y',alpha=.2,lw=.4)
axs[0].set_ylabel(r'Block failure probability $P_D$')
axs[1].axhline(threshold,color='0.35',ls='--',lw=.8);axs[1].text(.98,.91,r'$\tau=10^{-3}$',transform=axs[1].transAxes,ha='right')
s=selected['main'];axs[1].plot(s['B_star'],s['U'],'s',mfc='white',mec=orange,ms=6)
axs[1].annotate('139',xy=(139,s['U']),xytext=(.58,.35),textcoords='axes fraction',arrowprops={'arrowstyle':'-','lw':.6},color=orange)
ax=axs[2]
for pool,d,col,mk,op in [('main',m,teal,'o',False),('union',u,orange,'s',True)]:
 a=[x for x in d['n40_k2']['front'] if 130<=x['B_star']<=141 and .00089<x['p_upper']<.0012];plot(ax,a,col,mk,op,1000,pool.capitalize()+' menu',4)
ax.axhline(1,color='0.35',ls='--',lw=.8)
ax.set(xlabel=r'Check weight $B_*$',ylabel=r'Failure probability ($\times10^{-3}$)',title='(c) Threshold selection',xlim=(129.5,142),ylim=(.90,1.20),xticks=[130,135,139])
ax.legend(loc='upper right',fontsize=7.5,frameon=False)
for pool,col,tx,ty in [('main',teal,139.5,.92),('union',orange,131,.93)]:
 s=selected[pool];ax.annotate(str(s['B_star']),xy=(s['B_star'],1000*s['U']),xytext=(tx,ty),color=col,arrowprops={'arrowstyle':'->','color':col,'lw':.6})
ax.grid(axis='y',alpha=.2,lw=.4)
for ext in ['pdf','svg','png']:fig.savefig(out/f'fig3_tradeoff_v1.{ext}',dpi=300)
summary={'inputs':{p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in paths},'main_count':477,'main_menu_counts':{k:len(v['front']) for k,v in m.items()},'union_menu_counts':{k:len(v['front']) for k,v in u.items()},'selection':selected,'threshold':threshold,'panel_c_window':{'B':[130,141],'failure':[.00089,.0012]},'checks':'Unique code keys; valid endpoints; union records match originating main/80k records. Full enumeration and search not rerun.'}
(out/'fig3_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:{f:v for f,v in s.items() if f!='code_key'} for k,s in selected.items()},indent=2))
