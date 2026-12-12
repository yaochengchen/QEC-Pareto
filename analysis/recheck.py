"""Independent checks of v33 tables, using only archived results. No CUDA required."""
from pathlib import Path
from collections import Counter
import csv, gzip, json, sys
import numpy as np
from scipy.stats import spearmanr
root=Path(__file__).resolve().parents[1]
v=root
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'build/analysis'
out.mkdir(exist_ok=True,parents=True)
def load(f):return json.loads(f.read_bytes())
def table(name,rows):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if not __debug__:raise RuntimeError('Use Python without -O')
for f in (root/'02_raw/early').glob('*/*.json.gz'):
    assert isinstance(json.loads(gzip.decompress(f.read_bytes())),dict)
main=load(v/'results/main_signal_ablation/certified_fronts.json')
assert main==load(v/'measurement_noise/code/certified_fronts.json')
union=load(v/'paper/union_fronts_n40.json')
assert sum(len(x['front']) for x in main.values())==477
thresholds=[]
for label,menu in [('main',main),('union',union)]:
    f=menu['n40_k2']['front']
    for t in [.001,.0005,.0001]:
        r=min((x for x in f if x['p_upper']<=t),key=lambda x:(x['B_star'],x['p_upper']))
        cheaper=min(x['p_lower'] for x in f if x['B_star']<r['B_star'])
        assert cheaper>t
        thresholds.append(dict(menu=label,target=t,B_star=r['B_star'],L=r['p_lower'],U=r['p_upper'],cheaper_min_L=cheaper))
assert [x['B_star'] for x in thresholds]==[139,172,286,135,170,281]
table('thresholds.csv',thresholds)
s=load(v/'results/main_signal_ablation/summary.json')
hv={(r['n'],r['k'],r['arm'],r['seed']):r['hv'] for r in s['runs']}
assert len(hv)==1200
M=np.random.default_rng(20261015).choice([-1.,1.],size=(100000,30))
tests=[]
for t in s['tests']:
    n,k,b=[int(c[1:]) for c in t['cell'].split('_')]
    arm=t['comparison'].split()[-1]
    x=np.array([hv[n,k,'truncated',a]-hv[n,k,arm,a] for a in range(1009,1009+37*30,37)])
    p=(1+np.sum(abs((M*x).mean(axis=1))>=abs(x.mean())-1e-15))/100001
    assert abs(x.mean()-t['mean_diff'])<1e-13 and abs(p-t['p_raw'])<1e-13
    tests.append(dict(n=n,k=k,budget=b,comparator=arm,mean=x.mean(),wins=int(sum(x>1e-12)),losses=int(sum(x< -1e-12)),p=p))
raw=np.array([t['p'] for t in tests]); order=raw.argsort()
adj=np.zeros(32);adj[order]=np.minimum(1,np.maximum.accumulate(raw[order]*np.arange(32,0,-1)))
for row,adjusted,orig in zip(tests,adj,s['tests']):
    row['p_holm']=adjusted
    assert abs(adjusted-orig['p_holm'])<1e-13 and row['wins']==orig['wins'] and row['losses']==orig['losses']
table('paired_tests.csv',tests)
rows=[json.loads(l) for f in sorted((root/'measurement_noise/results_gpu_ds').glob('*.jsonl')) for l in f.read_bytes().splitlines()]
assert len(rows)==len({r['key'] for r in rows})==6184 and all(r['status']=='ok' for r in rows)
assert Counter(r['stage'] for r in rows)=={'S3':5644,'S3cc':477,'S2':60,'S1':3}
assert all(abs(x['p_hat']/x['cc_p_lower']-1)<4e-13 and x['B_star']==x['cost'] for x in rows if x['stage']=='S3cc')
totals=[]; decisions=[]
for q in [.01,.005]:
    for cell,menu in main.items():
        rr=[x for x in rows if x['stage']=='S3' and x['cell']==cell and x['q']==q]
        base=[x for x in rr if x['t']==0]
        assert {(i,t) for i,x in enumerate(menu['front']) for t in {0,1,2,4,8,(x['code']['n']-x['code']['k'])//2}}=={(x['idx'],x['t']) for x in rr}
        assert all(x['cc_p_lower']==menu['front'][x['idx']]['p_lower'] and x['B_star']==menu['front'][x['idx']]['B_star'] for x in rr)
        surv=[x for x in base if not any(y['cost']<=x['cost'] and y['p_hat']<=x['p_hat'] and (y['cost']<x['cost'] or y['p_hat']<x['p_hat']) for y in base)]
        sp=spearmanr([x['cc_p_lower'] for x in base],[x['p_hat'] for x in base]).statistic
        budgets=sorted({x['cost'] for x in rr});ratios=[];win=0
        rank=lambda x:(x['p_hat'],x['cost'],x['idx'],x['t'])
        for b in budgets:
            opts=[x for x in rr if x['cost']<=b]
            idx=min((x for x in base if x['cost']<=b),key=lambda x:(x['cc_p_lower'],x['idx']))['idx']
            joint=min(opts,key=rank)
            seq=min((x for x in opts if x['idx']==idx),key=rank)
            upper=max(x['upper'] for x in opts if x['p_hat']==joint['p_hat'])
            separated=upper<seq['p_hat']
            ratios.append(seq['p_hat']/joint['p_hat']);win+=int(separated)
            decisions.append(dict(q=q,cell=cell,budget=b,first_code=idx,first_t=seq['t'],first_L=seq['p_hat'],first_U=seq['upper'],joint_code=joint['idx'],joint_t=joint['t'],joint_L=joint['p_hat'],joint_U=joint['upper'],worst_tied_U=upper,ratio=ratios[-1],separated=separated))
        totals.append(dict(q=q,cell=cell,input_codes=len(base),surviving_records=len(surv),distinct_coordinates=len({(x['cost'],x['p_hat']) for x in surv}),rho_average_ranks=sp,budgets=len(budgets),separated=win,median_ratio=np.median(ratios)))
    current=[x for x in totals if x['q']==q]
    print(q, sum(x['separated'] for x in current), '/',sum(x['budgets'] for x in current))
assert [r['surviving_records'] for r in totals[:8]]==[8,4,13,24,22,24,39,31]
assert sum(x['separated'] for x in totals[:8])==1288 and len(decisions)==2672
table('noise_by_cell.csv',totals)
table('noise_by_budget.csv',decisions)
print('PASS: 6 threshold decisions, 32 paired tests and 6184 GPU records.')
