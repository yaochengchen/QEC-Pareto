"""Post hoc editorial checks on archived Paper 1 data. Run from any directory.
Dependencies: Python >=3.10, NumPy >=2. Data relative to this file.
"""
import csv, json, statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
A = HERE.parent
HERE = A / 'build/analysis'
HERE.mkdir(parents=True,exist_ok=True)
def save(name, rows):
    with (HERE / name).open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
data = defaultdict(list)
for path in sorted((A/'measurement_noise/results_gpu_ds').glob('results_shard*.jsonl')):
    for line in path.read_bytes().splitlines():
        x=json.loads(line)
        if x['stage']=='S3' and x['status']=='ok':
            data[x['q'], x['cell']].append(x)
assert sum(map(len,data.values()))==5644
out=[]; details=[]
for (q,cell),rows in sorted(data.items(),reverse=True):
    base={x['idx']:x for x in rows if x['t']==0}
    ts=sorted({x['t'] for x in rows})
    assert len(rows)==len(ts)*len(base)
    def nd(k,h):
        return {i for i,x in base.items() if not any(y['cost']<=x['cost'] and y[h]<=x[k] and (y['cost']<x['cost'] or y[h]<x[k]) for y in base.values())}
    cc=nd('cc_p_lower','cc_p_lower')
    noisy=nd('p_hat','p_hat')
    robust=nd('p_hat','upper')
    # Use the same code-first ranking as in the paper. Compare two small shortlists,
    # each adding at most one code per redundancy level to the measured candidates.
    rank=lambda x:(x['p_hat'],x['cost'],x['idx'],x['t'])
    cc_rank=lambda x:(x['cc_p_lower'],x['idx'])
    budgets=sorted({x['cost'] for x in rows})
    records=[]
    for b in budgets:
        fit=[x for x in rows if x['cost']<=b]
        lead=min((x for x in fit if x['t']==0),key=cc_rank)
        seq=min((x for x in fit if x['idx']==lead['idx']),key=rank)
        joint=min(fit,key=rank)
        joint_maxU=max(x['upper'] for x in fit if x['p_hat']==joint['p_hat'])
        # Keep the original code-first options too. The new list cannot be worse.
        cand={lead['idx']}
        per_t=[]
        for t in ts:
            group=[x for x in fit if x['t']==t]
            if group:
                pick=min(group,key=cc_rank)
                per_t.append(pick)
                cand.add(pick['idx'])
        shortlist=[x for x in fit if x['idx'] in cand]
        short=min(shortlist,key=rank)
        strict=min(per_t+[seq],key=rank)
        assert joint['p_hat']<=short['p_hat']<=strict['p_hat']<=seq['p_hat']
        others=[x['p_hat'] for x in fit if x is not joint]
        r=dict(q=q,cell=cell,budget=b,feasible_pairs=len(fit),shortlist_pairs=len(shortlist),
               unique_best=int(bool(others) and joint['upper']<min(others)),singleton=int(not others),
               regret_bound=0 if not others else max(0,joint['upper']/min(others)-1),
               joint_idx=joint['idx'],joint_t=joint['t'],joint_L=joint['p_hat'],joint_max_U=joint_maxU)
        for label,obj in [('original',seq),('one_per_t_plus_original',strict),('short',short)]:
            r.update({label+'_idx':obj['idx'],label+'_t':obj['t'],label+'_ratio':obj['p_hat']/joint['p_hat'],
                      label+'_min_ratio':obj['p_hat']/joint_maxU,label+'_separated':int(joint_maxU<obj['p_hat'])})
        details.append(r);records.append(r)
    o=dict(q=q,cell=cell,records=len(base),cc_point=len(cc),noisy_point=len(noisy),point_overlap=len(noisy&cc),
           noisy_interval=len(robust),lost_from_cc_point=len(cc-noisy),budgets=len(records))
    for lab in ['original','one_per_t_plus_original','short']:
        for k in ('ratio','min_ratio','separated'):
            col=lab+'_'+k
            o[col]=(sum if k=='separated' else st.median)(r[col] for r in records)
    o['short_median_pairs']=st.median(r['shortlist_pairs'] for r in records)
    o['median_pairs']=st.median(r['feasible_pairs'] for r in records)
    out.append(o)
    if q==.01: print(cell, len(base),len(cc),len(noisy),len(robust),len(cc&noisy),*[round(o[lab+'_ratio'],4) for lab in ['original','one_per_t_plus_original','short']],o['short_separated'],len(records))
for q in (.01,.005):
    rr=[r for r in details if r['q']==q]
    assert len(rr)==1336 and sum(x['original_separated'] for x in rr)==(1288 if q==.01 else 1277)
    for label in ['original','one_per_t_plus_original','short']:
        print(q,label,sum(r[label+'_separated'] for r in rr),st.median(r[label+'_ratio'] for r in rr),st.median(r[label+'_min_ratio'] for r in rr),sum(r[label+'_min_ratio']>=1.1 for r in rr))
for q in [.01,.005]:
    r=[x for x in details if x['q']==q]
    print('unique',q,sum(x['unique_best'] for x in r),'trivial',sum(x['singleton'] for x in r),'max regret',max(x['regret_bound'] for x in r))
    print('10% reduction robust',sum(x['short_min_ratio']>=1/.90 for x in r))
    for cell in sorted({x['cell'] for x in r}):
        g=[x for x in r if x['cell']==cell]
        print(cell,sum(x['unique_best'] for x in g),sum(x['singleton'] for x in g),len(g))
save('budget_comparisons.csv',details)
save('cell_summary.csv',out)
s=json.loads((A/'results/main_signal_ablation/summary.json').read_bytes())
hv={(r['n'],r['k'],r['arm'],r['seed']):r['hv'] for r in s['runs']}
results=[]
for omit in [0,2]:
    signs=np.random.default_rng(20261015).choice([-1.,1.],size=(100000,30-omit))
    tests=[]
    for t in s['tests']:
        n,k,b=[int(c[1:]) for c in t['cell'].split('_')]
        arm=t['comparison'].split()[-1]
        x=np.array([hv[n,k,'truncated',z]-hv[n,k,arm,z] for z in range(1009+37*omit,1009+37*30,37)])
        p=(1+np.sum(abs((signs*x).mean(axis=1))>=abs(x.mean())-1e-15))/100001
        tests.append(dict(seeds=len(x),n=n,k=k,arm=arm,delta=x.mean(),p=p))
    ps=np.array([t['p'] for t in tests]);order=np.argsort(ps);adj=np.zeros(32)
    adj[order]=np.minimum(1,np.maximum.accumulate(ps[order]*np.arange(32,0,-1)))
    for r,p,t in zip(tests,adj,s['tests']):
        if omit==0: assert abs(t['p_holm']-p)<1e-13
        r['p_holm']=p
        if (p<.05)!=(t['p_holm']<.05): print('changed',r)
    print(omit,[(arm,sum(t['arm']==arm and t['p_holm']<.05 and t['delta']>0 for t in tests)) for arm in ['distance','perlin']])
    results.extend(tests)
save('seed_sensitivity.csv',results)

# Cross-check the decision certificate by minimizing the upper endpoint.
# Report both attained measured costs and integer budgets over the full range.
overall=[]
for q in [.01,.005]:
    rr=[x for x in details if x['q']==q]
    gaps=[]; unresolved=[]; singles=0; uniform=0; uniform_sep=0
    for (p,cell),pairs in sorted(data.items()):
        if p!=q: continue
        cell_rows=sorted([r for r in rr if r['cell']==cell], key=lambda x:x['budget'])
        for i,r in enumerate(cell_rows):
            b=r['budget']
            span=cell_rows[i+1]['budget']-b if i+1<len(cell_rows) else 1
            uniform+=span
            uniform_sep+=span*r['short_separated']
            fit=[x for x in pairs if x['cost']<=b]
            if len(fit)==1:
                singles+=1
                assert r['singleton']==1
                continue
            best=min(fit,key=lambda x:x['upper'])
            gap=min(x['p_hat'] for x in fit if x is not best)-best['upper']
            assert (gap>0)==r['unique_best']
            if gap>0:
                assert (best['idx'],best['t'])==(r['joint_idx'],r['joint_t'])
                gaps.append(gap)
            else: unresolved.append((cell,b))
    assert unresolved==[('n14_k2',39),('n14_k2',40)]
    assert len(gaps)+len(unresolved)+singles==len(rr)
    def count_pairs(cols,sub):
        return len({tuple(r[k] for k in cols) for r in sub})
    cols=('cell','joint_idx','joint_t','short_idx','short_t')
    d=dict(q=q,attained=len(rr),singletons=singles,unique_by_intervals=len(gaps),
           min_strict_margin=min(gaps),unresolved=len(unresolved),
           original_separated=sum(r['original_separated'] for r in rr),
           shortlist_separated=sum(r['short_separated'] for r in rr),
           shortlist_gain_at_least_10pct=sum(r['short_min_ratio']>=1/0.90 for r in rr),
           original_median_ratio=st.median(r['original_ratio'] for r in rr),
           shortlist_median_ratio=st.median(r['short_ratio'] for r in rr),
           integer_budgets=uniform,integer_separated=uniform_sep,
           unique_joint_decisions=count_pairs(cols[:3],rr),
           distinct_comparisons=count_pairs(cols,rr),
           distinct_separated=count_pairs(cols,[r for r in rr if r['short_separated']]))
    overall.append(d)
save('overview.csv',overall)
