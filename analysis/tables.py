"""Generate numeric CSVs and check against the eight published tabular blocks."""
import re, json, csv, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
folder = root / ('artifacts' if '--snapshot' in sys.argv else 'build')
dest = folder/'tables'
dest.mkdir(exist_ok=True, parents=True)
def read(name):
    with (folder/'analysis'/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(i, columns, rows):
    with (dest/f'table{i}.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns.split())
        w.writerows(rows)
def nk(s):
    return tuple(map(int,re.findall(r'\d+',s)))
def cell(n,k):
    return f'({n},{k})'
tex=(root/'manuscript/main.tex').read_text('utf8')
blocks=re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}',tex,re.S)
assert len(blocks)==8
for i,t in enumerate(blocks,1):
    (dest/f'table{i}.tex').write_text(t+'\n','utf8')
main=json.loads((root/'results/main_signal_ablation/certified_fronts.json').read_bytes())
paired=read('paired_tests')
budgets=sorted(set((int(r['n']),int(r['k']),int(r['budget'])) for r in paired))
save(1,'n k queries_per_run',budgets)
ranges=[]
for s in sorted(main,key=nk):
    b=[x['B_star'] for x in main[s]['front']]
    ranges.append([*nk(s),len(b),min(b),max(b)])
save(2,'n k candidates B_min B_max',ranges)
thr=sorted(read('thresholds'),key=lambda r:(-float(r['target']),r['menu']))
save(3,'target menu B_star L U cheaper_min_L', [list(r.values())[1:2]+[r['menu'],r['B_star'],r['L'],r['U'],r['cheaper_min_L']] for r in thr])
t4=sorted([[int(r['n']),int(r['k']),float(r['mean']),int(r['wins']),int(r['losses']),float(r['p_holm'])] for r in paired if r['comparator']=='perlin'])
save(4,'n k mean_delta_HV wins losses p_Holm',t4)
noise={(r['cell'],float(r['q'])):r for r in read('noise_by_cell')}
t5=[]; t8=[]
for s in sorted(main,key=nk):
    x,y=noise[s,.01],noise[s,.005]
    t5.append([*nk(s),int(x['budgets']),float(x['median_ratio']),float(y['median_ratio']),int(x['separated'])])
    t8.append([*nk(s),int(x['input_codes']),int(x['distinct_coordinates']),int(x['surviving_records']),float(x['rho_average_ranks'])])
save(5,'n k budgets median_q01 median_q005 separated_q01',t5)
overview=read('overview')
save(6,'q attained median_shortlist_ratio separated at_least_10pct',[[r[k] for k in ('q','attained','shortlist_median_ratio','shortlist_separated','shortlist_gain_at_least_10pct')] for r in overview])
t7=[]
for path in sorted((root/'results/sensitivity').glob('*/summary.json')):
    for r in json.loads(path.read_bytes())['tests']:
        if r['comparison']=='truncated - perlin':
            t7.append([path.parent.name,*nk(r['cell'])[:2],r['mean_diff'],r['wins'],r['losses'],r['p_raw']])
save(7,'campaign n k mean_delta_HV wins losses p_raw',t7)
save(8,'n k input_codes coordinates surviving_records spearman_rho',t8)
for n,k,b in budgets:
    assert f'{n} & 2, 4 & {b:,}' in blocks[0]
for n,k,count,lo,hi in ranges:
    assert f'{cell(n,k)} & {count} & {lo}--{hi}' in blocks[1]
for r in thr:
    scale=1e5 if float(r['U'])<1e-4 else 1e4
    assert r['menu'].title()+' & '+r['B_star']+r' & \(['+','.join(f'{float(r[key])*scale:.6f}' for key in ('L','U'))+']' in blocks[2],r
for i,rows in [(4,t4),(7,[r[1:] for r in t7])]:
    for n,k,m,w,l,p in rows:
        row=rf'{cell(n,k)} & \({m:+.6f}\) & {w}/{l} & {p:.6f}'
        assert row in blocks[i-1],row
for n,k,b,m1,m2,sep in t5:
    assert f'{cell(n,k)} & {b} & {m1:.4f} & {m2:.4f} & {sep}/{b}' in blocks[4]
for r in overview:
    for val in [f"{float(r['shortlist_median_ratio']):.3f}",f"{int(r['shortlist_separated']):,}",r['shortlist_gain_at_least_10pct']]:
        assert val in blocks[5]
for n,k,num,coord,surv,rho in t8:
    assert f'{cell(n,k)} & {num} & {coord} & {surv} & {rho:.3f}' in blocks[7]
assert len(t4)==8 and len(t7)==10
print('Exported eight tables. Selected numeric fields match manuscript/main.tex.')
