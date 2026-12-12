"""Trace certified records to CPU archives, checking the tar and per-run SHA-256."""
import csv, gzip, hashlib, json, tarfile
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
raw = root / '02_raw'
results = root / '01_v33/results'
def load(path):
    return json.loads(path.read_bytes())

def require(condition, label):
    if not condition:
        raise ValueError(label)

def key(code):
    return (tuple(code['hx_int']), tuple(code['hz_int']))

def trace():
    status = load(raw/'CPU_STATUS.json')
    require(status['expected']==status['verified']==2208 and not status['errors'], 'CPU status incomplete')
    records = {Path(d['path']).parent.name+'/'+d['original']:d for d in status['records']}
    require(len(records)==2208, 'Duplicate raw path')
    received = set()
    with tarfile.open(raw/'Paper1_CPU_2208.tar') as archive:
        for item in archive:
            require(item.isfile() and item.name in records and item.name not in received, item.name)
            received.add(item.name)
            dig = hashlib.sha256(archive.extractfile(item).read()).hexdigest()
            require(dig==records[item.name]['sha256'], item.name)
    require(received==set(records), 'Tar inventory mismatch')
    campaigns = {}
    for f in sorted(results.rglob('certified_fronts.json')):
        campaign = Path(load(f.with_name('summary.json'))['source']).name
        campaigns[campaign] = load(f)
    pools = defaultdict(set)
    targets = {}
    hits = defaultdict(list)
    for campaign, menus in campaigns.items():
        for cell, menu in menus.items():
            for i, row in enumerate(menu['front']):
                k = (campaign,cell,key(row['code']))
                require(k not in targets, 'Duplicate code')
                targets[k] = (i,row)
    for original,record in sorted(records.items()):
        f = root/record['path']
        blob = f.read_bytes()
        require(hashlib.sha256(blob).hexdigest()==record['sha256'], original)
        campaign = f.parent.name
        if campaign not in campaigns:
            continue
        data = json.loads(gzip.decompress(blob))
        s = data['summary']
        cell = 'n{}_k{}'.format(s['n'],s['k'])
        for x in data['application']:
            code = key(x['code'])
            pools[campaign,cell].add(code)
            k = (campaign,cell,code)
            if k in targets:
                i,r = targets[k]
                require(r['code']==x['code'] and r['B_star']==x['metrics']['check_total']
                        and r['search_p_hat']==x['metrics']['p_hat'], original)
                hits[k].append((s['signal'] or s['method'],s['seed'],record['path']))
    for c,menus in campaigns.items():
        for cell,m in menus.items():
            require(len(pools[c,cell])==m['pool'], (c,cell,'pool size'))
        print(c, sum(len(x['front']) for x in menus.values()), 'front records,',
              sum(x['pool'] for x in menus.values()), 'pooled codes')
    rows=[]
    for k,(i,r) in targets.items():
        require(sorted(set(t[0] for t in hits[k]))==sorted(r['found_by']), (k[0],k[1],i,'arm mismatch'))
        for arm,seed,path in hits[k]:
            rows.append((k[0],k[1],i,r['B_star'],r['p_lower'],r['p_upper'],arm,seed,path))
    with (root/'06_checks/front_sources.csv').open('w',newline='',encoding='utf8') as fp:
        writer=csv.writer(fp)
        writer.writerow(['campaign','cell','index_zero_based','B_star','L','U','arm','seed','raw_file'])
        writer.writerows(rows)
    print(len(targets),'codes matched to',len(rows),'source occurrences')
if __name__=='__main__':
    trace()
