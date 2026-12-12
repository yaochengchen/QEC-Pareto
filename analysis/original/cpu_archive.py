"""Read-only remote collection, validated import and audit. Python >= 3.10."""
import argparse, gzip, hashlib, io, json, re, subprocess, tarfile, tempfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'02_raw'/'cpu'
OUT=ROOT/'02_raw'
def key(r):
    return tuple(r[k] for k in ('n','k','budget','arm','init','seed'))
def read_index():
    idx={}
    for f in sorted((ROOT/'01_v33'/'results').rglob('summary.json')):
        d=json.loads(f.read_bytes())
        c=Path(d['source']).name
        if not re.fullmatch('[a-zA-Z0-9_]+',c): raise ValueError(c)
        for r in d['runs']:
            if (c,key(r)) in idx: raise ValueError("duplicate summary")
            idx[c,key(r)]=r
    if len(idx)!=2208: raise ValueError("Expected 2208 summary rows")
    return idx
def decode(data):
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        d=json.loads(stream.read(64*1024*1024))
    s=d['summary']
    if not all(k in d for k in ['application','protected','bank']):raise ValueError('incomplete record')
    init=s.get('init','uniform')
    if s.get('walk'): init+=':'+('n' if s['walk']==s['n'] else '2n' if s['walk']==2*s['n'] else str(s['walk']))
    r={k:s[k] for k in ['n','k','budget','seed','max_d','seconds','unique_codes']}
    r.update(arm=s.get('signal') or s['method'],init=init,hv=s['application_hv'],
             feasible=s['application_success'],points=s['application_points'],
             curve=[[z['query'],z['application_hv']] for z in s['checkpoints']],
             application=[[x['metrics'][k] for k in ('p_hat','check_total','d','f_coeff')] for x in d['application']])
    if any(not all(a in x['code'] for a in ('hx_int','hz_int')) for x in d['application']):raise ValueError('missing matrix')
    return r,d.get('qecpareto_version','unknown')
def check(index,src=None):
    seen={}; errors=[]; versions=Counter()
    def add(c,name,data,save):
        try:
            r,version=decode(data)
            i=c,key(r)
            if i not in index: raise ValueError('unexpected run')
            diff=[k for k,v in index[i].items() if r.get(k)!=v]
            if diff: raise ValueError('mismatch '+','.join(diff))
            if not re.fullmatch(r'[A-Za-z0-9_.+*:-]+\.json\.gz',name): raise ValueError('unexpected filename')
            dest=RAW/c/name.replace('*','_STAR_').replace(':','_COLON_')
            digest=hashlib.sha256(data).hexdigest()
            if i in seen:
                if seen[i]['sha256']!=digest or not save: raise ValueError('conflicting duplicate')
                return
            if save:
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open('xb') as fp:fp.write(data)
            seen[i]=dict(path=dest.relative_to(ROOT).as_posix(),original=name,sha256=digest,version=version)
            versions[c,version]+=1
        except Exception as e:errors.append([c,name,str(e)])
    for f in sorted(RAW.glob('*/*.json.gz')):
        add(f.parent.name,f.name.replace('_STAR_','*').replace('_COLON_',':'),f.read_bytes(),False)
    if src:
        with tarfile.open(src,'r:*') as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith('.json.gz'):continue
                if m.size>64*1024*1024:raise ValueError(m.name)
                p=Path(m.name)
                add(p.parent.name,p.name,tf.extractfile(m).read(),True)
    counts=Counter(c for c,k in index)
    report={'verified':len(seen),'expected':len(index),'campaigns':{},'errors':errors,'missing':[]}
    for c,n in counts.items():
        report['campaigns'][c]={'expected':n,'verified':sum(x==c for x,k in seen),'versions':{v:t for (x,v),t in versions.items() if c==x}}
    for c,k in sorted(index.keys()-seen.keys()): report['missing'].append([c,*k])
    report['records']=[seen[i] for i in sorted(seen)]
    (OUT/'CPU_STATUS.json').write_text(json.dumps(report,indent=1)+'\n',encoding='utf8')
    status=[f'Validated CPU archives: {len(seen)} / {len(index)}',*(f"{c}: {v['verified']} / {v['expected']}" for c,v in report['campaigns'].items()),f'Errors: {len(errors)}', 'See CPU_STATUS.json for run keys and SHA-256.']
    (OUT/'CPU_STATUS.txt').write_text('\n'.join(status)+'\n',encoding='utf8')
    print('\n'.join(status),flush=True)
    if errors: print(errors[:3])
    return not errors and len(seen)==len(index)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--ssh',metavar='HOST')
    g.add_argument('--tar',type=Path)
    a=p.parse_args();index=read_index(); src=a.tar
    if a.ssh:
        if not re.fullmatch('[a-zA-Z0-9_.@][a-zA-Z0-9_.@-]*',a.ssh):p.error('invalid host')
        dirs=' '.join(sorted({c for c,k in index}))
        cmd=('cd "$HOME/software/jiapei/qecpareto_server/results" && '
             "find "+dirs+" -maxdepth 1 -type f -name '*.json.gz' -print0 | tar -cf - --null -T -")
        print('Reading original files via SSH. No remote files will be changed.',flush=True)
        with tempfile.NamedTemporaryFile(dir=OUT,delete=False,suffix='.part') as f:
            tmp=Path(f.name)
            rc=subprocess.run(['ssh','-T','-o','ConnectTimeout=20',a.ssh,cmd],stdout=f).returncode
        if rc or tmp.stat().st_size<=10240:
            if tmp.stat().st_size<=10240:tmp.unlink()
            raise SystemExit('SSH failed or no data received. Check host and results path.')
        h=hashlib.sha256(tmp.read_bytes()).hexdigest()
        src=OUT/('pu1_'+h[:16]+'.tar')
        if src.exists():
            if hashlib.sha256(src.read_bytes()).hexdigest()!=h:raise ValueError(src)
            tmp.unlink()
        else:tmp.rename(src)
    raise SystemExit(0 if check(index,src) else 2)
