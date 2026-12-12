"""Offline analyses and optional plots for the archived menus. Never launches a search."""
import argparse, hashlib, os, shutil, subprocess, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--verify',action='store_true',help='Verify file checksums and exit')
parser.add_argument('--trace',action='store_true',help='Also trace retained codes to original CPU records')
parser.add_argument('--figures',action='store_true',help='Also regenerate the five main plots')
args = parser.parse_args()
if args.verify:
    lines=(root/'SHA256SUMS').read_text('utf8').splitlines()
    for line in lines:
        digest, name = line.split('  ',1)
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Mismatch: '+name)
    print('Verified',len(lines),'files')
    sys.exit()
if not __debug__:
    raise RuntimeError('Run without -O')
os.environ.update(MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
def run(script,cwd=root):
    subprocess.run([sys.executable,'-B',str(cwd/script)],cwd=cwd,check=True)
for script in ['recheck','selection','tables']+(['trace_fronts'] if args.trace else []):
    run('analysis/'+script+'.py')
if args.figures:
    with tempfile.TemporaryDirectory(dir=root/'build') as temp:
        tmp=Path(temp)
        for name in ['code','results','measurement_noise','docs','paper','output']:
            shutil.copytree(root/name,tmp/name)
        shutil.copyfile(root/'run_all.py',tmp/'run_all.py')
        run('paper/make_sensitivity.py',tmp)
        run('run_all.py',tmp)
        output=root/'build/figures'
        shutil.copytree(tmp/'generated_figures',output,dirs_exist_ok=True)
        import pypdfium2 as pdf
        for path in output.glob('fig[1-5].pdf'):
            with pdf.PdfDocument(path) as doc:
                doc[0].render(scale=3).to_pil().save(path.with_suffix('.png'))
print('Outputs:', root/'build')
