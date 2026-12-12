"""Regenerate the five v33 manuscript figures from packaged data."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated_figures"
OUT.mkdir(exist_ok=True)

steps = [
    ("Figure 2 and numerical validation", "docs/rewrite_v2_figures/fig2/make_fig2.py"),
    ("Figure 3 and menu checks", "docs/rewrite_v2_figures/fig3/make_fig3.py"),
    ("Figures 1, 4, and 5", "output/manuscript_v33_revised/make_v33_figures.py"),
]
for label, script in steps:
    print(f"\n== {label} ==", flush=True)
    subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)

sources = {
    1: "output/manuscript_v33_revised/fig1.pdf",
    2: "docs/rewrite_v2_figures/fig2/fig2_validation_v1.pdf",
    3: "docs/rewrite_v2_figures/fig3/fig3_tradeoff_v1.pdf",
    4: "output/manuscript_v33_revised/fig4.pdf",
    5: "output/manuscript_v33_revised/fig5.pdf",
}
for number, rel in sources.items():
    src = ROOT / rel
    dest = OUT / f"fig{number}.pdf"
    if not src.is_file() or src.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty generated figure: {src}")
    shutil.copy2(src, dest)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(f"fig{number}.pdf: {dest.stat().st_size:,} bytes; SHA-256 {sha}")
print("\nAll five figures regenerated in", OUT)
