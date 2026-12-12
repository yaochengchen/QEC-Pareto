# qecpareto_server — how to run on the server

## Layout and update rule

Unzip `qecpareto_server_vX.Y.Z.zip` in your home directory; it creates/overwrites `qecpareto_server/`.
The zip contains **code only** (src, tests, scripts, configs, docs). Results are written to
`qecpareto_server/results/<protocol name>/` and logs to `qecpareto_server/logs/`. Neither directory is
ever inside a zip, so unzipping a newer version with `unzip -o` overwrites only code and leaves results
and logs untouched. The version
of the code that produced each run is stored inside its result file (`qecpareto_version`). Every run is
one file named by its parameters; `run_grid.py` skips files that already exist, so a re-run after an
update only computes what is missing (delete specific result files if you want them recomputed).

## First-time setup (inside your existing conda env)

```bash
cd ~
unzip -o qecpareto_server_v0.3.1.zip
cd qecpareto_server
python --version; python -c "import numpy; print(numpy.__version__)"
```

Python must be >= 3.11 and numpy >= 2.0 (`np.bitwise_count`). Then

```bash
pip install -e .          # installs only what is missing: numpy>=2.0, matplotlib, networkx, PyYAML
python -B -m unittest discover -s tests    # expect: Ran 67 tests ... OK  (~10 s)
```

`pip install -e .` upgrades numpy only if the env has numpy < 2.0; if you would rather not touch numpy in
that env, create a separate one: `conda create -n qec python=3.12 && conda activate qec && pip install -e .`.
The two shell scripts use whatever `python` is active, so run them from the activated env.

## Update to a newer version

```bash
cd ~ && unzip -o qecpareto_server_vX.Y.Z.zip      # overwrites code only
cd qecpareto_server && pip install -e . -q && python -B -m unittest discover -s tests
```

## Phase A (now)

```bash
./run_phaseA.sh 48          # 48 workers at nice 19; ~70 CPU-hours total, ~1.5-2 h wall
tail -f logs/phaseA_*.log   # one line per finished run; "done 108 runs" at the end
```

Resource footprint: 48 single-threaded processes (OMP/BLAS threads forced to 1), ≤ 300 MB RAM each, no GPU,
nice 19 so they yield to anything else. If you want to be even more conservative use `./run_phaseA.sh 24`
(about 3–4 h). If the job is interrupted, run the same command again; it resumes.

When the log says `done 108 runs`:

```bash
./collect.sh results/week2_phaseA
```

This writes the summaries and certified fronts and prints the name of a small `.tgz` (a few hundred KB)
to send back. Optionally also send `tar czf phaseA_raw.tgz results/week2_phaseA/*.json.gz` (a few MB).

## Phase B — the frozen main run

```bash
./run_main.sh 48                 # 1200 runs, ~440 CPU-hours, ~10 h on 48 workers at nice 19
tail -f logs/main_*.log          # ends with "done 1200 runs"
./collect.sh results/signal_ablation_main 24
```

The protocol is frozen (`frozen_at` in the YAML); if the run is interrupted, `./run_main.sh` again resumes.

## Scripts

- `scripts/run_grid.py <protocol.yaml> [--workers N] [--dry-run]` — runs the grid, resumable, atomic writes.
- `scripts/summarize_grid.py <dir>` — tables, HV-vs-query curves, paired tests, pooled fronts, figures, summary.json.
- `scripts/certify_fronts.py <dir> --W 6` — re-scores archive codes (exact DML for n ≤ 20, W = 6 bracket above), recomputes B_*, certified fronts.
- `scripts/validate_truncated.py`, `scripts/run_signal_pilot.py`, `scripts/analyze_signal_pilot.py`, `scripts/smoke_large_n.py` — week-1 scripts, already run; not needed on the server.
