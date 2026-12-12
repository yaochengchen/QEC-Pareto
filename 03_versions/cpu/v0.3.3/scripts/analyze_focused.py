"""Re-evaluate declared saved matrices; no search or code-space enumeration.

Pools remain separate. Exact rational DML removes objective duplicates caused by
floating point tails. Only selected representatives receive independent spectrum
and basis-threshold certificates; other pool codes are re-evaluated, not claimed
independently certified. Synthetic fixtures are never loaded by main().
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

# Set before importing numerical libraries, including through qecpareto.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import yaml
from qecpareto.code import CSSCode
from qecpareto.evaluate import Evaluator
from qecpareto.exact import exact_block_failure
from qecpareto.pareto import hypervolume
from qecpareto.decision import (group_objective_duplicates, nondominated_groups,
    positive_weight_certificates, weighted_sum_ties, threshold_staircase,
    select_representative_indices, linear_normalize)
from qecpareto.verify import dense_rank, brute_spectrum, low_weight_oracle, basis_threshold_certificate

METHODS = {
    "paper_aligned_truncated": {"directory": "results/algorithm_comparison_v2", "source_label": "paper_aligned_truncated", "historical_label": "paper_aligned_truncated"},
    "weighted_sum_sa": {"directory": "results/confirmatory_v2", "source_label": "weighted_sum_sa", "historical_label": "weighted_sum_sa"},
    "feasible_first_nsga2": {"directory": "results/confirmatory_v2", "source_label": "nsga2_feasible", "historical_label": "explicit_multiobjective"},
}
LIMITATIONS = [
    "Exploratory post-hoc analysis; no new confirmatory search or causal objective isolation.",
    "Final archives are nondominated survivors updated from all evaluations including rejected proposals; not all historical matrices.",
    "Ordinary traces lack matrix identities. Perlin code_key histories are intentionally excluded from the common recoverable-pool rule.",
    "Finite empirical fronts are not global Pareto sets. Unsupported finite-pool points are not certified global Pareto codes.",
    "DML and pure-type basis participation cost apply only to the fixed independent X/Z code-capacity model.",
    "Only representatives have new independent spectrum/basis certificates; class cross-references cover the original certified subset only.",
]


def json_default(value):
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator, "decimal": float(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(type(value).__name__)


def envelope(data, sources, timestamp):
    return {"schema_version": "1.0.0", "evidence_class": "exploratory_posthoc_finite_pool",
        "created_at_utc": timestamp, "sources": sources, "limitations": LIMITATIONS,
        "software": {"python": platform.python_version(), "numpy": np.__version__}, **data}


def load_gzip(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def run_path(root, config, case, method, seed):
    spec = config["methods"][method]
    return root / spec["directory"] / f"n{case['n']}_k{case['k']}_b{config['budget']}_{spec['source_label']}_s{seed}.json.gz"


def validate_run(run, case, source_label, seed, budget):
    summary = run["summary"]
    for field, expected in {"n": case["n"], "k": case["k"], "seed": seed,
                            "queries": budget, "budget": budget, "label": source_label}.items():
        if summary.get(field) != expected:
            raise ValueError(f"Run {field}: expected {expected}, found {summary.get(field)}")
    is_perlin = source_label == "paper_aligned_truncated"
    if is_perlin:
        if summary.get("initial_pool_queries") != 24 or summary.get("dry_run_queries") != 40 or summary.get("epoch_size") != 40:
            raise ValueError("Perlin paid initial-pool/dry-run/epoch mismatch")
        if summary.get("temperature_memory_mu") != .5 or summary.get("target_uphill_acceptance") != [.01, .0001]:
            raise ValueError("Perlin adaptive-control mismatch")
        if len(run.get("initial_pool", [])) != 24:
            raise ValueError("Perlin initial pool missing")
        for item in run["initial_pool"]:
            code = CSSCode.from_dict(item)
            if (code.n, code.k, len(code.hx), len(code.hz)) != tuple(case[k] for k in ("n", "k", "rx", "rz")):
                raise ValueError("Perlin initial-pool ranks mismatch")
    else:
        for field in ("rx", "rz"):
            if summary.get(field) != case[field]:
                raise ValueError(f"Run {field} mismatch")
        policy = summary.get("archive_policy", "")
        if "all evaluated" not in policy or "rejected proposals" not in policy:
            raise ValueError("Archive update policy does not include rejected proposals")
        if summary.get("distance_floor") != 3 or summary.get("check_weight_cap") is not None:
            raise ValueError("Application constraint mismatch")
        if summary.get("protection_mode") != "decoded" or summary.get("decoder_p") != .01:
            raise ValueError("DML noise/decoder configuration mismatch")
    archive = run["application_archive"]
    if bool(archive) != bool(summary["application_success"]):
        raise ValueError("Application success/archive mismatch")
    if not archive and summary["application_hv"] != 0:
        raise ValueError("Empty application archive must have HV zero")
    if not math.isfinite(summary["application_hv"]):
        raise ValueError("Nonfinite application HV")
    try:
        archive_points=[(float(item["metrics"]["f_protect"]),float(item["metrics"]["f_check"])) for item in archive]
    except (KeyError,TypeError,ValueError) as error:
        raise ValueError("Application archive lacks valid normalized HV coordinates") from error
    if any(not math.isfinite(value) for point in archive_points for value in point):
        raise ValueError("Nonfinite application archive HV coordinates")
    recomputed_hv=hypervolume(archive_points,reference=(1.01,1.01))
    if abs(recomputed_hv-summary["application_hv"])>1e-12:
        raise ValueError(f"Application archive hypervolume mismatch: summary={summary['application_hv']}, recomputed={recomputed_hv}")
    return {"all_evaluated_including_rejected_update_archive": True,
        "stores_complete_matrix_history": False,
        "recomputed_application_hv":recomputed_hv,"hv_reference":[1.01,1.01],
        "hv_absolute_difference":abs(recomputed_hv-summary["application_hv"]),
        "policy_evidence": "src/qecpareto/perlin.py assess and anneal" if is_perlin else "run summary archive_policy",
        "perlin_paid_initial_pool": 24 if is_perlin else None,
        "perlin_paid_dry_run": 40 if is_perlin else None}


def validate_trace(path, queries, method):
    """Validate every CSV row and paid-query count without decoding code keys."""
    path=Path(path)
    required={"query","d","accepted"}
    required.update({"phase","m","energy","B_star","P_D","code_key"} if method=="paper_aligned_truncated"
                    else {"f_protect","f_check","check_total","p_L_reference"})
    with gzip.open(path,"rt",encoding="utf-8",newline="") as stream:
        reader=csv.reader(stream)
        header=next(reader,[])
        missing=required-set(header)
        if missing or len(set(header))!=len(header):
            raise ValueError(f"{path}: trace required columns missing or duplicate: {sorted(missing)}")
        has_identity="code_key" in header
        if has_identity!=(method=="paper_aligned_truncated"):
            raise ValueError(f"{path}: unexpected trace identity schema")
        query_index=header.index("query")
        rows=0
        for row in reader:
            rows+=1
            if len(row)!=len(header):
                raise ValueError(f"{path}: malformed trace row {rows}")
            try:query=int(row[query_index])
            except ValueError as error:raise ValueError(f"{path}: invalid query field at row {rows}") from error
            if query!=rows:
                raise ValueError(f"{path}: nonsequential query at trace row {rows}")
    if rows!=queries:
        raise ValueError(f"{path}: trace row count {rows} differs from paid queries {queries}")
    return {"rows":rows,"columns":header,"has_code_key":has_identity,"matrix_identities_parsed":False,
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def canonical_id(code):
    return hashlib.sha256(json.dumps([code.n, list(code.hx), list(code.hz)], separators=(",", ":")).encode()).hexdigest()[:20]


def historical_identifier(code):
    """Match scripts/classify_v1_candidates.py's exact existing ID convention."""
    payload=json.dumps(code.as_dict(),sort_keys=True,separators=(",",":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def add_candidate(pool, item, origin):
    code = CSSCode.from_dict(item["code"])
    entry = pool.setdefault(code.key, {"code": code, "code_id": canonical_id(code), "origins": [], "stored_metrics": []})
    if origin not in entry["origins"]:
        entry["origins"].append(origin)
        entry["stored_metrics"].append(item.get("metrics", {}))


def validate_stored_metrics(stored, actual, tolerance=1e-12):
    for old, new in (("d", "d"), ("check_total", "B_star")):
        if old in stored and stored[old] != actual[new]:
            raise ValueError(f"Stored metric mismatch: {old}={stored[old]}, recomputed={actual[new]}")
    if stored.get("p_L_reference") is not None:
        value = float(stored["p_L_reference"])
        if not math.isfinite(value) or abs(value-float(actual["P_D"])) > tolerance:
            raise ValueError(f"Stored metric mismatch: P_D {value} versus {actual['P_D']}")


def paired_bootstrap(a, b, seed=20261014, resamples=10000):
    if resamples<=0:
        raise ValueError("resamples must be positive")
    if not len(a) or len(a) != len(b):
        raise ValueError("Paired arrays must have equal nonzero length")
    difference = np.asarray(a, dtype=float)-np.asarray(b, dtype=float)
    if not np.all(np.isfinite(difference)):
        raise ValueError("Paired values must be finite")
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(0, len(difference), size=(resamples, len(difference)))].mean(axis=1)
    return {"mean_difference": float(difference.mean()), "ci95": np.quantile(means, [.025,.975]).tolist(),
        "paired_differences": difference.tolist(), "bootstrap_seed": seed, "resamples": resamples,
        "interval": "paired bootstrap percentile 95%; descriptive, no preregistered hypothesis test"}


def analyze_pool(rows, case, single_lambda=Fraction(1,2), scan_lambdas=None):
    """Analyze one already-feasible fixed-instance pool, retaining code ties."""
    scan_lambdas = [Fraction(i,10) for i in range(11)] if scan_lambdas is None else scan_lambdas
    points = [(row["P_D"], Fraction(row["B_star"])) for row in rows]
    n, rx, rz = case["n"], case["rx"], case["rz"]
    upper = 1-Fraction(99,100)**(2*n)
    cost_upper = n*(rx+rz)
    normalized = linear_normalize(points, (0,upper), (0,cost_upper))
    groups = group_objective_duplicates(points)
    front_groups = nondominated_groups(points)
    def point_payload(group):
        return {"P_D": group["point"][0], "B_star": int(group["point"][1]),
            "code_ids": [rows[i]["code_id"] for i in group["indices"]],
            "distances": sorted({rows[i]["d"] for i in group["indices"]})}
    front = [point_payload(group) for group in front_groups]
    def cert_payload(cert, coordinates):
        return {**cert, "code_ids": [rows[i]["code_id"] for i in cert["indices"]], "coordinates": coordinates}
    raw_certs = [cert_payload(c,"raw_P_D_B_star") for c in positive_weight_certificates(points)]
    p_float=.01
    legacy = [(Fraction(format(math.log10(1+float(p)/p_float**2)/math.log10(1+(1-(1-p_float)**(2*n))/p_float**2), ".17g")),
               Fraction(format(float(b)/cost_upper,".17g"))) for p,b in points]
    legacy_certs = [cert_payload(c,"rounded_float64_legacy_log") for c in positive_weight_certificates(legacy)]
    front_codes={code_id for point in front for code_id in point["code_ids"]}
    def selection(weighted):
        ids=sorted({rows[i]["code_id"] for result in weighted for group in result["groups"] for i in group["indices"]})
        covered=[i for i,group in enumerate(front) if any(code_id in ids for code_id in group["code_ids"])]
        return {"selected_code_ids": ids, "front_point_indices_covered": covered,
            "front_point_indices_uncovered": [i for i in range(len(front)) if i not in covered],
            "front_points_covered": len(covered), "front_points_total": len(front),
            "selected_nonfront_code_ids": sorted(set(ids)-front_codes), "weighted_results": weighted}
    fixed=selection(weighted_sum_ties(normalized,[single_lambda]))
    scanned=selection(weighted_sum_ties(normalized,scan_lambdas))
    thresholds=[]
    for threshold in threshold_staircase(points, sorted({Fraction(0),*(group["P_D"] for group in front)})):
        thresholds.append({**threshold,"code_ids":[rows[i]["code_id"] for i in threshold["indices"]]})
    selected=select_representative_indices(points)
    representatives={role: rows[index]["code_id"] for role,index in selected.items()}
    return {"n":n,"matrix_count":len(rows),"objective_point_count":len(groups),"front":front,
        "objective_groups":[point_payload(group) for group in groups],
        "raw_support":raw_certs,"legacy_log_support":legacy_certs,
        "raw_front_class_counts":{kind:sum(c["classification"]==kind and bool(set(c["code_ids"]) & front_codes) for c in raw_certs)
                                  for kind in ("supported","isolated_tie","unsupported")},
        "legacy_front_class_counts":{kind:sum(c["classification"]==kind and bool(set(c["code_ids"]) & front_codes) for c in legacy_certs)
                                     for kind in ("supported","isolated_tie","unsupported")},
        "decisions":{"normalization":{"P_upper":upper,"B_upper":cost_upper,"type":"fixed positive linear scales"},
            "single_lambda":single_lambda,"scan_lambdas":scan_lambdas,"fixed":fixed,"scan":scanned,
            "pareto_code_ids":sorted(front_codes),"interpretation":"same-pool descriptive decision rules, not search performance"},
        "thresholds":thresholds,"representatives":representatives}


def representative_certificate(entry):
    code, metric = entry["code"], entry["metric"]
    ax,az=brute_spectrum(code)
    if (ax,az)!=(metric.ax,metric.az):
        raise ValueError(f"Independent spectrum mismatch {entry['code_id']}")
    low_x,low_z,witness_x,witness_z=low_weight_oracle(code,4)
    if low_x != ax[:5] or low_z != az[:5] or entry["d"]>4:
        raise ValueError("Low-weight witness verification failed")
    bx=basis_threshold_certificate(code.hx,metric.gx,code.n)
    bz=basis_threshold_certificate(code.hz,metric.gz,code.n)
    if bx["certified_minimum_sum"]+bz["certified_minimum_sum"]!=entry["B_star"]:
        raise ValueError("Basis certificate total mismatch")
    return {"code_id":entry["code_id"],"code":code.as_dict(),"distance":entry["d"],
        "full_independent_spectrum":{"X":ax,"Z":az},"low_weight_witness":{"X":witness_x,"Z":witness_z,"through_weight":4},
        "basis_X":bx,"basis_Z":bz,"exact_DML":entry["P_D"],
        "DML_method":"integer error-loop coset masses in exact_block_failure; independent arithmetic from float evaluator, shared GF(2) reduction primitive",
        "independently_checked":["dense ranks","commutation","full logical spectrum","basis weight-threshold rank certificate"],
        "not_claimed":"Full-pool independent certification or global Pareto optimality"}


def write_csv(path, rows, fieldnames):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v,default=json_default,separators=(",",":")) if isinstance(v,(dict,list,tuple)) else str(v) if isinstance(v,Fraction) else v for k,v in row.items()})


def plots(output_root, analyses, flow_rows, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    figure_dir=output_root/"figures"
    figure_dir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(figure_dir/f"{name}.png",dpi=180)
        fig.savefig(figure_dir/f"{name}.pdf")
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout="constrained")
    for ax,n in zip(axes,(10,12,14)):
        for pool,color,marker in (("certified_pool","#a97328","s"),("focused_recoverable_pool","#237892","o")):
            result=analyses[pool][str(n)]
            pts=result["objective_groups"]
            ax.scatter([float(v["P_D"]) for v in pts],[v["B_star"] for v in pts],s=25,alpha=.55,
                       marker=marker,color=color,label="A: certified" if pool=="certified_pool" else "B: recoverable")
            front=result["front"]
            ax.plot([float(v["P_D"]) for v in front],[v["B_star"] for v in front],color=color,lw=1.3)
            # The same deterministic representative IDs are used in certificates.
            representative_points={}
            for role,cid in result["representatives"].items():
                point=next(v for v in front if cid in v["code_ids"])
                key=(float(point["P_D"]),point["B_star"])
                representative_points.setdefault(key,[]).append(role)
            for (x,y),roles in representative_points.items():
                ax.scatter([x],[y],s=80,marker="D",facecolors="none",edgecolors=color,zorder=5)
                if pool=="focused_recoverable_pool":
                    label="/".join({"lowest_P":"low-P","lowest_B":"low-B","middle":"middle"}[role] for role in roles)
                    ax.annotate(label,(x,y),xytext=(7,7),textcoords="offset points",fontsize=7,color=color)
        ax.set(title=f"n={n}, k=2, d≥3",xlabel="DML block failure P_D",ylabel="Minimum basis cost B_*")
        ax.ticklabel_format(axis="x",style="sci",scilimits=(0,0));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Separate empirical pools and exact-objective fronts (not global fronts)")
    save(fig,"focused_fronts")
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for column,n in enumerate((10,12,14)):
        result=analyses["focused_recoverable_pool"][str(n)]
        front=result["front"]
        ax=axes[0,column]
        ax.plot([float(v["P_D"]) for v in front],[v["B_star"] for v in front],"o-",color="#237892",label="All Pareto points")
        for key,marker,color,label,size in (("scan","s","#a97328","11 weights",85),("fixed","*","#b83f4b","Fixed λ=1/2",155)):
            ids=set(result["decisions"][key]["selected_code_ids"])
            selected=[v for v in result["objective_groups"] if ids.intersection(v["code_ids"])]
            ax.scatter([float(v["P_D"]) for v in selected],[v["B_star"] for v in selected],s=size,marker=marker,
                       facecolors="none" if key=="scan" else color,edgecolors=color,label=label,zorder=4)
        ax.set(title=f"n={n}: same pool B",xlabel="P_D",ylabel="B_*");ax.grid(alpha=.2)
        ax.ticklabel_format(axis="x",style="sci",scilimits=(0,0))
        bottom=axes[1,column]
        if front:
            first=float(front[0]["P_D"]);last=float(front[-1]["P_D"])
            end=max(last*1.04, first*1.08)
            ts=[row for row in result["thresholds"] if row["feasible"]]
            bottom.axvspan(0,first,color="#e6dddd",alpha=.75,label="Infeasible")
            bottom.step([float(t["threshold"]) for t in ts]+[end],[float(t["min_B"]) for t in ts]+[float(ts[-1]["min_B"])],where="post",color="#237892")
            bottom.scatter([float(t["threshold"]) for t in ts],[float(t["min_B"]) for t in ts],s=17,color="#237892")
            bottom.set_xlim(0,end)
            if len(ts)>1:
                # Preserve the full infeasible domain while exposing the narrow
                # scientifically relevant staircase in a clearly labelled inset.
                inset=bottom.inset_axes([.10,.20,.65,.65])
                inset.step([float(t["threshold"]) for t in ts]+[end],[float(t["min_B"]) for t in ts]+[float(ts[-1]["min_B"])],where="post",color="#237892")
                inset.scatter([float(t["threshold"]) for t in ts],[float(t["min_B"]) for t in ts],s=10,color="#237892")
                inset.set_xlim(first-(last-first)*.06,end)
                inset.set_title("Feasible range (zoom)",fontsize=7)
                inset.tick_params(labelsize=6);inset.grid(alpha=.15)
                inset.ticklabel_format(axis="x",style="sci",scilimits=(0,0))
                inset.xaxis.get_offset_text().set_fontsize(6)
        else:
            bottom.text(.5,.5,"No feasible candidates",ha="center",transform=bottom.transAxes)
        bottom.set(xlabel="Reliability threshold τ",ylabel="Minimum known B_*");bottom.grid(alpha=.2)
        bottom.ticklabel_format(axis="x",style="sci",scilimits=(0,0))
    axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=8)
    fig.suptitle("Post-hoc preference choices and threshold decisions; no optimizer claim")
    save(fig,"focused_decisions")
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    short={"paper_aligned_truncated":"Perlin","weighted_sum_sa":"WS-SA","feasible_first_nsga2":"NSGA-II"}
    for column,n in enumerate((10,12,14)):
        group=[r for r in flow_rows if r["n"]==n]
        axes[0,column].bar(range(3),[r["feasible_runs"]/r["runs"] for r in group],color=["#a97328","#508c62","#237892"])
        axes[0,column].set_xticks(range(3),[short[r["method"]] for r in group])
        axes[0,column].set(title=f"n={n}; 30 paired seeds",ylim=(0,1.08),ylabel="Feasible fraction")
        for i,r in enumerate(group):axes[0,column].text(i,r["feasible_runs"]/r["runs"]+.025,f"{r['feasible_runs']}/30",ha="center",fontsize=8)
        pairs=[r for r in paired if r["n"]==n]
        ax=axes[1,column]
        for index,row in enumerate(pairs):
            ax.plot(row["ci95"],[index,index],color="#237892",lw=2)
            ax.scatter([row["mean_difference"]],[index],color="#237892",s=26)
        ax.axvline(0,color="gray",linestyle="--",lw=1)
        ax.set_yticks(range(len(pairs)),[f"{short[r['method_a']]} − {short[r['method_b']]}" for r in pairs],fontsize=8)
        ax.set(xlabel="Paired mean ΔHV; bootstrap 95% CI");ax.grid(axis="x",alpha=.2)
    fig.suptitle("Existing budget-5,000 workflows: exploratory paired comparison")
    save(fig,"focused_flow_validation")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/focused_analysis.json")
    args=parser.parse_args()
    started=time.perf_counter();timestamp=datetime.now(timezone.utc).isoformat()
    config=json.loads(args.config.read_text(encoding="utf-8"))
    protocol=yaml.safe_load((ROOT/"confirmatory_protocol.yaml").read_text(encoding="utf-8"))
    if config["seeds"]!=protocol["seeds"] or config["methods"]!=METHODS:
        raise ValueError("Frozen seeds or method mappings differ")
    if config["budget"]!=5000 or config["p_numerator"]!=1 or config["p_denominator"]!=100 or config["distance_floor"]!=3:
        raise ValueError("Frozen focused model mismatch")
    if config["cases"]!=protocol["cases"]:
        raise ValueError("Fixed cases differ from protocol")
    comparison_config=json.loads((ROOT/"configs/algorithm_comparison_v2.json").read_text())
    if comparison_config["paper_aligned_epoch_size"]!=40 or comparison_config["population"]!=24:
        raise ValueError("Historical Perlin schedule mismatch")
    source_files={"configs/focused_analysis.json","confirmatory_protocol.yaml","configs/algorithm_comparison_v2.json",
                  "results/v1_analysis/certified_catalog.json","results/equivalence_v2/classes.json",
                  "results/algorithm_comparison_v2/analysis.json","src/qecpareto/search.py","src/qecpareto/perlin.py","src/qecpareto/pareto.py",
                  "scripts/analyze_focused.py","src/qecpareto/decision.py","src/qecpareto/exact.py","src/qecpareto/evaluate.py",
                  "src/qecpareto/verify.py","scripts/classify_v1_candidates.py"}
    pools={"certified_pool":{},"focused_recoverable_pool":{}}
    catalog=json.loads((ROOT/"results/v1_analysis/certified_catalog.json").read_text())
    if len(catalog)!=36:raise ValueError("Expected 36 certified source matrices")
    for index,item in enumerate(catalog):
        add_candidate(pools["certified_pool"],item,{"source":"results/v1_analysis/certified_catalog.json","row":index,"historical_origins":item.get("origins",[])})
    runs={};inventory=[]
    for case in config["cases"]:
        for method,spec in config["methods"].items():
            for seed in config["seeds"]:
                path=run_path(ROOT,config,case,method,seed)
                relative=path.relative_to(ROOT).as_posix()
                run=load_gzip(path)
                try:contract=validate_run(run,case,spec["source_label"],seed,config["budget"])
                except (ValueError,KeyError) as error:raise ValueError(f"{relative}: {error}") from error
                runs[case["n"],method,seed]=run
                trace=path.with_name(path.name.replace(".json.gz","_trace.csv.gz"))
                if not trace.is_file():raise FileNotFoundError(trace)
                trace_check=validate_trace(trace,run["summary"]["queries"],method)
                has_identity=trace_check["has_code_key"]
                source_files.add(relative)
                source_files.add(trace.relative_to(ROOT).as_posix())
                inventory.append({"path":relative,"trace_path":trace.relative_to(ROOT).as_posix(),"n":case["n"],"method":method,"seed":seed,
                    "budget":5000,"application_archive_entries":len(run["application_archive"]),"trace_has_code_key":has_identity,
                    "used_matrix_source":"final_application_archive_only","trace_matrices_imported":False,
                    "trace_validation":trace_check,"archive_contract":contract})
                for index,item in enumerate(run["application_archive"]):
                    add_candidate(pools["focused_recoverable_pool"],item,{"source":relative,"row":index,"method":method,"seed":seed,"budget":5000})
    for case in config["cases"]:
        for seed in config["seeds"]:
            hashes={runs[case["n"],m,seed]["summary"]["initial_pool_sha256"] for m in METHODS}
            if len(hashes)!=1:raise ValueError("Historical shared initial pool hashes differ")
    equivalence=json.loads((ROOT/"results/equivalence_v2/classes.json").read_text())
    old_rows={row["candidate_id"]:row for row in equivalence["candidate_rows"]}
    old_codes={CSSCode.from_dict(item["code"]).key:historical_identifier(CSSCode.from_dict(item["code"])) for item in catalog}
    if set(old_codes.values())!=set(old_rows):
        raise ValueError("Certified input identities differ from existing classification")
    cache={};evaluators={};rows_by_pool={};source_rows=[];candidate_rows=[]
    total_unique=len(set().union(*(set(pool) for pool in pools.values())))
    print(f"Loaded 270 historical runs; {total_unique} canonical matrices to re-evaluate",flush=True)
    for pool_name,pool in pools.items():
        rows=[]
        for key,entry in sorted(pool.items()):
            if time.perf_counter()-started>config["maximum_analysis_seconds"]:
                raise TimeoutError("Frozen two-hour analysis cap reached; no scientific precision reduced")
            code=entry["code"];case=next((c for c in config["cases"] if c["n"]==code.n),None)
            if case is None or (code.k,dense_rank(code.hx,code.n),dense_rank(code.hz,code.n))!=(case["k"],case["rx"],case["rz"]):
                raise ValueError("Candidate ranks/instance mismatch")
            if any((x&z).bit_count()%2 for x in code.hx for z in code.hz):raise ValueError("Commutation failed")
            if key not in cache:
                evaluator=evaluators.setdefault(code.n,Evaluator(code.n,case["rx"],case["rz"],protection_mode="decoded",decoder_p=.01))
                metric=evaluator(code)
                probability=exact_block_failure(code,1,100)
                cache[key]={"metric":metric,"d":metric.d,"B_star":metric.check_total,"P_D":probability}
                if len(cache)%50==0:print(f"Re-evaluated {len(cache)}/{total_unique} matrices",flush=True)
            entry.update(cache[key])
            if entry["d"]<3:raise ValueError("Declared feasible source contains d<3")
            for stored in entry["stored_metrics"]:validate_stored_metrics(stored,entry,config["stored_metric_absolute_tolerance"])
            validate_stored_metrics(entry["metric"].as_dict(),entry,config["stored_metric_absolute_tolerance"])
            old_id=old_codes.get(key)
            classification=old_rows.get(old_id,{}) if key in pools["certified_pool"] else {}
            row={"pool":pool_name,"code_id":entry["code_id"],"n":code.n,"k":code.k,"rx":len(code.hx),"rz":len(code.hz),
                 "hx_int":code.hx,"hz_int":code.hz,"d":entry["d"],"P_D":entry["P_D"],"B_star":entry["B_star"],
                 "historical_candidate_id":old_id if classification else None,
                 "permutation_class":classification.get("permutation_class"),"permutation_dual_class":classification.get("permutation_dual_class"),
                 "equivalence_status":"existing_certified_subset" if classification else "not_classified",
                 "source_count":len(entry["origins"])}
            rows.append(row)
            candidate_rows.append({**row,"P_D_numerator":entry["P_D"].numerator,"P_D_denominator":entry["P_D"].denominator,"P_D_decimal":float(entry["P_D"])})
            for origin in entry["origins"]:source_rows.append({"pool":pool_name,"code_id":entry["code_id"],"source":origin["source"],"row":origin["row"],
                "method":origin.get("method"),"seed":origin.get("seed"),"budget":origin.get("budget"),"historical_origins":origin.get("historical_origins",[])})
        rows_by_pool[pool_name]=rows
    if any(row["equivalence_status"]!="existing_certified_subset" for row in rows_by_pool["certified_pool"]):
        raise ValueError("Failed to map every original certified matrix to existing equivalence IDs")
    analyses={pool:{str(case["n"]):analyze_pool([r for r in rows if r["n"]==case["n"]],case,
                Fraction(config["single_lambda"]),list(map(Fraction,config["scan_lambdas"]))) for case in config["cases"]}
                for pool,rows in rows_by_pool.items()}
    representative_ids={cid for pool in analyses.values() for result in pool.values() for cid in result["representatives"].values()}
    entries={entry["code_id"]:entry for pool in pools.values() for entry in pool.values()}
    certificates=[representative_certificate(entries[cid]) for cid in sorted(representative_ids)]
    print(f"Certified {len(certificates)} distinct deterministic representatives",flush=True)
    historical=json.loads((ROOT/"results/algorithm_comparison_v2/analysis.json").read_text())
    flow_rows=[];paired=[]
    for case in config["cases"]:
        n=case["n"]
        for method,spec in config["methods"].items():
            summaries=[runs[n,method,s]["summary"] for s in config["seeds"]]
            hvs=[s["application_hv"] for s in summaries]
            old=next(r for r in historical["summaries"] if r["n"]==n and r["budget"]==5000 and r["label"]==spec["historical_label"])
            mean=float(np.mean(hvs));feasible=sum(s["application_success"] for s in summaries)
            if abs(mean-old["mean_application_hv"])>1e-12 or feasible!=old["success_runs"]:raise ValueError("Historical summary comparison failed")
            flow_rows.append({"n":n,"method":method,"budget":5000,"runs":30,"feasible_runs":feasible,
                "mean_hv":mean,"sd_hv":float(np.std(hvs,ddof=1)),"historical_mean_difference":mean-old["mean_application_hv"],
                "source_directory":spec["directory"],"source_label":spec["source_label"],"evidence_class":"exploratory_posthoc"})
        for a,b in combinations(METHODS,2):
            result=paired_bootstrap([runs[n,a,s]["summary"]["application_hv"] for s in config["seeds"]],
                [runs[n,b,s]["summary"]["application_hv"] for s in config["seeds"]],config["bootstrap_seed"],config["bootstrap_resamples"])
            paired.append({"n":n,"method_a":a,"method_b":b,"seeds":config["seeds"],**result})
    output=ROOT/"results/focused";output.mkdir(parents=True,exist_ok=True)
    source_list=sorted(source_files)
    source_hashes={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in source_list}
    def emit(name,data):
        (output/name).write_text(json.dumps(envelope(data,source_list,timestamp),default=json_default,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    emit("config_used.json",{"config":config,"config_sha256":hashlib.sha256(args.config.read_bytes()).hexdigest()})
    from importlib.metadata import version
    emit("environment.json",{"platform":platform.platform(),"executable":sys.executable,
        "dependency_versions":{package:version(package) for package in ("numpy","matplotlib","PyYAML","networkx")},
        "thread_environment":{k:os.environ[k] for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}})
    emit("source_inventory.json",{"run_sources":inventory,"source_sha256":source_hashes,"certified_source_count":36,
         "pool_definitions":{"certified_pool":"36 certified V1 matrices only","focused_recoverable_pool":"270 run final application archives only; no reservoirs or Perlin trace matrices"}})
    write_csv(output/"candidate_pool.csv",candidate_rows,list(candidate_rows[0]) if candidate_rows else ["pool","code_id","n"])
    write_csv(output/"candidate_sources.csv",source_rows,["pool","code_id","source","row","method","seed","budget","historical_origins"])
    emit("fronts.json",{"pools":{p:{n:{k:v for k,v in r.items() if k in ("n","matrix_count","objective_point_count","front","raw_front_class_counts","legacy_front_class_counts")} for n,r in rs.items()} for p,rs in analyses.items()}})
    emit("objective_duplicates.json",{"pools":{p:{n:r["objective_groups"] for n,r in rs.items()} for p,rs in analyses.items()}})
    emit("support_raw.json",{"coordinate_method":"exact rational raw P_D and integer B_star; lambda in (0,1); intervals clipped to [0,1], endpoints 0/1 are not positive weight pairs","pools":{p:{n:r["raw_support"] for n,r in rs.items()} for p,rs in analyses.items()}})
    emit("support_legacy_log.json",{"coordinate_method":config["legacy_log_certificate"],"interval_tolerance":0,"scientific_limit":"Exact only for explicitly rounded input coordinates; near-boundary classification may depend on floating rounding; nonlinear transform can change support.","pools":{p:{n:r["legacy_log_support"] for n,r in rs.items()} for p,rs in analyses.items()}})
    emit("decision_rules.json",{"pool":"focused_recoverable_pool","by_n":{n:r["decisions"] for n,r in analyses["focused_recoverable_pool"].items()}})
    thresholds=[]
    for pool,by_n in analyses.items():
        for n,result in by_n.items():
            for t in result["thresholds"]:
                thresholds.append({"pool":pool,"n":int(n),"threshold_numerator":t["threshold"].numerator,"threshold_denominator":t["threshold"].denominator,
                    "threshold_decimal":float(t["threshold"]),"feasible":t["feasible"],"min_B":t["min_B"],"selected_P_D":t["point"][0] if t["point"] else None,"code_ids":t["code_ids"]})
    write_csv(output/"threshold_staircases.csv",thresholds,list(thresholds[0]))
    emit("representatives.json",{"rule":"nondominated exact target groups sorted by increasing P; endpoints and index floor(front_count/2) if >=3; first canonical-code-order member per group; duplicate roles refer to one representative","pools":{p:{n:r["representatives"] for n,r in rs.items()} for p,rs in analyses.items()}})
    emit("representative_certificates.json",{"certificates":certificates,"all_pool_independently_certified":False})
    write_csv(output/"flow_summary.csv",flow_rows,list(flow_rows[0]))
    emit("paired_differences.json",{"comparisons":paired,"multiplicity":"descriptive intervals; no new significance or preregistration claim"})
    table=["# Existing budget-5,000 workflows (exploratory)","", "| n | method | feasible / 30 | mean HV | SD | paired ΔHV vs Perlin [95% CI] |", "|---:|---|---:|---:|---:|---|"]
    for row in flow_rows:
        pair=next((x for x in paired if x["n"]==row["n"] and x["method_a"]=="paper_aligned_truncated" and x["method_b"]==row["method"]),None)
        interval="reference" if pair is None else f"{-pair['mean_difference']:+.6f} [{-pair['ci95'][1]:+.6f}, {-pair['ci95'][0]:+.6f}]"
        table.append(f"| {row['n']} | {row['method']} | {row['feasible_runs']} | {row['mean_hv']:.6f} | {row['sd_hv']:.6f} | {interval} |")
    table.extend(["","All 270 cells are existing runs. No-feasible runs contribute HV zero. Paired percentile bootstrap uses 10,000 resamples and fixed seed 20261014; intervals are descriptive. Full three-pair contrasts: paired_differences.json."])
    (output/"main_table.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    plots(ROOT,analyses,flow_rows,paired)
    result_summary={p:{n:{"matrices":r["matrix_count"],"objectives":r["objective_point_count"],"front_points":len(r["front"]),
             "raw_classes":r["raw_front_class_counts"],"legacy_classes":r["legacy_front_class_counts"],
             "fixed_covered":r["decisions"]["fixed"]["front_points_covered"],"scan_covered":r["decisions"]["scan"]["front_points_covered"]} for n,r in rs.items()} for p,rs in analyses.items()}
    unsupported=sum(r["raw_front_class_counts"]["unsupported"] for r in analyses["focused_recoverable_pool"].values())
    emit("analysis.json",{"status":"complete","pools":result_summary,"canonical_union_matrices":total_unique,"runs":270,"new_search_runs":0,
        "representatives_independently_checked":len(certificates),"raw_unsupported_B_count":unsupported,
        "unsupported_conclusion":"Finite-pool unsupported empirical points observed; no global Pareto claim." if unsupported else "No unsupported raw-coordinate empirical front points observed; omit the claimed empirical advantage over all positive weighted sums.",
        "same_pool_scope":"Only focused_recoverable_pool supports Q2. Pool A is analyzed separately as historical certified context.",
        "elapsed_seconds":time.perf_counter()-started})
    emit("execution_log.json",{"status":"complete","command":"$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; .\\.venv\\Scripts\\python.exe -B scripts\\analyze_focused.py",
        "elapsed_seconds":time.perf_counter()-started,"finished_at_utc":datetime.now(timezone.utc).isoformat(),
        "recomputed_unique_matrices":len(cache),"reused_old_runs":270,"new_search_queries":0,
        "verification":{"TDD_red":"ImportError: analyze_focused absent before implementation","stored_metric_tolerance":config["stored_metric_absolute_tolerance"],"historical_HV_tolerance":1e-12,
            "per_run_HV_recomputed":len(inventory),"per_run_HV_max_absolute_difference":max(row["archive_contract"]["hv_absolute_difference"] for row in inventory),
            "trace_files_verified":len(inventory),"trace_rows_verified":sum(row["trace_validation"]["rows"] for row in inventory),
            "trace_sha256_count":sum(path.endswith("_trace.csv.gz") for path in source_hashes),"source_sha256_count":len(source_hashes)}})
    print(json.dumps({"pools":result_summary,"elapsed_seconds":time.perf_counter()-started},indent=2),flush=True)


if __name__=="__main__":
    main()
