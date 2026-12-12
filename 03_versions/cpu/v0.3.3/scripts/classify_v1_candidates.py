"""Classify the 36 V1 candidates under permutations, duality, and decomposition."""

from __future__ import annotations

from pathlib import Path
import csv
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qecpareto.code import CSSCode
from qecpareto.equivalence import decomposition_certificate, equivalence_witness, verify_witness


def identifier(code: CSSCode) -> str:
    payload = json.dumps(code.as_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def classify(entries: list[dict], allow_dual: bool) -> tuple[list[dict], list[dict]]:
    classes: list[dict] = []
    certificates: list[dict] = []
    for entry in entries:
        code = entry["code_obj"]
        assigned = False
        for group in classes:
            witness = equivalence_witness(group["representative"]["code_obj"], code, allow_dual=allow_dual)
            if witness is None:
                continue
            if not verify_witness(group["representative"]["code_obj"], code, witness):
                raise AssertionError("Invalid equivalence witness")
            group["members"].append(entry)
            certificates.append({
                "representative_id": group["representative"]["id"],
                "member_id": entry["id"],
                **witness,
            })
            assigned = True
            break
        if not assigned:
            group = {"representative": entry, "members": [entry]}
            classes.append(group)
            certificates.append({
                "representative_id": entry["id"],
                "member_id": entry["id"],
                "permutation_old_to_new": list(range(code.n)),
                "dual_swap": False,
                "representation": "identity",
            })
    return classes, certificates


def main() -> None:
    tick = time.perf_counter()
    source = ROOT / "results" / "v1_analysis" / "certified_catalog.json"
    catalog = json.loads(source.read_text(encoding="utf-8"))
    if len(catalog) != 36:
        raise AssertionError(f"Expected 36 certified candidates, found {len(catalog)}")
    entries = []
    for raw in catalog:
        code = CSSCode.from_dict(raw["code"])
        entries.append({"id": identifier(code), "code_obj": code, "raw": raw})
    entries.sort(key=lambda item: (item["code_obj"].n, item["id"]))

    permutation_classes, permutation_certificates = classify(entries, allow_dual=False)
    representatives = [group["representative"] for group in permutation_classes]
    dual_rep_classes, dual_certificates = classify(representatives, allow_dual=True)
    strict_by_member = {}
    for index, group in enumerate(permutation_classes, start=1):
        class_id = f"P{index:02d}"
        for member in group["members"]:
            strict_by_member[member["id"]] = class_id
    dual_by_strict = {}
    for index, group in enumerate(dual_rep_classes, start=1):
        class_id = f"D{index:02d}"
        for member in group["members"]:
            dual_by_strict[strict_by_member[member["id"]]] = class_id

    decompositions = {}
    for group in dual_rep_classes:
        rep = group["representative"]
        decompositions[rep["id"]] = decomposition_certificate(rep["code_obj"])

    rows = []
    for entry in entries:
        p_class = strict_by_member[entry["id"]]
        d_class = dual_by_strict[p_class]
        dual_group = next(
            group for index, group in enumerate(dual_rep_classes, start=1)
            if f"D{index:02d}" == d_class
        )
        dual_rep = dual_group["representative"]
        decomp = decompositions[dual_rep["id"]]
        metrics = entry["raw"]["metrics"]
        rows.append({
            "candidate_id": entry["id"],
            "n": entry["code_obj"].n,
            "k": entry["code_obj"].k,
            "permutation_class": p_class,
            "permutation_dual_class": d_class,
            "dual_class_representative_id": dual_rep["id"],
            "decomposable": decomp is not None,
            "distance": metrics["d"],
            "P_D": metrics["p_L_reference"],
            "B_star": metrics["check_total"],
        })

    output = ROOT / "results" / "equivalence_v2"
    output.mkdir(parents=True, exist_ok=True)
    certificate_payload = {
        "basis_normalization": "GF(2) RREF in CSSCode constructor",
        "permutation_certificates": permutation_certificates,
        "dual_certificates_between_permutation_representatives": dual_certificates,
        "decomposition_certificates_by_dual_representative": decompositions,
    }
    (output / "certificates.json").write_text(json.dumps(certificate_payload, indent=2), encoding="utf-8")
    with (output / "classes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def group_payload(group: dict, prefix: str, index: int) -> dict:
        representative = group["representative"]
        return {
            "class_id": f"{prefix}{index:02d}",
            "representative_id": representative["id"],
            "representative_code": representative["code_obj"].as_dict(),
            "member_ids": [member["id"] for member in group["members"]],
        }

    result = {
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "input_candidates": len(entries),
        "permutation_classes": len(permutation_classes),
        "permutation_plus_dual_classes": len(dual_rep_classes),
        "indecomposable_dual_representatives": sum(
            decompositions[group["representative"]["id"]] is None for group in dual_rep_classes
        ),
        "elapsed_seconds": time.perf_counter() - tick,
        "permutation_class_table": [
            group_payload(group, "P", index)
            for index, group in enumerate(permutation_classes, start=1)
        ],
        "permutation_plus_dual_class_table": [
            {
                **group_payload(group, "D", index),
                "decomposition_certificate": decompositions[group["representative"]["id"]],
            }
            for index, group in enumerate(dual_rep_classes, start=1)
        ],
        "candidate_rows": rows,
        "novelty_status": "not assessed against a comprehensive external equivalence database; no new-code claim",
    }
    (output / "classes.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    sizes = sorted({entry["code_obj"].n for entry in entries})
    size_lines = []
    for n in sizes:
        candidates = sum(entry["code_obj"].n == n for entry in entries)
        p_count = sum(group["representative"]["code_obj"].n == n for group in permutation_classes)
        d_count = sum(group["representative"]["code_obj"].n == n for group in dual_rep_classes)
        indecomp = sum(
            group["representative"]["code_obj"].n == n
            and decompositions[group["representative"]["id"]] is None
            for group in dual_rep_classes
        )
        size_lines.append(f"| {n} | {candidates} | {p_count} | {d_count} | {indecomp} |")
    report = f"""# Equivalence Classification of the 36 V1 Candidates

All 36 inputs came from the independently certified V1 pooled application
front. Row-basis differences are removed by GF(2) RREF before classification.
Simultaneous qubit-permutation equivalence is decided by exact isomorphism of a
colored incidence graph containing every nonzero X and Z stabilizer element.
Every accepted graph mapping is rechecked directly on both RREF row spaces.

| n | candidates | permutation classes | permutation + X/Z classes | indecomposable representatives |
|---:|---:|---:|---:|---:|
{chr(10).join(size_lines)}
| **total** | **{len(entries)}** | **{len(permutation_classes)}** | **{len(dual_rep_classes)}** | **{result['indecomposable_dual_representatives']}** |

Decomposability uses the exact rank-separation criterion on every nontrivial
qubit bipartition, not connectivity of one generator presentation. Witness
partitions and all restricted ranks are in `results/equivalence_v2/certificates.json`.
Class membership, representative matrices, and candidate metrics are in the
JSON/CSV tables beside it.

## Claim boundary

These are representative candidates or equivalence classes within this search.
They have not been exhaustively matched against an external code database under
the same equivalence relation, so this report makes no new-code claim.
"""
    (ROOT / "EQUIVALENCE_CLASSIFICATION.md").write_text(report, encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "input_candidates", "permutation_classes", "permutation_plus_dual_classes",
        "indecomposable_dual_representatives", "elapsed_seconds"
    )}, indent=2))


if __name__ == "__main__":
    main()
