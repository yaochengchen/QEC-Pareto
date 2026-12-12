"""Fixture and synthetic checks only; never quantum-code scientific evidence."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from fractions import Fraction

from scripts import analyze_focused as analysis
from qecpareto.code import steane


class FocusedAnalysisTests(unittest.TestCase):
    case = {"n": 10, "k": 2, "rx": 4, "rz": 4}

    def fixture(self):
        return {"summary": {"n": 10, "k": 2, "rx": 4, "rz": 4,
            "seed": 1009, "budget": 5000, "queries": 5000,
            "label": "weighted_sum_sa", "archive_policy":
            "all evaluated candidates, including rejected proposals; one code per objective point",
            "distance_floor": 3, "check_weight_cap": None,
            "protection_mode": "decoded", "decoder_p": .01,
            "application_hv": 0., "application_success": False}, "application_archive": []}

    def test_gzip_loader_and_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json.gz"
            with gzip.open(path, "wt", encoding="utf8") as stream:
                json.dump(self.fixture(), stream)
            self.assertEqual(analysis.load_gzip(path), self.fixture())
            with self.assertRaises(FileNotFoundError):
                analysis.load_gzip(Path(tmp) / "missing.json.gz")

    def test_run_budget_identity_and_archive_contract(self):
        run = self.fixture()
        analysis.validate_run(run, self.case, "weighted_sum_sa", 1009, 5000)
        for field, value in (("queries", 4999), ("budget", 1500), ("seed", 1046),
                             ("rx", 3), ("archive_policy", "accepted only")):
            bad = self.fixture()
            bad["summary"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analysis.validate_run(bad, self.case, "weighted_sum_sa", 1009, 5000)

    def test_method_path_mapping(self):
        config = {"budget": 5000, "methods": analysis.METHODS}
        self.assertEqual(analysis.run_path(Path("repo"), config, self.case,
            "feasible_first_nsga2", 1009).as_posix(),
            "repo/results/confirmatory_v2/n10_k2_b5000_nsga2_feasible_s1009.json.gz")
        self.assertIn("algorithm_comparison_v2", str(analysis.run_path(
            Path("repo"), config, self.case, "paper_aligned_truncated", 1009)))

    def test_source_origins_deduplicate_code_but_preserve_origins(self):
        pool = {}
        code = steane()
        item = {"code": code.as_dict(), "metrics": {"d": 3}}
        analysis.add_candidate(pool, item, {"source": "one", "row": 0})
        analysis.add_candidate(pool, item, {"source": "two", "row": 1})
        analysis.add_candidate(pool, item, {"source": "one", "row": 0})
        self.assertEqual(len(pool), 1)
        self.assertEqual(len(next(iter(pool.values()))["origins"]), 2)

    def test_historical_identifier_matches_existing_equivalence_convention(self):
        from qecpareto.code import CSSCode
        code = CSSCode(10, (593, 994, 308, 680), (201, 474, 660, 864))
        self.assertEqual(analysis.historical_identifier(code), "b75712686a48f138")

    def test_bootstrap_is_paired_and_deterministic(self):
        first = analysis.paired_bootstrap([1, 3, 6], [0, 1, 3], 20261014, 1000)
        self.assertEqual(first, analysis.paired_bootstrap([1, 3, 6], [0, 1, 3], 20261014, 1000))
        self.assertEqual(first["mean_difference"], 2.)
        identical = analysis.paired_bootstrap([1, 2], [1, 2], 1, 100)
        self.assertEqual(identical["ci95"], [0., 0.])
        with self.assertRaises(ValueError):
            analysis.paired_bootstrap([1], [], 1, 10)

    def test_bootstrap_rejects_nonpositive_resamples_explicitly(self):
        for count in (0, -1):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "resamples must be positive"):
                analysis.paired_bootstrap([1,2], [0,1], 1, count)

    def test_run_hypervolume_recomputed_from_every_saved_archive_point(self):
        run=self.fixture()
        run["application_archive"]=[
            {"metrics":{"f_protect":.2,"f_check":.8}},
            {"metrics":{"f_protect":.5,"f_check":.4}},
        ]
        run["summary"].update(application_success=True, application_hv=.81*.21+.51*.4)
        checked=analysis.validate_run(run,self.case,"weighted_sum_sa",1009,5000)
        self.assertAlmostEqual(checked["recomputed_application_hv"],run["summary"]["application_hv"])
        run["summary"]["application_hv"]+=1e-5
        with self.assertRaisesRegex(ValueError,"archive hypervolume mismatch"):
            analysis.validate_run(run,self.case,"weighted_sum_sa",1009,5000)

    def test_trace_row_count_required_header_and_content_hash(self):
        import hashlib
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture_trace.csv.gz"
            header=["query","f_protect","f_check","d","check_total","p_L_reference","accepted"]
            def write_trace(columns, count):
                with gzip.open(path,"wt",encoding="utf8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=columns)
                    writer.writeheader()
                    for i in range(count):
                        row={key:0 for key in columns};row["query"]=i+1
                        writer.writerow(row)
            write_trace(header,3)
            result=analysis.validate_trace(path,3,"weighted_sum_sa")
            self.assertEqual(result["rows"],3)
            self.assertEqual(result["sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertFalse(result["matrix_identities_parsed"])
            with self.assertRaisesRegex(ValueError,"trace row count"):
                analysis.validate_trace(path,4,"weighted_sum_sa")
            write_trace([key for key in header if key!="f_check"],3)
            with self.assertRaisesRegex(ValueError,"trace required columns"):
                analysis.validate_trace(path,3,"weighted_sum_sa")

    def test_stored_metric_mismatch_fails(self):
        actual = {"d": 3, "B_star": 32, "P_D": Fraction(1, 100)}
        analysis.validate_stored_metrics({"d": 3, "check_total": 32, "p_L_reference": .01}, actual)
        for stored in ({"d": 2}, {"check_total": 33}, {"p_L_reference": .011}):
            with self.assertRaises(ValueError):
                analysis.validate_stored_metrics(stored, actual)

    def test_perlin_paid_pool_and_dry_run_boundaries(self):
        from qecpareto.code import CSSCode
        code=CSSCode(10,(593,994,308,680),(201,474,660,864))
        run=self.fixture()
        run["initial_pool"]=[code.as_dict() for _ in range(24)]
        run["summary"].update(label="paper_aligned_truncated",initial_pool_queries=24,
            dry_run_queries=40,epoch_size=40,temperature_memory_mu=.5,
            target_uphill_acceptance=[.01,.0001])
        contract=analysis.validate_run(run,self.case,"paper_aligned_truncated",1009,5000)
        self.assertEqual(contract["perlin_paid_dry_run"],40)
        run["summary"]["dry_run_queries"]=0
        with self.assertRaises(ValueError):
            analysis.validate_run(run,self.case,"paper_aligned_truncated",1009,5000)

    def test_empty_pool_has_no_front_or_invented_decision(self):
        result = analysis.analyze_pool([], self.case)
        self.assertEqual(result["front"], [])
        self.assertEqual(result["raw_support"], [])
        self.assertEqual(result["representatives"], {})
        self.assertFalse(result["thresholds"][0]["feasible"])

    def test_analysis_schema_all_ties_and_json_rationals(self):
        rows = [
            {"code_id": "a", "n": 10, "d": 3, "P_D": Fraction(1,100), "B_star": 32},
            {"code_id": "b", "n": 10, "d": 3, "P_D": Fraction(1,100), "B_star": 32},
        ]
        result = analysis.analyze_pool(rows, self.case)
        self.assertEqual(result["front"][0]["code_ids"], ["a", "b"])
        self.assertEqual(result["decisions"]["fixed"]["selected_code_ids"], ["a", "b"])
        self.assertEqual(result["thresholds"][-1]["code_ids"], ["a", "b"])
        payload = analysis.envelope({"result": result}, ["fixture-only"], "2026-10-14T00:00:00Z")
        for key in ("evidence_class", "sources", "limitations", "created_at_utc", "schema_version"):
            self.assertIn(key, payload)
        encoded = json.loads(json.dumps(payload, default=analysis.json_default))
        self.assertEqual(encoded["result"]["front"][0]["P_D"]["denominator"], 100)


if __name__ == "__main__":
    unittest.main()
