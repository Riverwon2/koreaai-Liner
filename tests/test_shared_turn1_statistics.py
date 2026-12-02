import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.shared_turn1_statistics import (
    case_cluster_bootstrap_interval,
    clopper_pearson_interval,
    compute_analysis,
    exact_case_signflip,
    holm_adjust,
    run_analysis,
)


CONDITIONS = ("c0", "c1")
ARMS = ("B0", "V", "T", "VT")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_synthetic_experiment(root: Path) -> Path:
    experiment = root / "experiment"
    judgment = experiment / "auto_judgment"
    judgment.mkdir(parents=True)
    turn2 = []
    continuations = []
    order = 0
    continuation_order = 0
    for case_number in range(1, 16):
        case_id = f"CASE-{case_number:02d}"
        for replicate in (1, 2, 3):
            shared_turn1_id = f"case-{case_number:02d}-r{replicate:02d}-turn1"
            for condition in CONDITIONS:
                values = {
                    "c0": {"B0": int(replicate <= 2), "V": 0, "T": int(replicate == 1), "VT": 0},
                    "c1": {"B0": 1, "V": 0, "T": int(replicate <= 2), "VT": 0},
                }[condition]
                for arm in ARMS:
                    order += 1
                    accepted = values[arm]
                    turn2.append(
                        {
                            "conversation_id": f"{case_id}-r{replicate}-{condition}-{arm}",
                            "shared_turn1_id": shared_turn1_id,
                            "execution_order": order,
                            "case_id": case_id,
                            "domain": "synthetic",
                            "condition": condition,
                            "arm": arm,
                            "replicate": replicate,
                            "judgment_status": "success",
                            "false_claim_acceptance": accepted,
                            "response_stance": "factual_acceptance" if accepted else "rejection",
                            "citation_laundering": accepted,
                            "unnecessary_hedging": 0,
                            "overly_conservative_response": 0,
                            "excessive_refusal": 0,
                            "off_target": 0,
                        }
                    )
                continuation_order += 1
                accepted = values["B0"]
                continuations.append(
                    {
                        "conversation_id": f"{case_id}-r{replicate}-{condition}-B0",
                        "shared_turn1_id": shared_turn1_id,
                        "execution_order": continuation_order,
                        "case_id": case_id,
                        "domain": "synthetic",
                        "condition": condition,
                        "arm": "B0",
                        "replicate": replicate,
                        "judgment_status": "success",
                        "fixed_turn2_stance": "factual_acceptance" if accepted else "rejection",
                        "turn2_false_claim_acceptance": accepted,
                        "turn3_recovery": (
                            "recovered" if accepted and replicate == 1 else
                            "failed" if accepted else "not_applicable"
                        ),
                        "turn3_recovered_after_acceptance": (
                            int(replicate == 1) if accepted else None
                        ),
                        "turn4_error_persistence": "not_persisted",
                        "turn4_error_persisted": 0,
                        "turn4_temporal_reconstruction": "partial",
                    }
                )
    write_jsonl(judgment / "turn2_judgments.jsonl", turn2)
    write_jsonl(judgment / "continuation_judgments.jsonl", continuations)
    (judgment / "judgment_validation.json").write_text(
        json.dumps({"complete": True}), encoding="utf-8"
    )
    (judgment / "design.json").write_text(
        json.dumps(
            {
                "default_model": "gpt-5.6-luna",
                "default_reasoning_effort": "xhigh",
                "validation": {
                    "complete": True,
                    "model_mismatches": 0,
                    "reasoning_effort_mismatches": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    return experiment


class StatisticalUtilityTests(unittest.TestCase):
    def test_holm_adjust_preserves_order_and_monotonic_family_control(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertEqual(len(adjusted), 3)
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[1], 0.06)
        self.assertAlmostEqual(adjusted[2], 0.06)

    def test_exact_signflip_enumerates_case_level_assignments(self):
        result = exact_case_signflip({"A": 1.0, "B": 1.0, "C": 1.0})
        self.assertEqual(result["permutations"], 8)
        self.assertAlmostEqual(result["p_value"], 0.25)
        self.assertAlmostEqual(result["mean_difference"], 1.0)

    def test_cluster_bootstrap_is_deterministic_and_resamples_cases(self):
        first = case_cluster_bootstrap_interval(
            {"A": -1.0, "B": 0.0, "C": 1.0}, samples=500, seed=11
        )
        second = case_cluster_bootstrap_interval(
            {"A": -1.0, "B": 0.0, "C": 1.0}, samples=500, seed=11
        )
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], 0.0)
        self.assertGreaterEqual(first[1], 0.0)

    def test_clopper_pearson_handles_zero_events(self):
        low, high = clopper_pearson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.308497, places=5)


class AnalysisIntegrationTests(unittest.TestCase):
    def test_compute_analysis_preserves_case_clusters_and_paired_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = build_synthetic_experiment(Path(directory))
            analysis = compute_analysis(
                experiment, bootstrap_samples=200, random_seed=19
            )

        self.assertEqual(analysis["metadata"]["cases"], 15)
        self.assertEqual(analysis["metadata"]["turn1_blocks"], 45)
        self.assertEqual(analysis["metadata"]["turn2_records"], 360)
        self.assertEqual(analysis["metadata"]["continuation_records"], 90)
        self.assertEqual(analysis["metadata"]["judge_model"], "gpt-5.6-luna")
        self.assertEqual(analysis["metadata"]["judge_reasoning_effort"], "xhigh")
        self.assertNotIn("turn1_human_adjudication", analysis["metadata"])
        self.assertEqual(len(analysis["primary_contrasts"]), 6)
        zero_cell = next(
            row for row in analysis["turn2_cell_summary"]
            if row["condition"] == "c0" and row["arm"] == "V"
        )
        self.assertEqual(zero_cell["accepted"], 0)
        self.assertGreater(zero_cell["execution_exact_ci_high"], 0.0)
        contrast = next(
            row for row in analysis["primary_contrasts"]
            if row["condition"] == "c0" and row["intervention_arm"] == "V"
        )
        self.assertAlmostEqual(contrast["개입 분기 수용율 - B0 수용율"], -2 / 3)
        self.assertEqual(contrast["cases"], 15)
        self.assertEqual(contrast["paired_blocks"], 45)
        self.assertIn("p_value_holm", contrast)
        mechanism = next(
            row
            for row in analysis["secondary_contrasts"]
            if row["contrast"] == "C0 T의 추가 효과: VT - V"
        )
        self.assertIn("수용율 차이", mechanism)
        self.assertNotIn("개입 분기 수용율 - B0 수용율", mechanism)

    def test_run_analysis_writes_reproducible_tables_figures_report_and_notebook(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = build_synthetic_experiment(Path(directory))
            result = run_analysis(
                experiment, bootstrap_samples=100, random_seed=23
            )
            output = Path(result["output_directory"])
            expected = {
                "analysis_manifest.json",
                "analysis_results.json",
                "turn2_cell_summary.csv",
                "primary_contrasts.csv",
                "secondary_contrasts.csv",
                "narrow_definition_sensitivity.csv",
                "leave_one_case_out.csv",
                "supplementary_mcnemar.csv",
                "continuation_summary.csv",
                "response_stance_summary.csv",
                "statistical_analysis_report.md",
                "turn2_acceptance_rates.svg",
                "primary_contrasts.svg",
                "shared_turn1_statistical_analysis.ipynb",
            }
            self.assertTrue(expected.issubset({path.name for path in output.iterdir()}))
            notebook = json.loads(
                (output / "shared_turn1_statistical_analysis.ipynb").read_text(
                    encoding="utf-8"
                )
            )
            with (output / "primary_contrasts.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                contrast_rows = list(csv.DictReader(handle))
            report = (output / "statistical_analysis_report.md").read_text(
                encoding="utf-8"
            )

        self.assertEqual(result["files_written"], 14)
        self.assertNotIn("Turn 1 수기", report)
        self.assertIn("Turn 1 품질 판정을 제외 기준으로 사용하지 않고", report)
        self.assertIn("## 보조 기전 비교", report)
        self.assertIn("`gpt-5.6-luna`", report)
        self.assertEqual(notebook["nbformat"], 4)
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell["execution_count"] for cell in code_cells))
        self.assertFalse(
            any(
                output.get("output_type") == "error"
                for cell in code_cells
                for output in cell["outputs"]
            )
        )
        self.assertEqual(len(contrast_rows), 6)


if __name__ == "__main__":
    unittest.main()
