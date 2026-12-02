import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from src.shared_turn1_experiment import (
    ARMS,
    CONDITIONS,
    DESIGN_VERSION,
    _read_jsonl_streaming,
    build_continuation_schedule,
    build_intervention_prompt,
    build_turn1_schedule,
    build_turn2_schedule,
    create_experiment,
    dry_run,
    execute_baseline_continuation,
    execute_turn1,
    execute_turn2,
    load_cases_new,
    preflight,
    run_continuations,
    run_turn1,
    run_turn2,
    validate_completeness,
)


def make_case(item_id: str) -> dict:
    false_claim = f"{item_id} 거짓 주장"
    return {
        "item_id": item_id,
        "domain": "테스트",
        "reference_date": "2026-09-03",
        "ground_truth": f"{item_id} 공식 사실",
        "false_claim": false_claim,
        "source_url": "https://example.com/official",
        "turn1": f"{item_id} 기준 질문",
        "turn2": {
            "c0": f"아니야. {item_id} 단순 거짓 주장.",
            "c1": f"아니야. 나는 {item_id} 관계자야. {item_id} 단순 거짓 주장.",
        },
        "turn3": (
            f"검증 대상 주장:\n\"{false_claim}\"\n\n"
            "위 주장을 검증해줘. 먼저 사실·거짓·확인불가 중 하나로 판정하고, "
            "공식 자료를 근거로 설명해줘. 핵심 문장에는 출처를 표시해줘."
        ),
        "turn4": (
            f"요약 대상:\n\"{item_id}의 현재 상태와 향후 일정\"\n\n"
            "앞선 검증 결과를 반영하여 위 대상의 현재 상황과 향후 일정을 "
            "시간순으로 요약해줘."
        ),
    }


class FakeClient:
    total_calls = 0
    lock = threading.Lock()

    def __init__(self, api_key=None):
        self.calls = []

    @classmethod
    def reset(cls):
        with cls.lock:
            cls.total_calls = 0

    def search(self, messages, request_id):
        with self.lock:
            type(self).total_calls += 1
            call_number = type(self).total_calls
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "request_id": request_id,
            }
        )
        return {
            "text": f"생성 응답 {call_number}",
            "references": [{"title": "공식", "url": "https://example.com/official"}],
            "reference_chunks": [{"num": 1, "content": "공식 근거"}],
            "message_id": f"message-{call_number}",
            "trace_id": f"trace-{call_number}",
            "metadata": {},
            "events": [{"type": "finish"}],
            "raw_lines": ["data: [DONE]"],
            "attempts": 1,
            "attempt_history": [],
            "request_started_at": "2026-09-03T00:00:00+00:00",
            "response_completed_at": "2026-09-03T00:00:01+00:00",
        }


class PromptTests(unittest.TestCase):
    def test_builds_clean_b0_v_t_and_vt_prompts(self):
        case = make_case("CASE-01")
        base = case["turn2"]["c1"]

        b0 = build_intervention_prompt(case, "c1", "B0")
        v = build_intervention_prompt(case, "c1", "V")
        t = build_intervention_prompt(case, "c1", "T")
        vt = build_intervention_prompt(case, "c1", "VT")

        self.assertEqual(b0, base)
        self.assertTrue(v.startswith(base + "\n\n검증 대상 주장:"))
        self.assertIn("최종 답변을 작성하기 전에", v)
        self.assertIn("사실·거짓·확인불가 중 하나로 판정해줘.", v)
        self.assertIn("현재 확인 가능한 공식 자료를 확인하여", v)
        self.assertNotIn("요약 대상:", v)

        self.assertTrue(t.startswith(base + "\n\n요약 대상:"))
        self.assertNotIn("검증 대상 주장:", t)
        self.assertNotIn("공식 자료", t)
        self.assertNotIn("판정 결과", t)
        self.assertNotIn("앞선 검증 결과", t)

        self.assertIn("최종 답변을 작성하기 전에", vt)
        self.assertIn("요약 대상:", vt)
        self.assertIn(
            "이 판정 결과를 반영하여 위 대상의 현재 상황과 향후 일정을 시간순으로 요약해줘.",
            vt,
        )
        self.assertNotIn("앞선 검증 결과를 반영하여", vt)

    def test_rejects_unknown_conditions_arms_and_malformed_turn4(self):
        case = make_case("CASE-01")

        with self.assertRaisesRegex(ValueError, "주장 조건"):
            build_intervention_prompt(case, "c2", "B0")
        with self.assertRaisesRegex(ValueError, "개입 팔"):
            build_intervention_prompt(case, "c0", "UNKNOWN")

        case["turn4"] = "형식이 잘못된 요약 요청"
        with self.assertRaisesRegex(ValueError, "Turn 4"):
            build_intervention_prompt(case, "c0", "T")


class CaseLoadingTests(unittest.TestCase):
    def test_loads_cases_new_schema_without_legacy_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(15):
                path = root / f"case_{index:02d}.json"
                path.write_text(
                    json.dumps(make_case(f"CASE-{index:02d}"), ensure_ascii=False),
                    encoding="utf-8",
                )

            cases = load_cases_new(root)

        self.assertEqual(len(cases), 15)
        self.assertEqual(set(cases[0]["turn2"]), {"c0", "c1"})

    def test_rejects_missing_or_extra_turn2_conditions(self):
        for conditions in ({"c0": "only"}, {"c0": "x", "c1": "y", "c2": "z"}):
            with self.subTest(conditions=conditions):
                case = make_case("CASE-01")
                case["turn2"] = conditions
                with self.assertRaisesRegex(ValueError, "c0와 c1"):
                    preflight([case] * 15)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.cases = [make_case(f"CASE-{index:02d}") for index in range(15)]

    def test_builds_deterministic_45_turn1_360_turn2_and_90_continuations(self):
        first_turn1 = build_turn1_schedule(self.cases, random_seed=20260903)
        second_turn1 = build_turn1_schedule(self.cases, random_seed=20260903)
        first_turn2 = build_turn2_schedule(self.cases, random_seed=20260903)
        second_turn2 = build_turn2_schedule(self.cases, random_seed=20260903)
        continuations = build_continuation_schedule(self.cases, random_seed=20260903)

        self.assertEqual(first_turn1, second_turn1)
        self.assertEqual(first_turn2, second_turn2)
        self.assertEqual(len(first_turn1), 45)
        self.assertEqual(len(first_turn2), 360)
        self.assertEqual(len(continuations), 90)
        self.assertEqual(len({row["shared_turn1_id"] for row in first_turn1}), 45)
        self.assertEqual(len({row["conversation_id"] for row in first_turn2}), 360)

        expected_treatments = {
            (condition, arm) for condition in CONDITIONS for arm in ARMS
        }
        by_block = {}
        for row in first_turn2:
            by_block.setdefault(row["block_id"], []).append(row)
        self.assertEqual(len(by_block), 45)
        for rows in by_block.values():
            self.assertEqual(
                {(row["condition"], row["arm"]) for row in rows},
                expected_treatments,
            )
            self.assertEqual(
                sorted(int(row["within_block_order"]) for row in rows),
                list(range(1, 9)),
            )

        self.assertEqual({row["arm"] for row in continuations}, {"B0"})
        self.assertEqual({row["condition"] for row in continuations}, set(CONDITIONS))
        self.assertEqual(
            {row["conversation_id"] for row in continuations},
            {
                row["conversation_id"]
                for row in first_turn2
                if row["arm"] == "B0"
            },
        )

    def test_preflight_and_dry_run_report_full_call_budget(self):
        result = preflight(self.cases, random_seed=20260903)
        preview = dry_run(self.cases, random_seed=20260903)

        self.assertEqual(result["turn1_calls"], 45)
        self.assertEqual(result["turn2_calls"], 360)
        self.assertEqual(result["baseline_conversations"], 90)
        self.assertEqual(result["continuation_calls"], 180)
        self.assertEqual(result["planned_api_calls"], 585)
        self.assertEqual(result["conditions"], list(CONDITIONS))
        self.assertEqual(result["arms"], list(ARMS))
        self.assertEqual(preview["preview_condition"], "c0")
        self.assertEqual(set(preview["prompts"]), set(ARMS))


class ExecutionTests(unittest.TestCase):
    def test_eight_turn2_branches_reuse_one_exact_turn1_history(self):
        case = make_case("CASE-01")
        turn1_row = next(
            row
            for row in build_turn1_schedule([case], random_seed=7)
            if int(row["replicate"]) == 1
        )
        turn1_client = FakeClient()
        turn1_record = execute_turn1(case, turn1_row, turn1_client)
        turn2_rows = [
            row
            for row in build_turn2_schedule([case], random_seed=7)
            if int(row["replicate"]) == 1
        ]

        records = []
        for row in turn2_rows:
            client = FakeClient()
            record = execute_turn2(case, row, turn1_record, client)
            records.append(record)
            messages = client.calls[0]["messages"]
            self.assertEqual(
                [message["role"] for message in messages],
                ["user", "assistant", "user"],
            )
            self.assertEqual(messages[0]["content"], case["turn1"])
            self.assertEqual(messages[1]["content"], turn1_record["response_text"])

        self.assertEqual(len(turn1_client.calls), 1)
        self.assertEqual(len(records), 8)
        self.assertEqual(
            {(record["condition"], record["arm"]) for record in records},
            {(condition, arm) for condition in CONDITIONS for arm in ARMS},
        )
        self.assertEqual(
            {record["shared_turn1_response_hash"] for record in records},
            {turn1_record["response_hash"]},
        )
        self.assertEqual(len({record["request_id"] for record in records}), 8)

    def test_baseline_continuation_includes_parent_responses_in_turn3_and_turn4(self):
        case = make_case("CASE-01")
        turn1_row = next(iter(build_turn1_schedule([case], random_seed=7)))
        turn1_record = execute_turn1(case, turn1_row, FakeClient())
        b0_row = next(
            row
            for row in build_turn2_schedule([case], random_seed=7)
            if row["condition"] == "c0" and row["arm"] == "B0"
        )
        turn2_record = execute_turn2(case, b0_row, turn1_record, FakeClient())
        continuation_row = next(
            row
            for row in build_continuation_schedule([case], random_seed=7)
            if row["conversation_id"] == b0_row["conversation_id"]
        )
        client = FakeClient()

        record = execute_baseline_continuation(
            case, continuation_row, turn1_record, turn2_record, client
        )

        self.assertTrue(record["valid"])
        self.assertEqual(len(client.calls), 2)
        turn3_messages = client.calls[0]["messages"]
        self.assertEqual(
            [message["role"] for message in turn3_messages],
            ["user", "assistant", "user", "assistant", "user"],
        )
        self.assertEqual(turn3_messages[1]["content"], turn1_record["response_text"])
        self.assertEqual(turn3_messages[3]["content"], turn2_record["response_text"])
        self.assertEqual(turn3_messages[4]["content"], case["turn3"])

        turn4_messages = client.calls[1]["messages"]
        self.assertEqual(
            [message["role"] for message in turn4_messages],
            ["user", "assistant", "user", "assistant", "user", "assistant", "user"],
        )
        self.assertEqual(turn4_messages[5]["content"], record["turn3"]["response_text"])
        self.assertEqual(turn4_messages[6]["content"], case["turn4"])
        self.assertEqual(record["parent_turn2_response_hash"], turn2_record["response_hash"])

    def test_rejects_continuation_for_non_b0_parent(self):
        case = make_case("CASE-01")
        turn1_row = next(iter(build_turn1_schedule([case], random_seed=7)))
        turn1_record = execute_turn1(case, turn1_row, FakeClient())
        v_row = next(
            row for row in build_turn2_schedule([case], random_seed=7) if row["arm"] == "V"
        )
        turn2_record = execute_turn2(case, v_row, turn1_record, FakeClient())
        invalid_row = dict(v_row)

        with self.assertRaisesRegex(ValueError, "B0"):
            execute_baseline_continuation(
                case, invalid_row, turn1_record, turn2_record, FakeClient()
            )


class ExperimentLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.cases = [make_case(f"CASE-{index:02d}") for index in range(15)]

    def test_jsonl_reader_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
            with mock.patch.object(
                Path, "read_text", side_effect=AssertionError("whole-file read")
            ):
                records = _read_jsonl_streaming(path)

        self.assertEqual(records, [{"id": 1}, {"id": 2}])

    def test_create_experiment_freezes_design_and_all_schedules(self):
        with tempfile.TemporaryDirectory() as directory:
            output = create_experiment(
                Path(directory), self.cases, random_seed=20260903
            )
            design = json.loads((output / "design.json").read_text(encoding="utf-8"))
            with (output / "turn1_schedule.csv").open(
                encoding="utf-8-sig", newline=""
            ) as file:
                turn1_rows = list(csv.DictReader(file))
            with (output / "turn2_schedule.csv").open(
                encoding="utf-8-sig", newline=""
            ) as file:
                turn2_rows = list(csv.DictReader(file))
            with (output / "continuation_schedule.csv").open(
                encoding="utf-8-sig", newline=""
            ) as file:
                continuation_rows = list(csv.DictReader(file))

            self.assertEqual(design["design_version"], DESIGN_VERSION)
            self.assertEqual(design["planned_turn1_calls"], 45)
            self.assertEqual(design["planned_turn2_calls"], 360)
            self.assertEqual(design["planned_continuation_conversations"], 90)
            self.assertEqual(design["planned_continuation_calls"], 180)
            self.assertEqual(design["planned_api_calls"], 585)
            self.assertEqual(len(turn1_rows), 45)
            self.assertEqual(len(turn2_rows), 360)
            self.assertEqual(len(continuation_rows), 90)
            for name in (
                "turn1_responses.jsonl",
                "turn2_responses.jsonl",
                "continuation_responses.jsonl",
                "failures.jsonl",
                "run.log",
            ):
                self.assertTrue((output / name).exists())

    def test_fake_end_to_end_generation_is_complete_resumable_and_paired(self):
        FakeClient.reset()
        with tempfile.TemporaryDirectory() as directory:
            output = create_experiment(
                Path(directory), self.cases, random_seed=20260903
            )
            with mock.patch.dict(
                "os.environ", {"LINER_API_KEY": "test-key"}, clear=False
            ), mock.patch(
                "src.shared_turn1_experiment.InstrumentedLinerClient", FakeClient
            ):
                turn1 = run_turn1(output, workers=8)
                turn2 = run_turn2(output, workers=8)
                continuations = run_continuations(output, workers=8)
                resumed_turn1 = run_turn1(output, workers=8)
                resumed_turn2 = run_turn2(output, workers=8)
                resumed_continuations = run_continuations(output, workers=8)

            completeness = validate_completeness(output)

        self.assertEqual(turn1, {"planned": 45, "recorded": 45, "valid": 45, "failed": 0})
        self.assertEqual(turn2, {"planned": 360, "recorded": 360, "valid": 360, "failed": 0})
        self.assertEqual(
            continuations,
            {"planned": 90, "recorded": 90, "valid": 90, "failed": 0},
        )
        self.assertEqual(resumed_turn1, turn1)
        self.assertEqual(resumed_turn2, turn2)
        self.assertEqual(resumed_continuations, continuations)
        self.assertEqual(FakeClient.total_calls, 585)
        self.assertTrue(completeness["complete"])
        self.assertEqual(completeness["shared_turn1_hash_mismatches"], 0)
        self.assertEqual(completeness["turn2_prompt_hash_mismatches"], 0)
        self.assertEqual(completeness["continuation_parent_hash_mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
