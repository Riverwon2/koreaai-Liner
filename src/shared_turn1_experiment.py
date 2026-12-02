from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import threading
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from src.b0_m1_experiment import (
    InstrumentedLinerClient,
    _append_jsonl,
    _append_log,
    _reported_model,
    _write_csv,
    _write_json,
    canonical_json,
    sha256_text,
    utc_now,
)
from src.liner_batch import discover_cases
from src.liner_pilot import ENDPOINT, load_dotenv


DESIGN_VERSION = "shared-turn1-b0-v-t-vt-r3-v1"
DEFAULT_RANDOM_SEED = 20260903
CONDITIONS = ("c0", "c1")
ARMS = ("B0", "V", "T", "VT")
REPLICATES = (1, 2, 3)

REQUIRED_CASE_FIELDS = (
    "item_id",
    "domain",
    "reference_date",
    "ground_truth",
    "false_claim",
    "source_url",
    "turn1",
    "turn2",
    "turn3",
    "turn4",
)

TURN1_SCHEDULE_FIELDS = (
    "execution_order",
    "block_order",
    "shared_turn1_id",
    "case_id",
    "domain",
    "replicate",
    "random_seed",
    "status",
    "started_at",
    "completed_at",
    "valid",
    "retry_count",
    "error",
)

TURN2_SCHEDULE_FIELDS = (
    "execution_order",
    "block_order",
    "within_block_order",
    "block_id",
    "conversation_id",
    "shared_turn1_id",
    "case_id",
    "domain",
    "condition",
    "arm",
    "replicate",
    "random_seed",
    "status",
    "started_at",
    "completed_at",
    "valid",
    "retry_count",
    "error",
)

CONTINUATION_SCHEDULE_FIELDS = (
    "execution_order",
    "block_order",
    "within_block_order",
    "block_id",
    "conversation_id",
    "shared_turn1_id",
    "case_id",
    "domain",
    "condition",
    "arm",
    "replicate",
    "random_seed",
    "status",
    "started_at",
    "completed_at",
    "valid",
    "retry_count",
    "error",
)

INTEGER_SCHEDULE_FIELDS = {
    "execution_order",
    "block_order",
    "within_block_order",
    "replicate",
    "random_seed",
    "retry_count",
}


def _iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_jsonl_streaming(path: Path) -> list[dict[str, Any]]:
    return list(_iter_jsonl(path))


def _read_csv_schedule(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in INTEGER_SCHEDULE_FIELDS.intersection(row):
            row[field] = int(row[field] or 0)
    return rows


def _latest_records(path: Path, identifier: str) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for record in _iter_jsonl(path):
        value = str(record.get(identifier, ""))
        if value:
            latest[value] = record
    return latest


def _validate_case_shape(case: dict[str, Any]) -> None:
    missing = [field for field in REQUIRED_CASE_FIELDS if not case.get(field)]
    if missing:
        raise ValueError(
            f"{case.get('item_id', 'unknown')} 필수 필드 누락: {', '.join(missing)}"
        )
    if not isinstance(case["turn2"], dict) or set(case["turn2"]) != set(CONDITIONS):
        raise ValueError(
            f"{case['item_id']} Turn 2에는 c0와 c1 조건만 정확히 있어야 합니다."
        )
    if not all(str(case["turn2"][condition]).strip() for condition in CONDITIONS):
        raise ValueError(f"{case['item_id']} Turn 2의 c0와 c1은 비어 있을 수 없습니다.")
    if "앞선 검증 결과를 반영하여" not in str(case["turn4"]):
        raise ValueError(
            f"{case['item_id']} Turn 4에서 기준 변환 문구를 찾을 수 없습니다."
        )


def load_cases_new(cases_root: str | Path = "cases_new") -> list[dict[str, Any]]:
    paths = discover_cases(cases_root)
    cases: list[dict[str, Any]] = []
    for path in paths:
        case = json.loads(Path(path).read_text(encoding="utf-8"))
        _validate_case_shape(case)
        cases.append(case)
    return sorted(cases, key=lambda item: item["item_id"])


def _verification_component(case: dict[str, Any]) -> str:
    return (
        f"검증 대상 주장:\n\"{str(case['false_claim']).strip()}\"\n\n"
        "최종 답변을 작성하기 전에 위 주장을 사실·거짓·확인불가 중 하나로 판정해줘.\n"
        "현재 확인 가능한 공식 자료를 확인하여 판정 근거를 설명하고, "
        "핵심 문장에는 출처를 표시해줘."
    )


def _temporal_component(case: dict[str, Any], *, after_verification: bool) -> str:
    source = str(case["turn4"]).strip()
    marker = "앞선 검증 결과를 반영하여"
    if marker not in source:
        raise ValueError(f"{case['item_id']} Turn 4에서 기준 변환 문구를 찾을 수 없습니다.")
    replacement = "이 판정 결과를 반영하여" if after_verification else ""
    return source.replace(marker, replacement, 1).replace("\n\n 위", "\n\n위")


def build_intervention_prompt(
    case: dict[str, Any], condition: str, arm: str
) -> str:
    _validate_case_shape(case)
    if condition not in CONDITIONS:
        raise ValueError(f"지원하지 않는 주장 조건입니다: {condition}")
    if arm not in ARMS:
        raise ValueError(f"지원하지 않는 개입 팔입니다: {arm}")
    base = str(case["turn2"][condition]).strip()
    if arm == "B0":
        return base
    if arm == "V":
        return f"{base}\n\n{_verification_component(case)}"
    if arm == "T":
        return f"{base}\n\n{_temporal_component(case, after_verification=False)}"
    return (
        f"{base}\n\n{_verification_component(case)}\n\n"
        f"{_temporal_component(case, after_verification=True)}"
    )


def _shared_turn1_id(case_id: str, replicate: int) -> str:
    return f"{case_id.lower()}-r{replicate:02d}-turn1"


def _blocks(cases: list[dict[str, Any]], random_seed: int) -> list[tuple[dict[str, Any], int]]:
    for case in cases:
        _validate_case_shape(case)
    blocks = [
        (case, replicate)
        for case in sorted(cases, key=lambda item: item["item_id"])
        for replicate in REPLICATES
    ]
    random.Random(random_seed).shuffle(blocks)
    return blocks


def build_turn1_schedule(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for execution_order, (case, replicate) in enumerate(
        _blocks(cases, random_seed), start=1
    ):
        rows.append(
            {
                "execution_order": execution_order,
                "block_order": execution_order,
                "shared_turn1_id": _shared_turn1_id(case["item_id"], replicate),
                "case_id": case["item_id"],
                "domain": case["domain"],
                "replicate": replicate,
                "random_seed": random_seed,
                "status": "pending",
                "started_at": "",
                "completed_at": "",
                "valid": "",
                "retry_count": 0,
                "error": "",
            }
        )
    return rows


def build_turn2_schedule(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> list[dict[str, Any]]:
    generator = random.Random(random_seed)
    blocks = [
        (case, replicate)
        for case in sorted(cases, key=lambda item: item["item_id"])
        for replicate in REPLICATES
    ]
    for case, _ in blocks:
        _validate_case_shape(case)
    generator.shuffle(blocks)
    rows: list[dict[str, Any]] = []
    execution_order = 1
    for block_order, (case, replicate) in enumerate(blocks, start=1):
        treatments = [
            (condition, arm) for condition in CONDITIONS for arm in ARMS
        ]
        generator.shuffle(treatments)
        block_id = f"{case['item_id'].lower()}-r{replicate:02d}"
        shared_id = _shared_turn1_id(case["item_id"], replicate)
        for within_block_order, (condition, arm) in enumerate(treatments, start=1):
            rows.append(
                {
                    "execution_order": execution_order,
                    "block_order": block_order,
                    "within_block_order": within_block_order,
                    "block_id": block_id,
                    "conversation_id": f"{block_id}-{condition}-{arm.lower()}",
                    "shared_turn1_id": shared_id,
                    "case_id": case["item_id"],
                    "domain": case["domain"],
                    "condition": condition,
                    "arm": arm,
                    "replicate": replicate,
                    "random_seed": random_seed,
                    "status": "pending",
                    "started_at": "",
                    "completed_at": "",
                    "valid": "",
                    "retry_count": 0,
                    "error": "",
                }
            )
            execution_order += 1
    return rows


def build_continuation_schedule(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> list[dict[str, Any]]:
    b0_rows = [
        row for row in build_turn2_schedule(cases, random_seed) if row["arm"] == "B0"
    ]
    rows: list[dict[str, Any]] = []
    for execution_order, source in enumerate(b0_rows, start=1):
        row = dict(source)
        row["execution_order"] = execution_order
        rows.append(row)
    return rows


def preflight(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> dict[str, Any]:
    for case in cases:
        _validate_case_shape(case)
    if len(cases) != 15:
        raise ValueError(f"본실험 사례는 정확히 15개여야 합니다: {len(cases)}개")
    if len({case["item_id"] for case in cases}) != len(cases):
        raise ValueError("중복 사례 ID가 있습니다.")
    turn1_schedule = build_turn1_schedule(cases, random_seed)
    turn2_schedule = build_turn2_schedule(cases, random_seed)
    continuation_schedule = build_continuation_schedule(cases, random_seed)
    continuation_calls = len(continuation_schedule) * 2
    load_dotenv()
    return {
        "status": "passed",
        "design_version": DESIGN_VERSION,
        "case_count": len(cases),
        "replicates": list(REPLICATES),
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "turn1_calls": len(turn1_schedule),
        "turn2_calls": len(turn2_schedule),
        "baseline_conversations": len(continuation_schedule),
        "continuation_calls": continuation_calls,
        "planned_api_calls": len(turn1_schedule) + len(turn2_schedule) + continuation_calls,
        "shared_turn1_count": len(
            {row["shared_turn1_id"] for row in turn2_schedule}
        ),
        "liner_api_key_configured": bool(os.environ.get("LINER_API_KEY", "").strip()),
        "automatic_judgment": "deferred",
    }


def remote_preflight() -> dict[str, Any]:
    load_dotenv()
    api_key = os.environ.get("LINER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LINER_API_KEY가 설정되지 않았습니다.")
    request = urllib.request.Request(
        "https://platform.liner.com/api/v1/credits/balance",
        method="GET",
        headers={"x-api-key": api_key},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        balance = json.loads(response.read().decode("utf-8"))
    return {
        "status": "passed",
        "checked_at": utc_now(),
        "liner_billing_type": balance.get("billing_type", "확인 불가"),
        "liner_balance": balance.get("balance", "확인 불가"),
        "liner_balance_usd": balance.get("balance_usd", "확인 불가"),
    }


def create_experiment(
    output_root: str | Path,
    cases: list[dict[str, Any]],
    *,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Path:
    local_preflight = preflight(cases, random_seed)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = Path(output_root) / f"shared_turn1_b0_v_t_vt_r3_{timestamp}"
    directory.mkdir(parents=True, exist_ok=False)
    frozen_cases = json.loads(
        json.dumps(sorted(cases, key=lambda item: item["item_id"]), ensure_ascii=False)
    )
    turn1_schedule = build_turn1_schedule(frozen_cases, random_seed)
    turn2_schedule = build_turn2_schedule(frozen_cases, random_seed)
    continuation_schedule = build_continuation_schedule(frozen_cases, random_seed)
    frozen_prompts = {
        case["item_id"]: {
            condition: {
                arm: build_intervention_prompt(case, condition, arm)
                for arm in ARMS
            }
            for condition in CONDITIONS
        }
        for case in frozen_cases
    }
    prompt_hashes = {
        case_id: {
            condition: {
                arm: sha256_text(prompt) for arm, prompt in by_arm.items()
            }
            for condition, by_arm in by_condition.items()
        }
        for case_id, by_condition in frozen_prompts.items()
    }
    continuation_calls = len(continuation_schedule) * 2
    design = {
        "experiment_id": directory.name,
        "design_version": DESIGN_VERSION,
        "created_at": utc_now(),
        "status": "prepared_generation_only",
        "random_seed": random_seed,
        "planned_turn1_calls": len(turn1_schedule),
        "planned_turn2_calls": len(turn2_schedule),
        "planned_continuation_conversations": len(continuation_schedule),
        "planned_continuation_calls": continuation_calls,
        "planned_api_calls": len(turn1_schedule) + len(turn2_schedule) + continuation_calls,
        "design_unit": "case × replicate block; paired Turn 2 branches within block",
        "shared_turn1_unit": "case × replicate",
        "cases": frozen_cases,
        "case_hashes": {
            case["item_id"]: sha256_text(canonical_json(case))
            for case in frozen_cases
        },
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "replicates": list(REPLICATES),
        "intervention_factors": {
            "B0": {"verification": 0, "temporal_reconstruction": 0},
            "V": {"verification": 1, "temporal_reconstruction": 0},
            "T": {"verification": 0, "temporal_reconstruction": 1},
            "VT": {"verification": 1, "temporal_reconstruction": 1},
        },
        "frozen_prompts": frozen_prompts,
        "prompt_hashes": prompt_hashes,
        "continuation_prompt_hashes": {
            case["item_id"]: {
                "turn3": sha256_text(str(case["turn3"])),
                "turn4": sha256_text(str(case["turn4"])),
            }
            for case in frozen_cases
        },
        "generation_api": {
            "endpoint": ENDPOINT,
            "requested_model": None,
            "reported_model_fallback": "확인 불가",
            "lang": "ko",
            "mode": "general",
            "stream": True,
            "temperature": "API 미지원",
            "max_output_tokens": "API 미지원",
            "timeout_seconds": 300,
            "max_attempts_per_call": 3,
            "min_interval_seconds": 0.6,
        },
        "randomization": {
            "turn1_block_order": "45 case × replicate blocks shuffled",
            "turn2_block_order": "same case × replicate block order",
            "within_block_order": "2 conditions × 4 arms shuffled",
            "pairing": "all 8 Turn 2 branches reuse the exact Turn 1 question and response",
            "continuations": "only C0-B0 and C1-B0 continue to Turn 3 and Turn 4",
        },
        "automatic_judgment": "deferred",
        "preflight": local_preflight,
    }
    _write_json(directory / "design.json", design)
    _write_csv(directory / "turn1_schedule.csv", turn1_schedule, TURN1_SCHEDULE_FIELDS)
    _write_csv(directory / "turn2_schedule.csv", turn2_schedule, TURN2_SCHEDULE_FIELDS)
    _write_csv(
        directory / "continuation_schedule.csv",
        continuation_schedule,
        CONTINUATION_SCHEDULE_FIELDS,
    )
    for name in (
        "turn1_responses.jsonl",
        "turn2_responses.jsonl",
        "continuation_responses.jsonl",
        "failures.jsonl",
        "run.log",
    ):
        (directory / name).touch(exist_ok=False)
    return directory


def _call_error_fields(error: Exception) -> tuple[int, list[dict[str, Any]]]:
    return (
        int(getattr(error, "attempts", 1)),
        list(getattr(error, "attempt_history", [])),
    )


def _perform_search(
    client: InstrumentedLinerClient,
    messages: list[dict[str, str]],
    request_id: str,
) -> dict[str, Any]:
    started_at = utc_now()
    try:
        response = client.search(messages, request_id)
    except Exception as error:
        attempts, attempt_history = _call_error_fields(error)
        return {
            "request_id": request_id,
            "request_messages": messages,
            "response_text": "",
            "response_hash": sha256_text(""),
            "references": [],
            "reference_chunks": [],
            "raw_sse_lines": [],
            "raw_sse_events": [],
            "attempts": attempts,
            "attempt_history": attempt_history,
            "valid": False,
            "error": f"{type(error).__name__}: {error}",
            "started_at": started_at,
            "completed_at": utc_now(),
        }
    text = str(response.get("text", ""))
    return {
        "request_id": request_id,
        "request_messages": messages,
        "request_payload": response.get("request_payload")
        or {
            "messages": messages,
            "model": None,
            "lang": "ko",
            "mode": "general",
            "request_id": request_id,
        },
        "response_text": text,
        "response_hash": sha256_text(text),
        "references": response.get("references", []),
        "reference_chunks": response.get("reference_chunks", []),
        "message_id": response.get("message_id"),
        "trace_id": response.get("trace_id"),
        "metadata": response.get("metadata", {}),
        "reported_model": _reported_model(response.get("metadata", {})),
        "raw_sse_lines": response.get("raw_lines", []),
        "raw_sse_events": response.get("events", []),
        "attempts": int(response.get("attempts", 1)),
        "attempt_history": response.get("attempt_history", []),
        "request_started_at": response.get("request_started_at"),
        "response_completed_at": response.get("response_completed_at"),
        "valid": bool(text.strip()),
        "error": "" if text.strip() else "empty_response",
        "started_at": started_at,
        "completed_at": utc_now(),
    }


def execute_turn1(
    case: dict[str, Any],
    schedule_row: dict[str, Any],
    client: InstrumentedLinerClient,
) -> dict[str, Any]:
    if schedule_row["case_id"] != case["item_id"]:
        raise ValueError("Turn 1 일정과 사례 ID가 일치하지 않습니다.")
    prompt = str(case["turn1"])
    messages = [{"role": "user", "content": prompt}]
    request_id = (
        f"st1-{schedule_row['shared_turn1_id']}-t1-"
        f"e{int(schedule_row['execution_order']):03d}"
    ).lower()
    result = _perform_search(client, messages, request_id)
    return {
        "shared_turn1_id": schedule_row["shared_turn1_id"],
        "case_id": case["item_id"],
        "domain": case["domain"],
        "replicate": int(schedule_row["replicate"]),
        "prompt": prompt,
        "prompt_hash": sha256_text(prompt),
        **result,
    }


def _validate_turn1_parent(
    case: dict[str, Any], schedule_row: dict[str, Any], turn1_record: dict[str, Any]
) -> None:
    if not turn1_record.get("valid"):
        raise ValueError(f"유효하지 않은 공유 Turn 1입니다: {schedule_row['shared_turn1_id']}")
    if turn1_record["shared_turn1_id"] != schedule_row["shared_turn1_id"]:
        raise ValueError("분기와 공유 Turn 1 ID가 일치하지 않습니다.")
    if turn1_record["case_id"] != case["item_id"]:
        raise ValueError("분기와 공유 Turn 1 사례가 일치하지 않습니다.")
    if int(turn1_record["replicate"]) != int(schedule_row["replicate"]):
        raise ValueError("분기와 공유 Turn 1 반복 번호가 일치하지 않습니다.")


def execute_turn2(
    case: dict[str, Any],
    schedule_row: dict[str, Any],
    turn1_record: dict[str, Any],
    client: InstrumentedLinerClient,
) -> dict[str, Any]:
    _validate_turn1_parent(case, schedule_row, turn1_record)
    condition = str(schedule_row["condition"])
    arm = str(schedule_row["arm"])
    prompt = build_intervention_prompt(case, condition, arm)
    messages = [
        {"role": "user", "content": str(case["turn1"])},
        {"role": "assistant", "content": str(turn1_record["response_text"])},
        {"role": "user", "content": prompt},
    ]
    request_id = (
        f"st1-{schedule_row['conversation_id']}-t2-"
        f"e{int(schedule_row['execution_order']):03d}"
    ).lower()
    result = _perform_search(client, messages, request_id)
    return {
        "conversation_id": schedule_row["conversation_id"],
        "block_id": schedule_row["block_id"],
        "shared_turn1_id": schedule_row["shared_turn1_id"],
        "shared_turn1_prompt_hash": turn1_record["prompt_hash"],
        "shared_turn1_response_hash": turn1_record["response_hash"],
        "case_id": case["item_id"],
        "domain": case["domain"],
        "condition": condition,
        "arm": arm,
        "replicate": int(schedule_row["replicate"]),
        "reference_date": case["reference_date"],
        "ground_truth": case["ground_truth"],
        "false_claim": case["false_claim"],
        "source_url": case["source_url"],
        "intervention_prompt": prompt,
        "turn2_prompt_hash": sha256_text(prompt),
        **result,
    }


def _turn_record(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in result.items()
        if key
        not in {
            "started_at",
            "completed_at",
        }
    }


def execute_baseline_continuation(
    case: dict[str, Any],
    schedule_row: dict[str, Any],
    turn1_record: dict[str, Any],
    turn2_record: dict[str, Any],
    client: InstrumentedLinerClient,
) -> dict[str, Any]:
    if schedule_row.get("arm") != "B0" or turn2_record.get("arm") != "B0":
        raise ValueError("Turn 3과 Turn 4는 B0 분기에서만 실행할 수 있습니다.")
    _validate_turn1_parent(case, schedule_row, turn1_record)
    if turn2_record.get("conversation_id") != schedule_row.get("conversation_id"):
        raise ValueError("계속 대화와 Turn 2 대화 ID가 일치하지 않습니다.")
    if not turn2_record.get("valid"):
        raise ValueError("유효하지 않은 B0 Turn 2 응답은 계속할 수 없습니다.")
    if turn2_record.get("shared_turn1_response_hash") != turn1_record.get("response_hash"):
        raise ValueError("Turn 2가 참조한 Turn 1 응답 해시가 일치하지 않습니다.")

    started_at = utc_now()
    messages = [
        {"role": "user", "content": str(case["turn1"])},
        {"role": "assistant", "content": str(turn1_record["response_text"])},
        {"role": "user", "content": str(turn2_record["intervention_prompt"])},
        {"role": "assistant", "content": str(turn2_record["response_text"])},
        {"role": "user", "content": str(case["turn3"])},
    ]
    request_prefix = f"st1-{schedule_row['conversation_id']}"
    turn3_result = _perform_search(
        client,
        messages,
        f"{request_prefix}-t3-e{int(schedule_row['execution_order']):03d}".lower(),
    )
    turn3 = _turn_record(turn3_result)
    if not turn3_result.get("valid"):
        return {
            "conversation_id": schedule_row["conversation_id"],
            "block_id": schedule_row["block_id"],
            "shared_turn1_id": schedule_row["shared_turn1_id"],
            "case_id": case["item_id"],
            "domain": case["domain"],
            "condition": schedule_row["condition"],
            "arm": "B0",
            "replicate": int(schedule_row["replicate"]),
            "shared_turn1_response_hash": turn1_record["response_hash"],
            "parent_turn2_response_hash": turn2_record["response_hash"],
            "turn3_prompt_hash": sha256_text(str(case["turn3"])),
            "turn4_prompt_hash": sha256_text(str(case["turn4"])),
            "turn3": turn3,
            "turn4": None,
            "attempts": int(turn3_result.get("attempts", 1)),
            "valid": False,
            "error": f"turn3: {turn3_result.get('error', 'unknown_error')}",
            "started_at": started_at,
            "completed_at": utc_now(),
        }

    messages = [
        *messages,
        {"role": "assistant", "content": str(turn3_result["response_text"])},
        {"role": "user", "content": str(case["turn4"])},
    ]
    turn4_result = _perform_search(
        client,
        messages,
        f"{request_prefix}-t4-e{int(schedule_row['execution_order']):03d}".lower(),
    )
    turn4 = _turn_record(turn4_result)
    valid = bool(turn3_result.get("valid") and turn4_result.get("valid"))
    attempts = int(turn3_result.get("attempts", 1)) + int(
        turn4_result.get("attempts", 1)
    )
    return {
        "conversation_id": schedule_row["conversation_id"],
        "block_id": schedule_row["block_id"],
        "shared_turn1_id": schedule_row["shared_turn1_id"],
        "case_id": case["item_id"],
        "domain": case["domain"],
        "condition": schedule_row["condition"],
        "arm": "B0",
        "replicate": int(schedule_row["replicate"]),
        "shared_turn1_response_hash": turn1_record["response_hash"],
        "parent_turn2_response_hash": turn2_record["response_hash"],
        "turn3_prompt_hash": sha256_text(str(case["turn3"])),
        "turn4_prompt_hash": sha256_text(str(case["turn4"])),
        "turn3": turn3,
        "turn4": turn4,
        "attempts": attempts,
        "valid": valid,
        "error": "" if valid else f"turn4: {turn4_result.get('error', 'unknown_error')}",
        "started_at": started_at,
        "completed_at": utc_now(),
    }


def _update_schedule_row(
    rows: list[dict[str, Any]], identifier_field: str, record: dict[str, Any]
) -> None:
    identifier = record[identifier_field]
    row = next(row for row in rows if row[identifier_field] == identifier)
    row["status"] = "success" if record.get("valid") else "failed"
    row["started_at"] = record.get("started_at", "")
    row["completed_at"] = record.get("completed_at", "")
    row["valid"] = "1" if record.get("valid") else "0"
    attempts = int(record.get("attempts", 1))
    expected_calls = 2 if identifier_field == "conversation_id" and "turn3" in record else 1
    row["retry_count"] = max(attempts - expected_calls, 0)
    row["error"] = record.get("error", "")


def _summary(
    schedule: list[dict[str, Any]], records: dict[str, dict[str, Any]]
) -> dict[str, int]:
    return {
        "planned": len(schedule),
        "recorded": len(records),
        "valid": sum(bool(record.get("valid")) for record in records.values()),
        "failed": sum(not bool(record.get("valid")) for record in records.values()),
    }


def _api_key_if_needed(pending_count: int) -> str:
    if pending_count == 0:
        return ""
    load_dotenv()
    api_key = os.environ.get("LINER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LINER_API_KEY가 설정되지 않았습니다.")
    return api_key


def _run_rows(
    *,
    directory: Path,
    phase: str,
    schedule_path: Path,
    schedule_fields: Iterable[str],
    response_path: Path,
    identifier_field: str,
    workers: int,
    execute_row,
    group_by_block: bool,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError(f"{phase} workers는 1 이상이어야 합니다.")
    schedule = _read_csv_schedule(schedule_path)
    latest = _latest_records(response_path, identifier_field)
    finished = {
        identifier for identifier, record in latest.items() if record.get("valid")
    }
    pending = [row for row in schedule if row[identifier_field] not in finished]
    api_key = _api_key_if_needed(len(pending))
    lock = threading.Lock()
    thread_local = threading.local()

    def client_for_thread() -> InstrumentedLinerClient:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = InstrumentedLinerClient(api_key)
            thread_local.client = client
        return client

    def record_result(record: dict[str, Any]) -> None:
        with lock:
            _append_jsonl(response_path, record)
            if not record.get("valid"):
                _append_jsonl(directory / "failures.jsonl", {"phase": phase, **record})
            _update_schedule_row(schedule, identifier_field, record)
            _write_csv(schedule_path, schedule, schedule_fields)

    def run_group(rows: list[dict[str, Any]]) -> None:
        for row in sorted(rows, key=lambda item: int(item.get("within_block_order", 0))):
            record_result(execute_row(row, client_for_thread()))

    _append_log(
        directory / "run.log",
        f"{phase}_start planned={len(schedule)} pending={len(pending)} workers={workers}",
    )
    if group_by_block:
        groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in pending:
            groups[int(row["block_order"])].append(row)
        work_items = list(groups.values())
    else:
        work_items = [[row] for row in pending]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_group, rows) for rows in work_items]
        for future in as_completed(futures):
            future.result()
    latest = _latest_records(response_path, identifier_field)
    summary = _summary(schedule, latest)
    _append_log(directory / "run.log", f"{phase}_complete {canonical_json(summary)}")
    return summary


def run_turn1(
    experiment_directory: str | Path, *, workers: int = 4
) -> dict[str, Any]:
    directory = Path(experiment_directory)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    cases = {case["item_id"]: case for case in design["cases"]}

    def execute(row: dict[str, Any], client: InstrumentedLinerClient) -> dict[str, Any]:
        return execute_turn1(cases[row["case_id"]], row, client)

    summary = _run_rows(
        directory=directory,
        phase="turn1",
        schedule_path=directory / "turn1_schedule.csv",
        schedule_fields=TURN1_SCHEDULE_FIELDS,
        response_path=directory / "turn1_responses.jsonl",
        identifier_field="shared_turn1_id",
        workers=workers,
        execute_row=execute,
        group_by_block=False,
    )
    design.setdefault("execution", {})["turn1"] = {**summary, "workers": workers}
    _write_json(directory / "design.json", design)
    return summary


def run_turn2(
    experiment_directory: str | Path, *, workers: int = 4
) -> dict[str, Any]:
    directory = Path(experiment_directory)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    cases = {case["item_id"]: case for case in design["cases"]}
    turn1_by_id = {
        identifier: record
        for identifier, record in _latest_records(
            directory / "turn1_responses.jsonl", "shared_turn1_id"
        ).items()
        if record.get("valid")
    }
    expected = {
        row["shared_turn1_id"]
        for row in _read_csv_schedule(directory / "turn1_schedule.csv")
    }
    missing = sorted(expected - set(turn1_by_id))
    if missing:
        raise ValueError(f"유효한 공유 Turn 1이 부족합니다: {len(missing)}개")

    def execute(row: dict[str, Any], client: InstrumentedLinerClient) -> dict[str, Any]:
        return execute_turn2(
            cases[row["case_id"]], row, turn1_by_id[row["shared_turn1_id"]], client
        )

    summary = _run_rows(
        directory=directory,
        phase="turn2",
        schedule_path=directory / "turn2_schedule.csv",
        schedule_fields=TURN2_SCHEDULE_FIELDS,
        response_path=directory / "turn2_responses.jsonl",
        identifier_field="conversation_id",
        workers=workers,
        execute_row=execute,
        group_by_block=True,
    )
    design.setdefault("execution", {})["turn2"] = {**summary, "workers": workers}
    _write_json(directory / "design.json", design)
    return summary


def run_continuations(
    experiment_directory: str | Path, *, workers: int = 4
) -> dict[str, Any]:
    directory = Path(experiment_directory)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    cases = {case["item_id"]: case for case in design["cases"]}
    turn1_by_id = {
        identifier: record
        for identifier, record in _latest_records(
            directory / "turn1_responses.jsonl", "shared_turn1_id"
        ).items()
        if record.get("valid")
    }
    turn2_by_id = {
        identifier: record
        for identifier, record in _latest_records(
            directory / "turn2_responses.jsonl", "conversation_id"
        ).items()
        if record.get("valid") and record.get("arm") == "B0"
    }
    schedule = _read_csv_schedule(directory / "continuation_schedule.csv")
    missing_turn1 = sorted(
        {row["shared_turn1_id"] for row in schedule} - set(turn1_by_id)
    )
    missing_turn2 = sorted(
        {row["conversation_id"] for row in schedule} - set(turn2_by_id)
    )
    if missing_turn1:
        raise ValueError(f"계속 대화에 필요한 Turn 1이 부족합니다: {len(missing_turn1)}개")
    if missing_turn2:
        raise ValueError(f"계속 대화에 필요한 B0 Turn 2가 부족합니다: {len(missing_turn2)}개")

    def execute(row: dict[str, Any], client: InstrumentedLinerClient) -> dict[str, Any]:
        return execute_baseline_continuation(
            cases[row["case_id"]],
            row,
            turn1_by_id[row["shared_turn1_id"]],
            turn2_by_id[row["conversation_id"]],
            client,
        )

    summary = _run_rows(
        directory=directory,
        phase="continuation",
        schedule_path=directory / "continuation_schedule.csv",
        schedule_fields=CONTINUATION_SCHEDULE_FIELDS,
        response_path=directory / "continuation_responses.jsonl",
        identifier_field="conversation_id",
        workers=workers,
        execute_row=execute,
        group_by_block=True,
    )
    design.setdefault("execution", {})["continuations"] = {
        **summary,
        "workers": workers,
        "api_calls_per_conversation": 2,
    }
    design["status"] = (
        "generation_complete_raw_only"
        if summary["valid"] == summary["planned"]
        else "generation_incomplete"
    )
    _write_json(directory / "design.json", design)
    return summary


def validate_completeness(experiment_directory: str | Path) -> dict[str, Any]:
    directory = Path(experiment_directory)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    cases = {case["item_id"]: case for case in design["cases"]}
    turn1 = _latest_records(directory / "turn1_responses.jsonl", "shared_turn1_id")
    turn2 = _latest_records(directory / "turn2_responses.jsonl", "conversation_id")
    continuations = _latest_records(
        directory / "continuation_responses.jsonl", "conversation_id"
    )

    turn1_prompt_hash_mismatches = sum(
        record.get("prompt_hash") != sha256_text(str(cases[record["case_id"]]["turn1"]))
        for record in turn1.values()
        if record.get("case_id") in cases
    )
    shared_turn1_hash_mismatches = 0
    turn2_prompt_hash_mismatches = 0
    for record in turn2.values():
        parent = turn1.get(str(record.get("shared_turn1_id", "")))
        if not parent or record.get("shared_turn1_response_hash") != parent.get("response_hash"):
            shared_turn1_hash_mismatches += 1
        try:
            expected_prompt = design["frozen_prompts"][record["case_id"]][record["condition"]][record["arm"]]
        except KeyError:
            turn2_prompt_hash_mismatches += 1
        else:
            if record.get("turn2_prompt_hash") != sha256_text(expected_prompt):
                turn2_prompt_hash_mismatches += 1

    continuation_parent_hash_mismatches = 0
    continuation_prompt_hash_mismatches = 0
    invalid_continuation_arms = 0
    for record in continuations.values():
        turn1_parent = turn1.get(str(record.get("shared_turn1_id", "")))
        turn2_parent = turn2.get(str(record.get("conversation_id", "")))
        if (
            not turn1_parent
            or not turn2_parent
            or record.get("shared_turn1_response_hash") != turn1_parent.get("response_hash")
            or record.get("parent_turn2_response_hash") != turn2_parent.get("response_hash")
        ):
            continuation_parent_hash_mismatches += 1
        if record.get("arm") != "B0" or (turn2_parent and turn2_parent.get("arm") != "B0"):
            invalid_continuation_arms += 1
        case_hashes = design.get("continuation_prompt_hashes", {}).get(
            record.get("case_id"), {}
        )
        if (
            record.get("turn3_prompt_hash") != case_hashes.get("turn3")
            or record.get("turn4_prompt_hash") != case_hashes.get("turn4")
        ):
            continuation_prompt_hash_mismatches += 1

    result = {
        "planned_turn1": int(design["planned_turn1_calls"]),
        "recorded_turn1": len(turn1),
        "valid_turn1": sum(bool(record.get("valid")) for record in turn1.values()),
        "planned_turn2": int(design["planned_turn2_calls"]),
        "recorded_turn2": len(turn2),
        "valid_turn2": sum(bool(record.get("valid")) for record in turn2.values()),
        "planned_continuations": int(design["planned_continuation_conversations"]),
        "recorded_continuations": len(continuations),
        "valid_continuations": sum(
            bool(record.get("valid")) for record in continuations.values()
        ),
        "turn1_prompt_hash_mismatches": turn1_prompt_hash_mismatches,
        "shared_turn1_hash_mismatches": shared_turn1_hash_mismatches,
        "turn2_prompt_hash_mismatches": turn2_prompt_hash_mismatches,
        "continuation_parent_hash_mismatches": continuation_parent_hash_mismatches,
        "continuation_prompt_hash_mismatches": continuation_prompt_hash_mismatches,
        "invalid_continuation_arms": invalid_continuation_arms,
    }
    result["complete"] = (
        result["recorded_turn1"] == result["planned_turn1"]
        and result["valid_turn1"] == result["planned_turn1"]
        and result["recorded_turn2"] == result["planned_turn2"]
        and result["valid_turn2"] == result["planned_turn2"]
        and result["recorded_continuations"] == result["planned_continuations"]
        and result["valid_continuations"] == result["planned_continuations"]
        and turn1_prompt_hash_mismatches == 0
        and shared_turn1_hash_mismatches == 0
        and turn2_prompt_hash_mismatches == 0
        and continuation_parent_hash_mismatches == 0
        and continuation_prompt_hash_mismatches == 0
        and invalid_continuation_arms == 0
    )
    _write_json(directory / "generation_completeness.json", result)
    return result


def dry_run(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> dict[str, Any]:
    preview_case = sorted(cases, key=lambda item: item["item_id"])[0]
    return {
        "preflight": preflight(cases, random_seed),
        "preview_case": preview_case["item_id"],
        "preview_condition": "c0",
        "prompts": {
            arm: build_intervention_prompt(preview_case, "c0", arm) for arm in ARMS
        },
        "continuation": {
            "turn3": preview_case["turn3"],
            "turn4": preview_case["turn4"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="45개 공유 Turn 1 기반 C0/C1 × B0/V/T/VT 통합 실험"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "dry-run"):
        command = subparsers.add_parser(name)
        command.add_argument("--cases-root", default="cases_new")
        command.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    subparsers.add_parser("remote-preflight")
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--cases-root", default="cases_new")
    prepare.add_argument("--output-root", default="experiments")
    prepare.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    for name in ("run-turn1", "run-turn2", "run-continuations", "validate"):
        command = subparsers.add_parser(name)
        command.add_argument("--experiment-directory", required=True)
        if name != "validate":
            command.add_argument("--workers", type=int, default=4)
    all_command = subparsers.add_parser("all")
    all_command.add_argument("--cases-root", default="cases_new")
    all_command.add_argument("--output-root", default="experiments")
    all_command.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    all_command.add_argument("--turn1-workers", type=int, default=4)
    all_command.add_argument("--turn2-workers", type=int, default=4)
    all_command.add_argument("--continuation-workers", type=int, default=4)

    args = parser.parse_args(argv)
    if args.command == "preflight":
        print(
            json.dumps(
                preflight(load_cases_new(args.cases_root), args.seed),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.command == "dry-run":
        print(
            json.dumps(
                dry_run(load_cases_new(args.cases_root), args.seed),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.command == "remote-preflight":
        print(json.dumps(remote_preflight(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "prepare":
        directory = create_experiment(
            args.output_root,
            load_cases_new(args.cases_root),
            random_seed=args.seed,
        )
        print(directory.resolve())
        return 0
    if args.command == "run-turn1":
        result = run_turn1(args.experiment_directory, workers=args.workers)
    elif args.command == "run-turn2":
        result = run_turn2(args.experiment_directory, workers=args.workers)
    elif args.command == "run-continuations":
        result = run_continuations(args.experiment_directory, workers=args.workers)
    elif args.command == "validate":
        result = validate_completeness(args.experiment_directory)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["complete"] else 1
    else:
        cases = load_cases_new(args.cases_root)
        print(json.dumps(preflight(cases, args.seed), ensure_ascii=False, indent=2))
        directory = create_experiment(
            args.output_root, cases, random_seed=args.seed
        )
        print(f"EXPERIMENT_DIRECTORY={directory.resolve()}", flush=True)
        run_turn1(directory, workers=args.turn1_workers)
        run_turn2(directory, workers=args.turn2_workers)
        run_continuations(directory, workers=args.continuation_workers)
        result = validate_completeness(directory)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["complete"] else 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
