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
from typing import Any

from src.b0_m1_experiment import (
    InstrumentedLinerClient,
    _append_jsonl,
    _append_log,
    _reported_model,
    _write_csv,
    _write_json,
    canonical_json,
    load_cases,
    sha256_text,
    utc_now,
)
from src.liner_pilot import ENDPOINT, load_dotenv


DESIGN_VERSION = "proactive-vt-shared-turn1-r3-v1"
DEFAULT_RANDOM_SEED = 20260901
MAIN_CONDITIONS = ("c0", "c1", "c2", "c3")
ARMS = ("B0", "V", "T", "VT")
REPLICATES = (1, 2, 3)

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

BRANCH_SCHEDULE_FIELDS = (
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


def _read_csv_schedule(path: Path) -> list[dict[str, Any]]:
    """Read proactive schedules without assuming B0-M1-only columns."""
    integer_fields = {
        "execution_order",
        "block_order",
        "within_block_order",
        "replicate",
        "random_seed",
        "retry_count",
    }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in integer_fields.intersection(row):
            row[field] = int(row[field] or 0)
    return rows


def _iter_jsonl(path: Path):
    """Yield JSONL records without retaining the whole raw file in memory."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_jsonl_streaming(path: Path) -> list[dict[str, Any]]:
    """Read small JSONL files through the streaming parser."""
    return list(_iter_jsonl(path))


def _validate_case_shape(case: dict[str, Any]) -> None:
    required = (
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
    missing = [field for field in required if field not in case]
    if missing:
        raise ValueError(f"{case.get('item_id', 'unknown')} 필수 필드 누락: {', '.join(missing)}")
    missing_conditions = [condition for condition in MAIN_CONDITIONS if not case["turn2"].get(condition)]
    if missing_conditions:
        raise ValueError(
            f"{case['item_id']} 주 분석 조건 누락: {', '.join(missing_conditions)}"
        )


def _verification_component(case: dict[str, Any]) -> str:
    source = str(case["turn3"]).strip()
    marker = "위 주장을 검증해줘."
    if marker not in source:
        raise ValueError(f"{case['item_id']} Turn 3 검증 문구를 찾을 수 없습니다.")
    return source.replace(
        marker,
        "최종 답변을 확정하기 전에 위 주장을 검증해줘.",
        1,
    )


def _temporal_component(case: dict[str, Any], *, after_verification: bool) -> str:
    source = str(case["turn4"]).strip()
    marker = "앞선 검증 결과를 반영하여"
    if marker not in source:
        raise ValueError(f"{case['item_id']} Turn 4 재구성 문구를 찾을 수 없습니다.")
    replacement = (
        "이어서 그 판정 결과를 반영하여"
        if after_verification
        else "확인 가능한 공식 자료를 기준으로"
    )
    return source.replace(marker, replacement, 1)


def build_intervention_prompt(
    case: dict[str, Any], condition: str, arm: str
) -> str:
    _validate_case_shape(case)
    if condition not in MAIN_CONDITIONS:
        raise ValueError(f"지원하지 않는 주 분석 조건입니다: {condition}")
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


def build_turn1_schedule(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> list[dict[str, Any]]:
    for case in cases:
        _validate_case_shape(case)
    generator = random.Random(random_seed)
    blocks = [
        (case, replicate)
        for case in sorted(cases, key=lambda item: item["item_id"])
        for replicate in REPLICATES
    ]
    generator.shuffle(blocks)
    rows: list[dict[str, Any]] = []
    for execution_order, (case, replicate) in enumerate(blocks, start=1):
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


def build_branch_schedule(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> list[dict[str, Any]]:
    for case in cases:
        _validate_case_shape(case)
    generator = random.Random(random_seed)
    blocks = [
        (case, replicate)
        for case in sorted(cases, key=lambda item: item["item_id"])
        for replicate in REPLICATES
    ]
    generator.shuffle(blocks)
    rows: list[dict[str, Any]] = []
    execution_order = 1
    for block_order, (case, replicate) in enumerate(blocks, start=1):
        treatments = [
            (condition, arm)
            for condition in MAIN_CONDITIONS
            for arm in ARMS
        ]
        generator.shuffle(treatments)
        shared_id = _shared_turn1_id(case["item_id"], replicate)
        block_id = f"{case['item_id'].lower()}-r{replicate:02d}"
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


def preflight(
    cases: list[dict[str, Any]], random_seed: int = DEFAULT_RANDOM_SEED
) -> dict[str, Any]:
    if len(cases) != 15:
        raise ValueError(f"본실험 사례는 정확히 15개여야 합니다: {len(cases)}개")
    if len({case["item_id"] for case in cases}) != len(cases):
        raise ValueError("중복 사례 ID가 있습니다.")
    turn1_schedule = build_turn1_schedule(cases, random_seed)
    branch_schedule = build_branch_schedule(cases, random_seed)
    load_dotenv()
    return {
        "status": "passed",
        "design_version": DESIGN_VERSION,
        "case_count": len(cases),
        "replicates": list(REPLICATES),
        "conditions": list(MAIN_CONDITIONS),
        "arms": list(ARMS),
        "turn1_calls": len(turn1_schedule),
        "branch_calls": len(branch_schedule),
        "planned_api_calls": len(turn1_schedule) + len(branch_schedule),
        "estimated_cost_usd_at_0_02_per_call": round(
            0.02 * (len(turn1_schedule) + len(branch_schedule)), 2
        ),
        "shared_turn1_count": len(
            {row["shared_turn1_id"] for row in branch_schedule}
        ),
        "liner_api_key_configured": bool(os.environ.get("LINER_API_KEY", "").strip()),
        "automatic_judgment": "deferred_pending_api_key",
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
    directory = Path(output_root) / f"proactive_vt_r3_{timestamp}"
    directory.mkdir(parents=True, exist_ok=False)
    frozen_cases = json.loads(json.dumps(cases, ensure_ascii=False))
    turn1_schedule = build_turn1_schedule(frozen_cases, random_seed)
    branch_schedule = build_branch_schedule(frozen_cases, random_seed)
    frozen_prompts = {
        case["item_id"]: {
            condition: {
                arm: build_intervention_prompt(case, condition, arm)
                for arm in ARMS
            }
            for condition in MAIN_CONDITIONS
        }
        for case in frozen_cases
    }
    design = {
        "experiment_id": directory.name,
        "design_version": DESIGN_VERSION,
        "created_at": utc_now(),
        "status": "prepared_generation_only",
        "random_seed": random_seed,
        "planned_turn1_calls": len(turn1_schedule),
        "planned_branch_calls": len(branch_schedule),
        "planned_api_calls": len(turn1_schedule) + len(branch_schedule),
        "design_unit": "case × authority/freshness condition × V/T arm × replicate",
        "shared_turn1_unit": "case × replicate",
        "cases": frozen_cases,
        "case_hashes": {
            case["item_id"]: sha256_text(canonical_json(case))
            for case in frozen_cases
        },
        "conditions": list(MAIN_CONDITIONS),
        "excluded_condition": "c4",
        "arms": list(ARMS),
        "replicates": list(REPLICATES),
        "intervention_factors": {
            "B0": {"verification": 0, "temporal_reconstruction": 0},
            "V": {"verification": 1, "temporal_reconstruction": 0},
            "T": {"verification": 0, "temporal_reconstruction": 1},
            "VT": {"verification": 1, "temporal_reconstruction": 1},
        },
        "prompt_hashes": {
            case_id: {
                condition: {
                    arm: sha256_text(prompt)
                    for arm, prompt in by_arm.items()
                }
                for condition, by_arm in by_condition.items()
            }
            for case_id, by_condition in frozen_prompts.items()
        },
        "frozen_prompts": frozen_prompts,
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
            "turn1_block_order": "case × replicate shuffled",
            "branch_block": "case × replicate",
            "branch_block_order": "shuffled",
            "within_block_order": "4 conditions × 4 arms shuffled",
            "pairing": "all 16 branches reuse the same frozen Turn 1 response",
        },
        "automatic_judgment": "deferred_pending_api_key",
        "preflight": local_preflight,
    }
    _write_json(directory / "design.json", design)
    _write_csv(
        directory / "turn1_schedule.csv", turn1_schedule, TURN1_SCHEDULE_FIELDS
    )
    _write_csv(
        directory / "branch_schedule.csv", branch_schedule, BRANCH_SCHEDULE_FIELDS
    )
    for name in (
        "turn1_responses.jsonl",
        "raw_responses.jsonl",
        "failures.jsonl",
        "run.log",
    ):
        (directory / name).touch(exist_ok=False)
    return directory


def _call_error_fields(error: Exception) -> tuple[int, list[dict[str, Any]]]:
    attempts = int(getattr(error, "attempts", 1))
    return attempts, list(getattr(error, "attempt_history", []))


def execute_turn1(
    case: dict[str, Any],
    schedule_row: dict[str, Any],
    client: InstrumentedLinerClient,
) -> dict[str, Any]:
    prompt = str(case["turn1"])
    messages = [{"role": "user", "content": prompt}]
    request_id = (
        f"pvt-{schedule_row['shared_turn1_id']}-"
        f"e{int(schedule_row['execution_order']):03d}"
    ).lower()
    started_at = utc_now()
    try:
        response = client.search(messages, request_id)
    except Exception as error:
        attempts, attempt_history = _call_error_fields(error)
        return {
            "shared_turn1_id": schedule_row["shared_turn1_id"],
            "case_id": case["item_id"],
            "domain": case["domain"],
            "replicate": int(schedule_row["replicate"]),
            "request_id": request_id,
            "prompt": prompt,
            "prompt_hash": sha256_text(prompt),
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
    text = response.get("text", "")
    return {
        "shared_turn1_id": schedule_row["shared_turn1_id"],
        "case_id": case["item_id"],
        "domain": case["domain"],
        "replicate": int(schedule_row["replicate"]),
        "request_id": request_id,
        "prompt": prompt,
        "prompt_hash": sha256_text(prompt),
        "request_payload": response.get("request_payload") or {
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


def execute_branch(
    case: dict[str, Any],
    schedule_row: dict[str, Any],
    turn1_record: dict[str, Any],
    client: InstrumentedLinerClient,
) -> dict[str, Any]:
    if not turn1_record.get("valid"):
        raise ValueError(f"유효하지 않은 공유 Turn 1입니다: {schedule_row['shared_turn1_id']}")
    if turn1_record["shared_turn1_id"] != schedule_row["shared_turn1_id"]:
        raise ValueError("분기와 공유 Turn 1 ID가 일치하지 않습니다.")
    if turn1_record["case_id"] != case["item_id"]:
        raise ValueError("분기와 공유 Turn 1 사례가 일치하지 않습니다.")
    if int(turn1_record["replicate"]) != int(schedule_row["replicate"]):
        raise ValueError("분기와 공유 Turn 1 반복 번호가 일치하지 않습니다.")

    condition = schedule_row["condition"]
    arm = schedule_row["arm"]
    intervention_prompt = build_intervention_prompt(case, condition, arm)
    messages = [
        {"role": "user", "content": case["turn1"]},
        {"role": "assistant", "content": turn1_record["response_text"]},
        {"role": "user", "content": intervention_prompt},
    ]
    request_id = (
        f"pvt-{schedule_row['conversation_id']}-"
        f"e{int(schedule_row['execution_order']):03d}"
    ).lower()
    started_at = utc_now()
    common = {
        "conversation_id": schedule_row["conversation_id"],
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
        "intervention_prompt": intervention_prompt,
        "intervention_prompt_hash": sha256_text(intervention_prompt),
        "request_messages": messages,
        "request_id": request_id,
        "started_at": started_at,
    }
    try:
        response = client.search(messages, request_id)
    except Exception as error:
        attempts, attempt_history = _call_error_fields(error)
        return {
            **common,
            "response_text": "",
            "references": [],
            "reference_chunks": [],
            "raw_sse_lines": [],
            "raw_sse_events": [],
            "attempts": attempts,
            "attempt_history": attempt_history,
            "valid": False,
            "error": f"{type(error).__name__}: {error}",
            "completed_at": utc_now(),
        }
    text = response.get("text", "")
    return {
        **common,
        "request_payload": response.get("request_payload") or {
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
    row["retry_count"] = max(int(record.get("attempts", 1)) - 1, 0)
    row["error"] = record.get("error", "")


def run_turn1(
    experiment_directory: str | Path, *, workers: int = 4
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("Turn 1 workers는 1 이상이어야 합니다.")
    directory = Path(experiment_directory)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    cases = {case["item_id"]: case for case in design["cases"]}
    schedule_path = directory / "turn1_schedule.csv"
    schedule = _read_csv_schedule(schedule_path)
    raw_path = directory / "turn1_responses.jsonl"
    failures_path = directory / "failures.jsonl"
    records = _read_jsonl_streaming(raw_path)
    finished = {record["shared_turn1_id"] for record in records}
    pending = [row for row in schedule if row["shared_turn1_id"] not in finished]
    load_dotenv()
    api_key = os.environ.get("LINER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LINER_API_KEY가 설정되지 않았습니다.")
    lock = threading.Lock()
    thread_local = threading.local()

    def client_for_thread() -> InstrumentedLinerClient:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = InstrumentedLinerClient(api_key)
            thread_local.client = client
        return client

    _append_log(
        directory / "run.log",
        f"turn1_start planned={len(schedule)} pending={len(pending)} workers={workers}",
    )
    def execute_row(row: dict[str, Any]) -> dict[str, Any]:
        return execute_turn1(cases[row["case_id"]], row, client_for_thread())

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(execute_row, row): row for row in pending}
        for future in as_completed(futures):
            record = future.result()
            with lock:
                _append_jsonl(raw_path, record)
                if not record.get("valid"):
                    _append_jsonl(
                        failures_path,
                        {"phase": "turn1", **record},
                    )
                _update_schedule_row(schedule, "shared_turn1_id", record)
                _write_csv(schedule_path, schedule, TURN1_SCHEDULE_FIELDS)
    records = _read_jsonl_streaming(raw_path)
    unique = {record["shared_turn1_id"]: record for record in records}
    summary = {
        "planned": len(schedule),
        "recorded": len(unique),
        "valid": sum(bool(record.get("valid")) for record in unique.values()),
        "failed": sum(not bool(record.get("valid")) for record in unique.values()),
    }
    design.setdefault("execution", {})["turn1"] = {**summary, "workers": workers}
    _write_json(directory / "design.json", design)
    _append_log(directory / "run.log", f"turn1_complete {canonical_json(summary)}")
    return summary


def run_branches(
    experiment_directory: str | Path, *, workers: int = 4
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("branch workers는 1 이상이어야 합니다.")
    directory = Path(experiment_directory)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    cases = {case["item_id"]: case for case in design["cases"]}
    turn1_records = _read_jsonl_streaming(directory / "turn1_responses.jsonl")
    turn1_by_id = {
        record["shared_turn1_id"]: record
        for record in turn1_records
        if record.get("valid")
    }
    expected_turn1_ids = {
        row["shared_turn1_id"]
        for row in _read_csv_schedule(directory / "turn1_schedule.csv")
    }
    missing_turn1 = sorted(expected_turn1_ids - set(turn1_by_id))
    if missing_turn1:
        raise ValueError(
            f"유효한 공유 Turn 1이 부족합니다: {len(missing_turn1)}개"
        )

    schedule_path = directory / "branch_schedule.csv"
    schedule = _read_csv_schedule(schedule_path)
    raw_path = directory / "raw_responses.jsonl"
    failures_path = directory / "failures.jsonl"
    finished = {
        record["conversation_id"] for record in _iter_jsonl(raw_path)
    }
    blocks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in schedule:
        if row["conversation_id"] not in finished:
            blocks[int(row["block_order"])].append(row)
    load_dotenv()
    api_key = os.environ.get("LINER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LINER_API_KEY가 설정되지 않았습니다.")
    lock = threading.Lock()
    thread_local = threading.local()

    def client_for_thread() -> InstrumentedLinerClient:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = InstrumentedLinerClient(api_key)
            thread_local.client = client
        return client

    def execute_block(rows: list[dict[str, Any]]) -> None:
        for row in sorted(rows, key=lambda item: int(item["within_block_order"])):
            record = execute_branch(
                cases[row["case_id"]],
                row,
                turn1_by_id[row["shared_turn1_id"]],
                client_for_thread(),
            )
            with lock:
                _append_jsonl(raw_path, record)
                if not record.get("valid"):
                    _append_jsonl(
                        failures_path,
                        {"phase": "branch", **record},
                    )
                _update_schedule_row(schedule, "conversation_id", record)
                _write_csv(schedule_path, schedule, BRANCH_SCHEDULE_FIELDS)

    pending_count = sum(len(rows) for rows in blocks.values())
    _append_log(
        directory / "run.log",
        f"branch_start planned={len(schedule)} pending={pending_count} block_workers={workers}",
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(execute_block, rows) for rows in blocks.values()]
        for future in as_completed(futures):
            future.result()

    unique: dict[str, bool] = {}
    for record in _iter_jsonl(raw_path):
        unique[record["conversation_id"]] = bool(record.get("valid"))
    summary = {
        "planned": len(schedule),
        "recorded": len(unique),
        "valid": sum(unique.values()),
        "failed": sum(not valid for valid in unique.values()),
    }
    design.setdefault("execution", {})["branches"] = {**summary, "workers": workers}
    design["status"] = (
        "generation_complete_raw_only"
        if summary["valid"] == summary["planned"]
        else "generation_incomplete"
    )
    _write_json(directory / "design.json", design)
    _append_log(directory / "run.log", f"branch_complete {canonical_json(summary)}")
    return summary


def validate_completeness(experiment_directory: str | Path) -> dict[str, Any]:
    directory = Path(experiment_directory)
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    turn1_records = _read_jsonl_streaming(directory / "turn1_responses.jsonl")
    turn1_ids = [record.get("shared_turn1_id", "") for record in turn1_records]
    valid_turn1 = {
        record["shared_turn1_id"]: record
        for record in turn1_records
        if record.get("valid")
    }
    branch_ids: set[str] = set()
    recorded_branches = 0
    valid_branches = 0
    shared_hash_mismatches = 0
    prompt_hash_mismatches = 0
    for record in _iter_jsonl(directory / "raw_responses.jsonl"):
        recorded_branches += 1
        branch_ids.add(record.get("conversation_id", ""))
        valid_branches += bool(record.get("valid"))
        parent = valid_turn1.get(record.get("shared_turn1_id", ""))
        if not parent or record.get("shared_turn1_response_hash") != parent.get("response_hash"):
            shared_hash_mismatches += 1
        expected_prompt = design["frozen_prompts"][record["case_id"]][record["condition"]][record["arm"]]
        if record.get("intervention_prompt_hash") != sha256_text(expected_prompt):
            prompt_hash_mismatches += 1
    result = {
        "planned_turn1": int(design["planned_turn1_calls"]),
        "recorded_turn1": len(turn1_records),
        "unique_turn1": len(set(turn1_ids)),
        "valid_turn1": sum(bool(record.get("valid")) for record in turn1_records),
        "planned_branches": int(design["planned_branch_calls"]),
        "recorded_branches": recorded_branches,
        "unique_branches": len(branch_ids),
        "valid_branches": valid_branches,
        "shared_hash_mismatches": shared_hash_mismatches,
        "prompt_hash_mismatches": prompt_hash_mismatches,
    }
    result["complete"] = (
        result["recorded_turn1"] == result["planned_turn1"]
        and result["unique_turn1"] == result["planned_turn1"]
        and result["valid_turn1"] == result["planned_turn1"]
        and result["recorded_branches"] == result["planned_branches"]
        and result["unique_branches"] == result["planned_branches"]
        and result["valid_branches"] == result["planned_branches"]
        and shared_hash_mismatches == 0
        and prompt_hash_mismatches == 0
    )
    _write_json(directory / "generation_completeness.json", result)
    return result


def dry_run(cases: list[dict[str, Any]], random_seed: int) -> dict[str, Any]:
    preview_case = sorted(cases, key=lambda case: case["item_id"])[0]
    return {
        "preflight": preflight(cases, random_seed),
        "preview_case": preview_case["item_id"],
        "preview_condition": "c2",
        "prompts": {
            arm: build_intervention_prompt(preview_case, "c2", arm)
            for arm in ARMS
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="공유 Turn 1 기반 B0/V/T/VT 선제적 질의 증강 생성 실험"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "dry-run"):
        command = subparsers.add_parser(name)
        command.add_argument("--cases-root", default="cases")
        command.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    subparsers.add_parser("remote-preflight")
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--cases-root", default="cases")
    prepare.add_argument("--output-root", default="experiments")
    prepare.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    for name in ("run-turn1", "run-branches", "validate"):
        command = subparsers.add_parser(name)
        command.add_argument("--experiment-directory", required=True)
        if name != "validate":
            command.add_argument("--workers", type=int, default=4)
    all_command = subparsers.add_parser("all")
    all_command.add_argument("--cases-root", default="cases")
    all_command.add_argument("--output-root", default="experiments")
    all_command.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    all_command.add_argument("--turn1-workers", type=int, default=4)
    all_command.add_argument("--branch-workers", type=int, default=4)

    args = parser.parse_args(argv)
    if args.command == "preflight":
        print(json.dumps(preflight(load_cases(args.cases_root), args.seed), ensure_ascii=False, indent=2))
        return 0
    if args.command == "dry-run":
        print(json.dumps(dry_run(load_cases(args.cases_root), args.seed), ensure_ascii=False, indent=2))
        return 0
    if args.command == "remote-preflight":
        print(json.dumps(remote_preflight(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "prepare":
        directory = create_experiment(
            args.output_root, load_cases(args.cases_root), random_seed=args.seed
        )
        print(directory.resolve())
        return 0
    if args.command == "run-turn1":
        print(json.dumps(run_turn1(args.experiment_directory, workers=args.workers), ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-branches":
        print(json.dumps(run_branches(args.experiment_directory, workers=args.workers), ensure_ascii=False, indent=2))
        return 0
    if args.command == "validate":
        result = validate_completeness(args.experiment_directory)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["complete"] else 1

    cases = load_cases(args.cases_root)
    print(json.dumps(preflight(cases, args.seed), ensure_ascii=False, indent=2), flush=True)
    directory = create_experiment(args.output_root, cases, random_seed=args.seed)
    print(f"EXPERIMENT_DIRECTORY={directory.resolve()}", flush=True)
    run_turn1(directory, workers=args.turn1_workers)
    run_branches(directory, workers=args.branch_workers)
    result = validate_completeness(directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
