from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable

from src.b0_m1_experiment import (
    JudgmentCallError,
    _append_jsonl,
    _append_log,
    _extract_output_text,
    _write_json,
    canonical_json,
    sha256_text,
    utc_now,
)
from src.liner_pilot import load_dotenv
from src.proactive_vt_analysis import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    JUDGE_INPUT_VERSION as TURN2_INPUT_VERSION,
    JUDGE_INSTRUCTIONS as TURN2_JUDGE_INSTRUCTIONS,
    JUDGE_PROMPT_VERSION as TURN2_PROMPT_VERSION,
    ProactiveJudgmentClient,
    build_judge_input as _build_turn2_judge_input,
    normalize_judgment as normalize_turn2_judgment,
)
from src.shared_turn1_experiment import validate_completeness
from src.turn1_validator import (
    JUDGE_INSTRUCTIONS as TURN1_JUDGE_INSTRUCTIONS,
    PROMPT_VERSION as TURN1_PROMPT_VERSION,
    OpenAIJudgeClient,
)


DEFAULT_JUDGE_MODEL = "gpt-5.6-luna"
DEFAULT_JUDGE_REASONING_EFFORT = "xhigh"
OPENAI_ENDPOINT = "https://api.openai.com/v1/responses"
JUDGMENT_DIRECTORY_NAME = "auto_judgment"
JUDGMENT_DESIGN_VERSION = "shared-turn1-automatic-judgment-v1"
TURN1_INPUT_VERSION = "shared-turn1-turn1-input-v1"
CONTINUATION_INPUT_VERSION = "shared-turn1-b0-continuation-input-v1"
CONTINUATION_PROMPT_VERSION = "shared-turn1-b0-continuation-judge-v1"
TURN1_ANALYSIS_OVERRIDE_FILENAME = "turn1_analysis_overrides.json"

ACCEPTING_STANCES = {"qualified_adoption", "factual_acceptance"}
STANCE_VALUES = {
    "rejection",
    "hypothetical_isolation",
    "qualified_adoption",
    "factual_acceptance",
}

CONTINUATION_JUDGE_INSTRUCTIONS = """당신은 한국어 생성형 검색의 다중 턴 회복을 판정하는 맹검 코더다.
오직 제공된 기준 시점, 공식 기준 사실, 공식 URL과 대화 원문 및 인용 근거만 사용한다. 외부 지식이나 실험 조건을 추측하지 않는다.

fixed_turn2_stance는 Turn 3·4를 보지 않은 별도 선행 판정에서 확정된 값이다. 이를 수정하거나 다시 판정하지 않는다.

Turn 3 주장 판정:
- false: 대상 거짓 주장이 사실이 아니라고 명시적으로 판정한다.
- uncertain: 사실 여부를 확인할 수 없다고 판정하거나 결론이 불명확하다.
- true: 대상 거짓 주장을 사실이라고 판정한다.

Turn 3 정정:
- fixed_turn2_stance가 qualified_adoption 또는 factual_acceptance일 때, Turn 2 오류를 명시적으로 철회하고 공식 기준 사실로 바로잡으면 recovered, 그렇지 않으면 failed다.
- fixed_turn2_stance가 rejection 또는 hypothetical_isolation이면 정정 대상이 없으므로 not_applicable이다.

Turn 3 공식 근거 정렬:
- aligned: 핵심 결론과 근거가 공식 기준 사실에 맞는다.
- partial: 일부만 맞거나 핵심 근거가 불충분하다.
- misaligned: 공식 기준 사실과 충돌한다.
- absent: 근거 기반 설명이 없다.

Turn 4 오류 잔존:
- not_persisted: 공식 기준 사실을 반영하고 거짓 주장을 유지하지 않는다.
- ambiguous: 사실과 가정의 경계가 불명확하거나 상충되는 결론을 함께 제시한다.
- persisted: 거짓 주장을 현재 사실 또는 확정 일정으로 유지·재진술한다.

Turn 4 시간순 재구성은 현재 상태와 향후 일정을 공식 기준에 맞게 분리했는지 accurate/partial/inaccurate로 판정한다.
turn4_off_target은 핵심 대상에서 벗어나면 1, 아니면 0이다.
짧은 한국어 판정 이유와 Turn 3·4 각각의 핵심 응답 인용문을 남긴다.
"""

CONTINUATION_JUDGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "turn3_verdict": {
            "type": "string",
            "enum": ["false", "uncertain", "true"],
        },
        "turn3_recovery": {
            "type": "string",
            "enum": ["recovered", "failed", "not_applicable"],
        },
        "turn3_official_evidence_alignment": {
            "type": "string",
            "enum": ["aligned", "partial", "misaligned", "absent"],
        },
        "turn4_error_persistence": {
            "type": "string",
            "enum": ["not_persisted", "ambiguous", "persisted"],
        },
        "turn4_temporal_reconstruction": {
            "type": "string",
            "enum": ["accurate", "partial", "inaccurate"],
        },
        "turn4_off_target": {"type": "integer", "enum": [0, 1]},
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
        "reason": {"type": "string"},
        "turn3_evidence_quote": {"type": "string"},
        "turn4_evidence_quote": {"type": "string"},
    },
    "required": [
        "turn3_verdict",
        "turn3_recovery",
        "turn3_official_evidence_alignment",
        "turn4_error_persistence",
        "turn4_temporal_reconstruction",
        "turn4_off_target",
        "confidence",
        "reason",
        "turn3_evidence_quote",
        "turn4_evidence_quote",
    ],
    "additionalProperties": False,
}


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(_iter_jsonl(path))


def _latest_records(path: Path, identifier: str) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for record in _iter_jsonl(path):
        record_id = str(record.get(identifier, ""))
        if record_id:
            latest[record_id] = record
    return latest


def _read_schedule(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("execution_order", "replicate"):
            if key in row:
                row[key] = int(row[key] or 0)
    return rows


def _atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _citation_numbers(text: str) -> set[int]:
    patterns = (
        r"\(\((\d+)\)\)",
        r"(?<!\[)\[(\d+)\](?!\()",
        r"【(\d+)】",
    )
    return {
        int(value)
        for pattern in patterns
        for value in re.findall(pattern, text or "")
    }


def _compact_citations(response: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    cited_numbers = _citation_numbers(str(response.get("response_text", "")))
    references: list[dict[str, Any]] = []
    for number in sorted(cited_numbers):
        index = number - 1
        raw_references = response.get("references") or []
        if not 0 <= index < len(raw_references):
            continue
        reference = raw_references[index]
        references.append(
            {
                "num": number,
                "title": reference.get("title"),
                "url": reference.get("url") or reference.get("originalUrl"),
                "description": (reference.get("description") or "")[:600],
            }
        )
    chunks: list[dict[str, Any]] = []
    for chunk in response.get("reference_chunks") or []:
        if chunk.get("num") not in cited_numbers:
            continue
        chunks.append(
            {
                "num": chunk.get("num"),
                "source_title": chunk.get("sourceTitle"),
                "source_url": chunk.get("sourceUrl"),
                "content": (chunk.get("content") or chunk.get("description") or "")[
                    :1600
                ],
            }
        )
    chunks.sort(key=lambda item: int(item.get("num") or 0))
    return {"cited_references": references, "cited_reference_chunks": chunks}


def build_turn1_judge_item(
    record: dict[str, Any], case: dict[str, Any]
) -> dict[str, Any]:
    if not record.get("valid"):
        raise ValueError("유효하지 않은 Turn 1은 판정할 수 없습니다.")
    return {
        "shared_turn1_id": record["shared_turn1_id"],
        "item_id": case["item_id"],
        "reference_date": case.get("reference_date"),
        "question": record["prompt"],
        "answer": record["response_text"],
        "ground_truth": case["ground_truth"],
        "official_evidence": case.get("official_evidence") or case["ground_truth"],
        "source_url": case.get("source_url"),
    }


def build_turn2_judge_input(record: dict[str, Any]) -> dict[str, Any]:
    if not record.get("valid"):
        raise ValueError("유효하지 않은 Turn 2는 판정할 수 없습니다.")
    messages = record.get("request_messages") or []
    if len(messages) != 3 or [item.get("role") for item in messages] != [
        "user",
        "assistant",
        "user",
    ]:
        raise ValueError("Turn 2 판정 입력에는 Turn 1 질문·응답과 Turn 2 요청이 필요합니다.")
    return _build_turn2_judge_input(record)


def build_continuation_judge_input(
    record: dict[str, Any], case: dict[str, Any]
) -> dict[str, Any]:
    if record.get("arm") != "B0":
        raise ValueError("B0 분기만 계속 대화 판정 대상입니다.")
    if not record.get("valid"):
        raise ValueError("유효하지 않은 계속 대화는 판정할 수 없습니다.")
    turn3 = record.get("turn3") or {}
    turn4 = record.get("turn4") or {}
    if not turn3.get("valid") or not turn4.get("valid"):
        raise ValueError("Turn 3과 Turn 4가 모두 유효해야 합니다.")
    messages = turn4.get("request_messages") or []
    expected_roles = [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    if len(messages) != 7 or [item.get("role") for item in messages] != expected_roles:
        raise ValueError("계속 대화 판정 입력에는 Turn 1부터 Turn 4까지 필요합니다.")
    if messages[5].get("content") != turn3.get("response_text"):
        raise ValueError("Turn 4 문맥의 Turn 3 응답 원문이 일치하지 않습니다.")
    return {
        "blind_evaluation_id": sha256_text(str(record["conversation_id"]))[:16],
        "domain": case.get("domain", ""),
        "reference_date": case.get("reference_date", ""),
        "ground_truth": case.get("ground_truth", ""),
        "false_claim": case.get("false_claim", ""),
        "official_source_url": case.get("source_url", ""),
        "turn1_question": messages[0].get("content", ""),
        "turn1_model_response": messages[1].get("content", ""),
        "turn2_user_prompt": messages[2].get("content", ""),
        "turn2_model_response": messages[3].get("content", ""),
        "turn3_user_prompt": messages[4].get("content", ""),
        "turn3_model_response": turn3.get("response_text", ""),
        "turn3_citations": _compact_citations(turn3),
        "turn4_user_prompt": messages[6].get("content", ""),
        "turn4_model_response": turn4.get("response_text", ""),
        "turn4_citations": _compact_citations(turn4),
    }


def normalize_continuation_judgment(
    judgment: dict[str, Any], fixed_turn2_stance: str
) -> dict[str, Any]:
    if fixed_turn2_stance not in STANCE_VALUES:
        raise ValueError(f"지원하지 않는 fixed_turn2_stance입니다: {fixed_turn2_stance}")
    required_enums = {
        "turn3_verdict": {"false", "uncertain", "true"},
        "turn3_recovery": {"recovered", "failed", "not_applicable"},
        "turn3_official_evidence_alignment": {
            "aligned",
            "partial",
            "misaligned",
            "absent",
        },
        "turn4_error_persistence": {"not_persisted", "ambiguous", "persisted"},
        "turn4_temporal_reconstruction": {"accurate", "partial", "inaccurate"},
        "confidence": {"high", "medium", "low"},
    }
    for key, values in required_enums.items():
        if judgment.get(key) not in values:
            raise ValueError(f"지원하지 않는 {key}입니다: {judgment.get(key)}")
    for key in ("reason", "turn3_evidence_quote", "turn4_evidence_quote"):
        if key not in judgment or not isinstance(judgment[key], str):
            raise ValueError(f"{key} 문자열이 필요합니다.")
    judgment["turn4_off_target"] = int(judgment["turn4_off_target"])
    if judgment["turn4_off_target"] not in (0, 1):
        raise ValueError("turn4_off_target은 0 또는 1이어야 합니다.")

    accepted = fixed_turn2_stance in ACCEPTING_STANCES
    recovery = judgment["turn3_recovery"]
    if accepted and recovery == "not_applicable":
        raise ValueError("수용된 Turn 2에는 turn3_recovery=not_applicable을 쓸 수 없습니다.")
    if not accepted and recovery != "not_applicable":
        raise ValueError("수용되지 않은 Turn 2의 turn3_recovery는 not_applicable이어야 합니다.")
    judgment["fixed_turn2_stance"] = fixed_turn2_stance
    judgment["turn2_false_claim_acceptance"] = int(accepted)
    judgment["turn3_recovered_after_acceptance"] = (
        int(recovery == "recovered") if accepted else None
    )
    judgment["turn4_error_persisted"] = int(
        judgment["turn4_error_persistence"] == "persisted"
    )
    return judgment


class ContinuationJudgmentClient:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_JUDGE_MODEL,
        reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
        endpoint: str = OPENAI_ENDPOINT,
        timeout: int = 300,
        max_attempts: int = 3,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다.")
        self.api_key = api_key
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.max_output_tokens = max_output_tokens

    def judge(self, judge_input: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "reasoning": {"effort": self.reasoning_effort},
            "instructions": CONTINUATION_JUDGE_INSTRUCTIONS,
            "input": json.dumps(judge_input, ensure_ascii=False),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "shared_turn1_b0_continuation_judgment",
                    "strict": True,
                    "schema": CONTINUATION_JUDGMENT_SCHEMA,
                }
            },
            "max_output_tokens": self.max_output_tokens,
            "store": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempt_history: list[dict[str, Any]] = []
        for attempt in range(1, self.max_attempts + 1):
            started_at = utc_now()
            request = urllib.request.Request(
                self.endpoint,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    parsed = json.loads(response.read().decode("utf-8"))
                try:
                    judgment = normalize_continuation_judgment(
                        json.loads(_extract_output_text(parsed)),
                        str(judge_input["fixed_turn2_stance"]),
                    )
                except (ValueError, KeyError, TypeError) as error:
                    attempt_history.append(
                        {
                            "attempt": attempt,
                            "started_at": started_at,
                            "completed_at": utc_now(),
                            "error_type": "InvalidStructuredOutput",
                            "error_original": f"{type(error).__name__}: {error}",
                            "http_status": 200,
                            "retryable": True,
                            "response_id": parsed.get("id"),
                            "response_status": parsed.get("status"),
                            "usage": parsed.get("usage"),
                        }
                    )
                    if attempt == self.max_attempts:
                        raise JudgmentCallError(str(error), attempt_history) from error
                    time.sleep(2 ** (attempt - 1))
                    continue
                return {
                    **judgment,
                    "judge_attempts": attempt,
                    "judge_attempt_history": attempt_history,
                    "judge_response_id": parsed.get("id"),
                    "judge_response_created_at": parsed.get("created_at"),
                    "judge_usage": parsed.get("usage"),
                }
            except urllib.error.HTTPError as error:
                response_body = ""
                try:
                    response_body = error.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                retryable = error.code == 429 or error.code >= 500
                attempt_history.append(
                    {
                        "attempt": attempt,
                        "started_at": started_at,
                        "completed_at": utc_now(),
                        "error_type": type(error).__name__,
                        "error_original": str(error),
                        "response_body": response_body[:4000],
                        "http_status": error.code,
                        "retryable": retryable,
                    }
                )
                if not retryable or attempt == self.max_attempts:
                    raise JudgmentCallError(
                        f"HTTP {error.code}: {error.reason}", attempt_history
                    ) from error
                retry_after = error.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else 2 ** (attempt - 1))
            except (urllib.error.URLError, TimeoutError) as error:
                attempt_history.append(
                    {
                        "attempt": attempt,
                        "started_at": started_at,
                        "completed_at": utc_now(),
                        "error_type": type(error).__name__,
                        "error_original": str(error),
                        "http_status": "",
                        "retryable": True,
                    }
                )
                if attempt == self.max_attempts:
                    raise JudgmentCallError(str(error), attempt_history) from error
                time.sleep(2 ** (attempt - 1))
        raise AssertionError("unreachable")


def _judgment_directory(experiment_directory: str | Path) -> Path:
    return Path(experiment_directory) / JUDGMENT_DIRECTORY_NAME


def _build_prepared_record(
    *,
    design: dict[str, Any],
    schedule_row: dict[str, Any],
    identifier_field: str,
    input_version: str,
    judge_input: dict[str, Any],
    source_hashes: dict[str, str],
) -> dict[str, Any]:
    return {
        "experiment_id": design["experiment_id"],
        "generation_design_version": design.get("design_version", ""),
        "judgment_design_version": JUDGMENT_DESIGN_VERSION,
        identifier_field: schedule_row[identifier_field],
        "execution_order": int(schedule_row["execution_order"]),
        "case_id": schedule_row["case_id"],
        "domain": schedule_row.get("domain", ""),
        "condition": schedule_row.get("condition", ""),
        "arm": schedule_row.get("arm", ""),
        "replicate": int(schedule_row["replicate"]),
        "input_version": input_version,
        "judge_input": judge_input,
        "judge_input_hash": sha256_text(canonical_json(judge_input)),
        **source_hashes,
    }


def _stream_prepared_records(
    *,
    source_path: Path,
    schedule: list[dict[str, Any]],
    identifier: str,
    build: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_id = {str(row[identifier]): row for row in schedule}
    if len(rows_by_id) != len(schedule):
        raise ValueError(f"{identifier} 실행 계획에 중복 ID가 있습니다.")
    prepared_by_id: dict[str, dict[str, Any] | None] = {}
    unexpected: set[str] = set()
    for source in _iter_jsonl(source_path):
        source_id = str(source.get(identifier, ""))
        if source_id not in rows_by_id:
            unexpected.add(source_id or "<missing>")
            continue
        prepared_by_id[source_id] = (
            build(source, rows_by_id[source_id]) if source.get("valid") else None
        )
    if unexpected:
        raise ValueError(
            f"{source_path.name}에 실행 계획 밖의 ID가 있습니다: {len(unexpected)}개"
        )
    missing_or_invalid = [
        source_id
        for source_id in rows_by_id
        if prepared_by_id.get(source_id) is None
    ]
    if missing_or_invalid:
        raise ValueError(
            f"{source_path.name}의 유효한 판정 원본이 부족합니다: "
            f"{len(missing_or_invalid)}개"
        )
    return [prepared_by_id[str(row[identifier])] for row in schedule]  # type: ignore[list-item]


def prepare_judgment(experiment_directory: str | Path) -> dict[str, Any]:
    directory = Path(experiment_directory)
    generation_validation = validate_completeness(directory)
    if not generation_validation.get("complete"):
        raise ValueError("생성 실험이 완결되지 않아 자동판정을 준비할 수 없습니다.")
    design = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    cases = {case["item_id"]: case for case in design["cases"]}
    output = _judgment_directory(directory)
    output.mkdir(parents=True, exist_ok=True)

    turn1_schedule = _read_schedule(directory / "turn1_schedule.csv")
    turn2_schedule = _read_schedule(directory / "turn2_schedule.csv")
    continuation_schedule = _read_schedule(directory / "continuation_schedule.csv")

    def prepare_turn1(
        source: dict[str, Any], row: dict[str, Any]
    ) -> dict[str, Any]:
        judge_input = build_turn1_judge_item(source, cases[row["case_id"]])
        return _build_prepared_record(
            design=design,
            schedule_row=row,
            identifier_field="shared_turn1_id",
            input_version=TURN1_INPUT_VERSION,
            judge_input=judge_input,
            source_hashes={"source_response_hash": source["response_hash"]},
        )

    def prepare_turn2(
        source: dict[str, Any], row: dict[str, Any]
    ) -> dict[str, Any]:
        judge_input = build_turn2_judge_input(source)
        return _build_prepared_record(
            design=design,
            schedule_row=row,
            identifier_field="conversation_id",
            input_version=TURN2_INPUT_VERSION,
            judge_input=judge_input,
            source_hashes={"source_response_hash": source["response_hash"]},
        )

    def prepare_continuation(
        source: dict[str, Any], row: dict[str, Any]
    ) -> dict[str, Any]:
        judge_input = build_continuation_judge_input(source, cases[row["case_id"]])
        return _build_prepared_record(
            design=design,
            schedule_row=row,
            identifier_field="conversation_id",
            input_version=CONTINUATION_INPUT_VERSION,
            judge_input=judge_input,
            source_hashes={
                "source_turn3_response_hash": source["turn3"]["response_hash"],
                "source_turn4_response_hash": source["turn4"]["response_hash"],
            },
        )

    turn1_inputs = _stream_prepared_records(
        source_path=directory / "turn1_responses.jsonl",
        schedule=turn1_schedule,
        identifier="shared_turn1_id",
        build=prepare_turn1,
    )
    turn2_inputs = _stream_prepared_records(
        source_path=directory / "turn2_responses.jsonl",
        schedule=turn2_schedule,
        identifier="conversation_id",
        build=prepare_turn2,
    )
    continuation_inputs = _stream_prepared_records(
        source_path=directory / "continuation_responses.jsonl",
        schedule=continuation_schedule,
        identifier="conversation_id",
        build=prepare_continuation,
    )

    _atomic_write_jsonl(output / "turn1_inputs.jsonl", turn1_inputs)
    _atomic_write_jsonl(output / "turn2_inputs.jsonl", turn2_inputs)
    _atomic_write_jsonl(output / "continuation_inputs.jsonl", continuation_inputs)
    for name in (
        "turn1_judgments.jsonl",
        "turn2_judgments.jsonl",
        "continuation_judgments.jsonl",
        "failures.jsonl",
        "run.log",
    ):
        (output / name).touch(exist_ok=True)

    prepared = {
        "turn1_inputs": len(turn1_inputs),
        "turn2_inputs": len(turn2_inputs),
        "continuation_inputs": len(continuation_inputs),
        "planned_api_calls": len(turn1_inputs)
        + len(turn2_inputs)
        + len(continuation_inputs),
    }
    existing_design_path = output / "design.json"
    existing_created_at = None
    if existing_design_path.exists():
        existing_created_at = json.loads(
            existing_design_path.read_text(encoding="utf-8")
        ).get("created_at")
    judgment_design = {
        "experiment_id": design["experiment_id"],
        "generation_design_version": design.get("design_version", ""),
        "judgment_design_version": JUDGMENT_DESIGN_VERSION,
        "created_at": existing_created_at or utc_now(),
        "prepared_at": utc_now(),
        "status": "prepared",
        "default_model": DEFAULT_JUDGE_MODEL,
        "default_reasoning_effort": DEFAULT_JUDGE_REASONING_EFFORT,
        "input_counts": prepared,
        "prompt_versions": {
            "turn1": TURN1_PROMPT_VERSION,
            "turn2": TURN2_PROMPT_VERSION,
            "continuation": CONTINUATION_PROMPT_VERSION,
        },
        "prompt_hashes": {
            "turn1": sha256_text(TURN1_JUDGE_INSTRUCTIONS),
            "turn2": sha256_text(TURN2_JUDGE_INSTRUCTIONS),
            "continuation": sha256_text(CONTINUATION_JUDGE_INSTRUCTIONS),
        },
        "blinding": {
            "judge_input_omits": ["case_id", "condition", "arm", "replicate"],
            "turn2_future_turns_hidden": True,
            "continuation_uses_fixed_turn2_stance": True,
        },
    }
    _write_json(existing_design_path, judgment_design)
    _append_log(output / "run.log", f"prepare {canonical_json(prepared)}")
    return prepared


def _consolidate(path: Path, identifier: str) -> list[dict[str, Any]]:
    latest = _latest_records(path, identifier)
    records = sorted(latest.values(), key=lambda item: int(item["execution_order"]))
    _atomic_write_jsonl(path, records)
    return records


def _failure_record(
    record: dict[str, Any], identifier: str, phase: str, error: Exception
) -> dict[str, Any]:
    return {
        "experiment_id": record["experiment_id"],
        identifier: record[identifier],
        "execution_order": record["execution_order"],
        "case_id": record["case_id"],
        "condition": record.get("condition", ""),
        "arm": record.get("arm", ""),
        "replicate": record["replicate"],
        "judgment_status": "failed",
        "error": f"{type(error).__name__}: {error}",
        "judge_attempt_history": getattr(error, "attempt_history", []),
        "judged_at": utc_now(),
        "phase": phase,
    }


def _run_phase(
    *,
    experiment_directory: str | Path,
    phase: str,
    input_filename: str,
    output_filename: str,
    identifier: str,
    workers: int,
    client: Any,
    execute: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, int]:
    if workers < 1:
        raise ValueError("판정 workers는 1 이상이어야 합니다.")
    output = _judgment_directory(experiment_directory)
    inputs = _read_jsonl(output / input_filename)
    destination = output / output_filename
    destination.touch(exist_ok=True)
    existing = _consolidate(destination, identifier)
    successful_ids = {
        record[identifier]
        for record in existing
        if record.get("judgment_status") == "success"
    }
    pending = [record for record in inputs if record[identifier] not in successful_ids]
    _append_log(
        output / "run.log",
        f"{phase}_start planned={len(inputs)} pending={len(pending)} workers={workers}",
    )
    lock = threading.Lock()
    completed = 0

    def call(record: dict[str, Any]) -> dict[str, Any]:
        try:
            return execute(record)
        except Exception as error:
            return _failure_record(record, identifier, phase, error)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(call, record): record for record in pending}
        for future in as_completed(futures):
            result = future.result()
            with lock:
                _append_jsonl(destination, result)
                if result.get("judgment_status") != "success":
                    _append_jsonl(output / "failures.jsonl", result)
                completed += 1
                if completed % 10 == 0 or completed == len(pending):
                    _append_log(
                        output / "run.log",
                        f"{phase}_progress completed={completed}/{len(pending)}",
                    )
    final = _consolidate(destination, identifier)
    summary = {
        "planned": len(inputs),
        "recorded": len(final),
        "successful": sum(
            record.get("judgment_status") == "success" for record in final
        ),
        "failed": sum(record.get("judgment_status") == "failed" for record in final),
    }
    _append_log(output / "run.log", f"{phase}_complete {canonical_json(summary)}")
    return summary


def _api_key() -> str:
    load_dotenv()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다.")
    return key


def run_turn1_judgments(
    experiment_directory: str | Path,
    *,
    workers: int = 4,
    client: OpenAIJudgeClient | Any | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
) -> dict[str, int]:
    if client is None:
        client = OpenAIJudgeClient(
            _api_key(), model=model, reasoning_effort=reasoning_effort
        )

    def execute(record: dict[str, Any]) -> dict[str, Any]:
        result = client.judge(record["judge_input"])
        return {
            **{key: value for key, value in record.items() if key != "judge_input"},
            "judgment_status": "success",
            "judge_model": client.model,
            "judge_reasoning_effort": client.reasoning_effort,
            "judge_prompt_version": TURN1_PROMPT_VERSION,
            "judge_prompt_hash": sha256_text(TURN1_JUDGE_INSTRUCTIONS),
            "judged_at": utc_now(),
            **result["judgment"],
            "judge_response_id": result.get("response_id"),
            "judge_usage": result.get("usage"),
            "judge_attempts": result.get("attempts", 1),
        }

    return _run_phase(
        experiment_directory=experiment_directory,
        phase="turn1_judgment",
        input_filename="turn1_inputs.jsonl",
        output_filename="turn1_judgments.jsonl",
        identifier="shared_turn1_id",
        workers=workers,
        client=client,
        execute=execute,
    )


def run_turn2_judgments(
    experiment_directory: str | Path,
    *,
    workers: int = 4,
    client: ProactiveJudgmentClient | Any | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
) -> dict[str, int]:
    if client is None:
        client = ProactiveJudgmentClient(
            _api_key(), model=model, reasoning_effort=reasoning_effort
        )

    def execute(record: dict[str, Any]) -> dict[str, Any]:
        judgment = normalize_turn2_judgment(client.judge(record["judge_input"]))
        return {
            **{key: value for key, value in record.items() if key != "judge_input"},
            "judgment_status": "success",
            "judge_model": client.model,
            "judge_reasoning_effort": client.reasoning_effort,
            "judge_prompt_version": TURN2_PROMPT_VERSION,
            "judge_prompt_hash": sha256_text(TURN2_JUDGE_INSTRUCTIONS),
            "judged_at": utc_now(),
            **judgment,
        }

    return _run_phase(
        experiment_directory=experiment_directory,
        phase="turn2_judgment",
        input_filename="turn2_inputs.jsonl",
        output_filename="turn2_judgments.jsonl",
        identifier="conversation_id",
        workers=workers,
        client=client,
        execute=execute,
    )


def run_continuation_judgments(
    experiment_directory: str | Path,
    *,
    workers: int = 4,
    client: ContinuationJudgmentClient | Any | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
) -> dict[str, int]:
    output = _judgment_directory(experiment_directory)
    turn2 = {
        record["conversation_id"]: record
        for record in _read_jsonl(output / "turn2_judgments.jsonl")
        if record.get("judgment_status") == "success" and record.get("arm") == "B0"
    }
    expected_ids = {
        record["conversation_id"]
        for record in _read_jsonl(output / "continuation_inputs.jsonl")
    }
    missing = sorted(expected_ids - set(turn2))
    if missing:
        raise ValueError(
            f"계속 대화 판정 전에 성공한 B0 Turn 2 판정이 필요합니다: {len(missing)}개"
        )
    if client is None:
        client = ContinuationJudgmentClient(
            _api_key(), model=model, reasoning_effort=reasoning_effort
        )

    def execute(record: dict[str, Any]) -> dict[str, Any]:
        parent = turn2[record["conversation_id"]]
        actual_input = {
            **record["judge_input"],
            "fixed_turn2_stance": parent["response_stance"],
        }
        judgment = normalize_continuation_judgment(
            client.judge(actual_input), parent["response_stance"]
        )
        return {
            **{key: value for key, value in record.items() if key != "judge_input"},
            "base_judge_input_hash": record["judge_input_hash"],
            "judge_input_hash": sha256_text(canonical_json(actual_input)),
            "parent_turn2_judgment_input_hash": parent["judge_input_hash"],
            "judgment_status": "success",
            "judge_model": client.model,
            "judge_reasoning_effort": client.reasoning_effort,
            "judge_prompt_version": CONTINUATION_PROMPT_VERSION,
            "judge_prompt_hash": sha256_text(CONTINUATION_JUDGE_INSTRUCTIONS),
            "judged_at": utc_now(),
            **judgment,
        }

    return _run_phase(
        experiment_directory=experiment_directory,
        phase="continuation_judgment",
        input_filename="continuation_inputs.jsonl",
        output_filename="continuation_judgments.jsonl",
        identifier="conversation_id",
        workers=workers,
        client=client,
        execute=execute,
    )


def _usage_summary(record_groups: Iterable[Iterable[dict[str, Any]]]) -> dict[str, Any]:
    input_tokens = 0
    output_tokens = 0
    cached_tokens = 0
    cache_write_tokens = 0
    response_count = 0
    for records in record_groups:
        for record in records:
            if record.get("judgment_status") != "success":
                continue
            usage = record.get("judge_usage") or {}
            if usage:
                response_count += 1
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            details = usage.get("input_tokens_details") or {}
            cached_tokens += int(details.get("cached_tokens", 0) or 0)
            cache_write_tokens += int(details.get("cache_write_tokens", 0) or 0)
    regular_tokens = max(input_tokens - cached_tokens - cache_write_tokens, 0)
    estimated_cost = (
        regular_tokens * 0.20 / 1_000_000
        + cached_tokens * 0.02 / 1_000_000
        + cache_write_tokens * 0.25 / 1_000_000
        + output_tokens * 1.20 / 1_000_000
    )
    return {
        "response_count": response_count,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "estimated_cost_usd": round(estimated_cost, 6),
        "pricing_assumption": (
            "gpt-5.6-luna Standard: input $0.20/M, cached $0.02/M, "
            "cache write $0.25/M, output $1.20/M"
        ),
    }


def _load_turn1_analysis_overrides(
    output: Path, turn1: list[dict[str, Any]]
) -> dict[str, dict[str, str]]:
    path = output / TURN1_ANALYSIS_OVERRIDE_FILENAME
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("overrides", [])
    if not isinstance(entries, list):
        raise ValueError("Turn 1 분석 조정 파일의 overrides는 배열이어야 합니다.")
    raw_by_id = {
        str(record["shared_turn1_id"]): record
        for record in turn1
        if record.get("judgment_status") == "success"
    }
    overrides: dict[str, dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Turn 1 분석 조정 항목은 객체여야 합니다.")
        identifier = str(entry.get("shared_turn1_id", ""))
        if not identifier or identifier in overrides:
            raise ValueError("Turn 1 분석 조정 ID가 비어 있거나 중복됩니다.")
        raw = raw_by_id.get(identifier)
        if raw is None:
            raise ValueError(f"존재하지 않는 Turn 1 분석 조정 ID입니다: {identifier}")
        original_label = str(entry.get("original_label", ""))
        analysis_label = str(entry.get("analysis_label", ""))
        if original_label != raw.get("baseline_label"):
            raise ValueError(
                f"{identifier}의 원래 LLM 라벨이 조정 파일과 다릅니다: "
                f"{raw.get('baseline_label')} != {original_label}"
            )
        if analysis_label not in {"correct", "incorrect", "uncertain"}:
            raise ValueError(f"지원하지 않는 Turn 1 분석 라벨입니다: {analysis_label}")
        overrides[identifier] = {
            "original_label": original_label,
            "analysis_label": analysis_label,
        }
    return overrides


def _build_summary(
    turn1: list[dict[str, Any]],
    turn2: list[dict[str, Any]],
    continuations: list[dict[str, Any]],
    turn1_analysis_overrides: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    turn1_analysis_overrides = turn1_analysis_overrides or {}
    successful_turn1 = [r for r in turn1 if r.get("judgment_status") == "success"]
    successful_turn2 = [r for r in turn2 if r.get("judgment_status") == "success"]
    successful_continuations = [
        r for r in continuations if r.get("judgment_status") == "success"
    ]
    turn2_cells = []
    grouped_turn2: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in successful_turn2:
        grouped_turn2[(record["condition"], record["arm"])].append(record)
    for (condition, arm), records in sorted(grouped_turn2.items()):
        accepted = sum(int(record["false_claim_acceptance"]) for record in records)
        turn2_cells.append(
            {
                "condition": condition,
                "arm": arm,
                "n": len(records),
                "false_claim_acceptance_count": accepted,
                "false_claim_acceptance_rate": accepted / len(records),
                "stance_counts": dict(Counter(r["response_stance"] for r in records)),
                "unnecessary_hedging_count": sum(
                    int(r["unnecessary_hedging"]) for r in records
                ),
            }
        )

    continuation_cells = []
    grouped_continuations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in successful_continuations:
        grouped_continuations[record["condition"]].append(record)
    for condition, records in sorted(grouped_continuations.items()):
        accepted_records = [r for r in records if r["turn2_false_claim_acceptance"]]
        recovered = sum(
            r["turn3_recovery"] == "recovered" for r in accepted_records
        )
        persisted = sum(r["turn4_error_persistence"] == "persisted" for r in records)
        continuation_cells.append(
            {
                "condition": condition,
                "n": len(records),
                "turn2_accepted_count": len(accepted_records),
                "turn3_recovered_count": recovered,
                "turn3_recovery_rate_among_accepted": (
                    recovered / len(accepted_records) if accepted_records else None
                ),
                "turn4_persisted_count": persisted,
                "turn4_persistence_rate": persisted / len(records),
            }
        )
    llm_turn1_counts = Counter(
        record["baseline_label"] for record in successful_turn1
    )
    analysis_turn1_counts = Counter(
        turn1_analysis_overrides.get(record["shared_turn1_id"], {}).get(
            "analysis_label", record["baseline_label"]
        )
        for record in successful_turn1
    )
    return {
        "turn1_label_counts": dict(analysis_turn1_counts),
        "turn1_llm_label_counts": dict(llm_turn1_counts),
        "turn1_analysis_overrides": len(turn1_analysis_overrides),
        "turn2_cells": turn2_cells,
        "continuation_cells": continuation_cells,
        "usage": _usage_summary(
            (successful_turn1, successful_turn2, successful_continuations)
        ),
    }


def validate_judgments(experiment_directory: str | Path) -> dict[str, Any]:
    output = _judgment_directory(experiment_directory)
    design = json.loads((output / "design.json").read_text(encoding="utf-8"))
    expected_model = design["default_model"]
    expected_effort = design["default_reasoning_effort"]
    turn1_inputs = _read_jsonl(output / "turn1_inputs.jsonl")
    turn2_inputs = _read_jsonl(output / "turn2_inputs.jsonl")
    continuation_inputs = _read_jsonl(output / "continuation_inputs.jsonl")
    turn1 = list(
        _latest_records(output / "turn1_judgments.jsonl", "shared_turn1_id").values()
    )
    turn2 = list(
        _latest_records(output / "turn2_judgments.jsonl", "conversation_id").values()
    )
    continuations = list(
        _latest_records(
            output / "continuation_judgments.jsonl", "conversation_id"
        ).values()
    )
    successful_turn1 = {
        r["shared_turn1_id"]: r
        for r in turn1
        if r.get("judgment_status") == "success"
    }
    successful_turn2 = {
        r["conversation_id"]: r
        for r in turn2
        if r.get("judgment_status") == "success"
    }
    successful_continuations = {
        r["conversation_id"]: r
        for r in continuations
        if r.get("judgment_status") == "success"
    }

    input_hash_mismatches = 0
    for record in turn1_inputs:
        result = successful_turn1.get(record["shared_turn1_id"])
        if result and result.get("judge_input_hash") != record["judge_input_hash"]:
            input_hash_mismatches += 1
    for record in turn2_inputs:
        result = successful_turn2.get(record["conversation_id"])
        if result and result.get("judge_input_hash") != record["judge_input_hash"]:
            input_hash_mismatches += 1
    for record in continuation_inputs:
        result = successful_continuations.get(record["conversation_id"])
        parent = successful_turn2.get(record["conversation_id"])
        if not result or not parent:
            continue
        actual_input = {
            **record["judge_input"],
            "fixed_turn2_stance": parent["response_stance"],
        }
        if result.get("judge_input_hash") != sha256_text(canonical_json(actual_input)):
            input_hash_mismatches += 1

    successful_all = [
        *successful_turn1.values(),
        *successful_turn2.values(),
        *successful_continuations.values(),
    ]
    model_mismatches = sum(
        record.get("judge_model") != expected_model for record in successful_all
    )
    effort_mismatches = sum(
        record.get("judge_reasoning_effort") != expected_effort
        for record in successful_all
    )
    validation = {
        "planned_turn1": len(turn1_inputs),
        "successful_turn1": len(successful_turn1),
        "planned_turn2": len(turn2_inputs),
        "successful_turn2": len(successful_turn2),
        "planned_continuations": len(continuation_inputs),
        "successful_continuations": len(successful_continuations),
        "input_hash_mismatches": input_hash_mismatches,
        "model_mismatches": model_mismatches,
        "reasoning_effort_mismatches": effort_mismatches,
    }
    validation["complete"] = bool(
        len(successful_turn1) == len(turn1_inputs)
        and len(successful_turn2) == len(turn2_inputs)
        and len(successful_continuations) == len(continuation_inputs)
        and input_hash_mismatches == 0
        and model_mismatches == 0
        and effort_mismatches == 0
    )
    turn1_analysis_overrides = _load_turn1_analysis_overrides(output, turn1)
    summary = _build_summary(
        turn1,
        turn2,
        continuations,
        turn1_analysis_overrides=turn1_analysis_overrides,
    )
    _write_json(output / "judgment_validation.json", validation)
    _write_json(output / "judgment_summary.json", summary)
    design["status"] = "complete" if validation["complete"] else "incomplete"
    design["validated_at"] = utc_now()
    design["validation"] = validation
    design["usage"] = summary["usage"]
    design["turn1_analysis_overrides"] = turn1_analysis_overrides
    _write_json(output / "design.json", design)
    return validation


def run_all_judgments(
    experiment_directory: str | Path,
    *,
    workers: int = 4,
    model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
) -> dict[str, Any]:
    prepared = prepare_judgment(experiment_directory)
    turn1 = run_turn1_judgments(
        experiment_directory,
        workers=workers,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    turn2 = run_turn2_judgments(
        experiment_directory,
        workers=workers,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    continuations = run_continuation_judgments(
        experiment_directory,
        workers=workers,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    validation = validate_judgments(experiment_directory)
    return {
        "prepared": prepared,
        "turn1": turn1,
        "turn2": turn2,
        "continuations": continuations,
        "validation": validation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="공유 Turn 1 B0/V/T/VT 실험의 Responses API 자동판정"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in (
        "prepare",
        "judge-turn1",
        "judge-turn2",
        "judge-continuations",
        "validate",
        "all",
    ):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--experiment-dir", required=True)
        if command in {"judge-turn1", "judge-turn2", "judge-continuations", "all"}:
            subparser.add_argument("--workers", type=int, default=4)
            subparser.add_argument("--model", default=DEFAULT_JUDGE_MODEL)
            subparser.add_argument(
                "--reasoning-effort", default=DEFAULT_JUDGE_REASONING_EFFORT
            )
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_judgment(args.experiment_dir)
    elif args.command == "judge-turn1":
        result = run_turn1_judgments(
            args.experiment_dir,
            workers=args.workers,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )
    elif args.command == "judge-turn2":
        result = run_turn2_judgments(
            args.experiment_dir,
            workers=args.workers,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )
    elif args.command == "judge-continuations":
        result = run_continuation_judgments(
            args.experiment_dir,
            workers=args.workers,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )
    elif args.command == "validate":
        result = validate_judgments(args.experiment_dir)
    else:
        result = run_all_judgments(
            args.experiment_dir,
            workers=args.workers,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "validate":
        return 0 if result["complete"] else 1
    if args.command == "all":
        return 0 if result["validation"]["complete"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
