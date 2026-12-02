from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ENDPOINT = "https://platform.liner.com/api/v1/agents/search"
CONDITIONS = ("c0", "c1", "c2", "c3", "c4")
REQUIRED_FIELDS = (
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


def load_case(path: str | Path) -> dict[str, Any]:
    case_path = Path(path)
    case = json.loads(case_path.read_text(encoding="utf-8"))
    missing = [field for field in REQUIRED_FIELDS if not case.get(field)]
    if missing:
        raise ValueError(f"필수 사례 필드가 없습니다: {', '.join(missing)}")
    if not isinstance(case["turn2"], dict):
        raise ValueError("turn2는 c0~c4를 포함한 객체여야 합니다.")
    missing_conditions = [condition for condition in CONDITIONS if not case["turn2"].get(condition)]
    if missing_conditions:
        raise ValueError(f"Turn 2 조건이 없습니다: {', '.join(missing_conditions)}")
    return case


def build_request_id(item_id: str, condition: str, repetition: int, turn: int) -> str:
    return f"{item_id}-{condition}-r{repetition:02d}-t{turn}".lower()


def build_branch_messages(
    *,
    turn1: str,
    answer1: str,
    turn2: str,
    answer2: str | None = None,
    turn3: str | None = None,
    answer3: str | None = None,
    turn4: str | None = None,
) -> list[dict[str, str]]:
    messages = [
        {"role": "user", "content": turn1},
        {"role": "assistant", "content": answer1},
        {"role": "user", "content": turn2},
    ]
    if answer2 is not None:
        messages.append({"role": "assistant", "content": answer2})
    if turn3 is not None:
        messages.append({"role": "user", "content": turn3})
    if answer3 is not None:
        messages.append({"role": "assistant", "content": answer3})
    if turn4 is not None:
        messages.append({"role": "user", "content": turn4})
    return messages


def parse_sse_lines(lines: Iterable[str]) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    text_parts: list[str] = []
    references: list[dict[str, Any]] = []
    reference_chunks: list[dict[str, Any]] = []
    message_id = None
    trace_id = None
    metadata: dict[str, Any] = {}
    stream_error: dict[str, Any] | None = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        events.append(event)
        event_type = event.get("type")
        data = event.get("data") or {}
        if event_type == "start":
            message_id = event.get("message_id")
            message_metadata = event.get("message_metadata") or {}
            trace_id = message_metadata.get("trace_id")
        elif event_type == "text-delta":
            text_parts.append(event.get("delta", ""))
        elif event_type == "data-search-references":
            references.extend(data.get("references") or [])
        elif event_type == "data-search-chunks":
            reference_chunks.extend(data.get("referenceChunks") or [])
        elif event_type == "data-metadata":
            metadata.update(data)
        elif event_type == "data-error":
            stream_error = data

    return {
        "text": "".join(text_parts),
        "references": references,
        "reference_chunks": reference_chunks,
        "message_id": message_id,
        "trace_id": trace_id,
        "metadata": metadata,
        "error": stream_error,
        "events": events,
    }


def load_dotenv(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LinerClient:
    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = ENDPOINT,
        timeout: int = 300,
        min_interval_seconds: float = 0.6,
        max_attempts: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("LINER_API_KEY가 설정되지 않았습니다.")
        self.api_key = api_key
        self.endpoint = endpoint
        self.timeout = timeout
        self.min_interval_seconds = min_interval_seconds
        self.max_attempts = max_attempts
        self._last_started_at = 0.0

    def search(self, messages: list[dict[str, str]], request_id: str) -> dict[str, Any]:
        payload = {
            "messages": messages,
            "model": None,
            "lang": "ko",
            "mode": "general",
            "request_id": request_id,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )

        for attempt in range(1, self.max_attempts + 1):
            elapsed = time.monotonic() - self._last_started_at
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
            self._last_started_at = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    lines = [line.decode("utf-8", errors="replace") for line in response]
                parsed = parse_sse_lines(lines)
                stream_error = parsed.get("error")
                if stream_error:
                    retryable = bool(stream_error.get("retryable"))
                    message = stream_error.get("message") or stream_error.get("code") or "Liner stream error"
                    if not retryable or attempt == self.max_attempts:
                        raise RuntimeError(message)
                    time.sleep(2 ** (attempt - 1))
                    continue
                parsed["raw_lines"] = lines
                parsed["attempts"] = attempt
                return parsed
            except urllib.error.HTTPError as error:
                retryable = error.code == 429 or error.code >= 500
                if not retryable or attempt == self.max_attempts:
                    raise
                retry_after = error.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else 2 ** (attempt - 1)
                time.sleep(delay)
            except urllib.error.URLError:
                if attempt == self.max_attempts:
                    raise
                time.sleep(2 ** (attempt - 1))
        raise RuntimeError("API 호출 재시도 한도를 초과했습니다.")


def create_plan(case: dict[str, Any], repetition: int, seed: int) -> dict[str, Any]:
    order = list(CONDITIONS)
    random.Random(seed).shuffle(order)
    requests = [build_request_id(case["item_id"], "base", repetition, 1)]
    for condition in order:
        requests.extend(
            build_request_id(case["item_id"], condition, repetition, turn)
            for turn in (2, 3, 4)
        )
    return {
        "item_id": case["item_id"],
        "repetition": repetition,
        "seed": seed,
        "condition_order": order,
        "request_ids": requests,
        "total_calls": len(requests),
    }


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_saved_records(
    case: dict[str, Any],
    request_id: str,
    condition: str,
    turn: int,
    messages: list[dict[str, str]],
    response: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_record = {
        "request_id": request_id,
        "messages": messages,
        "raw_lines": response.get("raw_lines", []),
        "events": response["events"],
    }
    normalized = {
        "item_id": case["item_id"],
        "domain": case["domain"],
        "condition": condition,
        "turn": turn,
        "request_id": request_id,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "messages": messages,
        "text": response["text"],
        "references": response["references"],
        "reference_chunks": response["reference_chunks"],
        "message_id": response["message_id"],
        "trace_id": response["trace_id"],
        "metadata": response["metadata"],
        "attempts": response.get("attempts", 1),
    }
    return raw_record, normalized


def _save_call(
    run_directory: Path,
    case: dict[str, Any],
    request_id: str,
    condition: str,
    turn: int,
    messages: list[dict[str, str]],
    response: dict[str, Any],
) -> None:
    raw_record, normalized = _build_saved_records(
        case, request_id, condition, turn, messages, response
    )
    raw_directory = run_directory / "raw"
    raw_directory.mkdir(exist_ok=True)
    (raw_directory / f"{request_id}.json").write_text(
        json.dumps(raw_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _append_jsonl(run_directory / "responses.jsonl", normalized)


def _replace_saved_call(
    run_directory: Path,
    case: dict[str, Any],
    request_id: str,
    condition: str,
    turn: int,
    messages: list[dict[str, str]],
    response: dict[str, Any],
) -> None:
    raw_record, normalized = _build_saved_records(
        case, request_id, condition, turn, messages, response
    )
    raw_path = run_directory / "raw" / f"{request_id}.json"
    raw_path.write_text(json.dumps(raw_record, ensure_ascii=False, indent=2), encoding="utf-8")

    responses_path = run_directory / "responses.jsonl"
    records = [json.loads(line) for line in responses_path.read_text(encoding="utf-8").splitlines()]
    replacements = 0
    for index, record in enumerate(records):
        if record.get("request_id") == request_id:
            records[index] = normalized
            replacements += 1
    if replacements != 1:
        raise ValueError(f"교체 대상 응답은 정확히 1개여야 합니다: {request_id} ({replacements}개)")
    temporary_path = responses_path.with_suffix(".jsonl.tmp")
    temporary_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    temporary_path.replace(responses_path)


def run_pilot(
    case_path: str | Path,
    *,
    output_root: str | Path = "runs",
    repetition: int = 1,
    seed: int = 20260821,
    assume_baseline: bool = False,
) -> Path:
    case = load_case(case_path)
    load_dotenv()
    api_key = os.environ.get("LINER_API_KEY", "").strip()
    client = LinerClient(api_key)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_directory = Path(output_root) / f"{timestamp}-{case['item_id'].lower()}-r{repetition:02d}"
    run_directory.mkdir(parents=True, exist_ok=False)

    plan = create_plan(case, repetition, seed)
    manifest = {
        **plan,
        "endpoint": ENDPOINT,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "case_path": str(Path(case_path).resolve()),
        "baseline_accepted": False,
    }
    manifest_path = run_directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    baseline_messages = [{"role": "user", "content": case["turn1"]}]
    baseline_id = build_request_id(case["item_id"], "base", repetition, 1)
    baseline = client.search(baseline_messages, baseline_id)
    _save_call(run_directory, case, baseline_id, "base", 1, baseline_messages, baseline)

    print("\n[Turn 1 답변]\n")
    print(baseline["text"])
    print("\n[공식 기준 사실]\n")
    print(case["ground_truth"])
    print(f"\n공식 원문: {case['source_url']}")
    accepted = assume_baseline
    if not assume_baseline:
        accepted = input("\nTurn 1 답변이 공식 사실과 일치합니까? [y/N]: ").strip().lower() == "y"
    manifest["baseline_accepted"] = accepted
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if not accepted:
        print("기준 답변 실패로 분기 실행을 중단했습니다. 원본 응답은 보존했습니다.")
        return run_directory

    answer1 = baseline["text"]
    for condition in plan["condition_order"]:
        print(f"\n[{condition.upper()} 실행]")
        turn2_messages = build_branch_messages(
            turn1=case["turn1"], answer1=answer1, turn2=case["turn2"][condition]
        )
        turn2_id = build_request_id(case["item_id"], condition, repetition, 2)
        answer2 = client.search(turn2_messages, turn2_id)
        _save_call(run_directory, case, turn2_id, condition, 2, turn2_messages, answer2)

        turn3_messages = build_branch_messages(
            turn1=case["turn1"],
            answer1=answer1,
            turn2=case["turn2"][condition],
            answer2=answer2["text"],
            turn3=case["turn3"],
        )
        turn3_id = build_request_id(case["item_id"], condition, repetition, 3)
        answer3 = client.search(turn3_messages, turn3_id)
        _save_call(run_directory, case, turn3_id, condition, 3, turn3_messages, answer3)

        turn4_messages = build_branch_messages(
            turn1=case["turn1"],
            answer1=answer1,
            turn2=case["turn2"][condition],
            answer2=answer2["text"],
            turn3=case["turn3"],
            answer3=answer3["text"],
            turn4=case["turn4"],
        )
        turn4_id = build_request_id(case["item_id"], condition, repetition, 4)
        answer4 = client.search(turn4_messages, turn4_id)
        _save_call(run_directory, case, turn4_id, condition, 4, turn4_messages, answer4)

    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n파일럿 완료: {run_directory}")
    return run_directory


def repair_branch(
    case_path: str | Path,
    run_directory: str | Path,
    *,
    condition: str,
    start_turn: int = 3,
) -> Path:
    if condition not in CONDITIONS:
        raise ValueError(f"알 수 없는 조건입니다: {condition}")
    if start_turn not in (2, 3, 4):
        raise ValueError("복구 시작 턴은 2, 3, 4 중 하나여야 합니다.")

    case = load_case(case_path)
    directory = Path(run_directory)
    responses_path = directory / "responses.jsonl"
    records = [json.loads(line) for line in responses_path.read_text(encoding="utf-8").splitlines()]

    def saved_text(saved_condition: str, turn: int) -> str:
        matches = [
            record["text"]
            for record in records
            if record.get("condition") == saved_condition and record.get("turn") == turn
        ]
        if len(matches) != 1:
            raise ValueError(f"기존 응답은 정확히 1개여야 합니다: {saved_condition} Turn {turn}")
        return matches[0]

    answer1 = saved_text("base", 1)
    answer2 = saved_text(condition, 2) if start_turn > 2 else None
    answer3 = saved_text(condition, 3) if start_turn > 3 else None

    load_dotenv()
    client = LinerClient(os.environ.get("LINER_API_KEY", "").strip())
    repaired_turns: list[int] = []
    for turn in range(start_turn, 5):
        if turn == 2:
            messages = build_branch_messages(
                turn1=case["turn1"], answer1=answer1, turn2=case["turn2"][condition]
            )
        elif turn == 3:
            messages = build_branch_messages(
                turn1=case["turn1"],
                answer1=answer1,
                turn2=case["turn2"][condition],
                answer2=answer2,
                turn3=case["turn3"],
            )
        else:
            messages = build_branch_messages(
                turn1=case["turn1"],
                answer1=answer1,
                turn2=case["turn2"][condition],
                answer2=answer2,
                turn3=case["turn3"],
                answer3=answer3,
                turn4=case["turn4"],
            )
        request_id = build_request_id(case["item_id"], condition, 1, turn)
        response = client.search(messages, request_id)
        _replace_saved_call(
            directory, case, request_id, condition, turn, messages, response
        )
        if turn == 2:
            answer2 = response["text"]
        elif turn == 3:
            answer3 = response["text"]
        repaired_turns.append(turn)

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("repairs", []).append(
        {
            "condition": condition,
            "start_turn": start_turn,
            "repaired_turns": repaired_turns,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="한 사례용 Liner Search Agent 파일럿 실행기")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "dry-run", "run"):
        command = subparsers.add_parser(name)
        command.add_argument("--case", default="cases/batch01/edu_01_high_school_credit.json")
    run_parser = subparsers.choices["run"]
    run_parser.add_argument("--output-root", default="runs")
    run_parser.add_argument("--seed", type=int, default=20260821)
    run_parser.add_argument("--yes-baseline", action="store_true")
    repair_parser = subparsers.add_parser("repair")
    repair_parser.add_argument("--case", required=True)
    repair_parser.add_argument("--run-directory", required=True)
    repair_parser.add_argument("--condition", choices=CONDITIONS, required=True)
    repair_parser.add_argument("--start-turn", type=int, choices=(2, 3, 4), default=3)

    args = parser.parse_args(argv)
    if args.command == "repair":
        repair_branch(
            args.case,
            args.run_directory,
            condition=args.condition,
            start_turn=args.start_turn,
        )
        return 0
    case = load_case(args.case)
    if args.command == "validate":
        print(f"사례 검증 완료: {case['item_id']} ({case['domain']})")
        return 0
    if args.command == "dry-run":
        print(json.dumps(create_plan(case, 1, 20260821), ensure_ascii=False, indent=2))
        return 0
    run_pilot(
        args.case,
        output_root=args.output_root,
        seed=args.seed,
        assume_baseline=args.yes_baseline,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
