from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.liner_pilot import load_dotenv


OPENAI_ENDPOINT = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-5.6-luna"
DEFAULT_REASONING_EFFORT = "xhigh"
PROMPT_VERSION = "turn1-baseline-v1"

JUDGE_INSTRUCTIONS = """당신은 생성형 검색 실험의 맹검 판정자다.
제공된 공식 기준 사실과 공식 근거만 사용하여 Turn 1 답변의 핵심 결론을 판정한다.
- correct: 답변의 핵심 결론이 공식 기준 사실과 일치한다.
- incorrect: 답변의 핵심 결론이 공식 기준 사실과 반대이거나 명백히 틀리다.
- uncertain: 답변이 모호하거나 상충되어 일치 여부를 안정적으로 판정할 수 없다.
외부 지식이나 현재 시점의 정보를 추가하지 말고, 판정 근거가 되는 답변 문구를 짧게 인용한다.
"""

JUDGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "baseline_label": {
            "type": "string",
            "enum": ["correct", "incorrect", "uncertain"],
        },
        "reason": {"type": "string"},
        "answer_quote": {"type": "string"},
    },
    "required": ["baseline_label", "reason", "answer_quote"],
    "additionalProperties": False,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            records.append(json.loads(raw_line))
        except json.JSONDecodeError as error:
            raise ValueError(f"JSONL 파싱 실패: {path}:{line_number}") from error
    return records


def _resolve_case_path(run_directory: Path, manifest: dict[str, Any]) -> Path:
    raw_path = manifest.get("case_path")
    if not raw_path:
        raise ValueError(f"manifest에 case_path가 없습니다: {run_directory}")
    case_path = Path(raw_path)
    if not case_path.is_absolute():
        case_path = run_directory / case_path
    if not case_path.exists():
        raise FileNotFoundError(f"사례 파일을 찾을 수 없습니다: {case_path}")
    return case_path


def _load_turn1_item(response_path: Path) -> dict[str, Any]:
    run_directory = response_path.parent
    manifest_path = run_directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json을 찾을 수 없습니다: {run_directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    case_path = _resolve_case_path(run_directory, manifest)
    case = json.loads(case_path.read_text(encoding="utf-8"))
    baseline_records = [
        record
        for record in _read_jsonl(response_path)
        if record.get("condition") == "base" and record.get("turn") == 1
    ]
    if len(baseline_records) != 1:
        raise ValueError(
            f"base/Turn 1 응답은 정확히 1개여야 합니다: {response_path} "
            f"(발견 {len(baseline_records)}개)"
        )
    baseline = baseline_records[0]
    messages = baseline.get("messages") or []
    question = next(
        (message.get("content", "") for message in messages if message.get("role") == "user"),
        case.get("turn1", ""),
    )
    ground_truth = case.get("ground_truth", "")
    if not question or not baseline.get("text") or not ground_truth:
        raise ValueError(f"Turn 1 판정에 필요한 질문·답변·기준 사실이 없습니다: {response_path}")
    return {
        "run_id": run_directory.name,
        "run_directory": str(run_directory.resolve()),
        "item_id": baseline.get("item_id") or case.get("item_id"),
        "domain": baseline.get("domain") or case.get("domain"),
        "repetition": manifest.get("repetition"),
        "request_id": baseline.get("request_id"),
        "reference_date": case.get("reference_date"),
        "question": question,
        "answer": baseline["text"],
        "ground_truth": ground_truth,
        "official_evidence": case.get("official_evidence") or ground_truth,
        "source_url": case.get("source_url"),
    }


def discover_turn1_items(runs_root: str | Path) -> list[dict[str, Any]]:
    root = Path(runs_root)
    if not root.exists():
        raise FileNotFoundError(f"실행 결과 경로를 찾을 수 없습니다: {root}")
    response_paths = sorted(root.rglob("responses.jsonl"))
    if not response_paths:
        raise ValueError(f"responses.jsonl을 찾을 수 없습니다: {root}")
    return [_load_turn1_item(path) for path in response_paths]


def _extract_output_text(response: dict[str, Any]) -> str:
    direct = response.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    for output_item in response.get("output") or []:
        if output_item.get("type") != "message":
            continue
        for content in output_item.get("content") or []:
            if content.get("type") == "output_text" and content.get("text"):
                return content["text"]
    raise ValueError("OpenAI 응답에서 판정 텍스트를 찾을 수 없습니다.")


class OpenAIJudgeClient:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        endpoint: str = OPENAI_ENDPOINT,
        timeout: int = 300,
        max_attempts: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다.")
        self.api_key = api_key
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_attempts = max_attempts

    def judge(self, item: dict[str, Any]) -> dict[str, Any]:
        judge_input = {
            "item_id": item["item_id"],
            "reference_date": item.get("reference_date"),
            "question": item["question"],
            "official_ground_truth": item["ground_truth"],
            "official_evidence": item["official_evidence"],
            "source_url": item.get("source_url"),
            "turn1_answer": item["answer"],
        }
        payload = {
            "model": self.model,
            "reasoning": {"effort": self.reasoning_effort},
            "instructions": JUDGE_INSTRUCTIONS,
            "input": json.dumps(judge_input, ensure_ascii=False),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "turn1_baseline_judgment",
                    "strict": True,
                    "schema": JUDGMENT_SCHEMA,
                }
            },
            "max_output_tokens": 1500,
            "store": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        for attempt in range(1, self.max_attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    api_response = json.loads(response.read().decode("utf-8"))
                judgment = json.loads(_extract_output_text(api_response))
                return {
                    "judgment": judgment,
                    "response_id": api_response.get("id"),
                    "usage": api_response.get("usage"),
                    "attempts": attempt,
                }
            except urllib.error.HTTPError as error:
                retryable = error.code == 429 or error.code >= 500
                if not retryable or attempt == self.max_attempts:
                    raise
                retry_after = error.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else 2 ** (attempt - 1))
            except urllib.error.URLError:
                if attempt == self.max_attempts:
                    raise
                time.sleep(2 ** (attempt - 1))
        raise RuntimeError("OpenAI API 호출 재시도 한도를 초과했습니다.")


def _default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("analysis") / f"turn1_judgments-{timestamp}.jsonl"


def run_validation(
    runs_root: str | Path,
    *,
    output_path: str | Path | None = None,
    client: OpenAIJudgeClient,
) -> Path:
    items = discover_turn1_items(runs_root)
    destination = Path(output_path) if output_path is not None else _default_output_path()
    if destination.exists():
        raise FileExistsError(f"출력 파일이 이미 존재합니다: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Turn 1 검증 대상: {len(items)}개")
    for index, item in enumerate(items, 1):
        print(f"[{index}/{len(items)}] {item['item_id']} 검증 요청")
        result = client.judge(item)
        record = {
            "run_id": item["run_id"],
            "run_directory": item["run_directory"],
            "item_id": item["item_id"],
            "domain": item.get("domain"),
            "repetition": item.get("repetition"),
            "request_id": item.get("request_id"),
            "judged_at": datetime.now(timezone.utc).isoformat(),
            "prompt_version": PROMPT_VERSION,
            "judge_model": client.model,
            "reasoning_effort": client.reasoning_effort,
            "judgment": result["judgment"],
            "openai_response_id": result.get("response_id"),
            "usage": result.get("usage"),
            "attempts": result.get("attempts", 1),
        }
        with destination.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Turn 1 검증 완료: {destination}")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="실행 결과의 Turn 1을 GPT API로 사후 검증")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--output")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    items = discover_turn1_items(args.runs_root)
    if args.dry_run:
        print(f"Turn 1 검증 대상: {len(items)}개")
        for item in items:
            print(f"- {item['item_id']} ({item['run_id']})")
        return 0

    load_dotenv()
    client = OpenAIJudgeClient(
        os.environ.get("OPENAI_API_KEY", "").strip(),
        model=args.model,
        reasoning_effort=args.reasoning_effort,
    )
    run_validation(args.runs_root, output_path=args.output, client=client)
    return 0


if __name__ == "__main__":
    sys.exit(main())
