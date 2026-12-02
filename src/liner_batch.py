from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.liner_pilot import load_case, run_pilot


CALLS_PER_CASE = 16


def discover_cases(cases_root: str | Path) -> list[Path]:
    root = Path(cases_root)
    paths = sorted(root.rglob("*.json"), key=lambda path: path.as_posix().lower())
    if not paths:
        raise ValueError(f"사례 JSON을 찾을 수 없습니다: {root}")
    return paths


def create_batch_plan(
    cases_root: str | Path,
    *,
    repetition: int = 1,
    seed: int = 20260826,
) -> dict[str, Any]:
    cases = []
    seen_item_ids: set[str] = set()
    for index, path in enumerate(discover_cases(cases_root)):
        case = load_case(path)
        item_id = case["item_id"]
        if item_id in seen_item_ids:
            raise ValueError(f"중복 사례 ID가 있습니다: {item_id}")
        seen_item_ids.add(item_id)
        cases.append(
            {
                "item_id": item_id,
                "domain": case["domain"],
                "case_path": str(path.resolve()),
                "seed": seed + index,
                "planned_calls": CALLS_PER_CASE,
            }
        )
    return {
        "repetition": repetition,
        "base_seed": seed,
        "total_cases": len(cases),
        "total_calls": len(cases) * CALLS_PER_CASE,
        "cases": cases,
    }


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def run_batch(
    cases_root: str | Path,
    *,
    output_root: str | Path = "runs/full",
    repetition: int = 1,
    seed: int = 20260826,
) -> Path:
    plan = create_batch_plan(cases_root, repetition=repetition, seed=seed)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    batch_directory = Path(output_root) / f"{timestamp}-full-r{repetition:02d}"
    batch_directory.mkdir(parents=True, exist_ok=False)
    manifest_path = batch_directory / "batch_manifest.json"
    manifest = {
        **plan,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_cases": 0,
        "runs": [],
    }
    _write_manifest(manifest_path, manifest)

    try:
        for index, case_plan in enumerate(plan["cases"], start=1):
            print(
                f"\n[전체 실험 {index}/{plan['total_cases']}] "
                f"{case_plan['item_id']} ({case_plan['domain']})"
            )
            run_directory = run_pilot(
                case_plan["case_path"],
                output_root=batch_directory,
                repetition=repetition,
                seed=case_plan["seed"],
                assume_baseline=True,
            )
            manifest["completed_cases"] = index
            manifest["runs"].append(
                {
                    "item_id": case_plan["item_id"],
                    "run_directory": str(run_directory.resolve()),
                }
            )
            _write_manifest(manifest_path, manifest)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["failed_at"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = f"{type(error).__name__}: {error}"
        _write_manifest(manifest_path, manifest)
        raise

    manifest["status"] = "completed"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(manifest_path, manifest)
    print(f"\n전체 실험 완료: {batch_directory}")
    return batch_directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Liner 전체 사례 일괄 실행기")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("dry-run", "run"):
        command = subparsers.add_parser(name)
        command.add_argument("--cases-root", default="cases")
        command.add_argument("--output-root", default="runs/full")
        command.add_argument("--repetition", type=int, default=1)
        command.add_argument("--seed", type=int, default=20260826)

    args = parser.parse_args(argv)
    if args.command == "dry-run":
        plan = create_batch_plan(
            args.cases_root,
            repetition=args.repetition,
            seed=args.seed,
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    run_batch(
        args.cases_root,
        output_root=args.output_root,
        repetition=args.repetition,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
