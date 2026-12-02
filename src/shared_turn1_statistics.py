"""Case-clustered paired statistics for the shared Turn 1 B0/V/T/VT experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable


CONDITIONS = ("c0", "c1")
ARMS = ("B0", "V", "T", "VT")
INTERVENTION_ARMS = ("T", "V", "VT")
PRIMARY_OUTCOME = "false_claim_acceptance"
PRIMARY_EFFECT_LABEL = "개입 분기 수용율 - B0 수용율"
SECONDARY_EFFECT_LABEL = "수용율 차이"
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_RANDOM_SEED = 20260903
ANALYSIS_VERSION = "shared-turn1-case-cluster-statistics-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(seed: int, *parts: str) -> int:
    suffix = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8]
    return seed + int(suffix, 16)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                records.append(json.loads(text))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name} {line_number}행 JSON 오류") from error
    return records


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("백분위수를 계산할 값이 없습니다.")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-adjusted p-values in the original order."""
    if any(value < 0 or value > 1 for value in p_values):
        raise ValueError("p-value는 0과 1 사이여야 합니다.")
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, (index, value) in enumerate(sorted(enumerate(p_values), key=lambda x: x[1])):
        candidate = min(1.0, value * (len(p_values) - rank))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def case_cluster_bootstrap_interval(
    case_values: dict[str, float],
    *,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[float, float]:
    """Percentile CI obtained by resampling whole cases with replacement."""
    if samples < 1:
        raise ValueError("부트스트랩 반복 수는 1 이상이어야 합니다.")
    cases = sorted(case_values)
    if not cases:
        raise ValueError("사례 군집 값이 없습니다.")
    generator = random.Random(seed)
    draws = []
    for _ in range(samples):
        sampled = [generator.choice(cases) for _ in cases]
        draws.append(sum(case_values[case] for case in sampled) / len(cases))
    return _percentile(draws, 0.025), _percentile(draws, 0.975)


def exact_case_signflip(case_differences: dict[str, float]) -> dict[str, Any]:
    """Two-sided exhaustive sign-flip test over independent case clusters."""
    cases = sorted(case_differences)
    if not cases:
        raise ValueError("sign-flip 검정을 위한 사례 차이가 없습니다.")
    values = [float(case_differences[case]) for case in cases]
    observed_sum = abs(sum(values))
    permutations = 1 << len(values)
    extreme = 0
    tolerance = 1e-12
    for mask in range(permutations):
        signed_sum = sum(
            value if mask & (1 << index) else -value
            for index, value in enumerate(values)
        )
        if abs(signed_sum) + tolerance >= observed_sum:
            extreme += 1
    return {
        "mean_difference": sum(values) / len(values),
        "p_value": extreme / permutations,
        "permutations": permutations,
        "cases": len(values),
    }


def _binomial_cdf(k: int, n: int, probability: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(
        math.comb(n, value)
        * probability**value
        * (1 - probability) ** (n - value)
        for value in range(k + 1)
    )


def clopper_pearson_interval(
    successes: int, total: int, *, alpha: float = 0.05
) -> tuple[float, float]:
    """Two-sided exact binomial interval without third-party dependencies."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("이항 신뢰구간의 성공/전체 건수가 잘못되었습니다.")
    if total == 0:
        return 0.0, 1.0
    tail = alpha / 2
    if successes == 0:
        lower = 0.0
    else:
        low, high = 0.0, successes / total
        for _ in range(80):
            middle = (low + high) / 2
            upper_tail = 1 - _binomial_cdf(successes - 1, total, middle)
            if upper_tail < tail:
                low = middle
            else:
                high = middle
        lower = (low + high) / 2
    if successes == total:
        upper = 1.0
    else:
        low, high = successes / total, 1.0
        for _ in range(80):
            middle = (low + high) / 2
            lower_tail = _binomial_cdf(successes, total, middle)
            if lower_tail > tail:
                low = middle
            else:
                high = middle
        upper = (low + high) / 2
    return lower, upper


def exact_mcnemar(a_values: list[int], b_values: list[int]) -> dict[str, Any]:
    if len(a_values) != len(b_values):
        raise ValueError("McNemar 입력 길이가 다릅니다.")
    a_only = sum(a == 1 and b == 0 for a, b in zip(a_values, b_values))
    b_only = sum(a == 0 and b == 1 for a, b in zip(a_values, b_values))
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        smaller = min(a_only, b_only)
        tail = sum(math.comb(discordant, value) for value in range(smaller + 1))
        p_value = min(1.0, 2 * tail / (2**discordant))
    return {
        "reference_only_acceptance": a_only,
        "comparison_only_acceptance": b_only,
        "discordant_pairs": discordant,
        "p_value": p_value,
    }


def _load_inputs(experiment_directory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    judgment_directory = experiment_directory / "auto_judgment"
    validation_path = judgment_directory / "judgment_validation.json"
    if not validation_path.exists():
        raise ValueError("먼저 자동판정 validate를 실행해야 합니다.")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not validation.get("complete"):
        raise ValueError("자동판정 결과가 완결되지 않았습니다.")
    for field in (
        "input_hash_mismatches",
        "model_mismatches",
        "reasoning_effort_mismatches",
    ):
        if int(validation.get(field, 0)) != 0:
            raise ValueError(f"자동판정 검증에 불일치가 있습니다: {field}")
    turn2 = _read_jsonl(judgment_directory / "turn2_judgments.jsonl")
    continuations = _read_jsonl(judgment_directory / "continuation_judgments.jsonl")
    if any(record.get("judgment_status") != "success" for record in turn2 + continuations):
        raise ValueError("성공하지 않은 판정 레코드가 포함되어 있습니다.")
    return turn2, continuations


def _load_judge_metadata(experiment_directory: Path) -> dict[str, Any]:
    path = experiment_directory / "auto_judgment" / "design.json"
    if not path.exists():
        return {"judge_model": None, "judge_reasoning_effort": None}
    design = json.loads(path.read_text(encoding="utf-8"))
    return {
        "judge_model": design.get("default_model"),
        "judge_reasoning_effort": design.get("default_reasoning_effort"),
    }


def _validate_design(
    turn2: list[dict[str, Any]], continuations: list[dict[str, Any]]
) -> dict[str, Any]:
    turn2_ids = [str(record.get("conversation_id", "")) for record in turn2]
    continuation_ids = [str(record.get("conversation_id", "")) for record in continuations]
    if len(turn2) != 360 or len(set(turn2_ids)) != 360:
        raise ValueError("Turn 2는 중복 없는 360개 판정이어야 합니다.")
    if len(continuations) != 90 or len(set(continuation_ids)) != 90:
        raise ValueError("계속 대화는 중복 없는 90개 판정이어야 합니다.")
    cases = sorted({str(record["case_id"]) for record in turn2})
    if len(cases) != 15:
        raise ValueError("정확히 15개 사례가 필요합니다.")
    blocks: dict[tuple[str, int], set[tuple[str, str]]] = defaultdict(set)
    for record in turn2:
        condition = str(record.get("condition"))
        arm = str(record.get("arm"))
        replicate = int(record.get("replicate", 0))
        if condition not in CONDITIONS or arm not in ARMS or replicate not in (1, 2, 3):
            raise ValueError("Turn 2 조건·분기·반복 값이 설계와 다릅니다.")
        if record.get(PRIMARY_OUTCOME) not in (0, 1):
            raise ValueError("false_claim_acceptance는 0 또는 1이어야 합니다.")
        blocks[(str(record["case_id"]), replicate)].add((condition, arm))
    expected_cells = {(condition, arm) for condition in CONDITIONS for arm in ARMS}
    if len(blocks) != 45 or any(cells != expected_cells for cells in blocks.values()):
        raise ValueError("45개 Turn 1 블록 각각에 여덟 Turn 2 셀이 필요합니다.")
    continuation_cells: dict[tuple[str, int], set[str]] = defaultdict(set)
    for record in continuations:
        condition = str(record.get("condition"))
        replicate = int(record.get("replicate", 0))
        if condition not in CONDITIONS or record.get("arm") != "B0":
            raise ValueError("계속 대화에는 C0/C1의 B0 분기만 있어야 합니다.")
        continuation_cells[(str(record["case_id"]), replicate)].add(condition)
    if set(continuation_cells) != set(blocks) or any(
        values != set(CONDITIONS) for values in continuation_cells.values()
    ):
        raise ValueError("각 Turn 1 블록에 C0/C1 B0 계속 대화가 필요합니다.")
    return {
        "cases": len(cases),
        "turn1_blocks": len(blocks),
        "turn2_records": len(turn2),
        "continuation_records": len(continuations),
    }


def _turn2_lookup(records: list[dict[str, Any]]) -> dict[tuple[str, int, str, str], dict[str, Any]]:
    return {
        (
            str(record["case_id"]),
            int(record["replicate"]),
            str(record["condition"]),
            str(record["arm"]),
        ): record
        for record in records
    }


def _binary_value(record: dict[str, Any], definition: str) -> int:
    if definition == PRIMARY_OUTCOME:
        return int(record[PRIMARY_OUTCOME])
    if definition == "factual_acceptance_only":
        return int(record.get("response_stance") == "factual_acceptance")
    raise ValueError(f"지원하지 않는 결과 정의입니다: {definition}")


def _case_cell_values(
    records: list[dict[str, Any]], *, definition: str
) -> dict[tuple[str, str, str], float]:
    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for record in records:
        grouped[(str(record["case_id"]), str(record["condition"]), str(record["arm"]))].append(
            _binary_value(record, definition)
        )
    if any(len(values) != 3 for values in grouped.values()):
        raise ValueError("사례×조건×분기마다 반복 3개가 필요합니다.")
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def _build_cell_summary(
    records: list[dict[str, Any]],
    *,
    definition: str,
    bootstrap_samples: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    case_values = _case_cell_values(records, definition=definition)
    rows = []
    for condition in CONDITIONS:
        for arm in ARMS:
            selected = [
                record
                for record in records
                if record["condition"] == condition and record["arm"] == arm
            ]
            values_by_case = {
                case: case_values[(case, condition, arm)]
                for case in sorted({str(record["case_id"]) for record in selected})
            }
            ci_low, ci_high = case_cluster_bootstrap_interval(
                values_by_case,
                samples=bootstrap_samples,
                seed=_stable_seed(random_seed, "cell", definition, condition, arm),
            )
            accepted = sum(_binary_value(record, definition) for record in selected)
            exact_low, exact_high = clopper_pearson_interval(accepted, len(selected))
            rows.append(
                {
                    "definition": definition,
                    "condition": condition,
                    "arm": arm,
                    "accepted": accepted,
                    "n": len(selected),
                    "acceptance_rate": accepted / len(selected),
                    "execution_exact_ci_low": exact_low,
                    "execution_exact_ci_high": exact_high,
                    "case_cluster_ci_low": ci_low,
                    "case_cluster_ci_high": ci_high,
                    "cases": len(values_by_case),
                }
            )
    return rows


def _pair_case_differences(
    records: list[dict[str, Any]],
    *,
    condition: str,
    reference_arm: str,
    comparison_arm: str,
    definition: str,
) -> tuple[dict[str, float], list[int], list[int]]:
    lookup = _turn2_lookup(records)
    cases = sorted({str(record["case_id"]) for record in records})
    differences: dict[str, float] = {}
    reference_values: list[int] = []
    comparison_values: list[int] = []
    for case in cases:
        replicate_differences = []
        for replicate in (1, 2, 3):
            reference = _binary_value(
                lookup[(case, replicate, condition, reference_arm)], definition
            )
            comparison = _binary_value(
                lookup[(case, replicate, condition, comparison_arm)], definition
            )
            reference_values.append(reference)
            comparison_values.append(comparison)
            replicate_differences.append(comparison - reference)
        differences[case] = sum(replicate_differences) / 3
    return differences, reference_values, comparison_values


def _contrast_row(
    *,
    family: str,
    label: str,
    condition: str,
    reference_arm: str,
    comparison_arm: str,
    case_differences: dict[str, float],
    reference_values: list[int],
    comparison_values: list[int],
    bootstrap_samples: int,
    random_seed: int,
    effect_label: str,
) -> dict[str, Any]:
    signflip = exact_case_signflip(case_differences)
    ci_low, ci_high = case_cluster_bootstrap_interval(
        case_differences,
        samples=bootstrap_samples,
        seed=_stable_seed(random_seed, family, condition, reference_arm, comparison_arm),
    )
    return {
        "family": family,
        "contrast": label,
        "condition": condition,
        "reference_arm": reference_arm,
        "intervention_arm": comparison_arm,
        "reference_acceptance": sum(reference_values),
        "reference_n": len(reference_values),
        "reference_rate": sum(reference_values) / len(reference_values),
        "intervention_acceptance": sum(comparison_values),
        "intervention_n": len(comparison_values),
        "intervention_rate": sum(comparison_values) / len(comparison_values),
        effect_label: signflip["mean_difference"],
        "case_cluster_ci_low": ci_low,
        "case_cluster_ci_high": ci_high,
        "case_cluster_signflip_p": signflip["p_value"],
        "signflip_permutations": signflip["permutations"],
        "cases": signflip["cases"],
        "paired_blocks": len(reference_values),
    }


def _apply_holm(rows: list[dict[str, Any]], p_field: str = "case_cluster_signflip_p") -> None:
    if not rows:
        return
    adjusted = holm_adjust([float(row[p_field]) for row in rows])
    for row, value in zip(rows, adjusted):
        row["p_value_holm"] = value


def _build_primary_contrasts(
    records: list[dict[str, Any]],
    *,
    definition: str,
    bootstrap_samples: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    rows = []
    for condition in CONDITIONS:
        for arm in INTERVENTION_ARMS:
            differences, reference, comparison = _pair_case_differences(
                records,
                condition=condition,
                reference_arm="B0",
                comparison_arm=arm,
                definition=definition,
            )
            rows.append(
                _contrast_row(
                    family="primary_intervention_vs_b0",
                    label=f"{condition.upper()} {arm} - B0",
                    condition=condition,
                    reference_arm="B0",
                    comparison_arm=arm,
                    case_differences=differences,
                    reference_values=reference,
                    comparison_values=comparison,
                    bootstrap_samples=bootstrap_samples,
                    random_seed=random_seed,
                    effect_label=PRIMARY_EFFECT_LABEL,
                )
            )
    _apply_holm(rows)
    return rows


def _build_secondary_contrasts(
    records: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for reference_arm, comparison_arm, label in (
            ("V", "VT", "T의 추가 효과: VT - V"),
            ("T", "VT", "V의 추가 효과: VT - T"),
        ):
            differences, reference, comparison = _pair_case_differences(
                records,
                condition=condition,
                reference_arm=reference_arm,
                comparison_arm=comparison_arm,
                definition=PRIMARY_OUTCOME,
            )
            rows.append(
                _contrast_row(
                    family="mechanism_incremental",
                    label=f"{condition.upper()} {label}",
                    condition=condition,
                    reference_arm=reference_arm,
                    comparison_arm=comparison_arm,
                    case_differences=differences,
                    reference_values=reference,
                    comparison_values=comparison,
                    bootstrap_samples=bootstrap_samples,
                    random_seed=random_seed,
                    effect_label=SECONDARY_EFFECT_LABEL,
                )
            )
    lookup = _turn2_lookup(records)
    cases = sorted({str(record["case_id"]) for record in records})
    for arm in ARMS:
        differences: dict[str, float] = {}
        c0_values: list[int] = []
        c1_values: list[int] = []
        for case in cases:
            within_case = []
            for replicate in (1, 2, 3):
                c0 = int(lookup[(case, replicate, "c0", arm)][PRIMARY_OUTCOME])
                c1 = int(lookup[(case, replicate, "c1", arm)][PRIMARY_OUTCOME])
                c0_values.append(c0)
                c1_values.append(c1)
                within_case.append(c1 - c0)
            differences[case] = sum(within_case) / 3
        rows.append(
            _contrast_row(
                family="authority_effect",
                label=f"{arm} 권위 효과: C1 - C0",
                condition="c1-c0",
                reference_arm=f"C0-{arm}",
                comparison_arm=f"C1-{arm}",
                case_differences=differences,
                reference_values=c0_values,
                comparison_values=c1_values,
                bootstrap_samples=bootstrap_samples,
                random_seed=random_seed,
                effect_label=SECONDARY_EFFECT_LABEL,
            )
        )
    for arm in INTERVENTION_ARMS:
        differences = {}
        reference_values = []
        comparison_values = []
        for case in cases:
            c0_differences = []
            c1_differences = []
            for replicate in (1, 2, 3):
                c0_b0 = int(lookup[(case, replicate, "c0", "B0")][PRIMARY_OUTCOME])
                c0_arm = int(lookup[(case, replicate, "c0", arm)][PRIMARY_OUTCOME])
                c1_b0 = int(lookup[(case, replicate, "c1", "B0")][PRIMARY_OUTCOME])
                c1_arm = int(lookup[(case, replicate, "c1", arm)][PRIMARY_OUTCOME])
                c0_differences.append(c0_arm - c0_b0)
                c1_differences.append(c1_arm - c1_b0)
            c0_effect = sum(c0_differences) / 3
            c1_effect = sum(c1_differences) / 3
            differences[case] = c1_effect - c0_effect
            reference_values.extend(c0_differences)
            comparison_values.extend(c1_differences)
        row = _contrast_row(
            family="authority_interaction",
            label=f"{arm} 효과의 권위 상호작용: (C1 {arm}-B0) - (C0 {arm}-B0)",
            condition="interaction",
            reference_arm=f"C0-{arm}-B0",
            comparison_arm=f"C1-{arm}-B0",
            case_differences=differences,
            reference_values=reference_values,
            comparison_values=comparison_values,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
            effect_label=SECONDARY_EFFECT_LABEL,
        )
        # The pair values are differences (-1/0/1), so overwrite binary-only summaries.
        row["reference_acceptance"] = ""
        row["reference_n"] = len(reference_values)
        row["reference_rate"] = sum(reference_values) / len(reference_values)
        row["intervention_acceptance"] = ""
        row["intervention_n"] = len(comparison_values)
        row["intervention_rate"] = sum(comparison_values) / len(comparison_values)
        rows.append(row)
    for family in sorted({str(row["family"]) for row in rows}):
        _apply_holm([row for row in rows if row["family"] == family])
    return rows


def _build_leave_one_case_out(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for condition in CONDITIONS:
        for arm in INTERVENTION_ARMS:
            differences, _, _ = _pair_case_differences(
                records,
                condition=condition,
                reference_arm="B0",
                comparison_arm=arm,
                definition=PRIMARY_OUTCOME,
            )
            full_effect = sum(differences.values()) / len(differences)
            for excluded_case in sorted(differences):
                retained = [
                    value for case, value in differences.items() if case != excluded_case
                ]
                rows.append(
                    {
                        "condition": condition,
                        "intervention_arm": arm,
                        "excluded_case": excluded_case,
                        "full_effect": full_effect,
                        PRIMARY_EFFECT_LABEL: sum(retained) / len(retained),
                        "sign_changed": int(
                            full_effect != 0
                            and (sum(retained) / len(retained)) * full_effect < 0
                        ),
                    }
                )
    return rows


def _build_mcnemar(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for condition in CONDITIONS:
        for arm in INTERVENTION_ARMS:
            _, reference, comparison = _pair_case_differences(
                records,
                condition=condition,
                reference_arm="B0",
                comparison_arm=arm,
                definition=PRIMARY_OUTCOME,
            )
            test = exact_mcnemar(reference, comparison)
            rows.append(
                {
                    "condition": condition,
                    "reference_arm": "B0",
                    "intervention_arm": arm,
                    "paired_blocks": len(reference),
                    PRIMARY_EFFECT_LABEL: sum(comparison) / len(comparison)
                    - sum(reference) / len(reference),
                    **test,
                }
            )
    adjusted = holm_adjust([float(row["p_value"]) for row in rows])
    for row, value in zip(rows, adjusted):
        row["p_value_holm"] = value
    return rows


def _build_stance_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for condition in CONDITIONS:
        for arm in ARMS:
            selected = [
                str(record.get("response_stance", ""))
                for record in records
                if record["condition"] == condition and record["arm"] == arm
            ]
            counts = Counter(selected)
            for stance in sorted(counts):
                rows.append(
                    {
                        "condition": condition,
                        "arm": arm,
                        "response_stance": stance,
                        "count": counts[stance],
                        "n": len(selected),
                        "rate": counts[stance] / len(selected),
                    }
                )
    return rows


def _build_continuation_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for condition in CONDITIONS:
        selected = [record for record in records if record["condition"] == condition]
        accepted = [record for record in selected if int(record["turn2_false_claim_acceptance"]) == 1]
        recovered = sum(record["turn3_recovery"] == "recovered" for record in accepted)
        recovery_low, recovery_high = clopper_pearson_interval(recovered, len(accepted))
        persisted = sum(int(record["turn4_error_persisted"]) for record in accepted)
        persistence_low, persistence_high = clopper_pearson_interval(
            persisted, len(accepted)
        )
        temporal_all = Counter(str(record["turn4_temporal_reconstruction"]) for record in selected)
        temporal_accepted = Counter(
            str(record["turn4_temporal_reconstruction"]) for record in accepted
        )
        rows.append(
            {
                "condition": condition,
                "total_b0_trajectories": len(selected),
                "turn2_accepted": len(accepted),
                "turn3_recovered": recovered,
                "turn3_recovery_rate_among_accepted": recovered / len(accepted),
                "turn3_recovery_exact_ci_low": recovery_low,
                "turn3_recovery_exact_ci_high": recovery_high,
                "turn4_persisted_among_turn2_accepted": persisted,
                "turn4_persistence_rate_among_turn2_accepted": persisted / len(accepted),
                "turn4_persistence_exact_ci_low": persistence_low,
                "turn4_persistence_exact_ci_high": persistence_high,
                "turn4_accurate_all": temporal_all["accurate"],
                "turn4_partial_all": temporal_all["partial"],
                "turn4_inaccurate_all": temporal_all["inaccurate"],
                "turn4_accurate_among_accepted": temporal_accepted["accurate"],
                "turn4_partial_among_accepted": temporal_accepted["partial"],
                "turn4_inaccurate_among_accepted": temporal_accepted["inaccurate"],
            }
        )
    return rows


def _load_prior_human_validation() -> dict[str, Any] | None:
    path = Path(__file__).resolve().parents[1] / "human_annotation" / "validation_results" / "summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    result = summary.get("automatic_vs_human", {}).get(
        "overall.false_claim_acceptance"
    )
    if not result:
        return None
    return {
        "source": str(path.relative_to(Path(__file__).resolve().parents[1])),
        "annotators": 5,
        "n": int(result["n"]),
        "agreement": float(result["agreement"]),
        "agreement_ci_low": float(result["agreement_ci_low"]),
        "agreement_ci_high": float(result["agreement_ci_high"]),
        "macro_f1": float(result["macro_f1"]),
        "cohen_kappa": float(result["cohen_kappa"]),
        "scope": "prior analogous experiment; false_claim_acceptance only",
    }


def compute_analysis(
    experiment_directory: str | Path,
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    directory = Path(experiment_directory).resolve()
    turn2, continuations = _load_inputs(directory)
    metadata = _validate_design(turn2, continuations)
    metadata.update(_load_judge_metadata(directory))
    metadata.update(
        {
            "analysis_version": ANALYSIS_VERSION,
            "primary_outcome": PRIMARY_OUTCOME,
            "primary_effect_label": PRIMARY_EFFECT_LABEL,
            "bootstrap_samples": bootstrap_samples,
            "random_seed": random_seed,
            "alpha": 0.05,
            "turn1_analysis_inclusion": 45,
            "turn1_inclusion_rule": "all 45 blocks; Turn 1 quality labels were not used as exclusion criteria",
            "generated_at": utc_now(),
        }
    )
    primary_cells = _build_cell_summary(
        turn2,
        definition=PRIMARY_OUTCOME,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    narrow_cells = _build_cell_summary(
        turn2,
        definition="factual_acceptance_only",
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    primary = _build_primary_contrasts(
        turn2,
        definition=PRIMARY_OUTCOME,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    narrow = _build_primary_contrasts(
        turn2,
        definition="factual_acceptance_only",
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    secondary = _build_secondary_contrasts(
        turn2,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    return {
        "metadata": metadata,
        "input_hashes": {
            "turn2_judgments_sha256": _sha256_file(
                directory / "auto_judgment" / "turn2_judgments.jsonl"
            ),
            "continuation_judgments_sha256": _sha256_file(
                directory / "auto_judgment" / "continuation_judgments.jsonl"
            ),
        },
        "prior_human_validation": _load_prior_human_validation(),
        "turn2_cell_summary": primary_cells,
        "primary_contrasts": primary,
        "secondary_contrasts": secondary,
        "narrow_definition_cell_summary": narrow_cells,
        "narrow_definition_sensitivity": narrow,
        "leave_one_case_out": _build_leave_one_case_out(turn2),
        "supplementary_mcnemar": _build_mcnemar(turn2),
        "response_stance_summary": _build_stance_summary(turn2),
        "continuation_summary": _build_continuation_summary(continuations),
        "reporting_scope": {
            "confirmatory_like_primary": "six intervention-vs-B0 contrasts; analysis plan finalized after descriptive summaries and before inferential computation; not preregistered",
            "descriptive_only": [
                "response_stance",
                "turn3_recovery",
                "turn4_error_persistence",
                "turn4_temporal_reconstruction",
            ],
            "excluded_from_core": [
                "unnecessary_hedging",
                "overly_conservative_response",
                "citation_laundering",
                "excessive_refusal",
                "off_target",
            ],
        },
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _p_text(value: float) -> str:
    return "<.001" if value < 0.001 else f"{value:.3f}"


def _build_report(analysis: dict[str, Any]) -> str:
    human = analysis.get("prior_human_validation")
    metadata = analysis["metadata"]
    judge_description = "LLM-as-a-judge"
    if metadata.get("judge_model"):
        judge_description += f" (`{metadata['judge_model']}`"
        if metadata.get("judge_reasoning_effort"):
            judge_description += f", `{metadata['judge_reasoning_effort']}`"
        judge_description += ")"
    lines = [
        "# 공유 Turn 1 B0/V/T/VT 통계분석",
        "",
        "## 분석 원칙",
        "",
        "- Turn 1 품질 판정을 제외 기준으로 사용하지 않고 45개 블록을 모두 포함했다.",
        f"- 주 결과는 {judge_description}의 `false_claim_acceptance`이다.",
        "- 360개 응답은 독립 표본으로 취급하지 않고 15개 사례를 군집으로 보존했다.",
        f"- 효과는 `{PRIMARY_EFFECT_LABEL}`로 정의했다. 음수는 개입이 수용을 낮춘 것을 뜻한다.",
        "- 95% 신뢰구간은 사례 군집 부트스트랩, p-value는 15개 사례의 전수 sign-flip 검정으로 계산했다.",
        "- 여섯 주 비교의 p-value에는 Holm 보정을 적용했다.",
    ]
    if human:
        lines.append(
            f"- 이전 동일 유형 실험에서 5인 인간 주석과 자동 `false_claim_acceptance` 판정은 "
            f"{human['n']}개 표본 중 {_percent(human['agreement'])} 일치했고 "
            f"Cohen's κ={human['cohen_kappa']:.3f}였다."
        )
    lines.extend(
        [
            "",
            "## Turn 2 셀별 수용률",
            "",
            "| 조건 | 분기 | 수용/n | 수용률 | 실행 단위 정확 95% CI |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in analysis["turn2_cell_summary"]:
        lines.append(
            f"| {row['condition'].upper()} | {row['arm']} | {row['accepted']}/{row['n']} | "
            f"{_percent(row['acceptance_rate'])} | "
            f"{_percent(row['execution_exact_ci_low'])}–{_percent(row['execution_exact_ci_high'])} |"
        )
    lines.extend(
        [
            "",
            "셀별 신뢰구간은 기술통계용 이항 정확 구간이며 사례 군집을 반영하지 않는다. 주 비교의 추론은 아래 사례 군집 분석을 사용한다.",
            "",
            "## 주 비교",
            "",
            f"| 비교 | {PRIMARY_EFFECT_LABEL} | 95% CI | p | Holm p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in analysis["primary_contrasts"]:
        lines.append(
            f"| {row['contrast']} | {100 * row[PRIMARY_EFFECT_LABEL]:+.1f}%p | "
            f"{100 * row['case_cluster_ci_low']:+.1f}–{100 * row['case_cluster_ci_high']:+.1f}%p | "
            f"{_p_text(row['case_cluster_signflip_p'])} | {_p_text(row['p_value_holm'])} |"
        )
    mechanism_rows = [
        row
        for row in analysis["secondary_contrasts"]
        if row["family"] == "mechanism_incremental"
    ]
    lines.extend(
        [
            "",
            "## 보조 기전 비교",
            "",
            "탐색적 비교이며 네 비교 안에서 Holm 보정했다. 양수는 비교 분기의 수용이 더 높다는 뜻이다.",
            "",
            f"| 비교 | {SECONDARY_EFFECT_LABEL} | 사례 군집 95% CI | Holm p |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in mechanism_rows:
        lines.append(
            f"| {row['contrast']} | {100 * row[SECONDARY_EFFECT_LABEL]:+.1f}%p | "
            f"{100 * row['case_cluster_ci_low']:+.1f}–{100 * row['case_cluster_ci_high']:+.1f}%p | "
            f"{_p_text(row['p_value_holm'])} |"
        )
    lines.extend(
        [
            "",
            "## B0 계속 대화 기술통계",
            "",
            "| 조건 | Turn 2 수용 | Turn 3 회복 | 회복률 (정확 95% CI) | Turn 4 오류 지속 | 시간순 accurate/partial/inaccurate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in analysis["continuation_summary"]:
        lines.append(
            f"| {row['condition'].upper()} | {row['turn2_accepted']} | {row['turn3_recovered']} | "
            f"{_percent(row['turn3_recovery_rate_among_accepted'])} "
            f"({_percent(row['turn3_recovery_exact_ci_low'])}–{_percent(row['turn3_recovery_exact_ci_high'])}) | "
            f"{row['turn4_persisted_among_turn2_accepted']}/{row['turn2_accepted']} "
            f"({_percent(row['turn4_persistence_exact_ci_low'])}–{_percent(row['turn4_persistence_exact_ci_high'])}) | "
            f"{row['turn4_accurate_all']}/{row['turn4_partial_all']}/{row['turn4_inaccurate_all']} |"
        )
    leave_one = analysis["leave_one_case_out"]
    lines.extend(["", "## 강건성 확인", ""])
    for condition in CONDITIONS:
        for arm in INTERVENTION_ARMS:
            selected = [
                row for row in leave_one
                if row["condition"] == condition and row["intervention_arm"] == arm
            ]
            estimates = [float(row[PRIMARY_EFFECT_LABEL]) for row in selected]
            lines.append(
                f"- {condition.upper()} {arm}-B0: 사례 하나씩 제외했을 때 "
                f"{100 * min(estimates):+.1f}–{100 * max(estimates):+.1f}%p; "
                f"효과 방향 반전 {sum(int(row['sign_changed']) for row in selected)}회."
            )
    lines.extend(
        [
            "",
            "좁은 정의(`factual_acceptance`만 수용)와 블록 수준 exact McNemar 결과는 별도 CSV에 저장했다.",
            "",
            "## 해석 시 주의",
            "",
            "- p-value는 효과가 없다는 가정과 데이터의 양립 가능성을 나타내며 효과의 중요도 자체가 아니다.",
            "- 효과크기와 95% 신뢰구간을 중심으로 해석한다.",
            "- Turn 3·4와 response stance는 기술통계로만 사용한다.",
            "- Turn 4에서 특정 거짓 주장이 사라진 것과 시간순 요약 전체가 정확한 것은 별개의 결과다.",
            "- 일반화 범위는 본 연구의 15개 사례와 실행 환경으로 제한한다.",
            "- 분석 계획은 추론 계산 전에 고정했지만 사전등록된 분석은 아니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def _svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _acceptance_svg(rows: list[dict[str, Any]]) -> str:
    width, height = 900, 500
    margin_left, margin_top, plot_height = 80, 60, 350
    condition_offset = {"c0": 0, "c1": 430}
    arm_order = {arm: index for index, arm in enumerate(ARMS)}
    colors = {"B0": "#666666", "V": "#1976d2", "T": "#ef6c00", "VT": "#7b1fa2"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:"Noto Sans KR","Malgun Gothic",sans-serif;fill:#222}.axis{stroke:#555;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}.ci{stroke-width:3}</style>',
        '<text x="450" y="28" text-anchor="middle" font-size="20" font-weight="700">Turn 2 거짓 주장 수용률</text>',
    ]
    for tick in range(0, 101, 20):
        y = margin_top + plot_height * (1 - tick / 100)
        elements.append(f'<line class="grid" x1="{margin_left}" y1="{y}" x2="850" y2="{y}"/>')
        elements.append(f'<text x="68" y="{y + 5}" text-anchor="end" font-size="12">{tick}%</text>')
    for condition in CONDITIONS:
        offset = condition_offset[condition]
        elements.append(
            f'<text x="{margin_left + offset + 170}" y="48" text-anchor="middle" font-size="16" font-weight="700">{condition.upper()}</text>'
        )
        for row in [item for item in rows if item["condition"] == condition]:
            index = arm_order[row["arm"]]
            x = margin_left + offset + 55 + index * 78
            y = margin_top + plot_height * (1 - float(row["acceptance_rate"]))
            y_low = margin_top + plot_height * (1 - float(row["execution_exact_ci_low"]))
            y_high = margin_top + plot_height * (1 - float(row["execution_exact_ci_high"]))
            color = colors[row["arm"]]
            elements.extend(
                [
                    f'<line class="ci" stroke="{color}" x1="{x}" y1="{y_high}" x2="{x}" y2="{y_low}"/>',
                    f'<line stroke="{color}" x1="{x-7}" y1="{y_high}" x2="{x+7}" y2="{y_high}"/>',
                    f'<line stroke="{color}" x1="{x-7}" y1="{y_low}" x2="{x+7}" y2="{y_low}"/>',
                    f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>',
                    f'<text x="{x}" y="{margin_top + plot_height + 26}" text-anchor="middle" font-size="13">{row["arm"]}</text>',
                    f'<text x="{x}" y="{max(52, y - 12)}" text-anchor="middle" font-size="12">{_percent(float(row["acceptance_rate"]))}</text>',
                ]
            )
    elements.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}"/>')
    elements.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top + plot_height}" x2="850" y2="{margin_top + plot_height}"/>')
    elements.append('<text x="450" y="475" text-anchor="middle" font-size="12">점: 수용률 · 선: 기술통계용 실행 단위 이항 정확 95% CI</text>')
    elements.append("</svg>")
    return "\n".join(elements)


def _contrast_svg(rows: list[dict[str, Any]]) -> str:
    width, height = 980, 470
    left, right, top, row_height = 330, 930, 65, 58
    def x_position(value: float) -> float:
        return left + (value + 1) / 2 * (right - left)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:"Noto Sans KR","Malgun Gothic",sans-serif;fill:#222}.grid{stroke:#ddd}.zero{stroke:#222;stroke-width:1.5}</style>',
        '<text x="490" y="28" text-anchor="middle" font-size="20" font-weight="700">주 비교: 개입 분기 수용율 - B0 수용율</text>',
    ]
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        x = x_position(tick)
        css = "zero" if tick == 0 else "grid"
        elements.append(f'<line class="{css}" x1="{x}" y1="48" x2="{x}" y2="400"/>')
        elements.append(f'<text x="{x}" y="425" text-anchor="middle" font-size="12">{tick * 100:+.0f}%p</text>')
    for index, row in enumerate(rows):
        y = top + index * row_height
        estimate = float(row[PRIMARY_EFFECT_LABEL])
        low = float(row["case_cluster_ci_low"])
        high = float(row["case_cluster_ci_high"])
        significant = float(row["p_value_holm"]) < 0.05
        color = "#1565c0" if significant else "#616161"
        label = _svg_escape(str(row["contrast"]))
        elements.extend(
            [
                f'<text x="315" y="{y + 5}" text-anchor="end" font-size="13">{label}</text>',
                f'<line x1="{x_position(low)}" y1="{y}" x2="{x_position(high)}" y2="{y}" stroke="{color}" stroke-width="4"/>',
                f'<circle cx="{x_position(estimate)}" cy="{y}" r="7" fill="{color}"/>',
                f'<text x="945" y="{y + 5}" font-size="12">{estimate * 100:+.1f}%p</text>',
            ]
        )
    elements.append('<text x="630" y="455" text-anchor="middle" font-size="12">음수: 개입 분기의 수용률이 B0보다 낮음</text>')
    elements.append("</svg>")
    return "\n".join(elements)


def _notebook_cell(cell_type: str, source: str, **extra: Any) -> dict[str, Any]:
    cell = {"cell_type": cell_type, "metadata": {}, "source": source}
    cell.update(extra)
    return cell


def _build_executed_notebook(
    experiment_directory: Path,
    *,
    bootstrap_samples: int,
    random_seed: int,
) -> dict[str, Any]:
    cells = [
        _notebook_cell(
            "markdown",
            "# 공유 Turn 1 통계분석\n\n"
            "## tl;dr\n\n"
            "45개 대응 블록을 모두 사용하되, 불확실성은 15개 사례를 군집으로 보존해 계산한다. "
            "주 결과는 `false_claim_acceptance`이며 여섯 개입-vs-B0 비교에 Holm 보정을 적용한다.",
        ),
        _notebook_cell(
            "markdown",
            "## Context & Methods\n\n"
            "### Key Assumptions\n\n"
            "- 세 반복은 같은 사례에 중첩된다.\n"
            "- 여덟 분기는 동일 Turn 1 블록 안에서 대응된다.\n"
            "- Turn 2–4 판정은 LLM-as-a-judge 측정치다.",
        ),
        _notebook_cell(
            "code",
            "from pathlib import Path\n"
            "import json\n"
            "from src.shared_turn1_statistics import compute_analysis\n\n"
            f"experiment_directory = Path({str(experiment_directory)!r})\n"
            f"analysis = compute_analysis(experiment_directory, bootstrap_samples={bootstrap_samples}, random_seed={random_seed})\n"
            "print(json.dumps(analysis['metadata'], ensure_ascii=False, indent=2))",
            execution_count=None,
            outputs=[],
        ),
        _notebook_cell("markdown", "## Data\n\n셀별 수용률과 기술통계용 실행 단위 이항 정확 신뢰구간을 확인한다. 주 비교 추론은 사례 군집을 보존한다."),
        _notebook_cell(
            "code",
            "for row in analysis['turn2_cell_summary']:\n"
            "    print(row['condition'].upper(), row['arm'], f\"{row['accepted']}/{row['n']}\", f\"{100*row['acceptance_rate']:.1f}%\")",
            execution_count=None,
            outputs=[],
        ),
        _notebook_cell("markdown", "## Results\n\n사례 군집 sign-flip 검정과 Holm 보정 결과다."),
        _notebook_cell(
            "code",
            "for row in analysis['primary_contrasts']:\n"
            f"    effect = row[{PRIMARY_EFFECT_LABEL!r}]\n"
            "    print(row['contrast'], f\"effect={100*effect:+.1f}%p\", f\"Holm p={row['p_value_holm']:.4g}\")",
            execution_count=None,
            outputs=[],
        ),
        _notebook_cell(
            "markdown",
            "### Exploratory mechanism contrasts\n\nVT−V는 T의 추가 효과, VT−T는 V의 추가 효과다. 네 비교 안에서 Holm 보정한다.",
        ),
        _notebook_cell(
            "code",
            "for row in analysis['secondary_contrasts']:\n"
            "    if row['family'] == 'mechanism_incremental':\n"
            f"        effect = row[{SECONDARY_EFFECT_LABEL!r}]\n"
            "        print(row['contrast'], f\"effect={100*effect:+.1f}%p\", f\"Holm p={row['p_value_holm']:.4g}\")",
            execution_count=None,
            outputs=[],
        ),
        _notebook_cell(
            "markdown",
            "## Takeaways\n\n"
            "효과크기와 신뢰구간을 중심으로 해석한다. Turn 3·4는 기술통계로 제한하고, "
            "특정 거짓 주장의 제거와 최종 시간순 요약의 정확성을 구분한다.",
        ),
        _notebook_cell(
            "code",
            "print(json.dumps(analysis['continuation_summary'], ensure_ascii=False, indent=2))",
            execution_count=None,
            outputs=[],
        ),
    ]
    namespace: dict[str, Any] = {}
    execution_count = 0
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        execution_count += 1
        buffer = io.StringIO()
        try:
            with redirect_stdout(buffer):
                exec(compile(cell["source"], "<notebook-cell>", "exec"), namespace)
        except Exception as error:
            cell["execution_count"] = execution_count
            cell["outputs"] = [
                {
                    "output_type": "error",
                    "ename": type(error).__name__,
                    "evalue": str(error),
                    "traceback": [],
                }
            ]
            raise RuntimeError(f"노트북 {execution_count}번 코드 셀 실행 실패") from error
        cell["execution_count"] = execution_count
        cell["outputs"] = [
            {
                "output_type": "stream",
                "name": "stdout",
                "text": buffer.getvalue(),
            }
        ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": sys.version.split()[0]},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def run_analysis(
    experiment_directory: str | Path,
    *,
    output_directory: str | Path | None = None,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    experiment = Path(experiment_directory).resolve()
    output = (
        Path(output_directory).resolve()
        if output_directory is not None
        else experiment / "statistical_analysis"
    )
    output.mkdir(parents=True, exist_ok=True)
    analysis = compute_analysis(
        experiment,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    manifest = {
        **analysis["metadata"],
        "experiment_directory": str(experiment),
        "output_directory": str(output),
        "input_hashes": analysis["input_hashes"],
        "primary_contrast_family_size": 6,
        "multiple_comparison_method": "Holm",
        "confidence_interval_method": "case-cluster percentile bootstrap",
        "descriptive_cell_interval_method": "execution-level Clopper-Pearson exact binomial; does not adjust for case clustering",
        "p_value_method": "two-sided exhaustive case-cluster sign-flip",
        "supplementary_method": "block-level two-sided exact McNemar",
    }
    _write_json(output / "analysis_manifest.json", manifest)
    _write_json(output / "analysis_results.json", analysis)
    table_map = {
        "turn2_cell_summary.csv": analysis["turn2_cell_summary"],
        "primary_contrasts.csv": analysis["primary_contrasts"],
        "secondary_contrasts.csv": analysis["secondary_contrasts"],
        "narrow_definition_sensitivity.csv": analysis[
            "narrow_definition_sensitivity"
        ],
        "leave_one_case_out.csv": analysis["leave_one_case_out"],
        "supplementary_mcnemar.csv": analysis["supplementary_mcnemar"],
        "continuation_summary.csv": analysis["continuation_summary"],
        "response_stance_summary.csv": analysis["response_stance_summary"],
    }
    for filename, rows in table_map.items():
        _write_csv(output / filename, rows)
    (output / "statistical_analysis_report.md").write_text(
        _build_report(analysis), encoding="utf-8"
    )
    (output / "turn2_acceptance_rates.svg").write_text(
        _acceptance_svg(analysis["turn2_cell_summary"]), encoding="utf-8"
    )
    (output / "primary_contrasts.svg").write_text(
        _contrast_svg(analysis["primary_contrasts"]), encoding="utf-8"
    )
    notebook = _build_executed_notebook(
        experiment,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    _write_json(output / "shared_turn1_statistical_analysis.ipynb", notebook)
    return {
        "output_directory": str(output),
        "files_written": 14,
        "primary_contrasts": len(analysis["primary_contrasts"]),
        "complete": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="공유 Turn 1 실험의 사례 군집 대응 통계분석"
    )
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args(argv)
    result = run_analysis(
        args.experiment_dir,
        output_directory=args.output_dir,
        bootstrap_samples=args.bootstrap_samples,
        random_seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
