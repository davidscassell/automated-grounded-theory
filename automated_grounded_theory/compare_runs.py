"""Compare exp-axial-w1 runs from saved JSON. Aggregates only.

The command reads a report file and a relationships file for each run.
Stdout is counts, denominators, Jaccard scores, and agreement rates.
It does not print ids, hashes, statement text, excerpts, or paths.
Stderr, including errors, uses a fixed word and does not repeat the input.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from automated_grounded_theory.exp_axial_w1 import _disposition, _tier_number, assertion_is_grounded
from automated_grounded_theory.relationship_tiers import _relevant_label_valid_test_bucket
from automated_grounded_theory.repeatability import statement_hash


class CompareError(Exception):
    """A fixed error word. The message is that word and nothing from the input."""


def _load_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CompareError("unreadable") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CompareError("not_json") from exc


def _relationship_rows(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, Mapping):
        rows = payload.get("relationships")
    else:
        raise CompareError("not_object")
    if not isinstance(rows, list):
        raise CompareError("not_object")
    return [row for row in rows if isinstance(row, Mapping) and not row.get("synthetic")]


def _relation_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    left = str(row.get("from_id") or "")
    right = str(row.get("to_id") or "")
    ordered = tuple(sorted((left, right)))
    return (ordered[0], ordered[1], statement_hash(str(row.get("statement") or "")))


def _jaccard(left: set[Any], right: set[Any]) -> float | None:
    union = left | right
    if not union:
        return None
    return round(len(left & right) / len(union), 4)


def _rate(agreed: int, compared: int) -> float | None:
    if compared == 0:
        return None
    return round(agreed / compared, 4)


def _case_rows(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    cases = row.get("counterexamples")
    if not isinstance(cases, list):
        raise CompareError("error")
    return [case for case in cases if isinstance(case, Mapping) and not case.get("synthetic")]


def _relevance(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    returned = 0
    relevant = 0
    unfiltered = 0
    valid_test_false = 0
    valid_test_missing = 0
    for row in rows:
        for case in _case_rows(row):
            judgment = case.get("judgment")
            if not judgment:
                continue
            returned += 1
            bucket = _relevant_label_valid_test_bucket(case)
            if bucket is None:
                continue
            unfiltered += 1
            if bucket == "headline":
                relevant += 1
            elif bucket == "false":
                valid_test_false += 1
            else:
                valid_test_missing += 1
    return {
        "returned_assessments": returned,
        "relevant_assessments": relevant,
        "relevant_unfiltered": unfiltered,
        "valid_test_false": valid_test_false,
        "valid_test_missing": valid_test_missing,
        "counterexample_relevance": None if returned == 0 else round(relevant / returned, 4),
        "counterexample_relevance_unfiltered": None if returned == 0 else round(unfiltered / returned, 4),
    }


def _grouped(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_relation_key(row), []).append(row)
    return grouped


def _single_value(rows: Sequence[Mapping[str, Any]], reader) -> tuple[Any, bool]:
    values = []
    for row in rows:
        value = reader(row)
        if value is None:
            continue
        if value not in values:
            values.append(value)
    if len(values) > 1:
        return None, True
    if not values:
        return None, False
    return values[0], False


def _summarize_run(label: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped = _grouped(rows)
    ambiguous = 0
    still_proposed: set[tuple[str, str, str]] = set()
    retained: set[tuple[str, str, str]] = set()
    grounded: set[tuple[str, str, str]] = set()
    tiers: dict[tuple[str, str, str], int | None] = {}
    decisions: dict[tuple[str, str, str], str | None] = {}
    tier_ambiguous: set[tuple[str, str, str]] = set()
    decision_ambiguous: set[tuple[str, str, str]] = set()
    for key, group in grouped.items():
        retained.add(key)
        if any(_disposition(row) == "proposed" for row in group):
            still_proposed.add(key)
        if any(assertion_is_grounded(row) for row in group):
            grounded.add(key)
        tier, tier_conflict = _single_value(group, _tier_number)
        decision, decision_conflict = _single_value(
            group,
            lambda row: _disposition(row) or None,
        )
        if tier_conflict or decision_conflict:
            ambiguous += 1
        if tier_conflict:
            tier_ambiguous.add(key)
        else:
            tiers[key] = tier
        if decision_conflict:
            decision_ambiguous.add(key)
        else:
            decisions[key] = decision
    summary = {
        "label": label,
        "relationships": len(rows),
        "retained": len(retained),
        "still_proposed": len(still_proposed),
        "grounded": len(grounded),
        "ambiguous_relation_keys": ambiguous,
    }
    summary.update(_relevance(rows))
    summary["_retained_keys"] = retained
    summary["_still_proposed_keys"] = still_proposed
    summary["_grounded_keys"] = grounded
    summary["_tiers"] = tiers
    summary["_decisions"] = decisions
    summary["_tier_ambiguous"] = tier_ambiguous
    summary["_decision_ambiguous"] = decision_ambiguous
    return summary


def _public_run(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if not str(key).startswith("_")}


def _agreement(left: Mapping[str, Any], right: Mapping[str, Any], field: str, ambiguous: str) -> tuple[float | None, int]:
    shared = set(left[field]) & set(right[field])
    shared -= left[ambiguous]
    shared -= right[ambiguous]
    compared = 0
    agreed = 0
    for key in shared:
        one = left[field][key]
        other = right[field][key]
        if one is None or other is None or one == "" or other == "":
            continue
        compared += 1
        if one == other:
            agreed += 1
    return _rate(agreed, compared), compared


def compare_payloads(loaded: Sequence[tuple[Any, Any]]) -> dict[str, Any]:
    """Aggregate two or more loaded runs. Labels are run1, run2, ..."""
    if len(loaded) < 2:
        raise CompareError("need_two_runs")
    runs = []
    for index, (report, relationships) in enumerate(loaded, start=1):
        if not isinstance(report, Mapping):
            raise CompareError("not_object")
        rows = _relationship_rows(relationships)
        runs.append(_summarize_run(f"run{index}", rows))
    pairwise = []
    for left_index, left in enumerate(runs):
        for right in runs[left_index + 1:]:
            retained_left = left["_retained_keys"]
            retained_right = right["_retained_keys"]
            proposed_left = left["_still_proposed_keys"]
            proposed_right = right["_still_proposed_keys"]
            grounded_left = left["_grounded_keys"]
            grounded_right = right["_grounded_keys"]
            tier_agreement, tier_compared = _agreement(left, right, "_tiers", "_tier_ambiguous")
            decision_agreement, decision_compared = _agreement(left, right, "_decisions", "_decision_ambiguous")
            pairwise.append({
                "left": left["label"],
                "right": right["label"],
                "retained_jaccard": _jaccard(retained_left, retained_right),
                "retained_intersection": len(retained_left & retained_right),
                "still_proposed_jaccard": _jaccard(proposed_left, proposed_right),
                "still_proposed_intersection": len(proposed_left & proposed_right),
                "grounded_jaccard": _jaccard(grounded_left, grounded_right),
                "grounded_intersection": len(grounded_left & grounded_right),
                "tier_agreement": tier_agreement,
                "tier_compared": tier_compared,
                "decision_agreement": decision_agreement,
                "decision_compared": decision_compared,
                "counterexample_relevance_left": left["counterexample_relevance"],
                "counterexample_relevance_right": right["counterexample_relevance"],
                "counterexample_relevance_unfiltered_left": left["counterexample_relevance_unfiltered"],
                "counterexample_relevance_unfiltered_right": right["counterexample_relevance_unfiltered"],
            })
    payload = {"runs": [_public_run(run) for run in runs], "pairwise": pairwise}
    _reject_private_text(payload, {run["label"] for run in runs})
    return payload


def _reject_private_text(value: Any, labels: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key.replace("_", "").isalnum():
                raise CompareError("internal")
            _reject_private_text(item, labels)
        return
    if isinstance(value, list):
        for item in value:
            _reject_private_text(item, labels)
        return
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise CompareError("internal")
        return
    if isinstance(value, str) and value in labels:
        return
    raise CompareError("internal")


def compare_files(paths: Sequence[str]) -> dict[str, Any]:
    """Each run is a report path followed by a relationships path."""
    if len(paths) < 4:
        raise CompareError("need_two_runs")
    if len(paths) % 2:
        raise CompareError("need_pairs")
    loaded = []
    for index in range(0, len(paths), 2):
        report = _load_json(Path(paths[index]))
        relationships = _load_json(Path(paths[index + 1]))
        loaded.append((report, relationships))
    return compare_payloads(loaded)


_ERROR_WORDS = {"unreadable", "not_json", "not_object", "need_two_runs", "need_pairs", "error"}


def _error_word(exc: BaseException) -> str:
    if isinstance(exc, CompareError):
        word = str(exc)
        if word in _ERROR_WORDS:
            return word
    return "error"


def main(argv: Sequence[str] | None = None) -> int:
    """Print the aggregate JSON. Errors are one fixed word on stderr."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        payload = compare_files(args)
    except Exception as exc:
        sys.stderr.write(_error_word(exc) + "\n")
        return 2
    try:
        sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
    except Exception:
        sys.stderr.write("error\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
