"""compare_runs prints aggregates and does not echo study text."""

from __future__ import annotations

import json
import subprocess
import sys

SENTINEL_ID = "SENTINEL_ID_do_not_print"
SENTINEL_TEXT = "SENTINEL_STATEMENT_do_not_print"
SENTINEL_EXCERPT = "SENTINEL_EXCERPT_do_not_print"
SENTINEL_HASH = "SENTINEL_HASH_do_not_print"


def _row(from_id, to_id, statement, *, disposition, tier, grounded, judgments):
    ends = []
    if grounded:
        ends = [
            {"endpoint": "from", "anchored": True, "quote": SENTINEL_EXCERPT, "reason": ""},
            {"endpoint": "to", "anchored": True, "quote": SENTINEL_EXCERPT, "reason": ""},
        ]
    return {
        "relationship_id": SENTINEL_ID,
        "from_id": from_id,
        "to_id": to_id,
        "statement": statement,
        "reviewer_disposition": disposition,
        "reviewer_decided": True,
        "evidence_tier": tier,
        "evidence_condition": "anchored" if grounded else "unanchored",
        "endpoint_anchoring": ends,
        "counterexamples": judgments,
        "prompt_hash": SENTINEL_HASH,
    }


def _write_run(directory, name, rows):
    report = directory / f"{name}-report.json"
    relationships = directory / f"{name}-relationships.json"
    report.write_text(
        json.dumps({
            "experiment": "exp-axial-w1",
            "note": SENTINEL_TEXT,
            "path": str(directory / SENTINEL_ID),
            "relationships": rows,
        }),
        encoding="utf-8",
    )
    relationships.write_text(json.dumps(rows), encoding="utf-8")
    return report, relationships


def test_compare_runs_prints_aggregates_and_leaks_nothing(tmp_path):
    left = [
        _row("alpha", "beta", SENTINEL_TEXT, disposition="proposed", tier=2, grounded=True, judgments=[
            {"judgment": "supports", "valid_test": True, "quote": SENTINEL_EXCERPT},
            {"judgment": "contradicts", "valid_test": False, "quote": SENTINEL_EXCERPT},
        ]),
        _row("gamma", "delta", "other " + SENTINEL_TEXT, disposition="accepted", tier=1, grounded=False, judgments=[
            {"judgment": "irrelevant", "valid_test": False, "quote": SENTINEL_EXCERPT},
        ]),
    ]
    right = [
        _row("alpha", "beta", SENTINEL_TEXT, disposition="proposed", tier=2, grounded=True, judgments=[
            {"judgment": "supports", "valid_test": True, "quote": SENTINEL_EXCERPT},
        ]),
        _row("epsilon", "zeta", SENTINEL_TEXT, disposition="proposed", tier=2, grounded=False, judgments=[]),
    ]
    folder = tmp_path / SENTINEL_ID
    folder.mkdir()
    first = _write_run(folder, "one", left)
    second = _write_run(folder, "two", right)
    completed = subprocess.run(
        [sys.executable, "-m", "automated_grounded_theory.compare_runs", *(str(path) for pair in (first, second) for path in pair)],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = completed.stdout + completed.stderr
    assert completed.returncode == 0
    assert completed.stderr == ""
    for secret in (SENTINEL_ID, SENTINEL_TEXT, SENTINEL_EXCERPT, SENTINEL_HASH, str(folder)):
        assert secret not in combined
    payload = json.loads(completed.stdout)
    assert [row["label"] for row in payload["runs"]] == ["run1", "run2"]
    assert payload["runs"][0]["relationships"] == 2
    assert payload["runs"][0]["retained"] == 2
    assert payload["runs"][0]["still_proposed"] == 1
    assert payload["runs"][1]["retained"] == 2
    assert payload["runs"][1]["still_proposed"] == 2
    assert payload["runs"][0]["grounded"] == 1
    assert payload["runs"][0]["returned_assessments"] == 3
    assert payload["runs"][0]["relevant_assessments"] == 1
    assert payload["runs"][0]["relevant_unfiltered"] == 2
    assert payload["runs"][0]["valid_test_false"] == 1
    assert payload["runs"][0]["valid_test_missing"] == 0
    assert payload["runs"][0]["relevant_unfiltered"] - payload["runs"][0]["relevant_assessments"] == (
        payload["runs"][0]["valid_test_false"] + payload["runs"][0]["valid_test_missing"]
    )
    assert payload["runs"][0]["counterexample_relevance"] == round(1 / 3, 4)
    assert payload["runs"][0]["counterexample_relevance_unfiltered"] == round(2 / 3, 4)
    assert payload["runs"][1]["counterexample_relevance"] == 1.0
    pair = payload["pairwise"][0]
    assert pair["left"] == "run1"
    assert pair["right"] == "run2"
    assert pair["still_proposed_jaccard"] == 0.5
    assert pair["retained_jaccard"] == round(1 / 3, 4)
    assert pair["grounded_jaccard"] == 1.0
    assert pair["tier_agreement"] == 1.0
    assert pair["decision_agreement"] == 1.0
    assert pair["tier_compared"] == 1
    assert pair["decision_compared"] == 1


def test_compare_runs_errors_do_not_echo_paths_or_text(tmp_path):
    folder = tmp_path / SENTINEL_ID
    folder.mkdir()
    missing = folder / "missing.json"
    broken = folder / "broken.json"
    broken.write_text(SENTINEL_TEXT + " { not json", encoding="utf-8")
    report = folder / "report.json"
    report.write_text("{}", encoding="utf-8")
    for args in (
        [str(missing), str(report), str(report), str(report)],
        [str(broken), str(report), str(report), str(report)],
        [str(report)],
    ):
        completed = subprocess.run(
            [sys.executable, "-m", "automated_grounded_theory.compare_runs", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        combined = completed.stdout + completed.stderr
        assert completed.returncode == 2
        assert completed.stdout == ""
        for secret in (SENTINEL_ID, SENTINEL_TEXT, str(folder), str(missing), str(broken)):
            assert secret not in combined
        assert completed.stderr.strip() in {"unreadable", "not_json", "need_two_runs", "need_pairs", "error"}
        assert "Traceback" not in combined


def _run_compare(args):
    return subprocess.run(
        [sys.executable, "-m", "automated_grounded_theory.compare_runs", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_malformed_inputs_print_one_error_word(tmp_path):
    folder = tmp_path / SENTINEL_ID
    folder.mkdir()
    report = folder / "report.json"
    report.write_text("{}", encoding="utf-8")
    other = folder / "other.json"
    other.write_text("[]", encoding="utf-8")
    secret_row = {
        "from_id": SENTINEL_ID,
        "to_id": SENTINEL_ID,
        "statement": SENTINEL_TEXT,
        "quote": SENTINEL_EXCERPT,
        "reviewer_disposition": "accepted",
        "reviewer_decided": True,
        "evidence_tier": 2,
    }

    def relationships(extra):
        path = folder / "rows.json"
        path.write_text(json.dumps([{**secret_row, **extra}]), encoding="utf-8")
        return path

    cases = [
        relationships({"counterexamples": {SENTINEL_TEXT: SENTINEL_EXCERPT}}),
        relationships({"flags": 1, "counterexamples": []}),
        relationships({"counterexamples": [{"judgment": {SENTINEL_TEXT: SENTINEL_EXCERPT}, "valid_test": True}]}),
    ]
    nested = folder / "nested.json"
    nested.write_text("[" * 10000 + "]" * 10000, encoding="utf-8")
    raw = folder / "raw.json"
    raw.write_bytes(b"\xff" + SENTINEL_TEXT.encode("utf-8"))
    cases.extend([nested, raw])
    for bad in cases:
        completed = _run_compare([str(report), str(bad), str(report), str(other)])
        combined = completed.stdout + completed.stderr
        assert completed.returncode != 0
        assert completed.stdout == ""
        assert completed.stderr.strip() == "error"
        assert "Traceback" not in combined
        for secret in (SENTINEL_ID, SENTINEL_TEXT, SENTINEL_EXCERPT, str(folder), str(bad)):
            assert secret not in combined


def test_compare_runs_leaves_an_empty_overlap_null():
    from automated_grounded_theory.compare_runs import compare_payloads

    payload = compare_payloads((({"ok": True}, []), ({"ok": True}, [])))
    pair = payload["pairwise"][0]
    assert payload["runs"][0]["counterexample_relevance"] is None
    assert payload["runs"][0]["counterexample_relevance_unfiltered"] is None
    assert pair["still_proposed_jaccard"] is None
    assert pair["retained_jaccard"] is None
    assert pair["grounded_jaccard"] is None
    assert pair["tier_agreement"] is None
    assert pair["decision_agreement"] is None
