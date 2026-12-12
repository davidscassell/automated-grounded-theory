"""A standalone axial export is enough for offline selective candidate scoring."""

from __future__ import annotations

from automated_grounded_theory.axial import (
    _load_category,
    _score_candidates,
    export_axial_state,
    load_axial_export,
)


def test_axial_export_round_trip_scores_candidates_without_a_focused_export(tmp_path):
    state = {
        "codebook": {
            "c-pay": {"code_id": "c-pay", "code": "paying", "definition": "Paying attention."},
            "c-ret": {"code_id": "c-ret", "code": "returning", "definition": "Returning to the work."},
        },
        "passages": [
            {
                "passage_id": "p1",
                "doc_id": "d1",
                "text": "They kept paying attention and then returned to the work.",
                "respondent_id": "r1",
            },
            {"passage_id": "synthetic-counterexample", "synthetic": True, "text": "not research"},
        ],
        "segments": [
            {"segment_id": "s1", "passage_id": "p1", "code_id": "c-pay", "text": "paying attention"},
            {"segment_id": "s2", "passage_id": "p1", "code_id": "c-ret", "text": "returned"},
            {"segment_id": "s-syn", "passage_id": "synthetic-counterexample", "code_id": "c-pay", "synthetic": True},
        ],
        "relationships": [
            {
                "relationship_id": "rel-1",
                "from_id": "c-pay",
                "to_id": "c-ret",
                "disposition": "proposed",
                "statement": "Paying attention supports returning.",
                "evidence_tier": 2,
                "passage_id": "p1",
            }
        ],
        "metadata": {},
        "warnings": [],
        "prompt_log": [],
    }
    directory = tmp_path / "axial-only"
    export_axial_state(state, directory)
    assert (directory / "axial_run.json").is_file()
    assert not (directory / "focused_run.json").exists()
    assert not (directory / "focused_selection.json").exists()
    loaded = load_axial_export(directory)
    assert set(loaded["codebook"]) == {"c-pay", "c-ret"}
    assert [row["passage_id"] for row in loaded["passages"]] == ["p1"]
    assert {row["segment_id"] for row in loaded["segments"]} == {"s1", "s2"}
    assert [row["relationship_id"] for row in loaded["relationships"]] == ["rel-1"]
    scores = _score_candidates(loaded)
    assert scores
    assert {row["code_id"] for row in scores} == {"c-pay", "c-ret"}
    assert all(row["proposed_centrality"] >= 1 for row in scores)
    held = _load_category(loaded)
    assert [row["code_id"] for row in held["core_candidates"]] == [row["code_id"] for row in scores]
