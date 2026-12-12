"""A standalone axial export is enough for offline selective candidate scoring."""

from __future__ import annotations

import asyncio

from automated_grounded_theory.axial import (
    _load_category,
    _score_candidates,
    aselective_code,
    export_axial_state,
    load_axial_export,
)


class _NoModel:
    """Not a chat model. A call would have to go through a missing method."""

    def __init__(self):
        self.calls = 0


def _axial_state():
    return {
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
            {"passage_id": "p-contrast", "text": "model-facing alias of the synthetic passage"},
        ],
        "segments": [
            {"segment_id": "s1", "passage_id": "p1", "code_id": "c-pay", "text": "paying attention"},
            {"segment_id": "s2", "passage_id": "p1", "code_id": "c-ret", "text": "returned"},
            {"segment_id": "s-syn", "passage_id": "synthetic-counterexample", "code_id": "c-pay", "synthetic": True},
            {"segment_id": "s-alias", "passage_id": "p-contrast", "code_id": "c-pay", "text": "alias"},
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


def test_axial_export_round_trip_scores_candidates_without_a_focused_export(tmp_path):
    state = _axial_state()
    directory = tmp_path / "axial-only"
    export_axial_state(state, directory)
    assert (directory / "axial_run.json").is_file()
    assert not (directory / "focused_run.json").exists()
    assert not (directory / "focused_selection.json").exists()
    loaded = load_axial_export(directory)
    assert set(loaded["codebook"]) == {"c-pay", "c-ret"}
    assert [row["passage_id"] for row in loaded["passages"]] == ["p1"]
    assert "p-contrast" not in {row["passage_id"] for row in loaded["passages"]}
    assert {row["segment_id"] for row in loaded["segments"]} == {"s1", "s2"}
    assert [row["relationship_id"] for row in loaded["relationships"]] == ["rel-1"]
    scores = _score_candidates(loaded)
    assert scores
    assert {row["code_id"] for row in scores} == {"c-pay", "c-ret"}
    assert all(row["proposed_centrality"] >= 1 for row in scores)
    held = _load_category(loaded)
    assert [row["code_id"] for row in held["core_candidates"]] == [row["code_id"] for row in scores]


def test_selective_code_accepts_an_axial_directory_without_core_candidates(tmp_path):
    directory = tmp_path / "axial-only"
    export_axial_state(_axial_state(), directory)
    assert not (directory / "core_candidates.json").exists()
    assert not (directory / "focused_run.json").exists()
    model = _NoModel()
    result = asyncio.run(
        aselective_code(directory, model, decision_mode="human", interrupt=True, seed=3)
    )
    assert model.calls == 0
    assert result.interrupted is True
    assert result.interrupt_payload["kind"] == "selective_core"
    assert result.core_candidates
    assert {row["code_id"] for row in result.core_candidates} == {"c-pay", "c-ret"}
    assert all(row["proposed_centrality"] >= 1 for row in result.core_candidates)
