"""A standalone axial export is enough for offline selective candidate scoring."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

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


def test_selective_run_persists_relationships_for_a_selective_only_directory(tmp_path):
    state = _axial_state()
    state["metadata"] = {"stage": "selective"}
    directory = tmp_path / "selective-only"
    export_axial_state(state, directory)
    assert (directory / "selective_run.json").is_file()
    assert not (directory / "category_relationships.json").exists()
    assert not (directory / "core_candidates.json").exists()
    stored = json.loads((directory / "selective_run.json").read_text(encoding="utf-8"))
    assert [row["relationship_id"] for row in stored["relationships"]] == ["rel-1"]
    loaded = load_axial_export(directory)
    assert [row["relationship_id"] for row in loaded["relationships"]] == ["rel-1"]
    assert loaded["relationships"][0]["from_id"] == "c-pay"
    assert loaded["relationships"][0]["to_id"] == "c-ret"


def test_axial_to_selective_handoff_writes_relationships_on_selective_run(tmp_path):
    from automated_grounded_theory import axial_code
    from tests.test_v080 import FakeAxialCoder, _corpus

    result = axial_code(
        _corpus(),
        FakeAxialCoder(),
        seed=3,
        max_axial_review_calls=4,
        decision_mode="llm",
        interrupt=False,
        also_selective=True,
        output_dir=tmp_path,
    )
    stored = json.loads((tmp_path / "selective_run.json").read_text(encoding="utf-8"))
    expected = [
        str(row.get("relationship_id") or "")
        for row in result.relationships
        if isinstance(row, dict) and not row.get("synthetic")
    ]
    assert expected
    assert [row["relationship_id"] for row in stored["relationships"]] == expected
    for name in ("category_relationships.json", "core_candidates.json", "axial_run.json"):
        sidecar = tmp_path / name
        if sidecar.exists():
            sidecar.unlink()
    loaded = load_axial_export(tmp_path)
    assert [row["relationship_id"] for row in loaded["relationships"]] == expected


def test_routing_docs_match_axial_only_directories():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "README.md",
        "docs/design.md",
        "docs/design-review-fixes-0937.md",
    ):
        text = (root / relative).read_text(encoding="utf-8")
        assert "even without `core_candidates.json`" in text
    axial = (root / "docs/design-axial-0800.md").read_text(encoding="utf-8")
    assert "`selective_run.json` includes `relationships`" in axial
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "`selective_run.json` includes `relationships`" in readme
    experiment = (root / "docs/exp-axial-w1.md").read_text(encoding="utf-8")
    assert "pair_list_path" in experiment
    assert "explicit_pair_list" in experiment
