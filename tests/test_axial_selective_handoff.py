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


def _pattern_claims(*, supports_core: bool) -> dict:
    use = "supported_evidence" if supports_core else "hypothesis_exploration"
    return {
        "pattern": {
            "component": "pattern",
            "present": True,
            "evidence_tier": 2,
            "evidence_use": use,
            "downstream_eligible": supports_core,
            "supports_core": supports_core,
        },
        "participant_explanation": {
            "component": "participant_explanation",
            "present": False,
            "downstream_eligible": False,
            "supports_core": False,
        },
        "analyst_interpretation": {
            "component": "analyst_interpretation",
            "present": False,
            "downstream_eligible": False,
            "supports_core": False,
        },
    }


def _human_handoff_state():
    """Axial directory fixture. The blocked row still claims it can support a core."""
    grounded = {
        "relationship_id": "rel-grounded",
        "from_id": "c-pay",
        "to_id": "c-ret",
        "statement": "Paying attention co-occurs with returning to the work.",
        "passage_id": "p-same",
        "evidence_tier": 2,
        "evidence_status": "pattern_supported",
        "disposition": "accepted",
        "reviewer_disposition": "accepted",
        "human_disposition": "accepted",
        "reviewer_decided": True,
        "evidence_condition": "anchored",
        "evidence_scope": "same_passage",
        "quotes_share_passage": True,
        "cases_with_both_endpoints": 2,
        "within_case_strength": "same_passage",
        "flags": [],
        "endpoint_anchoring": [
            {
                "endpoint": "from",
                "code_id": "c-pay",
                "anchored": True,
                "quote": "paying attention during the handoff",
                "passage_id": "p-same",
                "quote_passage_id": "p-same",
                "reason": "",
            },
            {
                "endpoint": "to",
                "code_id": "c-ret",
                "anchored": True,
                "quote": "returning to the work after the pause",
                "passage_id": "p-same",
                "quote_passage_id": "p-same",
                "reason": "",
            },
        ],
        "downstream_eligible": True,
        "eligibility_blocks": [],
        "evidence_use": "supported_evidence",
        "core_support_component": "pattern",
        "claims": _pattern_claims(supports_core=True),
    }
    blocked = {
        "relationship_id": "rel-blocked",
        "from_id": "c-side",
        "to_id": "c-ret",
        "statement": "Waiting co-occurs with returning to the work.",
        "passage_id": "p-other",
        "evidence_tier": 2,
        "evidence_status": "pattern_supported",
        "disposition": "accepted",
        "reviewer_disposition": "accepted",
        "human_disposition": "accepted",
        "reviewer_decided": True,
        "evidence_condition": "anchored",
        "evidence_scope": "cross_passage",
        "quotes_share_passage": False,
        "quote_scope_cause": "quote_found_in_other_passage",
        "cases_with_both_endpoints": 2,
        "within_case_strength": "same_passage",
        "flags": ["quotes_not_in_cited_passage"],
        "endpoint_anchoring": [
            {
                "endpoint": "from",
                "code_id": "c-side",
                "anchored": True,
                "quote": "waiting through the delay",
                "passage_id": "p-other",
                "quote_passage_id": "p-elsewhere",
                "reason": "",
            },
            {
                "endpoint": "to",
                "code_id": "c-ret",
                "anchored": True,
                "quote": "returning to the work after the pause",
                "passage_id": "p-other",
                "quote_passage_id": "p-same",
                "reason": "",
            },
        ],
        "quote_locations": [
            {"field": "quote_from", "passage_id": "p-elsewhere", "in_cited_passage": False},
            {"field": "quote_to", "passage_id": "p-same", "in_cited_passage": False},
        ],
        "downstream_eligible": True,
        "eligibility_blocks": [],
        "evidence_use": "supported_evidence",
        "core_support_component": "pattern",
        "claims": _pattern_claims(supports_core=True),
    }
    return {
        "codebook": {
            "c-pay": {"code_id": "c-pay", "code": "paying", "definition": "Paying attention."},
            "c-ret": {"code_id": "c-ret", "code": "returning", "definition": "Returning to the work."},
            "c-side": {"code_id": "c-side", "code": "waiting", "definition": "Waiting through a delay."},
        },
        "passages": [
            {
                "passage_id": "p-same",
                "doc_id": "d1",
                "text": "They kept paying attention during the handoff and then started returning to the work after the pause.",
                "respondent_id": "r1",
            },
            {
                "passage_id": "p-other",
                "doc_id": "d2",
                "text": "Waiting through the delay was recorded in a different passage.",
                "respondent_id": "r2",
            },
        ],
        "segments": [
            {"segment_id": "s1", "passage_id": "p-same", "code_id": "c-pay", "text": "paying attention during the handoff"},
            {"segment_id": "s2", "passage_id": "p-same", "code_id": "c-ret", "text": "returning to the work after the pause"},
            {"segment_id": "s3", "passage_id": "p-other", "code_id": "c-side", "text": "waiting through the delay"},
        ],
        "relationships": [grounded, blocked],
        "metadata": {},
        "warnings": [],
        "prompt_log": [],
    }


def test_human_axial_directory_handoff_writes_relationships_on_selective_run(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    from automated_grounded_theory import selective_code

    directory = tmp_path / "axial-only"
    export_axial_state(_human_handoff_state(), directory)
    assert (directory / "axial_run.json").is_file()
    assert (directory / "category_relationships.json").is_file()
    assert not (directory / "selective_run.json").exists()
    assert not (directory / "core_candidates.json").exists()
    assert not (directory / "focused_run.json").exists()

    model = _NoModel()
    saver = InMemorySaver()
    common = {
        "decision_mode": "human",
        "interrupt": True,
        "seed": 3,
        "include_memos": False,
        "include_storyline": False,
        "checkpointer": saver,
        "thread_id": "human-selective-core",
    }
    paused = selective_code(directory, model, **common)
    assert model.calls == 0
    assert paused.interrupted is True
    assert paused.interrupt_payload["kind"] == "selective_core"
    assert set(paused.interrupt_payload["relationship_preferred_core_ids"]) == {"c-pay", "c-ret"}
    assert "c-side" not in paused.interrupt_payload["relationship_preferred_core_ids"]
    assert paused.researcher_core_id == ""
    assert paused.model_core_id == ""
    assert paused.prompt_log == []
    assert not (directory / "selective_run.json").exists()

    finished = selective_code(
        directory,
        model,
        **common,
        resuming=True,
        resume={"core_id": "c-pay", "rationale": "Paying attention organizes the return to the work."},
        output_dir=directory,
    )
    assert model.calls == 0
    assert finished.interrupted is False
    assert finished.researcher_core_id == "c-pay"
    assert finished.model_core_id == ""
    assert finished.metadata.get("decision_mode") == "human"
    assert finished.metadata.get("core_unsupported_by_graph") is False
    assert finished.metadata.get("core_graph_support") == "tier_2_or_higher"
    assert finished.prompt_log == []
    by_code = {row["code_id"]: row for row in finished.core_candidates}
    assert by_code["c-pay"]["graph_supported"] is True
    assert by_code["c-pay"]["pattern_supported_centrality"] == 1
    assert by_code["c-pay"]["researcher_core"] is True
    assert by_code["c-ret"]["proposed_centrality"] == 2
    assert by_code["c-ret"]["pattern_supported_centrality"] == 1
    assert by_code["c-side"]["graph_supported"] is False
    assert by_code["c-side"]["pattern_supported_centrality"] == 0
    assert by_code["c-side"]["core_support_components"] == []
    assert by_code["c-side"]["researcher_core"] is False

    path = directory / "selective_run.json"
    assert path.is_file()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert [row["relationship_id"] for row in stored["relationships"]] == ["rel-grounded", "rel-blocked"]
    written = {row["relationship_id"]: row for row in stored["relationships"]}
    grounded = written["rel-grounded"]
    blocked = written["rel-blocked"]
    assert grounded["from_id"] == "c-pay"
    assert grounded["to_id"] == "c-ret"
    assert grounded["downstream_eligible"] is True
    assert grounded["core_support_component"] == "pattern"
    assert grounded["claims"]["pattern"]["supports_core"] is True
    assert "quotes_not_in_cited_passage" not in (grounded.get("flags") or [])
    assert blocked["from_id"] == "c-side"
    assert blocked["to_id"] == "c-ret"
    assert blocked["downstream_eligible"] is False
    assert blocked["core_support_component"] is None
    assert blocked["evidence_use"] == "hypothesis_exploration"
    assert "quotes_not_in_cited_passage" in blocked["flags"]
    assert "quotes_not_in_cited_passage" in blocked["eligibility_blocks"]
    assert blocked["claims"]["pattern"]["supports_core"] is False
    assert blocked["claims"]["pattern"]["downstream_eligible"] is False
    assert stored["metadata"]["researcher_core_id"] == "c-pay"
    assert stored["metadata"]["decision_mode"] == "human"
    assert not stored["metadata"].get("model_core_id")
    support = stored["metadata"]["graph_snapshot"]["support_components"]
    assert support["rel-grounded"] == "pattern"
    assert "rel-blocked" not in support
    assert "rel-blocked" in stored["metadata"]["graph_snapshot"]["relationship_ids"]

    for name in ("category_relationships.json", "core_candidates.json", "axial_run.json"):
        sidecar = directory / name
        if sidecar.exists():
            sidecar.unlink()
    loaded = load_axial_export(directory)
    assert [row["relationship_id"] for row in loaded["relationships"]] == ["rel-grounded", "rel-blocked"]
    loaded_blocked = loaded["relationships"][1]
    assert loaded_blocked["core_support_component"] is None
    assert "quotes_not_in_cited_passage" in loaded_blocked["flags"]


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
