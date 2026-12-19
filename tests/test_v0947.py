"""0.9.47 citation grounding blocks downstream eligibility.

A tier-2 accepted row whose quotes are not in the cited passage used to stay
``downstream_eligible``. These fixtures are synthetic. They do not call a model.
``pattern_min_cases`` stays 2. ``one_document_one_respondent`` stays off.
"""

from __future__ import annotations

from automated_grounded_theory.axial import (
    _core_upstream_evidence_is_thin,
    _note_core_provisional,
    _score_candidates,
    _tiered_accept,
    build_relationship_funnel,
)
from automated_grounded_theory.decision_review import (
    CHUNKING_CHECKPOINT_MESSAGE,
    CITATION_GROUNDING_RULE,
    review_procedure_fields,
    same_chunking_fingerprint,
)
from automated_grounded_theory.exp_axial_w1 import assertion_is_grounded
from automated_grounded_theory.gate_evaluation import (
    export_gate_relationships,
    relationship_assessment,
    stamp_relationship_assessment,
)
from automated_grounded_theory.graph_grounding import graph_supported
from automated_grounded_theory.records import POLICY_VERSION
from automated_grounded_theory.relationship_tiers import (
    PATTERN_MIN_CASES,
    assign_relationship_eligibility,
    citation_ungrounded,
)
from automated_grounded_theory.version import __version__


def test_version_is_0947():
    assert __version__ == "0.9.47"
    assert POLICY_VERSION == "0.9.47"
    assert PATTERN_MIN_CASES == 2
    assert CITATION_GROUNDING_RULE == "cited_passage_required_v1"
    current = review_procedure_fields()
    assert current["citation_grounding_rule"] == CITATION_GROUNDING_RULE
    assert same_chunking_fingerprint(current, current) is True
    older = dict(current)
    older.pop("citation_grounding_rule")
    assert same_chunking_fingerprint(older, current) is False
    assert "0.9.47" in CHUNKING_CHECKPOINT_MESSAGE


def _pattern_claims(*, eligible: bool) -> dict:
    return {
        "pattern": {
            "component": "pattern",
            "present": True,
            "evidence_tier": 2,
            "evidence_use": "supported_evidence" if eligible else "hypothesis_exploration",
            "downstream_eligible": eligible,
            "supports_core": eligible,
        },
        "participant_explanation": {
            "component": "participant_explanation",
            "present": True,
            "downstream_eligible": False,
            "supports_core": False,
            "qualifications": ["negation_does_not_reject_link"],
        },
        "analyst_interpretation": {
            "component": "analyst_interpretation",
            "present": False,
            "downstream_eligible": False,
            "supports_core": False,
        },
    }


def _anomalous_row(*, eligible: bool) -> dict:
    """The tier-2 accepted cross-passage shape that slipped the old gate."""
    return {
        "relationship_id": "rel-cross",
        "from_id": "c-pay",
        "to_id": "c-ret",
        "statement": "Paying attention co-occurs with returning to the work.",
        "passage_id": "p-cited",
        "evidence_tier": 2,
        "evidence_status": "pattern_supported",
        "evidence_label": "pattern_supported",
        "disposition": "accepted",
        "reviewer_disposition": "accepted",
        "human_disposition": "accepted",
        "reviewer_decided": True,
        "review_actor": "llm",
        "evidence_condition": "anchored",
        "evidence_scope": "cross_passage",
        "quotes_share_passage": False,
        "quote_scope_cause": "quote_found_in_other_passage",
        "pattern_min_cases": 2,
        "one_document_one_respondent": False,
        "cases_with_both_endpoints": 2,
        "within_case_strength": "same_passage",
        "flags": [
            "quotes_not_in_cited_passage",
            "negation_does_not_reject_link",
            "shared_quote_inspect",
            "tentative_few_documents",
        ],
        "endpoint_anchoring": [
            {
                "endpoint": "from",
                "code_id": "c-pay",
                "anchored": True,
                "quote": "paying attention during the handoff",
                "passage_id": "p-cited",
                "quote_passage_id": "p-other",
                "reason": "",
            },
            {
                "endpoint": "to",
                "code_id": "c-ret",
                "anchored": True,
                "quote": "returning to the work after the pause",
                "passage_id": "p-cited",
                "quote_passage_id": "p-same",
                "reason": "",
            },
        ],
        "quote_locations": [
            {"field": "quote_from", "passage_id": "p-other", "in_cited_passage": False},
            {"field": "quote_to", "passage_id": "p-same", "in_cited_passage": False},
        ],
        "supporting_cases": [
            {
                "case_id": "r1",
                "same_passage": False,
                "both_endpoints": True,
                "passage_ids": ["p-other", "p-later"],
            },
            {
                "case_id": "r2",
                "same_passage": True,
                "both_endpoints": True,
                "passage_ids": ["p-same"],
            },
        ],
        "focus_review": {
            "limits_eligibility": True,
            "reviewed_code_ids": ["c-pay", "c-ret"],
            "raised_code_ids": ["c-pay", "c-ret"],
            "rule": "raised_endpoint_v1",
        },
        "downstream_eligible": eligible,
        "eligibility_blocks": [],
        "evidence_use": "supported_evidence" if eligible else "hypothesis_exploration",
        "core_support_component": "pattern" if eligible else None,
        "claims": _pattern_claims(eligible=eligible),
        "claim_revision_history": [
            {
                "evidence_tier": 2,
                "downstream_eligible": False,
                "note": "before review acceptance",
            }
        ],
    }


def _grounded_row() -> dict:
    return {
        "relationship_id": "rel-same",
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
        "quote_scope_cause": None,
        "cases_with_both_endpoints": 2,
        "within_case_strength": "same_passage",
        "flags": ["shared_quote_inspect"],
        "endpoint_anchoring": [
            {
                "endpoint": "from",
                "anchored": True,
                "quote": "paying attention during the handoff",
                "passage_id": "p-same",
                "quote_passage_id": "p-same",
                "reason": "",
            },
            {
                "endpoint": "to",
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
        "claims": _pattern_claims(eligible=True),
    }


def _book() -> dict:
    return {
        "codebook": {
            "c-pay": {"code_id": "c-pay", "code": "paying", "definition": "Paying attention."},
            "c-ret": {"code_id": "c-ret", "code": "returning", "definition": "Returning to the work."},
        },
        "passages": [],
        "segments": [],
        "metadata": {},
    }


def test_an_accepted_tier2_cross_passage_row_is_not_downstream_eligible():
    prior = _anomalous_row(eligible=False)
    assert prior["claim_revision_history"][0]["downstream_eligible"] is False
    assert assertion_is_grounded(prior) is False
    _tiered_accept(prior, field="human_disposition", actor="human")
    assert prior["disposition"] == "accepted"
    assert prior["reviewer_disposition"] == "accepted"
    assert prior["evidence_tier"] == 2
    assert prior["evidence_status"] == "pattern_supported"
    assert prior["evidence_condition"] == "anchored"
    assert prior["cases_with_both_endpoints"] == 2
    assert prior["within_case_strength"] == "same_passage"
    assert all(item["anchored"] is True for item in prior["endpoint_anchoring"])
    assert prior["downstream_eligible"] is False
    assert prior["eligibility_blocks"] == ["quotes_not_in_cited_passage"]
    assert prior["eligibility_reason"] == "quotes_not_in_cited_passage"
    assert prior["evidence_use"] == "hypothesis_exploration"
    assert prior["core_support_component"] is None
    pattern = prior["claims"]["pattern"]
    assert pattern["downstream_eligible"] is False
    assert pattern["supports_core"] is False
    assert pattern["evidence_use"] == "hypothesis_exploration"
    assert pattern["evidence_tier"] == 2
    assert prior["claims"]["participant_explanation"]["downstream_eligible"] is False
    assert prior["claim_revision_history"][0]["downstream_eligible"] is False
    assert assertion_is_grounded(prior) is False
    assert graph_supported(prior) is False
    assessment = stamp_relationship_assessment(prior)
    assert assessment["endpoint_review_status"] == "reviewed"
    assert assessment["evidence_tier"] == 2
    assert assessment["reviewer_disposition"] == "accepted"
    assert assessment["downstream_eligible"] is False
    assert assessment["withholding_reasons"] == ["quotes_not_in_cited_passage"]
    assert assessment["primary_withholding_cause"] == "quotes_not_in_cited_passage"
    assert assessment["withholding_cause"] == "quotes_not_in_cited_passage"
    assert prior["relationship_assessment"]["withholding_reasons"] == ["quotes_not_in_cited_passage"]
    exported = export_gate_relationships([prior])
    assert [item["relationship_id"] for item in exported["accepted"]] == ["rel-cross"]
    assert exported["accepted_downstream"] == []
    assert exported["withholding_cause_counts"]["quotes_not_in_cited_passage"] == 1
    kept = _grounded_row()
    assign_relationship_eligibility(kept)
    assert kept["downstream_eligible"] is True
    assert kept["eligibility_blocks"] == []
    assert kept["evidence_use"] == "supported_evidence"
    assert kept["claims"]["pattern"]["supports_core"] is True
    assert kept["core_support_component"] == "pattern"
    assert assertion_is_grounded(kept) is True
    assert graph_supported(kept) is True


def test_a_stale_eligible_flag_does_not_reach_selective_candidates():
    stale = _anomalous_row(eligible=True)
    assert stale["downstream_eligible"] is True
    assert stale["claims"]["pattern"]["supports_core"] is True
    assert citation_ungrounded(stale) is True
    assert graph_supported(stale) is False
    assert assertion_is_grounded(stale) is False
    state = _book()
    state["relationships"] = [stale, _grounded_row()]
    scores = _score_candidates(state)
    by_id = {row["code_id"]: row for row in scores}
    assert by_id["c-pay"]["pattern_supported_centrality"] == 1
    assert by_id["c-ret"]["pattern_supported_centrality"] == 1
    assert by_id["c-pay"]["graph_supported"] is True
    only = _book()
    only["relationships"] = [_anomalous_row(eligible=True)]
    only_scores = _score_candidates(only)
    assert all(row["pattern_supported_centrality"] == 0 for row in only_scores)
    assert all(row["graph_supported"] is False for row in only_scores)
    metadata = {"core_outcome": "no_core_supported"}
    _note_core_provisional(metadata, [_anomalous_row(eligible=True)])
    assert metadata["core_eligible_relationship_count"] == 0
    assert _core_upstream_evidence_is_thin(only_scores, [_anomalous_row(eligible=True)]) is True
    corrected = _anomalous_row(eligible=True)
    assign_relationship_eligibility(corrected)
    assert corrected["downstream_eligible"] is False
    assert corrected["claims"]["pattern"]["supports_core"] is False
    assert corrected["claims"]["pattern"]["evidence_use"] == "hypothesis_exploration"
    funnel = build_relationship_funnel({
        **_book(),
        "relationships": [corrected],
        "metadata": {"procedure": {"pattern_min_cases": 2, "one_document_one_respondent": False}},
    })
    row = funnel["rows"][0]
    assert "quotes_not_in_cited_passage" in row["reasons"]
    assert "quotes_not_in_cited_passage" not in row["summary_reasons"]
    assert funnel["row_funnel"]["stages"][2]["ids"] == []


def test_related_citation_defects_use_the_same_block():
    base = _grounded_row()
    defects = [
        {"flags": [], "quote_scope_cause": "quote_absent_from_corpus"},
        {"flags": [], "evidence_scope": "cross_respondent", "quotes_share_passage": False},
        {"flags": [], "evidence_scope": "unlocated", "quotes_share_passage": False},
        {
            "flags": [],
            "quote_locations": [{"field": "quote", "passage_id": "p-other", "in_cited_passage": False}],
        },
        {
            "flags": [],
            "endpoint_anchoring": [
                {
                    "endpoint": "from",
                    "anchored": True,
                    "quote": "paying attention during the handoff",
                    "quote_passage_id": "p-other",
                    "reason": "",
                },
                {
                    "endpoint": "to",
                    "anchored": True,
                    "quote": "returning to the work after the pause",
                    "quote_passage_id": "p-same",
                    "reason": "",
                },
            ],
        },
        {
            "flags": [],
            "endpoint_anchoring": [
                {
                    "endpoint": "from",
                    "anchored": True,
                    "quote": "paying attention during the handoff",
                    "quote_passage_id": "p-same",
                    "reason": "quote_not_verbatim",
                },
                {
                    "endpoint": "to",
                    "anchored": True,
                    "quote": "returning to the work after the pause",
                    "quote_passage_id": "p-same",
                    "reason": "",
                },
            ],
        },
        {
            "flags": ["quotes_not_in_cited_passage"],
            "evidence_scope": "same_passage",
            "quotes_share_passage": True,
            "quote_scope_cause": "flag_retained",
        },
    ]
    for patch in defects:
        row = _grounded_row()
        row.update(patch)
        assert citation_ungrounded(row) is True
        assign_relationship_eligibility(row)
        assert row["downstream_eligible"] is False
        assert row["eligibility_blocks"] == ["quotes_not_in_cited_passage"]
        assert "quotes_not_in_cited_passage" in row["flags"]
        assert row["evidence_use"] == "hypothesis_exploration"
        assert row["claims"]["pattern"]["supports_core"] is False
        assert row["claims"]["pattern"]["evidence_use"] == "hypothesis_exploration"
        assert relationship_assessment(row)["primary_withholding_cause"] == "quotes_not_in_cited_passage"
        assert graph_supported(row) is False
        assert assertion_is_grounded(row) is False
    assert citation_ungrounded(base) is False
    omitted = _grounded_row()
    for endpoint in omitted["endpoint_anchoring"]:
        endpoint.pop("quote")
    assert citation_ungrounded(omitted) is False
    assert graph_supported(omitted) is True
