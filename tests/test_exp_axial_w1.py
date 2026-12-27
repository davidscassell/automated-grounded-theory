"""Offline gate for exp-axial-w1. The model is a fake. Spend on the run is not a live bill."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from automated_grounded_theory.axial import AxialError, AxialProposalBatch, AxialRelationshipDraft
from automated_grounded_theory.exp_axial_w1 import (
    CLASS_LEXICAL,
    CLASS_SAME,
    DRAW_LEXICAL,
    DRAW_SAME_RESPONDENT,
    FROZEN_TOKEN_PRICES,
    LEXICAL_ELIGIBILITY_RULE,
    counterexample_relevance_by_class,
    core_differs,
    exp_axial_w1,
    policy_fingerprint,
    preflight_workload,
    proposal_gate,
    proposal_request_fingerprint,
    reduce_scope,
    select_unexamined_draw,
    startup_fingerprint,
)
from automated_grounded_theory.relationship_tiers import classify_pair_evidence
from tests.test_v080 import FakeAxialCoder



def _tier_probe_proposal(pair: dict):
    """Proposals that give the dry run one accepted tier-2 row and one rejected tier-2 row.

    The reviewer rule is unchanged. These drafts only supply the quotes the
    tier rules read.
    """
    from automated_grounded_theory.axial import AxialCaseQuote, AxialProposalBatch, AxialRelationshipDraft

    left = str(pair.get("from_id") or "")
    right = str(pair.get("to_id") or "")
    ids = {left, right}
    statement = "These categories come up together for this person."
    if ids == {"x0", "y0"}:
        quote_from = "xquartz0 xvelvet0" if left == "x0" else "yquartz0 yvelvet0"
        quote_to = "yquartz0 yvelvet0" if left == "x0" else "xquartz0 xvelvet0"
        return AxialProposalBatch(relationships=[AxialRelationshipDraft(
            from_id=left,
            to_id=right,
            statement=statement,
            passage_id="p-both-a",
            quote="Both ends here xquartz0 xvelvet0 and yquartz0 yvelvet0 together.",
            quote_from=quote_from,
            quote_to=quote_to,
            case_quotes=[
                AxialCaseQuote(passage_id=passage_id, quote=quote_from, endpoint="from")
                for passage_id in ("p-both-a", "p-both-b")
            ] + [
                AxialCaseQuote(passage_id=passage_id, quote=quote_to, endpoint="to")
                for passage_id in ("p-both-a", "p-both-b")
            ],
            paradigm_role="context",
        )])
    if ids == {"x1", "y1"}:
        quote_from = "xquartz1 xvelvet1" if left == "x1" else "yquartz1 yvelvet1"
        other = "yquartz1 yvelvet1" if left == "x1" else "xquartz1 xvelvet1"
        return AxialProposalBatch(relationships=[AxialRelationshipDraft(
            from_id=left,
            to_id=right,
            statement=statement,
            passage_id="p-one-a",
            quote=quote_from,
            quote_from=quote_from,
            case_quotes=[
                AxialCaseQuote(passage_id=passage_id, quote=quote_from, endpoint="from")
                for passage_id in ("p-one-a", "p-one-b")
            ] + [
                AxialCaseQuote(passage_id=passage_id, quote=other, endpoint="to")
                for passage_id in ("p-one-a", "p-one-b")
            ],
            paradigm_role="context",
        )])
    return None


def _code(code_id: str, word_a: str, word_b: str) -> dict:
    return {"code_id": code_id, "code": code_id, "definition": f"{word_a} {word_b}"}


def _corpus():
    codebook = {}
    passages = []
    segments = []
    quotes = {}
    for index in range(7):
        code_id = f"s{index:02d}"
        word_a = f"amber{index}"
        word_b = f"basalt{index}"
        codebook[code_id] = _code(code_id, word_a, word_b)
        passage_id = f"ps{index:02d}"
        text = f"Marker sits alone here for {word_a} {word_b}."
        quotes[code_id] = (passage_id, "Marker sits alone here")
        passages.append({
            "passage_id": passage_id,
            "doc_id": "d-same",
            "respondent_id": "r-same",
            "text": text,
        })
        segments.append({"segment_id": f"seg-{code_id}", "code_id": code_id, "passage_id": passage_id, "quote": text})
    for index, prefix in ((0, "x"), (1, "x"), (2, "x"), (3, "x"), (0, "y"), (1, "y")):
        code_id = f"{prefix}{index}"
        word_a = f"{prefix}quartz{index}"
        word_b = f"{prefix}velvet{index}"
        codebook[code_id] = _code(code_id, word_a, word_b)
        passage_id = f"p{code_id}"
        respondent = "r-x" if prefix == "x" else "r-y"
        text = f"Local note for {word_a} {word_b} only."
        quotes[code_id] = (passage_id, f"Local note for {word_a}")
        passages.append({
            "passage_id": passage_id,
            "doc_id": f"d-{code_id}",
            "respondent_id": respondent,
            "text": text,
        })
        segments.append({"segment_id": f"seg-{code_id}", "code_id": code_id, "passage_id": passage_id, "quote": text})
    cross_terms = []
    for code_id, entry in codebook.items():
        if code_id.startswith(("x", "y")):
            cross_terms.append(entry["definition"])
    passages.append({
        "passage_id": "p-cross",
        "doc_id": "d-cross",
        "respondent_id": "r-cross",
        "text": "A third respondent mentions " + " ".join(cross_terms) + ".",
    })
    raised = list(codebook)
    codebook["not-raised"] = _code("not-raised", "unused", "label")
    passages.append({
        "passage_id": "p-counter",
        "doc_id": "d-counter",
        "respondent_id": "r-counter",
        "text": "however amber0 basalt0 showed up without the other pole.",
    })
    # Two witnesses for x0-y0 and two for x1-y1. No segments, so the pair
    # classes stay as they are. The stub cites these passages.
    passages.append({
        "passage_id": "p-both-a",
        "doc_id": "d-both-a",
        "respondent_id": "r-both-a",
        "text": "Both ends here xquartz0 xvelvet0 and yquartz0 yvelvet0 together.",
    })
    passages.append({
        "passage_id": "p-both-b",
        "doc_id": "d-both-b",
        "respondent_id": "r-both-b",
        "text": "Second witness xquartz0 xvelvet0 plus yquartz0 yvelvet0 recorded.",
    })
    passages.append({
        "passage_id": "p-one-a",
        "doc_id": "d-one-a",
        "respondent_id": "r-one-a",
        "text": "One side first xquartz1 xvelvet1 then yquartz1 yvelvet1 later.",
    })
    passages.append({
        "passage_id": "p-one-b",
        "doc_id": "d-one-b",
        "respondent_id": "r-one-b",
        "text": "One side second xquartz1 xvelvet1 then yquartz1 yvelvet1 later.",
    })
    source = {
        "codebook": list(codebook.values()),
        "passages": passages,
        "segments": segments,
        "memos": [],
        "raised_code_ids": raised,
        "metadata": {
            "raised_code_ids": raised,
            "selection_review_complete": True,
            "selection_status": "applied",
            "selection_withheld": False,
        },
    }
    return source, quotes


class _RejectingCoder(FakeAxialCoder):
    proposal_calls: int = 0
    repair_calls: int = 0
    counter_calls: int = 0
    relation_errors: int = 0
    counter_errors: int = 0
    proposal_timeouts: int = 0

    def proposals(self, body):
        self.proposal_calls += 1
        pair = (body.get("pairs") or [{}])[0]
        passages = [row for row in (body.get("passages") or []) if isinstance(row, dict) and row.get("text")]
        passage = passages[0] if passages else {"passage_id": "ps00", "text": "Marker sits alone here"}
        text = str(passage.get("text") or "")
        quote = text[:22] if len(text) >= 8 else "Marker sits alone here"
        if (self.mode == "accept" or str(self.mode).startswith("counter_")) and not body.get("statement_copy_retry") and self.proposal_calls == 1:
            return AxialProposalBatch(relationships=[
                AxialRelationshipDraft(
                    from_id=str(pair.get("from_id") or ""),
                    to_id=str(pair.get("to_id") or ""),
                    statement=quote,
                    passage_id=str(passage.get("passage_id") or ""),
                    quote=quote,
                    paradigm_role="context",
                )
            ])
        probed = _tier_probe_proposal(pair)
        if probed is not None and not body.get("statement_copy_retry"):
            return probed
        return AxialProposalBatch(relationships=[
            AxialRelationshipDraft(
                from_id=str(pair.get("from_id") or ""),
                to_id=str(pair.get("to_id") or ""),
                statement="These categories come up together for this person.",
                passage_id=str(passage.get("passage_id") or ""),
                quote=quote,
                paradigm_role="context",
            )
        ])

    def relation_review(self, body):
        from automated_grounded_theory.axial import AxialRelationDecision, AxialRelationDecisions
        from automated_grounded_theory.exp_axial_w1 import relation_review_decision

        decisions = []
        for row in body.get("relationships") or []:
            if self.mode == "accept":
                disposition, rationale = (
                    "accepted",
                    "The cited quote is enough to keep the row in play.",
                )
            else:
                disposition, rationale = relation_review_decision(row if isinstance(row, dict) else {})
            decisions.append(AxialRelationDecision(
                relationship_id=str(row.get("relationship_id") or ""),
                disposition=disposition,
                rationale=rationale,
            ))
        return AxialRelationDecisions(relationships=decisions)

    def with_structured_output(self, schema, **kwargs):
        if self.mode in {
            "provider_500", "provider_429", "provider_502", "provider_503", "provider_400",
            "provider_timeout", "provider_connection", "provider_at_5", "provider_proposal_11", "relation_error",
            "counter_500", "counter_503", "counter_connection", "timeout_then_counter",
            "relation_timeout", "timeout_after_one_proposal",
        }:
            from langchain_core.runnables import RunnableLambda

            inner = super().with_structured_output(schema, **kwargs)
            parent = self
            name = getattr(schema, "__name__", "")

            def _raise_selected(_messages):
                parent.call_count += 1
                error = None
                if parent.mode == "provider_timeout" and parent.call_count == 1:
                    error = TimeoutError("timed out")
                elif parent.mode == "provider_connection" and parent.call_count == 1:
                    error = ConnectionError("connection reset")
                elif parent.mode == "provider_at_5" and parent.call_count == 5:
                    error = RuntimeError("HTTP 500")
                    error.status_code = 500
                elif parent.mode == "provider_proposal_11" and name == "AxialProposalBatch" and parent.proposal_calls == 10:
                    error = RuntimeError("HTTP 503")
                    error.status_code = 503
                elif parent.mode in {"counter_500", "counter_503", "counter_connection"} and name == "AxialCounterexampleBatch" and parent.counter_errors == 0:
                    parent.counter_errors += 1
                    if parent.mode == "counter_connection":
                        error = ConnectionError("connection reset")
                    else:
                        code = int(parent.mode.rsplit("_", 1)[-1])
                        error = RuntimeError(f"HTTP {code}")
                        error.status_code = code
                elif parent.mode == "timeout_after_one_proposal" and name == "AxialProposalBatch" and parent.proposal_calls >= 1 and parent.proposal_timeouts == 0:
                    parent.proposal_timeouts += 1
                    error = TimeoutError("timed out")
                elif parent.mode == "timeout_then_counter" and name == "AxialProposalBatch" and parent.proposal_timeouts == 0:
                    parent.proposal_timeouts += 1
                    error = TimeoutError("timed out")
                elif parent.mode == "timeout_then_counter" and name == "AxialCounterexampleBatch" and parent.counter_errors == 0:
                    parent.counter_errors += 1
                    error = TimeoutError("timed out")
                elif parent.mode == "relation_timeout" and name == "AxialRelationDecisions" and parent.relation_errors == 0:
                    parent.relation_errors += 1
                    error = TimeoutError("timed out")
                elif parent.mode == "relation_error" and name == "AxialRelationDecisions" and parent.relation_errors == 0:
                    parent.relation_errors += 1
                    error = RuntimeError("review blew up")
                elif parent.mode.startswith("provider_") and parent.mode not in {"provider_at_5", "provider_timeout", "provider_connection", "provider_proposal_11"} and parent.call_count == 1:
                    code = int(parent.mode.rsplit("_", 1)[-1])
                    error = RuntimeError(f"HTTP {code}")
                    error.status_code = code
                if error is not None:
                    raise error
                parent.call_count -= 1
                return inner.invoke(_messages)

            return RunnableLambda(_raise_selected)
        if self.mode not in {"gate", "all_malformed"}:
            return super().with_structured_output(schema, **kwargs)
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda

        parent = self

        def _call(messages):
            parent.call_count += 1
            name = getattr(schema, "__name__", "")
            from tests.test_v080 import _payload

            body = _payload(messages)
            text = ""
            for message in messages:
                content = message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
                text += str(content)
            usage = {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}
            raw_content = "{}"
            parsed = None
            if name == "AxialProposalBatch":
                if "REPAIR THIS OUTPUT" in text:
                    parent.repair_calls += 1
                    parsed = parent.proposals(body)
                elif parent.mode == "all_malformed":
                    parent.proposal_calls += 1
                    raw = AIMessage(content="this is not valid schema output", usage_metadata=usage)
                    return {"raw": raw, "parsed": None, "parsing_error": ValueError("malformed schema output")}
                else:
                    parent.proposal_calls += 1
                    if parent.proposal_calls == 1:
                        raw = AIMessage(
                            content="this is not valid schema output",
                            usage_metadata=usage,
                        )
                        return {"raw": raw, "parsed": None, "parsing_error": ValueError("malformed schema output")}
                    if parent.proposal_calls == 3:
                        parsed = AxialProposalBatch(relationships=[], nothing_to_propose=True)
                    else:
                        parsed = parent.proposals(body)
            elif name == "AxialCounterexampleBatch":
                parent.counter_calls += 1
                parsed = parent.counterexamples(body)
                if parent.counter_calls == 1 and parent.mode == "gate":
                    # Settles near $0.56, under the $0.60 cap, so the next reservation hits the $0.55 kill guard.
                    usage = {"input_tokens": 448_000, "output_tokens": 20, "total_tokens": 448_020}
            elif name == "AxialRelationDecisions":
                parsed = parent.relation_review(body)
            elif name == "ModelSaturationDecision":
                parsed = schema(assessment="not_saturated", rationale="A later document still adds a code.")
            else:
                parsed = schema()
            raw = AIMessage(content=raw_content, usage_metadata=usage)
            return {"raw": raw, "parsed": parsed, "parsing_error": None}

        return RunnableLambda(_call)


def _history(path, examined, reuse):
    path.write_text(json.dumps({
        "examined_pairs": examined,
        "historical_expenditure": {"calls": 2, "input_tokens": 400, "dollars": 0.02},
        "reuse": reuse,
    }), encoding="utf-8")


def test_preflight_for_the_full_draw_and_the_reduction():
    original = preflight_workload(DRAW_SAME_RESPONDENT, DRAW_LEXICAL)
    assert original["prices"]["input_usd_per_million"] == 1.25
    assert original["prices"]["output_usd_per_million"] == 2.50
    assert FROZEN_TOKEN_PRICES["input_usd_per_million"] == 1.25
    assert original["calls"]["axial_proposal"] == 24
    assert original["calls"]["statement_copy_retry"] == 6
    assert original["calls"]["axial_counterexample_required"] == 24
    assert original["calls"]["axial_counterexample"] == 6
    assert original["counterexample_required_but_blocked"] == 18
    assert original["calls"]["axial_relation_review_required"] == 24
    assert original["calls"]["axial_relation_review"] == 24
    assert original["relation_review_shortfall"] == 0
    assert original["calls"]["axial_saturation_review"] == 1
    assert original["coding_calls"] == 36
    assert original["coding_input_tokens"] == 216_000
    assert original["total_calls"] == 61
    assert original["total_input_tokens"] == 366_000
    assert original["total_output_tokens"] == 55_567
    assert original["output_dollars"] is not None
    assert original["output_dollars"] == pytest.approx(0.138917)
    assert original["input_dollars"] == pytest.approx(0.4575)
    assert original["dollars"] == pytest.approx(0.596417)
    assert original["fits"] is False
    assert "counterexample_required_but_blocked" in original["reasons"]
    assert original["hard_cap_usd"] == 0.60
    assert original["kill_guard_usd"] == 0.55
    reduced = reduce_scope()
    assert reduced["reduced_scope"] == {
        "same_respondent": 8,
        "lexical_cross_case": 4,
        "pairs": 12,
    }
    fitted = reduced["reduced"]
    assert fitted["fits"] is True
    assert fitted["calls"]["statement_copy_retry"] == 6
    assert fitted["calls"]["axial_relation_review"] == 12
    assert fitted["counterexample_required_but_blocked"] == 0
    assert fitted["relation_review_shortfall"] == 0
    assert fitted["calls"]["schema_repair"] == 6
    assert fitted["coding_calls"] == 36
    assert fitted["coding_input_tokens"] == 216_000
    assert fitted["total_calls"] == 49
    assert fitted["total_input_tokens"] == 294_000
    assert fitted["total_output_tokens"] == 46_483
    assert fitted["output_dollars"] == pytest.approx(0.116207)
    assert fitted["dollars"] == pytest.approx(0.483707)
    assert fitted["dollars"] < 0.55
    assert fitted["fits_kill_guard"] is True
    assert original["calls"]["schema_repair"] == 0
    assert original["fits_kill_guard"] is False
    assert "kill_guard" in original["reasons"]
    over = preflight_workload(8, 4, per_call_input=20_000)
    assert over["fits_kill_guard"] is False
    assert "kill_guard" in over["reasons"]
    assert over["fits"] is False
    assert reduced["original"]["pairs"] == 24


def test_a_short_class_stops_without_substitution():
    evidence = {"by_class": {
        CLASS_SAME: [{"from_id": "a", "to_id": "b", "document_cooccurrence": 1}],
        CLASS_LEXICAL: [{"from_id": "c", "to_id": "d"}],
    }}
    draw = select_unexamined_draw(evidence, [], seed=4401)
    assert draw["status"] == "stopped"
    assert draw["reason"] == "class_shortfall"
    assert draw["round"] == []
    assert draw["shortfall"][CLASS_SAME]["available"] == 1
    assert draw["shortfall"][CLASS_LEXICAL]["available"] == 1
    assert draw["lexical_eligibility"]["rule"] == LEXICAL_ELIGIBILITY_RULE
    assert draw["lexical_eligibility"]["eligible"] is False
    assert draw["round"] == []


def test_core_deferral_compares_content_not_run_ids():
    same = {
        "from_id": "a",
        "to_id": "b",
        "statement": "One claim.",
        "quote": "A quote.",
        "evidence_tier": 2,
        "downstream_eligible": True,
        "paradigm_role": "context",
        "document_count": 1,
    }
    baseline = {"eligible_relationships": [same], "category_counts": {"a": 1, "b": 1}}
    renamed = dict(same)
    assert core_differs({"eligible_relationships": [renamed], "category_counts": {"a": 1, "b": 1}}, baseline) is False
    changed = dict(same)
    changed["statement"] = "A different claim."
    assert core_differs({"eligible_relationships": [changed], "category_counts": {"a": 1, "b": 1}}, baseline) is True
    assert core_differs({"eligible_relationships": [], "category_counts": {}}, None) is None


def test_kill_guard_refuses_before_the_call():
    metadata = {
        "exp_dollars_spent": 0.54,
        "procedure": {"exp_axial_w1": {
            "enabled": True,
            "token_prices": FROZEN_TOKEN_PRICES,
            "reuse": [],
        }},
    }
    gated = proposal_gate(
        metadata,
        {"pairs": [{"from_id": "a", "to_id": "b"}]},
        6000,
    )
    assert gated is not None
    assert gated["refused"] is True
    assert gated["reason"] == "kill_guard"
    assert gated["audits"][0]["status"] == "not_sent"


def _book(source):
    return {row["code_id"]: row for row in source["codebook"]}


def _evidence_for(source, code_id):
    passage_ids = [
        str(row.get("passage_id") or "")
        for row in source["segments"]
        if str(row.get("code_id") or "") == code_id
    ]
    return [
        row for row in source["passages"]
        if str(row.get("passage_id") or "") in passage_ids
    ]


def test_exp_axial_w1_unexamined_single_document_round(tmp_path):
    source, quotes = _corpus()
    raised = source["raised_code_ids"]
    book = _book(source)
    evidence = classify_pair_evidence(
        raised,
        source["passages"],
        source["segments"],
        book,
    )
    examined = [{"from_id": "s00", "to_id": "s01"}]
    draw = select_unexamined_draw(evidence, examined, seed=4401)
    assert draw["status"] == "selected"
    assert draw["available"][CLASS_SAME] >= 16
    assert draw["available"][CLASS_LEXICAL] >= 8
    lexical = draw["lexical_eligibility"]
    assert lexical["rule"] == LEXICAL_ELIGIBILITY_RULE
    assert lexical["pattern_min_cases_is_the_rule"] is False
    assert lexical["eligible"] is True
    assert lexical["meeting_rule"] == 8
    assert lexical["failed"] == []
    assert "two distinctive stems" in lexical["statement"]
    assert ("s00", "s01") not in {
        tuple(sorted((row["from_id"], row["to_id"]))) for row in draw["round"]
    }
    scope = reduce_scope(core_candidates=len(raised))["reduced_scope"]
    direct = select_unexamined_draw(
        evidence,
        examined,
        seed=4401,
        same_count=scope["same_respondent"],
        lexical_count=scope["lexical_cross_case"],
    )
    assert direct["status"] == "selected"
    chosen = direct["round"]
    assert {row["evidence_class"] for row in chosen} == {CLASS_SAME, CLASS_LEXICAL}
    accepted = chosen[0]
    rejected_reuse = chosen[1]
    coder_for_fp = _RejectingCoder()
    accepted_evidence = _evidence_for(source, accepted["from_id"]) + _evidence_for(source, accepted["to_id"])
    accepted_passage, accepted_quote = quotes[accepted["from_id"]]
    second_passage, second_quote = quotes[accepted["to_id"]]
    history = tmp_path / "examined-history.json"
    _history(history, examined, [
        {
            "from_id": accepted["from_id"],
            "to_id": accepted["to_id"],
            "request_fingerprint": proposal_request_fingerprint(
                accepted["from_id"],
                accepted["to_id"],
                evidence=accepted_evidence,
                model=coder_for_fp,
                passage_ids=[row["passage_id"] for row in accepted_evidence],
            ),
            "policy_fingerprint": policy_fingerprint(coder_for_fp),
            "relationships": [
                {
                    "from_id": accepted["from_id"],
                    "to_id": accepted["to_id"],
                    "statement": "A stored proposal kept because the fingerprints match.",
                    "passage_id": accepted_passage,
                    "quote": accepted_quote,
                    "paradigm_role": "context",
                },
                {
                    "from_id": accepted["from_id"],
                    "to_id": accepted["to_id"],
                    "statement": "A second stored claim on the same endpoints.",
                    "passage_id": second_passage,
                    "quote": second_quote,
                    "paradigm_role": "context",
                },
            ],
        },
        {
            "from_id": rejected_reuse["from_id"],
            "to_id": rejected_reuse["to_id"],
            "request_fingerprint": "not-the-request",
            "policy_fingerprint": policy_fingerprint(coder_for_fp),
            "relationships": [{
                "from_id": rejected_reuse["from_id"],
                "to_id": rejected_reuse["to_id"],
                "statement": "This stored proposal must not be reused.",
                "passage_id": quotes[rejected_reuse["from_id"]][0],
                "quote": quotes[rejected_reuse["from_id"]][1],
                "paradigm_role": "context",
            }],
        },
    ])
    coder = _RejectingCoder()
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    assert frozen["commit"] == "offline-fixture"
    assert len(frozen["prompts"]) == 64
    with pytest.raises(AxialError, match="refused to start"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints={**frozen, "commit": "different-commit"},
            baseline_core={"eligible_relationships": [], "category_counts": {code_id: 0 for code_id in raised}},
            token_prices=FROZEN_TOKEN_PRICES,
            seed=4401,
            commit="offline-fixture",
            decision_mode="llm",
            interrupt=False,
        )
    assert coder.proposal_calls == 0
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        baseline_core={"eligible_relationships": [], "category_counts": {code_id: 0 for code_id in raised}},
        token_prices=FROZEN_TOKEN_PRICES,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    assert report["status"] == "completed"
    assert report["preflight"]["original"]["pairs"] == 24
    assert report["preflight"]["original"]["coding_calls"] == 36
    assert "axial_core_review" not in report["preflight"]["original"]["calls"]
    assert "axial_core_review" not in report["preflight"]["original"]["calls_sent"]
    assert report["preflight"]["original"]["total_input_tokens"] == 366_000
    assert report["preflight"]["original"]["output_dollars"] is not None
    assert report["preflight"]["original"]["prices"]["output_usd_per_million"] == 2.50
    assert report["preflight"]["reduced"]["coding_calls"] == 36
    assert report["preflight"]["reduced"]["coding_input_tokens"] == 216_000
    assert report["preflight"]["reduced"]["total_calls"] == 49
    assert report["preflight"]["reduced"]["dollars"] == pytest.approx(0.483707)
    assert report["preflight"]["reduced"]["fits_kill_guard"] is True
    assert report["preflight"]["reduced"]["total_calls"] > 36
    assert report["preflight"]["reduced"]["total_input_tokens"] > 216_000
    assert report["preflight"]["reduced_scope"]["same_respondent"] == 8
    assert report["preflight"]["reduced_scope"]["lexical_cross_case"] == 4
    assert report["allowances"]["axial_proposal"] == 12
    assert report["allowances"]["statement_copy_retry"] == 6
    assert report["allowances"]["axial_counterexample"] == 12
    assert report["allowances"]["axial_relation_review"] == 12
    assert report["allowances"]["axial_saturation_review"] == 1
    assert report["preflight"]["reduced"]["counterexample_required_but_blocked"] == 0
    assert report["preflight"]["reduced"]["relation_review_shortfall"] == 0
    assert report["preflight"]["original"]["counterexample_required_but_blocked"] == 18
    reviewed = [row for row in report["result"].relationships if not row.get("synthetic")]
    assert reviewed
    assert all(row.get("reviewer_disposition") for row in reviewed)
    assert report["historical_expenditure"]["dollars"] == 0.02
    assert report["new_spend"]["calls"] > report["metrics"]["overall"]["new_pairs_examined"]
    assert report["universe"]["codebook_codes"] == len(raised) + 1
    assert report["universe"]["pair_universe"] == len(raised) * (len(raised) - 1) // 2
    assert report["universe"]["restricted_to_raised"] is True
    assert report["draw_method"] == "direct_seeded_draw"
    assert "not-raised" not in {row["from_id"] for row in report["round"]}
    assert coder.proposal_calls == len(chosen) - 1
    decisions = {row["decision"] for row in report["reuse_ledger"]}
    assert decisions == {"accepted", "rejected"}
    assert report["core"] == {
        "status": "not_requested",
        "reason": "evaluated separately",
        "calls": 0,
        "dollars": 0,
    }
    assert report["provider_max_attempts"] == 1
    assert report["provider_retries"] == "disabled"
    outcomes = report["pair_outcomes"]
    assert len(outcomes) == len(report["round"]) == 12
    assert {row["status"] for row in outcomes} <= {
        "attempted", "successfully_examined", "empty_response", "failed", "budget_blocked",
    }
    assert report["pair_coverage"]["successfully_examined"] == report["metrics"]["overall"]["new_pairs_examined"]
    assert "accepted" not in report["metrics"]["overall"]["eligibility_failures_by_reason"]
    assert all(row.get("stage") != "axial_core_review" for row in report["attempt_ledger"])
    assert report["saturation"]["status"] in {"executed", "blocked", "not_applicable"}
    assert report["saturation"]["reason"] is not None
    metrics = report["metrics"]
    assert metrics["by_class"][CLASS_SAME]["new_pairs_examined"] == 8
    assert metrics["by_class"][CLASS_LEXICAL]["new_pairs_examined"] == 4
    assert metrics["overall"]["new_pairs_examined"] == 12
    assert metrics["overall"]["grounded_assertions"] > 0
    assert metrics["overall"]["downstream_eligible"] == 0
    assert metrics["overall"]["reviewer_accepted"] >= 1
    assert metrics["overall"]["grounded_assertions_per_pair"] == round(
        metrics["overall"]["grounded_assertions"] / 12, 4
    )
    failures = metrics["overall"]["eligibility_failures_by_reason"]
    dispositions = {row.get("reviewer_disposition") for row in reviewed}
    assert {"accepted", "rejected", "proposed"} <= dispositions
    by_endpoints = {
        tuple(sorted((str(row.get("from_id") or ""), str(row.get("to_id") or "")))): row.get("reviewer_disposition")
        for row in reviewed
    }
    assert by_endpoints[("x0", "y0")] == "accepted"
    assert by_endpoints[("x1", "y1")] == "rejected"
    proposed_rows = sum(1 for row in reviewed if row.get("reviewer_disposition") == "proposed")
    assert report["relation_review"]["left_proposed"] == proposed_rows
    assert metrics["overall"]["left_proposed"] == proposed_rows
    assert metrics["overall"]["reviewer_accepted"] == sum(
        1 for row in reviewed if row.get("reviewer_disposition") == "accepted"
    )
    assert metrics["overall"]["reviewer_rejected"] == sum(
        1 for row in reviewed if row.get("reviewer_disposition") == "rejected"
    )
    assert "reviewer_rejected" not in failures or failures["reviewer_rejected"] == metrics["overall"]["reviewer_rejected"]
    assert "ineligible" not in failures
    assert "accepted" not in failures
    assert "tier_below_min_cases" in failures
    assert "not_accepted" in failures
    assert metrics["overall"]["counterexample_calls"] == 12
    assert metrics["overall"]["counterexample_returned"] == 12
    assert metrics["overall"]["counterexample_relevant"] == 8
    assert metrics["overall"]["counterexample_relevant_unfiltered"] == 12
    assert metrics["overall"]["counterexample_valid_test_false"] == 4
    assert metrics["overall"]["counterexample_valid_test_missing"] == 0
    assert metrics["overall"]["counterexample_relevant_unfiltered"] - metrics["overall"]["counterexample_relevant"] == (
        metrics["overall"]["counterexample_valid_test_false"] + metrics["overall"]["counterexample_valid_test_missing"]
    )
    assert metrics["overall"]["counterexample_relevance"] == 0.6667
    assert metrics["overall"]["counterexample_relevance_unfiltered"] == 1.0
    assert metrics["overall"]["elapsed_seconds"] is not None
    assert metrics["by_class"][CLASS_SAME]["supporting_cases"] is not None
    assert metrics["by_class"][CLASS_LEXICAL]["additional_supporting_cases"] is not None
    relevance = counterexample_relevance_by_class([], chosen)
    assert relevance["overall"]["counterexample_relevance"] is None
    assert relevance["overall"]["counterexample_relevance_unfiltered"] is None
    assert relevance["overall"]["returned_assessments"] == 0
    assert relevance["overall"]["calls"] == 0
    procedure = report["result"].metadata["procedure"]
    assert procedure["max_axial_review_calls"] == 36
    assert procedure["max_axial_review_tokens"] == 216_000
    assert procedure["pattern_min_cases"] == 2
    assert procedure["one_document_one_respondent"] is False
    assert procedure["allowance_transfers"] == []
    assert report["result"].metadata["retry_policy"]["provider_max_attempts"] == 1


def test_headline_relevance_requires_valid_test_and_matches_the_axial_summary():
    """valid_test false stays in the diagnostic and out of the headline."""
    from automated_grounded_theory.relationship_tiers import summarize_counterexample_judgments

    judgments = [
        {"from_id": "a", "to_id": "b", "judgment": "supports", "valid_test": True},
        {"from_id": "a", "to_id": "b", "judgment": "contradicts", "valid_test": False},
        {"from_id": "a", "to_id": "b", "judgment": "qualifies", "valid_test": False},
        {"from_id": "c", "to_id": "d", "judgment": "irrelevant", "valid_test": False},
        {"from_id": "c", "to_id": "d", "judgment": "supports", "valid_test": True},
    ]
    rounds = [
        {"from_id": "a", "to_id": "b", "evidence_class": CLASS_SAME},
        {"from_id": "c", "to_id": "d", "evidence_class": CLASS_LEXICAL},
    ]
    summary = summarize_counterexample_judgments(judgments)
    report = counterexample_relevance_by_class(judgments, rounds)
    overall = report["overall"]
    assert summary["relevant_judgments"] == 2
    assert summary["relevant_unfiltered"] == 4
    assert summary["valid_test_false"] == 2
    assert summary["valid_test_missing"] == 0
    assert summary["relevant_unfiltered"] - summary["relevant_judgments"] == (
        summary["valid_test_false"] + summary["valid_test_missing"]
    )
    assert overall["relevant_assessments"] == summary["relevant_judgments"]
    assert overall["relevant_unfiltered"] == summary["relevant_unfiltered"]
    assert overall["valid_test_false"] == summary["valid_test_false"]
    assert overall["valid_test_missing"] == summary["valid_test_missing"]
    assert overall["relevant_unfiltered"] - overall["relevant_assessments"] == (
        overall["valid_test_false"] + overall["valid_test_missing"]
    )
    assert overall["returned_assessments"] == 5
    assert overall["counterexample_relevance"] == pytest.approx(2 / 5)
    assert overall["counterexample_relevance_unfiltered"] == pytest.approx(4 / 5)
    assert report[CLASS_SAME]["relevant_assessments"] == 1
    assert report[CLASS_SAME]["relevant_unfiltered"] == 3
    assert report[CLASS_SAME]["valid_test_false"] == 2
    assert report[CLASS_SAME]["valid_test_missing"] == 0
    missing = [
        {"from_id": "a", "to_id": "b", "judgment": "supports"},
        {"from_id": "a", "to_id": "b", "judgment": "qualifies", "valid_test": "yes"},
    ]
    missing_summary = summarize_counterexample_judgments(missing)
    assert missing_summary["relevant_judgments"] == 1
    assert missing_summary["relevant_unfiltered"] == 2
    assert missing_summary["valid_test_false"] == 0
    assert missing_summary["valid_test_missing"] == 1
    assert missing_summary["relevant_unfiltered"] - missing_summary["relevant_judgments"] == (
        missing_summary["valid_test_false"] + missing_summary["valid_test_missing"]
    )
    assert report[CLASS_LEXICAL]["relevant_assessments"] == 1
    assert report[CLASS_LEXICAL]["returned_assessments"] == 2


def test_the_package_does_not_shadow_the_experiment_module():
    import automated_grounded_theory as pkg
    import automated_grounded_theory.exp_axial_w1 as mod

    assert pkg.exp_axial_w1 is mod
    assert callable(mod.exp_axial_w1)


def test_lexical_eligibility_can_fail_without_substitution(tmp_path):
    source, _quotes = _corpus()
    examined = [{"from_id": f"x{i}", "to_id": f"y{j}"} for i in range(4) for j in range(2)]
    history = tmp_path / "examined-history.json"
    _history(history, examined, [])
    coder = _RejectingCoder()
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        baseline_core={"eligible_relationships": [], "category_counts": {}},
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    assert report["status"] == "preflight_blocked"
    assert report["status"] != "completed"
    assert report["reason"] in {"lexical_ineligible", "class_shortfall"}
    assert report["model_calls"] == 0
    assert report["new_spend"]["calls"] == 0
    assert coder.proposal_calls == 0
    assert report["draw"]["lexical_eligibility"]["eligible"] is False
    assert report.get("round", []) == []
    assert report["core"]["status"] == "not_requested"
    assert report["core"]["reason"] == "evaluated separately"
    assert report["saturation"]["status"] == "not_applicable"


def test_kill_guard_stops_relation_review_before_the_model():
    import asyncio

    from automated_grounded_theory.axial import AxialDecisionReviewer, AxialRelationDecisions

    reviewer = AxialDecisionReviewer(_RejectingCoder(), max_calls=4, max_tokens=24000, token_budget=6000)
    metadata = {
        "procedure": {"exp_axial_w1": {"enabled": True}},
        "exp_possible_dollars": 0.55,
        "decision_calls_used": 0,
        "decision_calls_by_step": {},
    }
    payload = {
        "kind": "axial_relation_review",
        "relationships": [{"relationship_id": "rel-1", "statement": "A claim."}],
    }
    parsed, audit = asyncio.run(reviewer.decide(payload, AxialRelationDecisions, metadata))
    assert parsed is None
    assert audit["reason"] == "kill_guard"
    assert reviewer.model.call_count == 0


def test_unknown_and_timed_out_usage_stays_unmeasured():
    from automated_grounded_theory.exp_axial_w1 import account_call_spend, dispatch_spend_gate

    metadata = {"procedure": {"exp_axial_w1": {"enabled": True}}}
    account_call_spend(metadata, "axial_counterexample", None, known=False, timed_out=True)
    assert metadata["exp_spend_unknown"] is True
    assert metadata["exp_dollars_spent"] == 0
    assert metadata["exp_possible_dollars"] > 0
    row = metadata["exp_attempt_ledger"][-1]
    assert row["status"] == "timeout"
    assert row["provider_usage"] is None
    assert row["settlement"]["dollars"] is None
    assert row["estimated_input"] != row["provider_usage"]
    metadata["exp_baseline_possible"] = 0.55
    assert dispatch_spend_gate(metadata, "axial_saturation_review", 6000) == "kill_guard"


def test_accepted_rows_send_counterexamples_and_a_malformed_proposal_retries(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [{"from_id": "s00", "to_id": "s01"}], [])
    coder = _RejectingCoder(mode="accept")
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        baseline_core={"eligible_relationships": [], "category_counts": {code_id: 0 for code_id in source["raised_code_ids"]}},
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    assert report["status"] == "completed"
    sent = [
        row for row in report["result"].prompt_log
        if row.get("kind") == "axial_counterexample" and row.get("status") not in {"omitted", "not_sent", "refused"}
    ]
    assert sent
    retries = [
        row for row in report["result"].prompt_log
        if row.get("statement_copy_retry") is True and row.get("status") not in {"omitted", "not_sent"}
    ]
    assert retries
    assert report["preflight"]["original"]["counterexample_required_but_blocked"] == 18


def test_an_interrupted_experiment_can_resume(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [{"from_id": "s00", "to_id": "s01"}], [])
    coder = _RejectingCoder()
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    saver = InMemorySaver()
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        baseline_core={"eligible_relationships": [], "category_counts": {code_id: 0 for code_id in source["raised_code_ids"]}},
        seed=4401,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=True,
        checkpointer=saver,
        thread_id="exp-axial-w1-resume",
    )
    paused = exp_axial_w1(source, coder, **common)
    assert paused["result"].interrupted is True
    resumed = exp_axial_w1(
        source,
        coder,
        resuming=True,
        resume={"relationships": [{
            "relationship_id": paused["result"].relationships[0]["relationship_id"],
            "action": "reject",
        }]},
        **common,
    )
    assert resumed["result"].interrupted is True
    finished = exp_axial_w1(
        source,
        coder,
        resuming=True,
        resume={"decision": "not_saturated", "rationale": "Another document could still add a code."},
        **common,
    )
    assert finished["result"].interrupted is False


def _coverage_holds(outcomes, selected) -> bool:
    if len(outcomes) != len(selected):
        return False
    allowed = {"attempted", "successfully_examined", "empty_response", "failed", "budget_blocked", "provider_stopped"}
    keys = set()
    for row in outcomes:
        if row.get("status") not in allowed or not row.get("reason"):
            return False
        keys.add(tuple(sorted((row["from_id"], row["to_id"]))))
    return keys == set(selected)


def test_prompt_log_empty_response_and_repair_failure_are_specific():
    """These call the production pair reporter. Dropping the prompt-log branch fails them."""
    from automated_grounded_theory.exp_axial_w1 import pair_outcomes

    selected = [{"from_id": "a", "to_id": "b", "evidence_class": "same_respondent"}]
    empty = pair_outcomes(
        selected,
        [],
        [{
            "kind": "axial_proposal",
            "status": "validated",
            "pairs": [{"from_id": "a", "to_id": "b"}],
            "response": {"relationships": [], "nothing_to_propose": True},
        }],
    )
    assert empty[0]["status"] == "empty_response"
    assert empty[0]["reason"] == "nothing_to_propose"
    unrepaired = pair_outcomes(
        selected,
        [],
        [{
            "kind": "axial_proposal",
            "status": "parse_failed",
            "reason": "malformed",
            "pairs": [{"from_id": "a", "to_id": "b"}],
            "response": {},
        }],
    )
    assert unrepaired[0]["status"] == "failed"
    assert unrepaired[0]["reason"] == "parse_failed"
    repaired = pair_outcomes(
        selected,
        [],
        [
            {
                "kind": "axial_proposal",
                "status": "parse_failed",
                "pairs": [{"from_id": "a", "to_id": "b"}],
                "response": {},
            },
            {
                "kind": "schema_repair",
                "status": "validated",
                "pairs": [{"from_id": "a", "to_id": "b"}],
                "parsed": {"relationships": []},
            },
            {
                "kind": "axial_proposal",
                "status": "parse_failed",
                "pairs": [{"from_id": "a", "to_id": "b"}],
                "response": {},
            },
        ],
    )
    assert repaired[0]["reason"] == "parse_failed_after_schema_repair"
    assert unrepaired[0]["reason"] != repaired[0]["reason"]
    never_sent = pair_outcomes(
        [
            {"from_id": "a", "to_id": "b", "evidence_class": "same_respondent"},
            {"from_id": "c", "to_id": "d", "evidence_class": "same_respondent"},
        ],
        [],
        [],
        stop_reason="call_allowance",
    )
    assert {row["status"] for row in never_sent} == {"budget_blocked"}
    assert {row["reason"] for row in never_sent} == {"call_allowance"}
    assert "parse_failed" not in {row["reason"] for row in never_sent}
    selected = [
        {"from_id": "a", "to_id": "b", "evidence_class": "same_respondent"},
        {"from_id": "c", "to_id": "d", "evidence_class": "same_respondent"},
    ]
    sent_then_stopped = pair_outcomes(
        selected,
        [],
        [{
            "kind": "axial_proposal",
            "status": "error",
            "reason": "provider_error_503",
            "pairs": [{"from_id": "a", "to_id": "b"}],
        }],
        stop_reason="provider_error_503",
    )
    by_pair = {(row["from_id"], row["to_id"]): row for row in sent_then_stopped}
    assert by_pair[("a", "b")] == {
        "from_id": "a", "to_id": "b", "evidence_class": "same_respondent",
        "status": "failed", "reason": "provider_error_503",
    }
    assert by_pair[("c", "d")]["status"] == "provider_stopped"
    assert by_pair[("c", "d")]["reason"] == "provider_error_503"
    resumed_stop = pair_outcomes(
        selected,
        [],
        [{
            "kind": "axial_proposal",
            "status": "error",
            "reason": "provider_error_503",
            "pairs": [{"from_id": "a", "to_id": "b"}],
        }],
        stop_reason="",
        provider_stops=[{"reason": "provider_error_503", "stage": "axial_proposal"}],
    )
    resumed_by_pair = {(row["from_id"], row["to_id"]): row for row in resumed_stop}
    assert resumed_by_pair[("c", "d")]["status"] == "provider_stopped"
    assert resumed_by_pair[("c", "d")]["reason"] == "provider_error_503"
    assert resumed_by_pair[("c", "d")]["reason"] != "call_allowance"
    for guard in ("kill_guard", "hard_cap", "call_allowance"):
        guarded = pair_outcomes(
            selected,
            [],
            [],
            stop_reason=guard,
            provider_stops=[{"reason": "provider_error_503", "stage": "axial_proposal"}],
        )
        assert {row["status"] for row in guarded} == {"budget_blocked"}
        assert {row["reason"] for row in guarded} == {guard}


def test_grounded_ignores_the_reviewer_and_downstream_eligibility():
    from automated_grounded_theory.exp_axial_w1 import CLASS_SAME, assertion_is_grounded, build_metrics

    anchored = {
        "from_id": "a",
        "to_id": "b",
        "evidence_tier": 1,
        "evidence_condition": "anchored",
        "downstream_eligible": False,
        "reviewer_disposition": "rejected",
        "endpoint_anchoring": [
            {"endpoint": "from", "anchored": True, "quote": "amber basalt here", "reason": ""},
            {"endpoint": "to", "anchored": True, "quote": "amber basalt here", "reason": ""},
        ],
        "supporting_cases": [
            {"case_id": "r1", "respondent_id": "r1", "document_id": "d1", "both_endpoints": True, "passage_ids": ["p-cited"]},
            {"case_id": "same-document", "document_id": "d1", "both_endpoints": True, "passage_ids": ["p-other"]},
            {"case_id": "r2", "respondent_id": "r2", "document_id": "d2", "both_endpoints": True, "passage_ids": ["p-new"]},
        ],
        "passage_id": "p-cited",
    }
    assert assertion_is_grounded(anchored) is True
    assert assertion_is_grounded({**anchored, "downstream_eligible": True, "reviewer_disposition": "accepted"}) is True
    bare = {**anchored, "endpoint_anchoring": []}
    assert assertion_is_grounded(bare) is False
    metrics = build_metrics(
        round_rows=[{"from_id": "a", "to_id": "b", "evidence_class": CLASS_SAME}],
        relationships=[anchored],
        prompt_log=[],
        elapsed_seconds=None,
        token_prices=None,
    )
    overall = metrics["overall"]
    assert overall["grounded_assertions"] == 1
    assert overall["grounded_assertions_per_pair"] == 1
    assert overall["reviewer_accepted"] == 0
    assert overall["reviewer_rejected"] == 1
    assert overall["downstream_eligible"] == 0
    assert overall["supporting_cases"] == 3
    assert overall["additional_supporting_cases"] == 1
    same_document = {
        **anchored,
        "doc_id": "d1",
        "respondent_id": "r1",
        "supporting_cases": [
            {"case_id": "r1", "both_endpoints": True, "passage_ids": ["p-other"]},
            {"case_id": "r2", "respondent_id": "r2", "document_id": "d2", "both_endpoints": True, "passage_ids": ["p-new"]},
        ],
    }
    missed = build_metrics(
        round_rows=[{"from_id": "a", "to_id": "b", "evidence_class": CLASS_SAME}],
        relationships=[same_document],
        prompt_log=[],
        elapsed_seconds=None,
        token_prices=None,
    )
    assert missed["overall"]["supporting_cases"] == 2
    assert missed["overall"]["additional_supporting_cases"] == 1
    reasons = overall["eligibility_failures_by_reason"]
    assert "ineligible" not in reasons
    assert "accepted" not in reasons
    assert "tier_below_min_cases" in reasons
    assert "not_accepted" in reasons


def test_metrics_tokens_and_dollars_match_the_ledger():
    from automated_grounded_theory.exp_axial_w1 import ledger_measured_spend

    ledger = [
        {
            "status": "settled",
            "stage": "axial_proposal",
            "provider_usage": {"input_tokens": 30, "output_tokens": 12},
            "settlement": {"dollars": 0.000067, "kind": "usage"},
        },
        {
            "status": "settled",
            "stage": "schema_repair",
            "provider_usage": {"input_tokens": 40, "output_tokens": 10},
            "settlement": {"dollars": 0.000075, "kind": "usage"},
        },
        {
            "status": "settled",
            "stage": "axial_saturation_review",
            "provider_usage": {"input_tokens": 6000, "output_tokens": 100},
            "settlement": {"dollars": 0.00775, "kind": "usage"},
        },
        {"status": "budget_blocked", "stage": "axial_counterexample", "provider_usage": None, "settlement": None},
    ]
    measured = ledger_measured_spend(ledger)
    assert measured["input_tokens"] == 6070
    assert measured["output_tokens"] == 122
    assert measured["dollars"] == 0.007892
    unknown = ledger + [{
        "status": "timeout",
        "stage": "axial_relation_review",
        "provider_usage": None,
        "settlement": {"dollars": None, "kind": "timeout"},
    }]
    assert ledger_measured_spend(unknown)["dollars"] is None
    assert ledger_measured_spend(unknown)["input_tokens"] is None


def test_sdk_max_retries_must_be_zero():
    from automated_grounded_theory.axial import AxialError
    from automated_grounded_theory.exp_axial_w1 import force_sdk_max_retries

    class _Retries:
        def __init__(self):
            self.max_retries = 2

    model = _Retries()
    assert force_sdk_max_retries(model) == 0
    assert model.max_retries == 0

    class _Locked:
        @property
        def max_retries(self):
            return 2

        @max_retries.setter
        def max_retries(self, value):
            raise RuntimeError("locked")

    with pytest.raises(AxialError, match="refused to start"):
        force_sdk_max_retries(_Locked())


def test_a_reservation_is_not_expenditure_and_a_timeout_is_possible_spend():
    from automated_grounded_theory.exp_axial_w1 import reserve_attempt, settle_attempt

    metadata = {"procedure": {"exp_axial_w1": {"enabled": True}}}
    held = reserve_attempt(
        metadata,
        "axial_relation_review",
        6000,
        payload_fingerprint="payload-a",
    )
    assert held["status"] == "reserved"
    assert held["provider_usage"] is None
    assert held["estimated_input"] == 6000
    assert held["output_allowance"] > 0
    assert held["reservation"]["dollars"] > 0
    assert metadata["exp_dollars_spent"] == 0
    assert metadata["exp_possible_dollars"] == held["reservation"]["dollars"]
    assert metadata["exp_unresolved_reservation_dollars"] == held["reservation"]["dollars"]
    settle_attempt(metadata, held["attempt_id"], usage={"input_tokens": 30, "output_tokens": 12}, known=True)
    settled = metadata["exp_attempt_ledger"][0]
    assert settled["status"] == "settled"
    assert settled["provider_usage"] == {"input_tokens": 30, "output_tokens": 12}
    assert settled["provider_usage"]["input_tokens"] != settled["estimated_input"]
    assert settled["settlement"]["dollars"] != settled["reservation"]["dollars"]
    assert metadata["exp_dollars_spent"] == settled["settlement"]["dollars"]
    assert metadata["exp_unresolved_reservation_dollars"] == 0
    timed = reserve_attempt(metadata, "axial_saturation_review", 6000, payload_fingerprint="payload-b")
    settle_attempt(metadata, timed["attempt_id"], known=False, timed_out=True)
    timeout_row = metadata["exp_attempt_ledger"][-1]
    assert timeout_row["status"] == "timeout"
    assert timeout_row["provider_usage"] is None
    assert timeout_row["settlement"]["dollars"] is None
    assert metadata["exp_spend_unknown"] is True
    assert metadata["exp_dollars_spent"] == settled["settlement"]["dollars"]
    assert metadata["exp_possible_dollars"] > metadata["exp_dollars_spent"]


def test_relation_review_output_cap_sizes_the_reservation_and_the_preflight():
    """No cap stays at 321. A positive completion cap raises only relation review."""
    from automated_grounded_theory.exp_axial_w1 import (
        STAGE_MAX_OUTPUT,
        configured_completion_cap,
        preflight_workload,
        reserve_attempt,
        resolve_relation_review_output_cap,
        settle_attempt,
    )

    assert resolve_relation_review_output_cap(None) == 321
    assert resolve_relation_review_output_cap(0) == 321
    assert resolve_relation_review_output_cap(100) == 321
    assert resolve_relation_review_output_cap(2048) == 2048
    plain = preflight_workload(8, 4)
    assert plain["stage_max_output"] == STAGE_MAX_OUTPUT
    assert plain["stage_max_output"]["axial_relation_review"] == 321
    assert plain["dollars"] == pytest.approx(0.483707)
    assert plain["total_output_tokens"] == 46_483
    capped = preflight_workload(8, 4, relation_review_output_cap=2048)
    assert capped["stage_max_output"]["axial_relation_review"] == 2048
    assert capped["stage_max_output"]["axial_proposal"] == STAGE_MAX_OUTPUT["axial_proposal"]
    assert capped["stage_max_output"]["axial_saturation_review"] == STAGE_MAX_OUTPUT["axial_saturation_review"]
    assert capped["dollars"] == pytest.approx(0.535518)
    assert capped["fits_kill_guard"] is True
    low = preflight_workload(8, 4, relation_review_output_cap=100)
    assert low["dollars"] == pytest.approx(0.483707)
    assert low["stage_max_output"]["axial_relation_review"] == 321

    class _Capped:
        def __init__(self, **values):
            self.__dict__.update(values)

    assert configured_completion_cap(_Capped()) is None
    assert configured_completion_cap(_Capped(max_tokens=2048)) == 2048
    assert configured_completion_cap(_Capped(max_completion_tokens=1024)) == 1024
    assert configured_completion_cap(_Capped(max_output_tokens=4096)) == 4096
    assert configured_completion_cap(_Capped(max_tokens=100, max_completion_tokens=2048)) == 2048
    assert configured_completion_cap(_Capped(max_tokens=0, model_kwargs={"max_tokens": -1})) is None

    bare = {"procedure": {"exp_axial_w1": {"enabled": True}}}
    held = reserve_attempt(bare, "axial_relation_review", 100, payload_fingerprint="rel")
    assert held["output_allowance"] == 321
    settle_attempt(bare, held["attempt_id"], usage={"input_tokens": 100, "output_tokens": 1055}, known=True)
    settled = bare["exp_attempt_ledger"][0]
    assert settled["provider_usage"]["output_tokens"] == 1055
    assert settled["overshoot"]["output_tokens"] == 1055 - 321

    spec = {"procedure": {"exp_axial_w1": {"enabled": True, "relation_review_output_cap": 2048}}}
    wide = reserve_attempt(spec, "axial_relation_review", 100, payload_fingerprint="wide")
    assert wide["reservation"]["output_tokens"] == 2048
    settle_attempt(spec, wide["attempt_id"], usage={"input_tokens": 100, "output_tokens": 1055}, known=True)
    exact = spec["exp_attempt_ledger"][0]
    assert exact["provider_usage"]["output_tokens"] == 1055
    assert exact.get("overshoot") in (None, {})
    other = reserve_attempt(spec, "axial_proposal", 100, payload_fingerprint="proposal")
    assert other["output_allowance"] == STAGE_MAX_OUTPUT["axial_proposal"]


def test_a_relation_timeout_reserves_the_completion_cap_and_resume_keeps_it(tmp_path, monkeypatch):
    from langgraph.checkpoint.memory import InMemorySaver

    import automated_grounded_theory.exp_axial_w1 as exp

    monkeypatch.setattr(exp, "fingerprint_differences", lambda frozen, current: [])
    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="relation_timeout")
    object.__setattr__(coder, "max_tokens", 2048)
    saver = InMemorySaver()
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id="relation-cap-timeout",
    )
    stopped = exp.exp_axial_w1(source, coder, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["preflight"]["reduced"]["dollars"] == pytest.approx(0.535518)
    assert stopped["preflight"]["reduced"]["stage_max_output"]["axial_relation_review"] == 2048
    assert stopped["result"].metadata["procedure"]["exp_axial_w1"]["relation_review_output_cap"] == 2048
    failed = [row for row in stopped["attempt_ledger"] if row.get("stage") == "axial_relation_review" and row.get("status") == "failed"]
    assert len(failed) == 1
    assert failed[0]["reservation"]["output_tokens"] == 2048
    assert failed[0]["settlement"]["possible_dollars"] == failed[0]["reservation"]["dollars"]
    assert failed[0]["provider_usage"] is None
    resumed = exp.exp_axial_w1(source, coder, resuming=True, **common)
    assert resumed["status"] == "completed"
    restored = [row for row in resumed["attempt_ledger"] if row.get("attempt_id") == failed[0]["attempt_id"]]
    assert len(restored) == 1
    assert restored[0]["status"] == "failed"
    assert restored[0]["reservation"]["output_tokens"] == 2048
    assert restored[0]["settlement"]["possible_dollars"] == failed[0]["settlement"]["possible_dollars"]


def test_saturation_is_the_call_that_meets_the_kill_guard_after_capped_relation_reviews():
    from automated_grounded_theory.exp_axial_w1 import reserve_attempt, settle_attempt

    metadata = {"procedure": {"exp_axial_w1": {"enabled": True, "relation_review_output_cap": 2048}}}
    reserved = []
    for index in range(43):
        row = reserve_attempt(metadata, "axial_relation_review", 6000, payload_fingerprint=f"rel-{index}")
        assert row["status"] == "reserved"
        assert row["output_allowance"] == 2048
        settle_attempt(
            metadata,
            row["attempt_id"],
            usage={"input_tokens": 6000, "output_tokens": 2048},
            known=True,
        )
        reserved.append(row)
    blocked = reserve_attempt(metadata, "axial_saturation_review", 6000, payload_fingerprint="saturation")
    assert blocked["status"] == "budget_blocked"
    assert blocked["reason"] == "kill_guard"
    assert blocked["output_allowance"] != 2048
    assert metadata["exp_attempt_ledger"][-2]["stage"] == "axial_relation_review"
    assert metadata["exp_attempt_ledger"][-1]["stage"] == "axial_saturation_review"


def test_relation_review_packing_ignores_the_completion_cap():
    from automated_grounded_theory.decision_review import build_decision_plan

    ids = [f"rel-{index}" for index in range(6)]

    def estimate(chunk):
        return 400 * len(list(chunk))

    first = build_decision_plan(
        ids, estimate, kind="axial_relation_review", per_request=6000, max_tokens=24000, max_calls=8, omit_reason="single_relationship_exceeds_request_budget",
    )
    second = build_decision_plan(
        ids, estimate, kind="axial_relation_review", per_request=6000, max_tokens=24000, max_calls=8, omit_reason="single_relationship_exceeds_request_budget",
    )
    assert first == second
    assert first["per_request_budget"] == 6000
    assert first["max_tokens"] == 24000
    assert "relation_review_output_cap" not in first
    assert all(len(chunk) == 6 or sum(len(chunk) for chunk in first["chunks"]) == 6 for chunk in first["chunks"])


def test_schema_repair_keeps_the_repaired_stage_output_allowance():
    """A schema repair is ledgered as schema_repair and priced as the stage it repairs."""
    import inspect

    from automated_grounded_theory.exp_axial_w1 import STAGE_MAX_OUTPUT, reserve_attempt

    assert "output_allowance" not in inspect.signature(reserve_attempt).parameters
    metadata = {"procedure": {"exp_axial_w1": {"enabled": True, "relation_review_output_cap": 2048}}}
    counter = reserve_attempt(
        metadata,
        "schema_repair",
        100,
        payload_fingerprint="counter-repair",
        allowance_stage="axial_counterexample",
    )
    relation = reserve_attempt(
        metadata,
        "schema_repair",
        100,
        payload_fingerprint="relation-repair",
        allowance_stage="axial_relation_review",
    )
    assert counter["stage"] == "schema_repair"
    assert counter["output_allowance"] == STAGE_MAX_OUTPUT["axial_counterexample"]
    assert counter["output_allowance"] != STAGE_MAX_OUTPUT["schema_repair"]
    assert relation["stage"] == "schema_repair"
    assert relation["output_allowance"] == 2048


def test_a_relation_review_schema_repair_through_structured_call_reserves_the_cap():
    """Dropping allowance_stage at _structured_call would price the proposal heuristic."""
    import asyncio

    from langchain_core.runnables import RunnableLambda

    from automated_grounded_theory.axial import AxialRelationDecisions, AxialRuntime, _structured_call
    from automated_grounded_theory.exp_axial_w1 import STAGE_MAX_OUTPUT

    class _Timeout:
        max_retries = 0

        def with_structured_output(self, schema, **kwargs):
            def _raise(_messages):
                raise TimeoutError("repair timed out")

            return RunnableLambda(_raise)

    metadata = {"procedure": {"exp_axial_w1": {"enabled": True, "relation_review_output_cap": 2048}}}
    runtime = AxialRuntime(coder=_Timeout(), request_timeout=5, provider_max_attempts=1)
    asyncio.run(
        _structured_call(
            runtime,
            AxialRelationDecisions,
            [{"role": "user", "content": "repair the relation review"}],
            kind="schema_repair",
            repairs_kind="axial_relation_review",
            metadata=metadata,
            stage="coding",
            attempt_repair=False,
        )
    )
    row = metadata["exp_attempt_ledger"][-1]
    assert row["stage"] == "schema_repair"
    assert row["output_allowance"] == 2048
    assert row["reservation"]["output_tokens"] == 2048
    assert row["output_allowance"] != STAGE_MAX_OUTPUT["schema_repair"]


def _experiment_metadata(**extra):
    metadata = {
        "procedure": {"exp_axial_w1": {"enabled": True, "allowances": {}}},
        "axial_stop": "",
        "stage_outcomes": {},
    }
    metadata.update(extra)
    return metadata


def test_the_checkpoint_and_the_report_share_one_status_rule():
    """completed, budget_limited, and incomplete are one rule on both surfaces."""
    from automated_grounded_theory.axial import _apply_run_status
    from automated_grounded_theory.exp_axial_w1 import COUNTEREXAMPLE_BUDGET_STOP, experiment_run_status

    def agreed(metadata):
        _apply_run_status(metadata)
        terminal = experiment_run_status(metadata)
        assert metadata["status"] == terminal["status"]
        assert metadata["stop"] == terminal["stop"]
        assert metadata["complete"] is terminal["complete"]
        assert metadata["stop_detail"] == terminal["stop_detail"]
        return metadata

    clean = agreed(_experiment_metadata(
        stage_outcomes={"counterexamples": {"required": True, "status": "budget_limited", "reason": "budget"}},
        axial_counterexample_relevance={
            "no_call_reason": "budget",
            "plausible_candidates": 33,
            "attempted": 12,
            "remaining_candidates": 21,
        },
    ))
    assert clean["status"] == "completed"
    assert clean["complete"] is True
    assert clean["stop"] == COUNTEREXAMPLE_BUDGET_STOP
    assert clean["stop_detail"] == "unsearched_counterexample_candidates"
    assert clean["stage_outcomes"]["counterexamples"]["reason"] == COUNTEREXAMPLE_BUDGET_STOP
    assert clean["stop"] not in {"budget", "token_allowance", "call_allowance", "kill_guard", "hard_cap"}

    resumed = agreed(_experiment_metadata(
        provider_error_history=[{"reason": "provider_error_timeout", "stage": "axial_proposal"}],
        stage_outcomes={"counterexamples": {"required": True, "status": "budget_limited", "reason": "budget"}},
        axial_counterexample_relevance={"no_call_reason": "budget", "remaining_candidates": 4},
    ))
    assert resumed["status"] == "completed"
    assert resumed["stop"] == ""
    assert resumed["complete"] is True
    assert resumed["stage_outcomes"]["counterexamples"]["reason"] == COUNTEREXAMPLE_BUDGET_STOP

    for ceiling in ("token_allowance", "call_allowance"):
        limited = agreed(_experiment_metadata(
            axial_stop=ceiling,
            provider_error_history=[{"reason": "provider_error_timeout", "stage": "axial_proposal"}],
            stage_outcomes={"proposals": {"required": True, "status": "budget_limited", "reason": ceiling}},
        ))
        assert limited["status"] == "budget_limited"
        assert limited["stop"] == ceiling
        assert limited["complete"] is False
        assert limited["stop_detail"] == "coding_ceiling"

    for guard in ("kill_guard", "hard_cap"):
        blocked = agreed(_experiment_metadata(
            axial_stop=guard,
            stage_outcomes={"counterexamples": {"required": True, "status": "budget_limited", "reason": "budget"}},
            axial_counterexample_relevance={"no_call_reason": "budget", "remaining_candidates": 3},
        ))
        assert blocked["status"] == "incomplete"
        assert blocked["stop"] == guard
        assert blocked["complete"] is False
        assert blocked["stop_detail"] == "dollar_guard"
        assert blocked["stop"] != COUNTEREXAMPLE_BUDGET_STOP

    from_ledger = agreed(_experiment_metadata(
        exp_attempt_ledger=[{"stage": "axial_saturation_review", "status": "budget_blocked", "reason": "hard_cap"}],
    ))
    assert from_ledger["status"] == "incomplete"
    assert from_ledger["stop"] == "hard_cap"
    assert from_ledger["stop_detail"] == "dollar_guard"

    closed = agreed(_experiment_metadata(
        researcher_saturation={"decision": "not_saturated", "rationale": "Another document could add a code.", "actor": "human"},
        exp_attempt_ledger=[{"stage": "axial_counterexample", "status": "budget_blocked", "reason": "kill_guard"}],
        stage_outcomes={"counterexamples": {"required": True, "status": "budget_limited", "reason": "budget"}},
        axial_counterexample_relevance={"no_call_reason": "budget", "remaining_candidates": 2},
    ))
    assert closed["status"] == "completed"
    assert closed["stop"] == COUNTEREXAMPLE_BUDGET_STOP
    assert closed["complete"] is True


def test_a_package_run_keeps_the_unsearched_candidate_label():
    from automated_grounded_theory.axial import _apply_run_status

    metadata = {
        "stage_outcomes": {"counterexamples": {"required": True, "status": "budget_limited", "reason": "budget"}},
        "axial_counterexample_relevance": {"no_call_reason": "budget", "remaining_candidates": 3},
    }
    _apply_run_status(metadata)
    assert metadata["status"] == "budget_limited"
    assert metadata["stop"] == "budget"
    assert metadata["complete"] is False
    assert metadata["stage_outcomes"]["counterexamples"]["reason"] == "budget"
    assert metadata["axial_counterexample_relevance"]["no_call_reason"] == "budget"


def test_no_completion_cap_omits_the_relation_review_output_field():
    from automated_grounded_theory.exp_axial_w1 import persisted_relation_review_output_cap

    assert persisted_relation_review_output_cap(321) is None
    assert persisted_relation_review_output_cap(2048) == 2048


def test_relation_review_output_above_the_heuristic_is_an_overshoot():
    """321 tokens is the 800-character rationale heuristic, not a schema cap."""
    from automated_grounded_theory.axial import AxialRelationDecisions
    from automated_grounded_theory.exp_axial_w1 import (
        HARD_CAP_USD,
        KILL_GUARD_USD,
        STAGE_MAX_OUTPUT,
        preflight_workload,
        reserve_attempt,
        settle_attempt,
    )

    allowance = STAGE_MAX_OUTPUT["axial_relation_review"]
    assert allowance == 321
    rationale = AxialRelationDecisions.model_fields["relationships"].annotation.__args__[0].model_fields["rationale"]
    assert all(getattr(item, "max_length", None) in {None, 0} for item in rationale.metadata)
    metadata = {"procedure": {"exp_axial_w1": {"enabled": True, "allowances": {}}}}
    held = reserve_attempt(metadata, "axial_relation_review", 100, payload_fingerprint="rel")
    assert held["reservation"]["output_tokens"] == 321
    settle_attempt(
        metadata,
        held["attempt_id"],
        usage={"input_tokens": 100, "output_tokens": 1055},
        known=True,
    )
    row = metadata["exp_attempt_ledger"][0]
    assert row["status"] == "settled"
    assert row["provider_usage"]["output_tokens"] == 1055
    assert row["overshoot"]["output_tokens"] == 1055 - 321
    fitted = preflight_workload(8, 4)
    assert fitted["dollars"] == pytest.approx(0.483707)
    assert fitted["fits_kill_guard"] is True
    assert fitted["dollars"] <= KILL_GUARD_USD <= HARD_CAP_USD


def test_stored_saturation_review_rebuilds_the_reason_without_model_saturation():
    """The live model_saturation object is not what a stored report keeps."""
    from automated_grounded_theory.exp_axial_w1 import persist_saturation_review, saturation_record

    def rebuild(metadata, ledger):
        saved = persist_saturation_review(metadata)
        stored = json.loads(json.dumps({
            "saturation_review": saved,
            "attempt_ledger": ledger,
        }))
        reloaded = {"exp_saturation_review": stored["saturation_review"]}
        assert "model_saturation" not in reloaded
        return saturation_record(reloaded, stored["attempt_ledger"]), stored["saturation_review"]

    returned, saved = rebuild(
        {
            "model_saturation": {
                "assessment": "not_saturated",
                "rationale": "A later document still adds a code.",
                "model_judgment": True,
            }
        },
        [{"stage": "axial_saturation_review", "status": "settled"}],
    )
    assert saved == {
        "assessment": "not_saturated",
        "rationale": "A later document still adds a code.",
    }
    assert returned["status"] == "executed"
    assert returned["reason"] == "not_saturated"
    assert returned["calls"] == 1

    failed, failed_saved = rebuild(
        {},
        [{"stage": "axial_saturation_review", "status": "failed", "reason": "provider_error_500"}],
    )
    assert failed_saved == {"assessment": None, "rationale": None}
    assert failed["status"] == "executed"
    assert failed["reason"] is None
    assert failed["calls"] == 1

    blocked, blocked_saved = rebuild(
        {},
        [{"stage": "axial_saturation_review", "status": "budget_blocked", "reason": "kill_guard"}],
    )
    assert blocked_saved == {"assessment": None, "rationale": None}
    assert blocked == {"status": "blocked", "reason": "kill_guard", "calls": 0}

    absent, absent_saved = rebuild({}, [])
    assert absent_saved == {"assessment": None, "rationale": None}
    assert absent == {"status": "not_applicable", "reason": "saturation_review_did_not_run", "calls": 0}

    blank, blank_saved = rebuild(
        {"model_saturation": {"assessment": "", "rationale": "   ", "model_judgment": True}},
        [{"stage": "axial_saturation_review", "status": "settled"}],
    )
    assert blank_saved == {"assessment": None, "rationale": None}
    assert blank["reason"] is None


def test_an_empty_examined_universe_is_no_work(tmp_path):
    source, _quotes = _corpus()
    raised = source["raised_code_ids"]
    evidence = classify_pair_evidence(raised, source["passages"], source["segments"], _book(source))
    examined = []
    for name in (CLASS_SAME, CLASS_LEXICAL):
        for row in evidence["by_class"][name]:
            examined.append({"from_id": row["from_id"], "to_id": row["to_id"]})
    history = tmp_path / "examined-history.json"
    _history(history, examined, [])
    coder = _RejectingCoder()
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    assert report["status"] == "no_work"
    assert report["status"] != "completed"
    assert report["model_calls"] == 0
    assert report["new_spend"]["calls"] == 0
    assert coder.proposal_calls == 0
    assert report["core"]["reason"] == "evaluated separately"
    assert report["saturation"]["status"] == "not_applicable"


def test_exp_axial_w1_integration_gate(tmp_path):
    """One resumed run: list codebook, mixed review, schema repair, blocked counterexample, guard, spend continuity."""
    from langgraph.checkpoint.memory import InMemorySaver

    source, _quotes = _corpus()
    assert isinstance(source["codebook"], list)
    assert len(source["codebook"]) > len(source["raised_code_ids"])
    history = tmp_path / "examined-history.json"
    _history(history, [{"from_id": "s00", "to_id": "s01"}], [])
    coder = _RejectingCoder(mode="gate")
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    saver = InMemorySaver()
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=True,
        checkpointer=saver,
        thread_id="exp-axial-w1-gate",
        provider_max_attempts=4,
    )
    paused = exp_axial_w1(source, coder, **common)
    assert paused["result"].interrupted is True
    assert paused["result"].interrupt_payload["kind"] == "axial_relations"
    assert paused["provider_max_attempts"] == 1
    assert paused["result"].metadata["retry_policy"]["provider_max_attempts"] == 1
    ledger_at_pause = list(paused["attempt_ledger"])
    ids_at_pause = [row["attempt_id"] for row in ledger_at_pause]
    assert ids_at_pause == list(dict.fromkeys(ids_at_pause))
    repairs = [row for row in ledger_at_pause if row["stage"] == "schema_repair"]
    assert repairs
    assert repairs[0]["status"] == "settled"
    assert repairs[0]["reservation"] is not None
    assert isinstance(repairs[0]["reservation"], dict)
    assert repairs[0]["reservation"]["dollars"] > 0
    assert repairs[0]["reservation"]["input_tokens"] >= repairs[0]["estimated_input"]
    assert repairs[0]["provider_usage"]["input_tokens"] != repairs[0]["estimated_input"]
    assert paused["sdk_max_retries"] == 0
    assert coder.max_retries == 0
    assert coder.repair_calls == 1
    spent_at_pause = paused["result"].metadata["exp_dollars_spent"]
    calls_at_pause = paused["new_spend"]["calls"]
    budget_at_pause = int(paused["result"].metadata["provider_budget"]["calls_used"])
    allowances_at_pause = dict(paused["result"].metadata["procedure"])
    assert allowances_at_pause["max_axial_review_calls"] == 36
    relationships = [row for row in paused["result"].relationships if not row.get("synthetic")]
    assert relationships
    actions = []
    accepted = 0
    rejected = 0
    for row in relationships:
        keep = "s00" in {str(row.get("from_id") or ""), str(row.get("to_id") or "")}
        actions.append({
            "relationship_id": row["relationship_id"],
            "action": "accept" if keep else "reject",
        })
        accepted += int(keep)
        rejected += int(not keep)
    assert accepted and rejected
    resumed = exp_axial_w1(
        source,
        coder,
        resuming=True,
        resume={"relationships": actions},
        **common,
    )
    assert resumed["result"].interrupted is True
    assert resumed["result"].interrupt_payload["kind"] == "thematic_saturation"
    ledger_mid = list(resumed["attempt_ledger"])
    ids_mid = [row["attempt_id"] for row in ledger_mid]
    assert len(ids_mid) == len(set(ids_mid))
    assert ids_mid[: len(ids_at_pause)] == ids_at_pause
    for before, after in zip(ledger_at_pause, ledger_mid):
        assert after["attempt_id"] == before["attempt_id"]
        assert after["status"] == before["status"]
        assert after["settlement"] == before["settlement"]
    new_rows = ledger_mid[len(ledger_at_pause):]
    assert new_rows
    assert all(row["stage"] != "axial_proposal" for row in new_rows)
    blocked = [row for row in new_rows if row["status"] == "budget_blocked"]
    assert blocked
    assert blocked[0]["stage"] == "axial_counterexample"
    assert blocked[0]["reason"] == "kill_guard"
    assert blocked[0]["reservation"] is None
    assert coder.counter_calls == 1
    assert resumed["guard_exhaustion"]["stage"] == "axial_counterexample"
    assert resumed["new_spend"]["calls"] == calls_at_pause + 1
    assert resumed["result"].metadata["exp_dollars_spent"] > spent_at_pause
    assert int(resumed["result"].metadata["provider_budget"]["calls_used"]) >= budget_at_pause
    assert resumed["result"].metadata["procedure"]["max_axial_review_calls"] == 36
    assert resumed["saturation"]["status"] == "not_applicable"
    assert resumed["saturation"]["reason"] == "awaiting_saturation_resume"
    finished = exp_axial_w1(
        source,
        coder,
        resuming=True,
        resume={"decision": "not_saturated", "rationale": "Another document could still add a code."},
        **common,
    )
    assert finished["result"].interrupted is False
    assert finished["status"] == "completed"
    final_ids = [row["attempt_id"] for row in finished["attempt_ledger"]]
    assert final_ids == ids_mid
    assert finished["new_spend"]["calls"] == resumed["new_spend"]["calls"]
    assert finished["result"].metadata["exp_dollars_spent"] == resumed["result"].metadata["exp_dollars_spent"]
    assert finished["saturation"]["status"] == "executed"
    assert finished["saturation"]["actor"] == "human"
    assert finished["saturation"]["reason"] == "not_saturated"
    assert finished["core"]["status"] == "not_requested"
    assert finished["core"]["reason"] == "evaluated separately"
    outcomes = finished["pair_outcomes"]
    selected = {tuple(sorted((row["from_id"], row["to_id"]))) for row in finished["round"]}
    assert _coverage_holds(outcomes, selected)
    by_status = finished["pair_coverage"]["by_status"]
    assert by_status.get("empty_response") == 1
    assert by_status.get("successfully_examined") == len(selected) - 1
    empty_rows = [row for row in outcomes if row["status"] == "empty_response"]
    assert empty_rows[0]["reason"] == "nothing_to_propose"
    assert all(row.get("reason") for row in outcomes)
    assert finished["metrics"]["overall"]["new_pairs_examined"] == len(selected) - 1
    assert "accepted" not in (finished["metrics"]["overall"].get("eligibility_failures_by_reason") or {})
    counter = finished["counterexamples"]
    assert counter["calls"] >= 1
    assert counter["returned_assessments"] >= 1
    assert counter["relevant_unfiltered"] >= 1
    assert counter["relevant_assessments"] <= counter["relevant_unfiltered"]
    assert counter["counterexample_relevance"] is not None
    assert counter["counterexample_relevance_unfiltered"] is not None
    kept = [row for row in finished["result"].relationships if not row.get("synthetic")]
    dispositions = {str(row.get("human_disposition") or row.get("disposition") or "") for row in kept}
    requested = {str(row.get("acceptance_requested") or "") for row in kept}
    assert "accepted" in requested
    assert "rejected" in dispositions
    assert "accepted" not in (finished["metrics"]["overall"].get("eligibility_failures_by_reason") or {})
    sent_counter = [
        row for row in finished["attempt_ledger"]
        if row["stage"] == "axial_counterexample" and row["status"] == "settled"
    ]
    assert sent_counter
    assert sent_counter[0]["reservation"] is not None
    assert sent_counter[0]["overshoot"] is not None
    assert sent_counter[0]["overshoot"]["input_tokens"] > 0
    assert finished["reservation_overshoot"]["attempts"] >= 1
    from automated_grounded_theory.exp_axial_w1 import ledger_measured_spend

    measured = ledger_measured_spend(finished["attempt_ledger"])
    assert finished["metrics"]["overall"]["input_tokens"] == measured["input_tokens"]
    assert finished["metrics"]["overall"]["dollars"] == measured["dollars"]
    assert finished["new_spend"]["dollars"] == measured["dollars"]
    assert finished["new_spend"]["input_tokens"] == measured["input_tokens"]
    by_class = finished["metrics"]["by_class"]
    unattributed = finished["metrics"]["unattributed"]
    assert (
        by_class[CLASS_SAME]["input_tokens"]
        + by_class[CLASS_LEXICAL]["input_tokens"]
        + unattributed["input_tokens"]
    ) == measured["input_tokens"]
    assert (
        by_class[CLASS_SAME]["dollars"]
        + by_class[CLASS_LEXICAL]["dollars"]
        + unattributed["dollars"]
    ) == pytest.approx(measured["dollars"])
    allowances = {row["stage"]: row for row in finished["allowance_accounting"]["stages"]}
    assert allowances["axial_proposal"]["consumed"] <= allowances["axial_proposal"]["reserved"]
    assert allowances["schema_repair"]["consumed"] <= allowances["schema_repair"]["reserved"]
    assert allowances["statement_copy_retry"]["consumed"] <= allowances["statement_copy_retry"]["reserved"]
    assert finished["allowance_accounting"]["within_allowance"] is True


def test_candidate_manifest_pins_the_package_head(tmp_path):
    import subprocess

    source, _quotes = _corpus()
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    out = tmp_path / "exp-axial-w1-candidate.json"
    refused = subprocess.run(
        [sys.executable, "scripts/exp_axial_w1_manifest.py", "--out", str(tmp_path / "incomplete.json")],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0
    subprocess.check_call(
        [
            sys.executable,
            "scripts/exp_axial_w1_manifest.py",
            "--out", str(out),
            "--source", str(source_path),
            "--examined-history", str(history),
        ],
        cwd=Path.cwd(),
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    assert payload["candidate_manifest_version"] == 2
    assert payload["freeze_kind"] == "complete"
    assert payload["experiment"] == "exp-axial-w1"
    assert payload["commit"] == head
    assert payload["fingerprint_scheme"]["digest"] == "sha256"
    assert payload["fingerprint_scheme"]["json"]["ensure_ascii"] is False
    assert payload["prompts"] == frozen["prompts"]
    assert payload["eligibility_rules"] == frozen["eligibility_rules"]
    assert payload["model"] == "grok-4.20-0309-non-reasoning"
    assert str(payload["model_name"]).startswith("ChatXAI:")
    assert payload["sdk_max_retries"] == 0
    assert payload["timeout"] == 300
    assert payload["seed"] == 4401
    assert payload["export_manifest"]
    assert payload["examined_history_sha256"]
    assert set(payload["fingerprints"]) >= {"commit", "export_manifest", "model_config", "prompts", "eligibility_rules", "draw_mode", "pair_list_sha256", "examined_history_sha256"}
    assert "unspecified" not in out.read_text(encoding="utf-8")
    assert payload["prices"]["input_usd_per_million"] == 1.25
    assert payload["prices"]["output_usd_per_million"] == 2.50
    assert "6766bd28fc27cf41" not in out.read_text(encoding="utf-8")


def test_chatxai_transport_sends_one_request_when_the_server_errors():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from langchain_xai import ChatXAI

    from automated_grounded_theory.exp_axial_w1 import force_sdk_max_retries, transport_sdk_retries

    hits = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            hits["n"] += 1
            body = b'{"error":{"message":"no","type":"server_error"}}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        model = ChatXAI(
            model="grok-4.20-0309-non-reasoning",
            api_key="dummy",
            base_url=f"http://{host}:{port}/v1",
            max_retries=2,
            timeout=5,
        )
        assert model.root_client.max_retries == 2
        recorded = force_sdk_max_retries(model, timeout=300)
        assert recorded == 0
        assert transport_sdk_retries(model) == 0
        assert model.root_client.max_retries == 0
        assert model.root_async_client.max_retries == 0
        model.max_retries = 5
        assert transport_sdk_retries(model) == 0
        try:
            model.invoke("hello")
        except Exception:
            pass
        assert hits["n"] == 1
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_manifest_model_config_matches_a_real_chatxai_client(tmp_path):
    import importlib.util

    from automated_grounded_theory.exp_axial_w1 import (
        _sha,
        apply_experiment_sampling,
        build_experiment_model,
        configured_timeout,
        experiment_model_config,
    )

    spec = importlib.util.spec_from_file_location(
        "exp_axial_w1_manifest",
        Path("scripts/exp_axial_w1_manifest.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    build_manifest = module.build_manifest

    source, _quotes = _corpus()
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    client = build_experiment_model()
    runtime = _sha(experiment_model_config(client, timeout=configured_timeout(client, 300)))
    manifest = build_manifest(source_path, commit="offline-fixture", history_path=history)
    assert manifest["model_config"] == runtime
    assert manifest["seed"] == 4401
    assert str(manifest["model_name"]).startswith("ChatXAI:")
    assert manifest["sdk_max_retries"] == 0
    assert manifest["timeout"] == 300
    shifted = build_manifest(source_path, commit="offline-fixture", history_path=history, seed=4402)
    assert shifted["seed"] == 4402
    assert shifted["model_config"] != manifest["model_config"]
    apply_experiment_sampling(client, seed=4402)
    assert shifted["model_config"] == _sha(experiment_model_config(client, timeout=configured_timeout(client, 300), seed=4402))
    assert shifted["prompts"] == manifest["prompts"]
    assert shifted["eligibility_rules"] == manifest["eligibility_rules"]
    assert shifted["policy_version"] == manifest["policy_version"]
    from automated_grounded_theory.exp_axial_w1 import startup_fingerprint

    sourced = build_manifest(source_path, commit="offline-fixture", history_path=history, seed=4402)
    current = startup_fingerprint(
        source,
        client,
        commit="offline-fixture",
        timeout=sourced["timeout"],
        seed=4402,
    )
    assert sourced["seed"] == 4402
    assert sourced["model_config"] == current["model_config"]
    assert module.main([
        "--out", str(tmp_path / "cli.json"),
        "--commit", "offline-fixture",
        "--seed", "7",
        "--source", str(source_path),
        "--examined-history", str(history),
    ]) == 0
    assert json.loads((tmp_path / "cli.json").read_text(encoding="utf-8"))["seed"] == 7


def test_a_quote_copy_retry_does_not_consume_the_last_proposal(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [{"from_id": "s00", "to_id": "s01"}], [])
    coder = _RejectingCoder(mode="accept")
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    outcomes = report["pair_outcomes"]
    assert len(outcomes) == 12
    assert all(row["status"] == "successfully_examined" for row in outcomes)
    assert all(row["reason"] != "parse_failed" for row in outcomes)
    retries = [
        row for row in report["attempt_ledger"]
        if row["stage"] == "statement_copy_retry" and row["status"] == "settled"
    ]
    proposals = [
        row for row in report["attempt_ledger"]
        if row["stage"] == "axial_proposal" and row["status"] == "settled"
    ]
    assert retries
    assert len(proposals) == 12
    allowances = {row["stage"]: row for row in report["allowance_accounting"]["stages"]}
    assert allowances["statement_copy_retry"]["consumed"] >= 1
    assert allowances["statement_copy_retry"]["consumed"] <= allowances["statement_copy_retry"]["reserved"]
    assert allowances["axial_proposal"]["consumed"] == 12
    assert allowances["axial_proposal"]["consumed"] <= allowances["axial_proposal"]["reserved"]


def test_ledger_class_spend_adds_up_including_output():
    from automated_grounded_theory.exp_axial_w1 import CLASS_LEXICAL, CLASS_SAME, ledger_class_spend

    ledger = [
        {
            "status": "settled",
            "stage": "axial_proposal",
            "evidence_class": CLASS_SAME,
            "provider_usage": {"input_tokens": 100, "output_tokens": 40},
            "settlement": {"dollars": 0.000225},
        },
        {
            "status": "settled",
            "stage": "schema_repair",
            "evidence_class": CLASS_LEXICAL,
            "provider_usage": {"input_tokens": 50, "output_tokens": 10},
            "settlement": {"dollars": 0.000087},
        },
        {
            "status": "settled",
            "stage": "axial_saturation_review",
            "evidence_class": None,
            "provider_usage": {"input_tokens": 20, "output_tokens": 5},
            "settlement": {"dollars": 0.000037},
        },
    ]
    buckets = ledger_class_spend(ledger)
    assert buckets[CLASS_SAME]["input_tokens"] == 100
    assert buckets[CLASS_SAME]["output_tokens"] == 40
    assert buckets[CLASS_LEXICAL]["output_tokens"] == 10
    assert buckets["unattributed"]["input_tokens"] == 20
    assert (
        buckets[CLASS_SAME]["dollars"]
        + buckets[CLASS_LEXICAL]["dollars"]
        + buckets["unattributed"]["dollars"]
    ) == pytest.approx(0.000349)


def _assert_allowances_within_reserve(report):
    sources = (
        report["allowance_accounting"]["stages"],
        report["result"].metadata["allowance_accounting"]["stages"],
    )
    for stages in sources:
        for row in stages:
            reserved = row.get("reserved")
            if reserved is None:
                continue
            assert int(row.get("consumed") or 0) <= int(reserved)
            if "within_allowance" in row:
                assert row["within_allowance"] is True


def _offline_common(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    return source, history, frozen


def test_a_clean_stub_run_agrees_on_status_and_names_unsearched_candidates(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    saver = InMemorySaver()
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id="clean-status",
    )
    stored = saver.get({"configurable": {"thread_id": "clean-status"}})
    checkpoint = stored["channel_values"]["metadata"]
    meta = report["result"].metadata
    assert report["status"] == meta["status"] == checkpoint["status"]
    assert report["stop"] == meta["stop"] == checkpoint["stop"]
    assert report["complete"] is meta["complete"] is checkpoint["complete"]
    assert report["stop_detail"] == meta["stop_detail"] == checkpoint["stop_detail"]
    assert "relation_review_output_cap" not in meta["procedure"]["exp_axial_w1"]
    relevance = meta.get("axial_counterexample_relevance") or {}
    assert int(relevance.get("remaining_candidates") or 0) > 0
    assert int(relevance.get("attempted") or 0) == 12
    assert report["status"] == "completed"
    assert report["complete"] is True
    assert report["stop"] == "counterexample_budget"
    assert report["stop_detail"] == "unsearched_counterexample_candidates"
    assert relevance.get("no_call_reason") == "counterexample_budget"
    assert meta["stage_outcomes"]["counterexamples"]["status"] == "budget_limited"
    assert meta["stage_outcomes"]["counterexamples"]["reason"] == "counterexample_budget"


@pytest.mark.parametrize("mode,code", [
    ("provider_500", 500),
    ("provider_429", 429),
    ("provider_502", 502),
    ("provider_503", 503),
    ("provider_400", 400),
    ("provider_timeout", "timeout"),
    ("provider_connection", "connectionerror"),
])
def test_provider_error_settles_possible_spend_and_resume_keeps_it(tmp_path, mode, code):
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode=mode)
    saver = InMemorySaver()
    thread = f"provider-{code}"
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id=thread,
    )
    assert report["status"] == "incomplete"
    assert report["reason"] == f"provider_error_{code}"
    if code == "timeout":
        assert set(report["provider_error_history"][0]) == {"reason", "stage"}
    assert report["provider_max_attempts"] == 1
    assert coder.call_count == 1
    failed = [row for row in report["attempt_ledger"] if row.get("status") == "failed"]
    assert len(failed) == 1
    row = failed[0]
    assert row["reason"] == f"provider_error_{code}"
    assert row["spend"] == "unknown/possible"
    assert row["provider_usage"] is None
    assert row["settlement"]["dollars"] is None
    assert row["settlement"]["possible_dollars"] == row["reservation"]["dollars"]
    assert report["new_spend"]["dollars"] is None
    assert report["new_spend"]["possible_dollars"] == row["reservation"]["dollars"]
    matched = [
        item for item in report["pair_outcomes"]
        if item["status"] == "failed" and item["reason"] == f"provider_error_{code}"
    ]
    assert len(matched) == 1
    assert any(item["status"] == "provider_stopped" and item["reason"] == f"provider_error_{code}" for item in report["pair_outcomes"])
    attempt_id = row["attempt_id"]
    possible = row["settlement"]["possible_dollars"]
    resumed = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id=thread,
        resuming=True,
    )
    restored = [item for item in resumed["attempt_ledger"] if item.get("attempt_id") == attempt_id]
    assert len(restored) == 1
    assert restored[0]["status"] == "failed"
    assert restored[0]["provider_usage"] is None
    assert restored[0]["spend"] == "unknown/possible"
    assert restored[0]["settlement"]["possible_dollars"] == possible
    assert resumed["new_spend"]["possible_dollars"] >= possible
    assert coder.call_count > 1


def test_schema_repair_allowance_is_enforced_and_not_counted_as_proposals(tmp_path):
    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="all_malformed")
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    assert coder.repair_calls == 6
    sent = [row for row in report["attempt_ledger"] if row.get("stage") == "schema_repair"]
    assert len(sent) == 6
    assert all(row.get("status") == "settled" for row in sent)
    exhausted = [row for row in report["pair_outcomes"] if row["reason"] == "schema_repair_allowance_exhausted"]
    assert exhausted
    assert all(row["status"] == "failed" for row in exhausted)
    assert all(row["reason"] != "parse_failed_after_schema_repair" for row in exhausted)
    experiment = {row["stage"]: row for row in report["allowance_accounting"]["stages"]}
    package = {row["stage"]: row for row in report["result"].metadata["allowance_accounting"]["stages"]}
    assert experiment["schema_repair"]["consumed"] == 6
    assert experiment["schema_repair"]["reserved"] == 6
    assert package["schema_repair"]["consumed"] == 6
    assert package["schema_repair"]["reserved"] == 6
    assert package["axial_proposal"]["consumed"] == experiment["axial_proposal"]["consumed"]
    assert package["axial_proposal"]["consumed"] <= package["axial_proposal"]["reserved"]
    _assert_allowances_within_reserve(report)


def test_mid_run_provider_error_resumes_and_the_kill_guard_counts_possible_spend(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    from automated_grounded_theory.exp_axial_w1 import _exposure

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="provider_at_5")
    saver = InMemorySaver()
    thread = "provider-at-5"
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id=thread,
    )
    stopped = exp_axial_w1(source, coder, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["reason"] == "provider_error_500"
    failed = [row for row in stopped["attempt_ledger"] if row.get("status") == "failed"]
    assert len(failed) == 1
    attempt_id = failed[0]["attempt_id"]
    possible = failed[0]["settlement"]["possible_dollars"]
    assert failed[0]["provider_usage"] is None
    assert possible == failed[0]["reservation"]["dollars"]
    assert any(row["status"] == "provider_stopped" for row in stopped["pair_outcomes"])
    resumed = exp_axial_w1(source, coder, resuming=True, **common)
    assert resumed["status"] == "completed"
    assert resumed["stop"] == ""
    meta = resumed["result"].metadata
    assert meta["status"] == resumed["status"]
    assert meta["stop"] == resumed["stop"]
    assert meta["stage_outcomes"]["decision_review"]["status"] == "complete"
    assert not str(meta["stage_outcomes"]["decision_review"].get("reason") or "").startswith("provider_error")
    assert resumed["exp_saturation_review"] == resumed["saturation_review"]
    assert meta.get("exp_saturation_review") == resumed["saturation_review"]
    assert any(item.get("reason") == "provider_error_500" for item in resumed["provider_error_history"])
    restored = [row for row in resumed["attempt_ledger"] if row.get("attempt_id") == attempt_id]
    assert len(restored) == 1
    assert restored[0]["status"] == "failed"
    assert restored[0]["settlement"]["possible_dollars"] == possible
    exposure = _exposure(resumed["result"].metadata)
    settled = sum(
        float(row["settlement"]["dollars"])
        for row in resumed["attempt_ledger"]
        if isinstance(row.get("settlement"), dict) and row["settlement"].get("dollars") is not None
    )
    assert exposure + 1e-9 >= settled + possible
    assert exposure > settled
    same = resumed["metrics"]["by_class"]["same_respondent"]
    lexical = resumed["metrics"]["by_class"]["lexical_cross_case"]
    unattributed = resumed["metrics"]["unattributed"]
    assert resumed["metrics"]["overall"]["dollars"] is None
    for bucket in (same, lexical, unattributed):
        if bucket.get("unknown_possible_dollars"):
            assert bucket["dollars"] is None
            assert bucket["input_tokens"] is None
        elif bucket.get("settled_spend"):
            assert bucket["dollars"] == bucket["settled_spend"]["dollars"]
    settled_dollars = sum(bucket["settled_spend"]["dollars"] for bucket in (same, lexical, unattributed))
    unknown_possible = sum(bucket["unknown_possible_dollars"] for bucket in (same, lexical, unattributed))
    assert settled_dollars == pytest.approx(resumed["metrics"]["overall"]["settled_spend"]["dollars"])
    assert unknown_possible == pytest.approx(resumed["metrics"]["overall"]["unknown_possible_dollars"])
    assert unknown_possible + 1e-9 >= possible
    assert resumed["new_spend"]["possible_dollars"] + 1e-9 >= settled_dollars + unknown_possible
    failed_pairs = [row for row in resumed["pair_outcomes"] if row["reason"] == "provider_error_500"]
    assert len(failed_pairs) == 1
    assert failed_pairs[0]["status"] == "failed"


def test_a_late_proposal_503_labels_the_unsent_pair_provider_stopped(tmp_path):
    """Eleven proposal slots used, one pair never sent. That pair is not call_allowance."""
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="provider_proposal_11")
    saver = InMemorySaver()
    thread = "provider-proposal-11"
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id=thread,
    )
    stopped = exp_axial_w1(source, coder, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["reason"] == "provider_error_503"
    proposals = [row for row in stopped["attempt_ledger"] if row.get("stage") == "axial_proposal"]
    assert len(proposals) == 11
    assert sum(1 for row in proposals if row.get("status") == "failed") == 1
    experiment = {row["stage"]: row for row in stopped["allowance_accounting"]["stages"]}
    assert int(experiment["axial_proposal"]["consumed"]) < int(experiment["axial_proposal"]["reserved"])
    unsent = [row for row in stopped["pair_outcomes"] if row["status"] == "provider_stopped"]
    assert len(unsent) == 1
    assert unsent[0]["reason"] == "provider_error_503"
    assert not any(
        row["status"] == "budget_blocked" and row["reason"] == "call_allowance"
        for row in stopped["pair_outcomes"]
    )
    assert any(item.get("reason") == "provider_error_503" and item.get("stage") == "axial_proposal" for item in stopped["provider_error_history"])
    resumed = exp_axial_w1(source, coder, resuming=True, **common)
    assert any(item.get("reason") == "provider_error_503" for item in resumed["provider_error_history"])
    assert any(row["status"] == "failed" and row["reason"] == "provider_error_503" for row in resumed["pair_outcomes"])
    assert not any(row["reason"] == "call_allowance" for row in resumed["pair_outcomes"])


def test_relation_review_error_is_resumed_and_not_reported_complete(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="relation_error")
    saver = InMemorySaver()
    thread = "relation-error"
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id=thread,
    )
    stopped = exp_axial_w1(source, coder, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["status"] != "completed"
    assert stopped["reason"] == "review_error"
    unreviewed = [
        row for row in stopped["result"].relationships
        if not row.get("synthetic") and not row.get("reviewer_disposition")
    ]
    assert unreviewed
    resumed = exp_axial_w1(source, coder, resuming=True, **common)
    reviewed = [row for row in resumed["result"].relationships if not row.get("synthetic")]
    assert reviewed
    assert all(row.get("reviewer_disposition") for row in reviewed)
    assert resumed["status"] == "completed"
    assert resumed["stop"] != "review_error"
    assert any(item.get("reason") == "review_error" for item in resumed["provider_error_history"])


def test_unknown_class_spend_is_null_and_settled_spend_reconciles():
    from automated_grounded_theory.exp_axial_w1 import CLASS_LEXICAL, CLASS_SAME, ledger_class_spend, ledger_measured_spend

    ledger = [
        {
            "status": "settled",
            "stage": "axial_proposal",
            "evidence_class": CLASS_SAME,
            "provider_usage": {"input_tokens": 10000, "output_tokens": 400},
            "settlement": {"dollars": 0.0135},
        },
        {
            "status": "failed",
            "stage": "axial_proposal",
            "evidence_class": CLASS_SAME,
            "provider_usage": None,
            "reservation": {"dollars": 0.01},
            "settlement": {"dollars": None, "possible_dollars": 0.01},
        },
        {
            "status": "settled",
            "stage": "axial_proposal",
            "evidence_class": CLASS_LEXICAL,
            "provider_usage": {"input_tokens": 5000, "output_tokens": 560},
            "settlement": {"dollars": 0.00765},
        },
    ]
    buckets = ledger_class_spend(ledger)
    assert buckets[CLASS_SAME]["dollars"] is None
    assert buckets[CLASS_SAME]["input_tokens"] is None
    assert buckets[CLASS_SAME]["settled"]["input_tokens"] == 10000
    assert buckets[CLASS_SAME]["settled"]["dollars"] == pytest.approx(0.0135)
    assert buckets[CLASS_SAME]["possible_dollars"] == pytest.approx(0.01)
    assert buckets[CLASS_LEXICAL]["input_tokens"] == 5000
    assert buckets[CLASS_LEXICAL]["dollars"] == pytest.approx(0.00765)
    assert ledger_measured_spend(ledger)["dollars"] is None
    assert (
        buckets[CLASS_SAME]["settled"]["dollars"]
        + buckets[CLASS_LEXICAL]["settled"]["dollars"]
        + buckets["unattributed"]["settled"]["dollars"]
    ) == pytest.approx(0.02115)


def test_proposal_and_counterexample_timeouts_finish_on_the_second_resume(tmp_path):
    """Attempt 1 times out in proposals. Resume 1 times out in counterexamples. Resume 2 finishes.

    The checkpoint status and stop match the report. No stage keeps a provider_error reason.
    """
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="timeout_then_counter")
    saver = InMemorySaver()
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id="timeout-then-counter",
    )
    stopped = exp_axial_w1(source, coder, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["reason"] == "provider_error_timeout"
    assert stopped["result"].metadata["provider_error_stage"] == "axial_proposal"
    resumed = exp_axial_w1(source, coder, resuming=True, **common)
    assert resumed["status"] == "incomplete"
    assert resumed["reason"] == "provider_error_timeout"
    assert resumed["result"].metadata["provider_error_stage"] == "axial_counterexample"
    finished = exp_axial_w1(source, coder, resuming=True, **common)
    meta = finished["result"].metadata
    assert finished["status"] == "completed"
    assert finished["stop"] == ""
    assert meta["status"] == finished["status"]
    assert meta["stop"] == finished["stop"]
    for row in (meta.get("stage_outcomes") or {}).values():
        if isinstance(row, dict):
            assert not str(row.get("reason") or "").startswith("provider_error")
            assert str(row.get("reason") or "") != "review_error"
    timeouts = [item for item in finished["provider_error_history"] if item.get("reason") == "provider_error_timeout"]
    assert {item.get("stage") for item in timeouts} >= {"axial_proposal", "axial_counterexample"}


def test_a_proposal_timeout_does_not_leave_unreviewed_fields_after_resume(tmp_path):
    """A timeout close marks rows unreviewed. The reviewed export drops those fields."""
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="timeout_after_one_proposal")
    saver = InMemorySaver()
    stopped_dir = tmp_path / "stopped"
    finished_dir = tmp_path / "finished"
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id="timeout-then-reviewed",
    )
    stopped = exp_axial_w1(source, coder, output_dir=stopped_dir, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["reason"] == "provider_error_timeout"
    stopped_rows = [row for row in stopped["result"].relationships if not row.get("synthetic")]
    assert stopped_rows
    assert all(row.get("relation_review_status") == "unreviewed" for row in stopped_rows)
    assert all(row.get("relation_unreviewed_reason") == "provider_error_timeout" for row in stopped_rows)
    assert stopped["result"].metadata.get("relation_unreviewed_rows")
    stopped_export = json.loads((stopped_dir / "category_relationships.json").read_text(encoding="utf-8"))
    assert any(
        row.get("relation_review_status") == "unreviewed"
        and row.get("relation_unreviewed_reason") == "provider_error_timeout"
        for row in stopped_export["relationships"]
    )
    finished = exp_axial_w1(source, coder, resuming=True, output_dir=finished_dir, **common)
    reviewed = [row for row in finished["result"].relationships if not row.get("synthetic")]
    assert reviewed
    assert all(row.get("reviewer_decided") is True for row in reviewed)
    assert not finished["result"].metadata.get("relation_unreviewed_rows")
    assert all("relation_review_status" not in row and "relation_unreviewed_reason" not in row for row in reviewed)
    exported = json.loads((finished_dir / "category_relationships.json").read_text(encoding="utf-8"))
    exported_rows = [row for row in exported["relationships"] if not row.get("synthetic")]
    assert exported_rows
    assert all(row.get("reviewer_decided") is True for row in exported_rows)
    assert all("relation_review_status" not in row and "relation_unreviewed_reason" not in row for row in exported_rows)
    run_export = json.loads((finished_dir / "axial_run.json").read_text(encoding="utf-8"))
    assert not run_export["metadata"].get("relation_unreviewed_rows")


def _ceiling_after_timeout(monkeypatch, tmp_path, *, calls=None, tokens=None):
    """Time out once, then resume into a real coding ceiling."""
    import automated_grounded_theory.exp_axial_w1 as exp
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode="provider_timeout")
    saver = InMemorySaver()
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id="ceiling-after-timeout",
    )
    stopped = exp.exp_axial_w1(source, coder, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["reason"] == "provider_error_timeout"
    real_procedure = exp.apply_experiment_procedure
    real_axial = exp.axial_code

    def _tight(procedure, spec):
        procedure = real_procedure(procedure, spec)
        if calls is not None:
            procedure["max_axial_review_calls"] = calls
        if tokens is not None:
            procedure["max_axial_review_tokens"] = tokens
        return procedure

    def _axial(*args, **kwargs):
        if calls is not None:
            kwargs["max_axial_review_calls"] = calls
        if tokens is not None:
            kwargs["max_axial_review_tokens"] = tokens
        return real_axial(*args, **kwargs)

    monkeypatch.setattr(exp, "apply_experiment_procedure", _tight)
    monkeypatch.setattr(exp, "axial_code", _axial)
    # The ceiling change is the resume under test, so the checkpoint check allows it.
    return exp.exp_axial_w1(source, coder, resuming=True, allow_changes=True, **common)


def test_a_resume_into_token_allowance_keeps_that_stop(monkeypatch, tmp_path):
    resumed = _ceiling_after_timeout(monkeypatch, tmp_path, tokens=1)
    meta = resumed["result"].metadata
    assert meta["axial_stop"] == "token_allowance"
    assert resumed["stop"] == "token_allowance"
    assert meta["stop"] == "token_allowance"
    assert meta["stage_outcomes"]["proposals"]["reason"] == "token_allowance"


def test_a_resume_into_call_allowance_keeps_that_stop(monkeypatch, tmp_path):
    resumed = _ceiling_after_timeout(monkeypatch, tmp_path, calls=1)
    meta = resumed["result"].metadata
    assert meta["axial_stop"] == "call_allowance"
    assert resumed["stop"] == "call_allowance"
    assert meta["stop"] == "call_allowance"
    assert meta["stage_outcomes"]["proposals"]["reason"] == "call_allowance"


def test_axial_code_records_whether_the_idle_timeout_is_enforced():
    from automated_grounded_theory.axial import axial_code

    source, _quotes = _corpus()
    enforced = axial_code(
        source,
        _RejectingCoder(),
        seed=4401,
        interrupt=False,
        max_axial_review_calls=0,
        axial_request_timeout=30,
        idle_timeout=12,
        idle_timeout_enforced=True,
        decision_mode="llm",
    )
    policy = enforced.metadata["timeout_policy"]
    assert policy["idle_timeout_enforced"] is True
    assert policy["idle_timeout_seconds"] == 12
    assert policy["run_timeout_seconds"] == 30
    assert policy["idle_timeout_enforcement"] == "stream_gap"
    plain = axial_code(
        source,
        _RejectingCoder(),
        seed=4401,
        interrupt=False,
        max_axial_review_calls=0,
        axial_request_timeout=30,
        decision_mode="llm",
    )
    assert plain.metadata["timeout_policy"]["idle_timeout_enforced"] is False
    assert plain.metadata["timeout_policy"]["idle_timeout_enforcement"] == "not_feasible"
    assert "is not enforced" in plain.metadata["timeout_policy"]["note"]


def test_the_export_checkpoint_stores_exp_saturation_review(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    saver = InMemorySaver()
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id="saturation-checkpoint",
    )
    stored = saver.get({"configurable": {"thread_id": "saturation-checkpoint"}})
    meta = stored["channel_values"]["metadata"]
    assert meta["exp_saturation_review"] == report["exp_saturation_review"]
    assert meta["exp_saturation_review"]["assessment"] == "not_saturated"


def test_finished_reviews_clear_provider_and_review_errors():
    from automated_grounded_theory.axial import _note_chunked_review, _note_review_outcome

    review = {
        "stage_outcomes": {
            "decision_review": {"required": True, "status": "incomplete", "reason": "review_error"},
        }
    }
    _note_review_outcome(review, audit={"status": "validated"}, parsed={"ok": True})
    assert review["stage_outcomes"]["decision_review"]["status"] == "complete"
    assert review["stage_outcomes"]["decision_review"]["reason"] == ""
    chunk = {
        "stage_outcomes": {
            "decision_review": {"required": True, "status": "incomplete", "reason": "provider_error_timeout"},
        }
    }
    _note_chunked_review(chunk, "decision_review", {"complete": True})
    assert chunk["stage_outcomes"]["decision_review"]["status"] == "complete"
    assert chunk["stage_outcomes"]["decision_review"]["reason"] == ""


def test_each_timeout_diagnostic_call_site_records_its_limit():
    import asyncio
    import time

    import httpx
    from langchain_core.runnables import RunnableLambda

    from automated_grounded_theory.axial import AxialDecisionReviewer, AxialRelationDecisions, AxialRuntime, _structured_call
    from automated_grounded_theory.backends import note_experiment_stream

    class _Boom:
        def __init__(self, exc):
            self.exc = exc
            self.max_retries = 0

        def with_structured_output(self, schema, **kwargs):
            exc = self.exc

            def _raise(_messages):
                raise exc

            return RunnableLambda(_raise)

    def _arm(exc, phase):
        model = _Boom(exc)
        note_experiment_stream(model, True, idle_timeout=1, total_timeout=5)
        object.__setattr__(
            model,
            "_agt_stream_clock",
            {"started": time.perf_counter(), "last_chunk": time.perf_counter(), "phase": phase},
        )
        return model

    def _coding(exc, phase):
        model = _arm(exc, phase)
        metadata = {"procedure": {"exp_axial_w1": {"enabled": True}}}
        runtime = AxialRuntime(coder=model, request_timeout=5, provider_max_attempts=1)
        asyncio.run(
            _structured_call(
                runtime,
                AxialRelationDecisions,
                [{"role": "user", "content": "hi"}],
                kind="axial_proposal",
                metadata=metadata,
                stage="coding",
            )
        )
        return metadata["provider_error_history"][-1]

    coding_timeout = _coding(TimeoutError("The stream went idle before the choice finished."), "receiving")
    assert coding_timeout["limit"] == "idle_gap"
    assert coding_timeout["seconds_since_last_chunk"] >= 0
    coding_http = _coding(httpx.ReadTimeout("read"), "receiving")
    assert coding_http["limit"] == "httpx_read"

    def _review(exc, phase):
        model = _arm(exc, phase)
        metadata = {"procedure": {"exp_axial_w1": {"enabled": True}}}
        reviewer = AxialDecisionReviewer(model, max_calls=2, timeout=5, max_tokens=1000, token_budget=1000)
        asyncio.run(
            reviewer.decide(
                {"kind": "axial_relation_review", "relationships": [{"relationship_id": "r"}]},
                AxialRelationDecisions,
                metadata,
            )
        )
        return metadata["provider_error_history"][-1]

    reviewed = _review(TimeoutError("timed out after 9s"), "receiving")
    assert reviewed["limit"] == "stream_ceiling"
    headers = _review(httpx.ReadTimeout("read"), "response_headers")
    assert headers["limit"] == "response_headers"
    assert headers["elapsed_seconds"] >= 0


def test_sampling_fingerprint_is_stable_for_the_same_model_object():
    from automated_grounded_theory.exp_axial_w1 import experiment_model_config, startup_fingerprint

    source, _quotes = _corpus()

    class _SamplingModel:
        def __init__(self):
            self.max_retries = 2
            self.temperature = None
            self.seed = None

    first = _SamplingModel()
    opened = startup_fingerprint(source, first, commit="offline-fixture", timeout=300, seed=4401)
    again = startup_fingerprint(source, first, commit="offline-fixture", timeout=300, seed=4401)
    fresh = startup_fingerprint(source, _SamplingModel(), commit="offline-fixture", timeout=300, seed=4401)
    assert opened["model_config"] == again["model_config"] == fresh["model_config"]
    config = experiment_model_config(first, timeout=300, seed=4401)
    assert config["temperature"] == 0.0
    assert config["seed"] == 4401
    assert first.temperature == 0.0
    assert first.seed == 4401


@pytest.mark.parametrize("mode,reason", [
    ("counter_500", "provider_error_500"),
    ("counter_503", "provider_error_503"),
    ("counter_connection", "provider_error_connectionerror"),
])
def test_counterexample_error_resume_keeps_reviews_and_the_allowance(tmp_path, mode, reason):
    from langgraph.checkpoint.memory import InMemorySaver

    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder(mode=mode)
    saver = InMemorySaver()
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        checkpointer=saver,
        thread_id=f"counter-{mode}",
    )
    stopped = exp_axial_w1(source, coder, **common)
    assert stopped["status"] == "incomplete"
    assert stopped["reason"] == reason
    reviews = [row for row in stopped["attempt_ledger"] if row.get("stage") == "axial_relation_review"]
    assert reviews
    verdicts = {
        str(row.get("relationship_id") or ""): row.get("reviewer_disposition")
        for row in stopped["result"].relationships
        if not row.get("synthetic") and row.get("relationship_id")
    }
    assert verdicts
    assert all(verdicts.values())
    resumed = exp_axial_w1(source, coder, resuming=True, **common)
    assert resumed["status"] == "completed"
    assert resumed["stop"] == ""
    assert resumed["result"].metadata["status"] == resumed["status"]
    assert resumed["result"].metadata["stop"] == resumed["stop"]
    assert any(item.get("reason") == reason for item in resumed["provider_error_history"])
    again = [row for row in resumed["attempt_ledger"] if row.get("stage") == "axial_relation_review"]
    assert [row["attempt_id"] for row in again] == [row["attempt_id"] for row in reviews]
    resumed_verdicts = {
        str(row.get("relationship_id") or ""): row.get("reviewer_disposition")
        for row in resumed["result"].relationships
        if not row.get("synthetic") and row.get("relationship_id")
    }
    assert resumed_verdicts == verdicts
    counters = [row for row in resumed["attempt_ledger"] if row.get("stage") == "axial_counterexample"]
    reserved = int(resumed["allowances"]["axial_counterexample"])
    assert counters
    assert len(counters) <= reserved
    assert any(row["status"] == "failed" for row in counters)
    _assert_allowances_within_reserve(resumed)


def test_a_preset_temperature_is_recorded_when_it_is_replaced(tmp_path):
    source, history, frozen = _offline_common(tmp_path)
    coder = _RejectingCoder()
    object.__setattr__(coder, "temperature", 0.7)
    report = exp_axial_w1(
        source,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    assert report["temperature_override"] == {"from": 0.7, "to": 0.0}
    assert coder.temperature == 0.0


def test_real_chatxai_schema_errors_are_repaired_and_ledgered():
    import asyncio
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from langchain_xai import ChatXAI

    from automated_grounded_theory.axial import AxialProposalBatch, AxialRuntime, _messages, _repair_visit, _structured_call
    from automated_grounded_theory.exp_axial_w1 import FROZEN_TOKEN_PRICES, force_sdk_max_retries

    cases = {
        "invalid_json": ("not json at all", "stop"),
        "blank_statement": (
            '{"relationships":[{"statement":" ","from_id":"a","to_id":"b","paradigm_role":"context"}],"nothing_to_propose":false}',
            "stop",
        ),
        "length_cutoff": ('{"relationships":', "length"),
    }

    def _completion(content: str, finish: str) -> bytes:
        payload = {
            "id": "chatcmpl-offline",
            "object": "chat.completion",
            "created": 1,
            "model": "grok-4.20-0309-non-reasoning",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        }
        return json.dumps(payload).encode("utf-8")

    valid = _completion('{"relationships":[],"nothing_to_propose":true}', "stop")

    async def _one(kind: str, content: str, finish: str) -> None:
        hits = {"n": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8", "replace")
                hits["n"] += 1
                body = valid if "REPAIR THIS OUTPUT" in raw or hits["n"] > 1 else _completion(content, finish)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address
        try:
            model = ChatXAI(
                model="grok-4.20-0309-non-reasoning",
                api_key="dummy",
                base_url=f"http://{host}:{port}/v1",
                timeout=10,
            )
            force_sdk_max_retries(model, timeout=10)
            runtime = AxialRuntime(coder=model, request_timeout=10, provider_max_attempts=1)
            metadata = {
                "procedure": {"exp_axial_w1": {
                    "enabled": True,
                    "allowances": {"schema_repair": 6, "axial_proposal": 4},
                    "token_prices": dict(FROZEN_TOKEN_PRICES),
                }},
            }
            messages = _messages("axial_proposal", {
                "pairs": [{"from_id": "a", "to_id": "b"}],
                "categories": [],
                "passages": [{"passage_id": "p", "text": "Marker sits alone here"}],
            })
            result = await _structured_call(
                runtime,
                AxialProposalBatch,
                messages,
                kind="axial_proposal",
                metadata=metadata,
                stage="coding",
                attempt_repair=False,
            )
            assert result["repair_pending"] is True, kind
            repaired = await _repair_visit(
                runtime,
                metadata,
                AxialProposalBatch,
                result["sent"],
                stage="coding",
                original_raw=str((result.get("parsed") or {}).get("raw_response") or content),
                repairs_kind="axial_proposal",
            )
            assert repaired["refused"] is False, kind
            ledger = metadata["exp_attempt_ledger"]
            dispatched = [row for row in ledger if row.get("status") in {"settled", "failed", "unknown", "timeout"}]
            assert hits["n"] == len(dispatched), kind
            assert any(row.get("stage") == "schema_repair" for row in dispatched)
            assert hits["n"] >= 2
        finally:
            server.shutdown()
            thread.join(timeout=2)

    for name, (content, finish) in cases.items():
        asyncio.run(_one(name, content, finish))


def _anchored(*names: str) -> list[dict]:
    return [{"endpoint": name, "anchored": True, "quote": "quote", "reason": ""} for name in names]


def test_fixture_dry_run_pins_accepted_rejected_and_proposed(tmp_path):
    """Empty history, seed 4401, frozen fingerprints. Swapping the two tier-2 rows fails."""
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    from automated_grounded_theory.exp_axial_w1 import _all_prompts, _sha, saturation_record

    assert frozen["prompts"] == "ac9887392bccb872bbf0847539295c6b5660b6e48ce4f8755a0d4155caf153ed"
    assert _sha(_all_prompts()) == frozen["prompts"]
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    metrics = report["metrics"]["overall"]
    assert report["status"] == "completed"
    assert report["new_spend"]["calls"] == 29
    assert metrics["new_pairs_examined"] == 12
    assert metrics["grounded_assertions"] == 11
    assert metrics["reviewer_accepted"] == 1
    assert metrics["reviewer_rejected"] == 1
    assert metrics["left_proposed"] == 10
    assert metrics["downstream_eligible"] == 0
    assert report["relation_review"]["left_proposed"] == 10
    assert report["relation_review"]["by_class"][CLASS_SAME]["left_proposed"] == 8
    assert report["relation_review"]["by_class"][CLASS_LEXICAL]["left_proposed"] == 2
    reviewed = [row for row in report["result"].relationships if not row.get("synthetic")]
    by_endpoints = {
        tuple(sorted((str(row.get("from_id") or ""), str(row.get("to_id") or "")))): row.get("reviewer_disposition")
        for row in reviewed
    }
    assert by_endpoints[("x0", "y0")] == "accepted"
    assert by_endpoints[("x1", "y1")] == "rejected"
    assert sum(1 for row in reviewed if row.get("reviewer_disposition") == "proposed") == 10
    assert sum(1 for row in reviewed if row.get("reviewer_disposition") == "accepted") == 1
    assert sum(1 for row in reviewed if row.get("reviewer_disposition") == "rejected") == 1
    saved = report["saturation_review"]
    assert set(saved) == {"assessment", "rationale"}
    assert report["exp_saturation_review"] == saved
    assert report["result"].metadata["exp_saturation_review"] == saved
    stored = json.loads(json.dumps({"saturation_review": saved, "attempt_ledger": report["attempt_ledger"]}))
    rebuilt = saturation_record(
        {"exp_saturation_review": stored["saturation_review"]},
        stored["attempt_ledger"],
    )
    assert rebuilt["reason"] == report["saturation"]["reason"]
    assert rebuilt["status"] == report["saturation"]["status"]


def test_dry_run_rejects_a_tier_0_row_end_to_end(tmp_path):
    """A drawn pair with one ungrounded endpoint is tier 0 and is rejected.

    The freeze file and its pinned counts stay as they are. This source only
    replaces one drawn code's segment quote with text that is not in a passage.
    """
    from automated_grounded_theory.exp_axial_w1 import (
        EXPERIMENT_REQUEST_TIMEOUT,
        _all_prompts,
        _sha,
        apply_experiment_sampling,
        configured_timeout,
        force_sdk_max_retries,
        startup_fingerprint,
    )

    source, _quotes = _corpus()
    raised = source["raised_code_ids"]
    evidence = classify_pair_evidence(raised, source["passages"], source["segments"], _book(source))
    scope = reduce_scope(core_candidates=len(raised))["reduced_scope"]
    direct = select_unexamined_draw(
        evidence,
        [],
        seed=4401,
        same_count=scope["same_respondent"],
        lexical_count=scope["lexical_cross_case"],
    )
    assert direct["status"] == "selected"
    same_rows = [row for row in direct["round"] if row.get("evidence_class") == CLASS_SAME]
    assert same_rows
    dropped = str(same_rows[0]["from_id"])
    derived = json.loads(json.dumps(source))
    changed = 0
    for segment in derived["segments"]:
        if str(segment.get("code_id") or "") == dropped:
            segment["quote"] = "zzzz-ungrounded-not-in-any-passage"
            changed += 1
    assert changed == 1
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    coder = _RejectingCoder()
    force_sdk_max_retries(coder, timeout=EXPERIMENT_REQUEST_TIMEOUT)
    apply_experiment_sampling(coder, seed=4401)
    frozen = startup_fingerprint(
        derived,
        coder,
        commit="offline-fixture",
        timeout=configured_timeout(coder, EXPERIMENT_REQUEST_TIMEOUT),
        seed=4401,
    )
    assert frozen["prompts"] == "ac9887392bccb872bbf0847539295c6b5660b6e48ce4f8755a0d4155caf153ed"
    assert _sha(_all_prompts()) == frozen["prompts"]
    original = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    assert frozen["export_manifest"] != original["export_manifest"]
    assert frozen["eligibility_rules"] == original["eligibility_rules"]
    report = exp_axial_w1(
        derived,
        coder,
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
    )
    assert report["status"] == "completed"
    reviewed = [row for row in report["result"].relationships if not row.get("synthetic")]
    tier0 = [
        row for row in reviewed
        if row.get("evidence_tier") == 0
        and dropped in {str(row.get("from_id") or ""), str(row.get("to_id") or "")}
    ]
    assert tier0
    assert all(row.get("reviewer_disposition") == "rejected" for row in tier0)
    rationales = [
        str(item.get("rationale") or "")
        for row in tier0
        for item in (row.get("review_history") or [])
        if isinstance(item, dict)
    ]
    assert rationales
    assert all("category evidence" in text for text in rationales)
    assert any(row.get("reviewer_disposition") == "proposed" for row in reviewed)
    assert any(row.get("evidence_tier") == 1 for row in reviewed)


def test_dry_run_review_leaves_tier_1_proposed_and_counts_it():
    """Proposed is not accepted and not rejected. Dropping or remapping it fails this test."""
    import importlib.util

    from automated_grounded_theory.exp_axial_w1 import (
        CLASS_LEXICAL,
        CLASS_SAME,
        _all_prompts,
        _sha,
        relation_review_decision,
        relation_review_left_proposed,
    )

    spec = importlib.util.spec_from_file_location(
        "exp_axial_w1_dry_review",
        Path("scripts/exp_axial_w1_dry_review.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tier_1 = {
        "relationship_id": "t1",
        "from_id": "a",
        "to_id": "b",
        "evidence_tier": 1,
        "evidence_class": CLASS_SAME,
        "endpoint_anchoring": _anchored("from", "to"),
    }
    both = {
        "relationship_id": "t2",
        "from_id": "c",
        "to_id": "d",
        "evidence_tier": 2,
        "evidence_class": CLASS_LEXICAL,
        "endpoint_anchoring": _anchored("from", "to"),
    }
    one = {
        "relationship_id": "t2-one",
        "from_id": "e",
        "to_id": "f",
        "evidence_tier": 2,
        "evidence_class": CLASS_LEXICAL,
        "endpoint_anchoring": _anchored("from"),
    }
    first = relation_review_decision(tier_1)
    assert first == relation_review_decision(dict(tier_1))
    assert first[0] == "proposed"
    assert first[1]
    assert module.review_relationship(tier_1)["disposition"] == "proposed"
    assert relation_review_decision(both)[0] == "accepted"
    assert relation_review_decision(one)[0] == "rejected"
    assert relation_review_decision({"evidence_tier": 0, "endpoint_anchoring": _anchored("from", "to")})[0] == "rejected"
    assert relation_review_decision({"evidence_tier": 3, "endpoint_anchoring": _anchored("from", "to")}) == (
        "proposed",
        "Tier 3 is not verified here. The reviewer does not set verified.",
    )
    assert relation_review_decision({"evidence_tier": 4, "endpoint_anchoring": _anchored("from", "to")})[0] == "proposed"
    assert relation_review_decision({"evidence_tier": 5, "endpoint_anchoring": _anchored("from", "to")})[0] == "proposed"
    assert relation_review_decision({"evidence_tier": "nope"})[0] == "proposed"
    assert relation_review_decision({"evidence_tier": "2.7"})[0] == "proposed"
    assert relation_review_decision({"evidence_tier": "2", "endpoint_anchoring": _anchored("from", "to")})[0] == "accepted"
    assert relation_review_decision({"evidence_tier": 2.7, "endpoint_anchoring": _anchored("from", "to")})[0] == "accepted"
    assert "missing" in relation_review_decision({"evidence_tier": True})[1]
    assert relation_review_decision({"evidence_tier": True})[0] == "proposed"
    assert "verified" not in {relation_review_decision(row)[0] for row in (
        {"evidence_tier": 0},
        {"evidence_tier": 1},
        {"evidence_tier": 2, "endpoint_anchoring": _anchored("from", "to")},
        {"evidence_tier": 2, "endpoint_anchoring": _anchored("from")},
        {"evidence_tier": 3},
        {"evidence_tier": 4},
        {"evidence_tier": True},
        {"evidence_tier": "nope"},
    )}
    assert all(relation_review_decision(row)[1] for row in (tier_1, both, one))

    def reviewed(row, disposition):
        return {
            **row,
            "reviewer_decided": True,
            "reviewer_disposition": disposition,
            "disposition": "proposed",
        }

    mixed_rows = [
        reviewed(tier_1, "proposed"),
        reviewed(both, "accepted"),
        reviewed(one, "rejected"),
    ]
    mixed_round = [
        {"from_id": "a", "to_id": "b", "evidence_class": CLASS_SAME},
        {"from_id": "c", "to_id": "d", "evidence_class": CLASS_LEXICAL},
        {"from_id": "e", "to_id": "f", "evidence_class": CLASS_LEXICAL},
    ]
    counted = relation_review_left_proposed(mixed_rows, mixed_round)
    assert counted["left_proposed"] == 1
    assert counted["by_class"][CLASS_SAME]["left_proposed"] == 1
    assert counted["by_class"][CLASS_LEXICAL]["left_proposed"] == 0
    accepted = sum(row["reviewer_disposition"] == "accepted" for row in mixed_rows)
    rejected = sum(row["reviewer_disposition"] == "rejected" for row in mixed_rows)
    assert accepted == 1
    assert rejected == 1
    assert counted["left_proposed"] == 1

    all_proposed = [reviewed({**tier_1, "relationship_id": f"p{i}", "from_id": f"a{i}"}, "proposed") for i in range(3)]
    all_round = [{"from_id": row["from_id"], "to_id": "b", "evidence_class": CLASS_SAME} for row in all_proposed]
    assert relation_review_left_proposed(all_proposed, all_round)["left_proposed"] == 3

    none_proposed = [reviewed(both, "accepted"), reviewed(one, "rejected")]
    none_round = [
        {"from_id": "c", "to_id": "d", "evidence_class": CLASS_LEXICAL},
        {"from_id": "e", "to_id": "f", "evidence_class": CLASS_LEXICAL},
    ]
    assert relation_review_left_proposed(none_proposed, none_round)["left_proposed"] == 0
    assert relation_review_left_proposed(
        [{"disposition": "proposed", "from_id": "a", "to_id": "b"}],
        [{"from_id": "a", "to_id": "b", "evidence_class": CLASS_SAME}],
    )["left_proposed"] is None

    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    assert _sha(_all_prompts()) == frozen["prompts"]
