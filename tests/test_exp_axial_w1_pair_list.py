"""Opt-in explicit pair list for exp-axial-w1. The model is a fake."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from automated_grounded_theory.axial import AxialCheckpointMismatch, AxialError
from automated_grounded_theory.exp_axial_w1 import (
    CLASS_LEXICAL,
    CLASS_SAME,
    DRAW_MODE_EXPLICIT,
    DRAW_MODE_SEEDED,
    _eligible_pools,
    _pair_key,
    explicit_draw_resume_conflict,
    explicit_pair_list_sha256,
    exp_axial_w1,
    fingerprint_differences,
    load_examined_history,
    parse_explicit_pair_list,
    reduce_scope,
    select_unexamined_draw,
    startup_fingerprint,
    startup_preflight_fingerprints,
)
from automated_grounded_theory.records import POLICY_VERSION
from automated_grounded_theory.relationship_tiers import classify_pair_evidence
from tests.test_exp_axial_w1 import _RejectingCoder, _book, _corpus, _history

ELIGIBILITY = "1293893eb7c02f88f6c1e95cc5d2f4a4103bdaa68378388dbbd343ed71f251b7"
PROMPTS = "ac9887392bccb872bbf0847539295c6b5660b6e48ce4f8755a0d4155caf153ed"
_FINGERPRINT_KEYS = {"commit", "export_manifest", "model_config", "prompts", "eligibility_rules"}


def _evidence(source, examined):
    raised = source["raised_code_ids"]
    evidence = classify_pair_evidence(raised, source["passages"], source["segments"], _book(source))
    examined_keys = {_pair_key(row) for row in examined}
    pools = _eligible_pools(evidence, examined_keys)
    return evidence, pools


def _write(path: Path, same, lexical) -> None:
    path.write_text(
        json.dumps({
            CLASS_SAME: [{"from_id": row["from_id"], "to_id": row["to_id"]} for row in same],
            CLASS_LEXICAL: [{"from_id": row["from_id"], "to_id": row["to_id"]} for row in lexical],
        }),
        encoding="utf-8",
    )


def _active_counts():
    scope = reduce_scope()["reduced_scope"]
    return int(scope["same_respondent"]), int(scope["lexical_cross_case"])


def _common(tmp_path, source):
    history = tmp_path / "examined-history.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    return history, examined, frozen


def test_startup_fingerprint_keys_and_hashes_stay_on_the_seeded_draw():
    source, _quotes = _corpus()
    opened = startup_fingerprint(source, _RejectingCoder(), commit="offline-fixture", timeout=300, seed=4401)
    assert set(opened) == _FINGERPRINT_KEYS
    assert opened["prompts"] == PROMPTS
    assert opened["eligibility_rules"] == ELIGIBILITY
    assert POLICY_VERSION == "0.9.47"


def test_default_round_matches_the_seeded_sampler_and_records_no_pair_list(tmp_path):
    source, _quotes = _corpus()
    history, examined, frozen = _common(tmp_path, source)
    _evidence_rows, pools = _evidence(source, examined)
    same_n, lexical_n = _active_counts()
    seeded = select_unexamined_draw(
        classify_pair_evidence(source["raised_code_ids"], source["passages"], source["segments"], _book(source)),
        examined,
        seed=4401,
        same_count=same_n,
        lexical_count=lexical_n,
    )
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
    assert report["draw_method"] == DRAW_MODE_SEEDED
    assert report["executed_draw"]["method"] == DRAW_MODE_SEEDED
    assert "draw_mode" not in report
    assert "pair_list_sha256" not in report
    assert report["fingerprints"]["draw_mode"] == DRAW_MODE_SEEDED
    assert report["fingerprints"]["pair_list_sha256"] == ""
    assert report["fingerprints"]["examined_history_sha256"] == load_examined_history(history)["sha256"]
    assert report["freeze_verification"]["kind"] == "legacy"
    assert report["freeze_verification"]["fully_verified"] is False
    assert "examined_history_sha256" in report["freeze_verification"]["missing_pins"]
    spec = report["result"].metadata["procedure"]["exp_axial_w1"]
    assert "draw_mode" not in spec
    assert "pair_list_sha256" not in spec
    assert [_pair_key(row) for row in report["round"]] == [_pair_key(row) for row in seeded["round"]]
    assert len(pools[CLASS_SAME]) >= 16
    assert report["metrics"]["by_class"][CLASS_SAME]["new_pairs_examined"] == 8
    assert report["metrics"]["by_class"][CLASS_LEXICAL]["new_pairs_examined"] == 4


def test_explicit_pair_list_is_the_round_and_records_its_hash(tmp_path):
    source, _quotes = _corpus()
    history, examined, frozen = _common(tmp_path, source)
    evidence, pools = _evidence(source, examined)
    seeded = select_unexamined_draw(evidence, examined, seed=4401, same_count=8, lexical_count=4)
    seeded_keys = {_pair_key(row) for row in seeded["round"]}
    same = [row for row in pools[CLASS_SAME] if _pair_key(row) not in seeded_keys][:8]
    lexical = [row for row in pools[CLASS_LEXICAL] if _pair_key(row) not in seeded_keys][:4]
    assert len(same) == 8 and len(lexical) == 4
    path = tmp_path / "pairs.json"
    _write(path, same, lexical)
    digest = explicit_pair_list_sha256({CLASS_SAME: same, CLASS_LEXICAL: lexical})
    pinned = {
        **frozen,
        "draw_mode": DRAW_MODE_EXPLICIT,
        "pair_list_sha256": digest,
        "examined_history_sha256": load_examined_history(history)["sha256"],
    }
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=history,
        frozen_fingerprints=pinned,
        seed=4401,
        commit="offline-fixture",
        decision_mode="llm",
        interrupt=False,
        pair_list_path=path,
    )
    expected = [_pair_key(row) for row in same] + [_pair_key(row) for row in lexical]
    assert [_pair_key(row) for row in report["round"]] == expected
    assert report["pair_list_sha256"] == digest
    assert expected != [_pair_key(row) for row in seeded["round"]]
    assert report["status"] == "completed"
    assert report["draw_method"] == DRAW_MODE_EXPLICIT
    assert report["draw_mode"] == DRAW_MODE_EXPLICIT
    assert report["executed_draw"]["method"] == DRAW_MODE_EXPLICIT
    assert report["pair_list_sha256"] == digest
    assert report["executed_draw"]["pair_list_sha256"] == digest
    assert report["fingerprints"]["draw_mode"] == DRAW_MODE_EXPLICIT
    assert report["fingerprints"]["pair_list_sha256"] == digest
    assert report["fingerprints"]["examined_history_sha256"] == load_examined_history(history)["sha256"]
    assert report["fingerprints"]["prompts"] == PROMPTS
    assert report["fingerprints"]["eligibility_rules"] == ELIGIBILITY
    assert set(report["fingerprints"]) >= _FINGERPRINT_KEYS
    opened = startup_fingerprint(source, _RejectingCoder(), commit="offline-fixture", timeout=300, seed=4401)
    assert report["fingerprints"]["prompts"] == opened["prompts"]
    assert report["fingerprints"]["eligibility_rules"] == opened["eligibility_rules"]
    spec = report["result"].metadata["procedure"]["exp_axial_w1"]
    assert spec["draw_mode"] == DRAW_MODE_EXPLICIT
    assert spec["pair_list_sha256"] == digest
    assert report["metrics"]["by_class"][CLASS_SAME]["new_pairs_examined"] == 8
    assert report["metrics"]["by_class"][CLASS_LEXICAL]["new_pairs_examined"] == 4
    assert POLICY_VERSION == "0.9.47"


def test_explicit_pair_list_rejects_bad_files(tmp_path):
    source, _quotes = _corpus()
    history, examined, frozen = _common(tmp_path, source)
    evidence, pools = _evidence(source, examined)
    same = list(pools[CLASS_SAME][:8])
    lexical = list(pools[CLASS_LEXICAL][:4])
    path = tmp_path / "pairs.json"

    path.write_text("{", encoding="utf-8")
    with pytest.raises(AxialError, match="not JSON"):
        exp_axial_w1(source, _RejectingCoder(), history_path=history, frozen_fingerprints=frozen, seed=4401, commit="offline-fixture", decision_mode="llm", interrupt=False, pair_list_path=path)

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(AxialError, match="JSON object"):
        parse_explicit_pair_list(path, same_count=8, lexical_count=4)

    _write(path, same[:7], lexical)
    with pytest.raises(AxialError, match="same_respondent must contain 8 pairs"):
        parse_explicit_pair_list(path, same_count=8, lexical_count=4)

    duplicated = list(same)
    duplicated[1] = dict(same[0])
    _write(path, duplicated, lexical)
    with pytest.raises(AxialError, match="duplicate pair"):
        parse_explicit_pair_list(path, same_count=8, lexical_count=4)

    path.write_text(json.dumps({
        CLASS_SAME: [{"from_id": row["from_id"], "to_id": row["to_id"]} for row in same],
        CLASS_LEXICAL: [{"from_id": row["from_id"], "to_id": row["to_id"]} for row in lexical[:3]] + ["nope"],
    }), encoding="utf-8")
    with pytest.raises(AxialError, match="must be an object"):
        parse_explicit_pair_list(path, same_count=8, lexical_count=4)

    missing = tmp_path / "missing.json"
    with pytest.raises(AxialError, match="not found"):
        exp_axial_w1(source, _RejectingCoder(), history_path=history, frozen_fingerprints=frozen, seed=4401, commit="offline-fixture", decision_mode="llm", interrupt=False, pair_list_path=missing)

    outsider = list(same)
    outsider[0] = {"from_id": "not-a-code", "to_id": "also-missing"}
    _write(path, outsider, lexical)
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="not in the eligible unexamined same_respondent pool"):
        exp_axial_w1(source, coder, history_path=history, frozen_fingerprints=frozen, seed=4401, commit="offline-fixture", decision_mode="llm", interrupt=False, pair_list_path=path)
    assert coder.proposal_calls == 0

    examined_pair = {"from_id": "s00", "to_id": "s01"}
    taken = list(pools[CLASS_SAME][:7])
    _write(path, [examined_pair, *taken], lexical)
    with pytest.raises(AxialError, match="already examined"):
        exp_axial_w1(source, _RejectingCoder(), history_path=history, frozen_fingerprints=frozen, seed=4401, commit="offline-fixture", decision_mode="llm", interrupt=False, pair_list_path=path)

    wrong = list(same)
    wrong[0] = dict(lexical[0])
    _write(path, wrong, lexical[1:] + [same[0]])
    with pytest.raises(AxialError, match="not in the eligible unexamined same_respondent pool"):
        exp_axial_w1(source, _RejectingCoder(), history_path=history, frozen_fingerprints=frozen, seed=4401, commit="offline-fixture", decision_mode="llm", interrupt=False, pair_list_path=path)


def test_manifest_records_the_pair_list_hash_only_when_asked(tmp_path):
    import importlib.util

    source, _quotes = _corpus()
    _evidence_rows, pools = _evidence(source, [])
    same = list(pools[CLASS_SAME][:8])
    lexical = list(pools[CLASS_LEXICAL][:4])
    path = tmp_path / "pairs.json"
    _write(path, same, lexical)
    spec = importlib.util.spec_from_file_location(
        "exp_axial_w1_manifest_pair_list",
        Path("scripts/exp_axial_w1_manifest.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    history = tmp_path / "examined-history.json"
    _history(history, [{"from_id": "s00", "to_id": "s01"}], [])
    plain = module.build_manifest(source_path, commit="offline-fixture", history_path=history)
    assert plain["draw_mode"] == "direct_seeded_draw"
    assert plain["pair_list_sha256"] is None
    assert plain["prompts"] == PROMPTS
    assert plain["eligibility_rules"] == ELIGIBILITY
    assert plain["policy_version"] == "0.9.47"
    assert plain["seed"] == 4401
    assert plain["examined_history_sha256"] == load_examined_history(history)["sha256"]
    recorded = module.build_manifest(source_path, commit="offline-fixture", history_path=history, pair_list_path=path)
    assert recorded["draw_mode"] == DRAW_MODE_EXPLICIT
    assert recorded["pair_list_sha256"] == explicit_pair_list_sha256({CLASS_SAME: same, CLASS_LEXICAL: lexical})
    assert recorded["prompts"] == plain["prompts"]
    assert recorded["eligibility_rules"] == plain["eligibility_rules"]
    assert recorded["model_config"] == plain["model_config"]
    assert recorded["policy_version"] == plain["policy_version"]
    with_history = module.build_manifest(source_path, commit="offline-fixture", history_path=history)
    assert with_history["examined_history_sha256"] == load_examined_history(history)["sha256"]
    assert with_history["examined_history_name"] == history.name
    assert with_history["model_config"] == plain["model_config"]
    assert with_history["prompts"] == plain["prompts"]
    assert with_history["eligibility_rules"] == plain["eligibility_rules"]
    assert with_history["policy_version"] == plain["policy_version"]
    assert with_history["draw_mode"] == "direct_seeded_draw"
    assert module.main([
        "--out", str(tmp_path / "cli.json"),
        "--commit", "offline-fixture",
        "--seed", "4401",
        "--source", str(source_path),
        "--examined-history", str(history),
    ]) == 0
    cli = json.loads((tmp_path / "cli.json").read_text(encoding="utf-8"))
    assert cli["seed"] == 4401
    assert cli["examined_history_sha256"] == with_history["examined_history_sha256"]
    assert cli["draw_mode"] == "direct_seeded_draw"


def test_startup_fingerprint_differences_cover_pinned_draw_and_history(tmp_path):
    source, _quotes = _corpus()
    history, examined, frozen = _common(tmp_path, source)
    evidence, pools = _evidence(source, examined)
    same = list(pools[CLASS_SAME][:8])
    lexical = list(pools[CLASS_LEXICAL][:4])
    path = tmp_path / "pairs.json"
    _write(path, same, lexical)
    digest = explicit_pair_list_sha256({CLASS_SAME: same, CLASS_LEXICAL: lexical})
    opened = startup_fingerprint(source, _RejectingCoder(), commit="offline-fixture", timeout=300, seed=4401)
    history_sha = load_examined_history(history)["sha256"]
    current = startup_preflight_fingerprints(opened, history_sha256=history_sha, pair_list_path=path)
    seeded = startup_preflight_fingerprints(opened, history_sha256=history_sha)
    matching = {
        **opened,
        "draw_mode": DRAW_MODE_EXPLICIT,
        "pair_list_sha256": digest,
        "examined_history_sha256": history_sha,
    }
    assert current["draw_mode"] == DRAW_MODE_EXPLICIT
    assert current["pair_list_sha256"] == digest
    assert current["examined_history_sha256"] == history_sha
    assert seeded["draw_mode"] == DRAW_MODE_SEEDED
    assert seeded["pair_list_sha256"] == ""
    assert fingerprint_differences(matching, current) == []
    assert fingerprint_differences(opened, current) == []
    assert fingerprint_differences({**opened, "draw_mode": "", "examined_history_sha256": None}, current) == []
    assert fingerprint_differences({**matching, "commit": "other"}, current) == ["commit"]
    assert fingerprint_differences({**matching, "draw_mode": DRAW_MODE_SEEDED}, current) == ["draw_mode"]
    assert fingerprint_differences({**matching, "pair_list_sha256": "0" * 64}, current) == ["pair_list_sha256"]
    assert fingerprint_differences({**matching, "examined_history_sha256": "1" * 64}, current) == ["examined_history_sha256"]
    assert fingerprint_differences(matching, seeded) == ["draw_mode", "pair_list_sha256"]
    assert fingerprint_differences({**matching, "commit": "other", "draw_mode": "nope"}, current) == ["commit", "draw_mode"]

    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="examined_history_sha256"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints={**frozen, "examined_history_sha256": "1" * 64},
            seed=4401,
            commit="offline-fixture",
            decision_mode="llm",
            interrupt=False,
            pair_list_path=path,
        )
    assert coder.proposal_calls == 0
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="pair_list_sha256"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints={**frozen, "draw_mode": DRAW_MODE_EXPLICIT, "pair_list_sha256": "0" * 64},
            seed=4401,
            commit="offline-fixture",
            decision_mode="llm",
            interrupt=False,
            pair_list_path=path,
        )
    assert coder.proposal_calls == 0
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="draw_mode"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints={**frozen, "draw_mode": DRAW_MODE_EXPLICIT, "pair_list_sha256": digest},
            seed=4401,
            commit="offline-fixture",
            decision_mode="llm",
            interrupt=False,
        )
    assert coder.proposal_calls == 0


def test_a_mismatched_pair_list_cannot_resume(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    source, _quotes = _corpus()
    history, examined, frozen = _common(tmp_path, source)
    evidence, pools = _evidence(source, examined)
    seeded = select_unexamined_draw(evidence, examined, seed=4401, same_count=8, lexical_count=4)
    seeded_keys = {_pair_key(row) for row in seeded["round"]}
    same = [row for row in pools[CLASS_SAME] if _pair_key(row) not in seeded_keys][:8]
    lexical = [row for row in pools[CLASS_LEXICAL] if _pair_key(row) not in seeded_keys][:4]
    path = tmp_path / "pairs.json"
    _write(path, same, lexical)
    reordered = tmp_path / "reordered.json"
    _write(reordered, list(reversed(same)), lexical)
    assert explicit_pair_list_sha256({CLASS_SAME: same, CLASS_LEXICAL: lexical}) != explicit_pair_list_sha256({
        CLASS_SAME: list(reversed(same)),
        CLASS_LEXICAL: lexical,
    })
    saver = InMemorySaver()
    coder = _RejectingCoder()
    common = dict(
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=True,
        checkpointer=saver,
        thread_id="explicit-list",
        pair_list_path=path,
    )
    paused = exp_axial_w1(source, coder, **common)
    assert paused["result"].interrupted is True
    assert paused["draw_mode"] == DRAW_MODE_EXPLICIT
    with pytest.raises(AxialCheckpointMismatch, match="pair_list_sha256"):
        exp_axial_w1(source, coder, resuming=True, resume={"accept": True}, **{**common, "pair_list_path": reordered})
    with pytest.raises(AxialCheckpointMismatch, match="draw_mode"):
        exp_axial_w1(source, coder, resuming=True, resume={"accept": True}, **{key: value for key, value in common.items() if key != "pair_list_path"})
    resumed = exp_axial_w1(
        source,
        coder,
        resuming=True,
        resume={"accept": True},
        **common,
    )
    assert resumed["result"].interrupted is True
    assert resumed["pair_list_sha256"] == paused["pair_list_sha256"]
    assert explicit_draw_resume_conflict({}, {}) == []
    assert explicit_draw_resume_conflict({"exp_axial_w1": {"enabled": True}}, {"exp_axial_w1": {"enabled": True}}) == []
