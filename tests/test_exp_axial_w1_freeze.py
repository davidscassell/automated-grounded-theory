"""Offline freeze verification for exp-axial-w1. Synthetic data. No provider call."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from automated_grounded_theory.axial import AxialCheckpointMismatch, AxialError
from automated_grounded_theory.exp_axial_w1 import (
    CLASS_LEXICAL,
    CLASS_SAME,
    COLAB_IDLE_TIMEOUT,
    COLAB_MODEL_ALIAS,
    COLAB_MODEL_IDENTITY,
    COLAB_MODEL_WEIGHTS,
    COLAB_RUNTIME,
    COLAB_RUNTIME_VERSION,
    COLAB_STREAM_TOTAL_TIMEOUT,
    COMPLETE_FINGERPRINTS,
    DRAW_MODE_EXPLICIT,
    DRAW_MODE_SEEDED,
    FREEZE_KIND_COMPLETE,
    FREEZE_KIND_LEGACY,
    _eligible_pools,
    _pair_key,
    apply_experiment_sampling,
    apply_experiment_stream,
    collect_frozen_pins,
    exp_axial_w1,
    experiment_model_config,
    force_sdk_max_retries,
    freeze_kind,
    load_examined_history,
    note_experiment_model_identity,
    startup_fingerprint,
    startup_preflight_fingerprints,
    verify_frozen_inputs,
)
from automated_grounded_theory.relationship_tiers import classify_pair_evidence
from tests.test_exp_axial_w1 import _RejectingCoder, _book, _corpus, _history
from tests.test_exp_axial_w1_pair_list import _write


def _load_manifest_module():
    spec = importlib.util.spec_from_file_location(
        "exp_axial_w1_manifest_freeze",
        Path("scripts/exp_axial_w1_manifest.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evidence(source, examined):
    raised = source["raised_code_ids"]
    evidence = classify_pair_evidence(raised, source["passages"], source["segments"], _book(source))
    examined_keys = {_pair_key(row) for row in examined}
    return _eligible_pools(evidence, examined_keys)


def _prepared_coder(*, stream=False, timeout=300.0, total=None, seed=4401, identity=None):
    coder = _RejectingCoder()
    force_sdk_max_retries(coder, timeout=timeout)
    apply_experiment_sampling(coder, seed=seed)
    if stream:
        apply_experiment_stream(coder, True, idle_timeout=timeout, total_timeout=total)
    else:
        apply_experiment_stream(coder, False)
    if identity is not None:
        note_experiment_model_identity(coder, identity)
    return coder


def _complete_freeze(source, history, pair_path, *, identity=None, stream=False, timeout=300.0, total=None, seed=4401):
    coder = _prepared_coder(stream=stream, timeout=timeout, total=total, seed=seed, identity=identity)
    opened = startup_fingerprint(source, coder, commit="offline-fixture", timeout=timeout, seed=seed)
    history_sha = load_examined_history(history)["sha256"]
    compared = startup_preflight_fingerprints(opened, history_sha256=history_sha, pair_list_path=pair_path)
    manifest = {
        "candidate_manifest_version": 2,
        "freeze_kind": FREEZE_KIND_COMPLETE,
        "experiment": "exp-axial-w1",
        "commit": opened["commit"],
        "export_manifest": opened["export_manifest"],
        "model_config": opened["model_config"],
        "prompts": opened["prompts"],
        "eligibility_rules": opened["eligibility_rules"],
        "draw_mode": compared["draw_mode"],
        "pair_list_sha256": compared["pair_list_sha256"] or None,
        "examined_history_sha256": history_sha,
        "timeout": timeout,
        "seed": seed,
        "stream": stream,
        "fingerprints": {name: compared[name] for name in COMPLETE_FINGERPRINTS},
    }
    if stream:
        manifest["stream_total_timeout_seconds"] = total
    if identity is not None:
        manifest["model_identity"] = dict(identity)
    return manifest, coder


def _pair_file(tmp_path, source, examined):
    pools = _evidence(source, examined)
    same = list(pools[CLASS_SAME][:8])
    lexical = list(pools[CLASS_LEXICAL][:4])
    path = tmp_path / "pairs.json"
    _write(path, same, lexical)
    return path


def test_matching_complete_freeze_passes_before_any_model_call(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    pair_path = _pair_file(tmp_path, source, examined)
    manifest, _coder = _complete_freeze(source, history, pair_path)
    coder = _RejectingCoder()
    verified = verify_frozen_inputs(
        manifest,
        source,
        coder,
        history_path=history,
        pair_list_path=pair_path,
        seed=4401,
        commit="offline-fixture",
    )
    assert verified["kind"] == FREEZE_KIND_COMPLETE
    assert verified["fully_verified"] is True
    assert verified["missing_pins"] == []
    assert verified["fingerprints"]["examined_history_sha256"] == load_examined_history(history)["sha256"]
    assert coder.proposal_calls == 0
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=history,
        frozen_fingerprints=manifest,
        seed=4401,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=False,
        pair_list_path=pair_path,
    )
    assert report["status"] == "completed"
    assert report["freeze_verification"]["fully_verified"] is True
    assert set(report["fingerprints"]) == set(COMPLETE_FINGERPRINTS)
    assert report["fingerprints"]["examined_history_sha256"] == verified["fingerprints"]["examined_history_sha256"]
    spec = report["result"].metadata["procedure"]["exp_axial_w1"]
    assert spec["examined_history_sha256"] == report["fingerprints"]["examined_history_sha256"]
    assert spec["fingerprints"]["examined_history_sha256"] == report["fingerprints"]["examined_history_sha256"]


def test_complete_freeze_refuses_missing_or_mismatched_pins_before_a_model_call(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    pair_path = _pair_file(tmp_path, source, examined)
    manifest, _coder = _complete_freeze(source, history, pair_path)

    missing = json.loads(json.dumps(manifest))
    missing["fingerprints"].pop("examined_history_sha256")
    missing.pop("examined_history_sha256")
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="missing pins: examined_history_sha256"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints=missing,
            seed=4401,
            commit="offline-fixture",
            decision_mode="human",
            interrupt=False,
            pair_list_path=pair_path,
        )
    assert coder.proposal_calls == 0

    mismatched = json.loads(json.dumps(manifest))
    mismatched["fingerprints"]["examined_history_sha256"] = "1" * 64
    mismatched["examined_history_sha256"] = "1" * 64
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="examined_history_sha256"):
        verify_frozen_inputs(
            mismatched,
            source,
            coder,
            history_path=history,
            pair_list_path=pair_path,
            seed=4401,
            commit="offline-fixture",
        )
    assert coder.proposal_calls == 0

    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="pair_list_sha256"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints={
                **manifest,
                "pair_list_sha256": "0" * 64,
                "fingerprints": {**manifest["fingerprints"], "pair_list_sha256": "0" * 64},
            },
            seed=4401,
            commit="offline-fixture",
            decision_mode="human",
            interrupt=False,
            pair_list_path=pair_path,
        )
    assert coder.proposal_calls == 0


def test_an_earlier_history_file_is_refused_against_the_frozen_cumulative_digest(tmp_path):
    source, _quotes = _corpus()
    earlier = tmp_path / "examined-history-earlier.json"
    cumulative = tmp_path / "examined-history.json"
    _history(earlier, [{"from_id": "s00", "to_id": "s01"}], [])
    _history(cumulative, [{"from_id": "s00", "to_id": "s01"}, {"from_id": "s02", "to_id": "s03"}], [])
    pair_path = _pair_file(tmp_path, source, [{"from_id": "s00", "to_id": "s01"}, {"from_id": "s02", "to_id": "s03"}])
    manifest, _coder = _complete_freeze(source, cumulative, pair_path)
    assert load_examined_history(earlier)["sha256"] != load_examined_history(cumulative)["sha256"]
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="examined_history_sha256"):
        exp_axial_w1(
            source,
            coder,
            history_path=earlier,
            frozen_fingerprints=manifest,
            seed=4401,
            commit="offline-fixture",
            decision_mode="human",
            interrupt=False,
            pair_list_path=pair_path,
        )
    assert coder.proposal_calls == 0
    verified = verify_frozen_inputs(
        manifest,
        source,
        _RejectingCoder(),
        history_path=cumulative,
        pair_list_path=pair_path,
        seed=4401,
        commit="offline-fixture",
    )
    assert verified["fully_verified"] is True


def test_legacy_freeze_is_not_treated_as_fully_verified(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    assert freeze_kind(frozen) == FREEZE_KIND_LEGACY
    verified = verify_frozen_inputs(
        frozen,
        source,
        _RejectingCoder(),
        history_path=history,
        seed=4401,
        commit="offline-fixture",
    )
    assert verified["kind"] == FREEZE_KIND_LEGACY
    assert verified["fully_verified"] is False
    assert "examined_history_sha256" in verified["missing_pins"]
    assert "draw_mode" in verified["missing_pins"]
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=history,
        frozen_fingerprints=frozen,
        seed=4401,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=False,
    )
    assert report["status"] == "completed"
    assert report["freeze_verification"]["fully_verified"] is False
    assert report["fingerprints"]["examined_history_sha256"] == load_examined_history(history)["sha256"]
    assert report["fingerprints"]["draw_mode"] == DRAW_MODE_SEEDED


def test_legacy_colab_manifest_checks_a_top_level_history_digest(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    earlier = tmp_path / "examined-history-earlier.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    _history(earlier, [], [])
    frozen = json.loads(Path("tests/fixtures/exp_axial_w1_freeze.json").read_text(encoding="utf-8"))
    legacy = {
        "candidate_manifest_version": 1,
        "fingerprints": dict(frozen),
        "examined_history_sha256": load_examined_history(history)["sha256"],
        **frozen,
    }
    pins = collect_frozen_pins(legacy)
    assert pins["examined_history_sha256"] == load_examined_history(history)["sha256"]
    assert freeze_kind(legacy) == FREEZE_KIND_LEGACY
    verified = verify_frozen_inputs(
        legacy,
        source,
        _RejectingCoder(),
        history_path=history,
        seed=4401,
        commit="offline-fixture",
    )
    assert verified["fully_verified"] is False
    assert "examined_history_sha256" in verified["checked_pins"]
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="examined_history_sha256"):
        exp_axial_w1(
            source,
            coder,
            history_path=earlier,
            frozen_fingerprints=legacy,
            seed=4401,
            commit="offline-fixture",
            decision_mode="human",
            interrupt=False,
        )
    assert coder.proposal_calls == 0
    five_only = dict(frozen)
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=earlier,
        frozen_fingerprints=five_only,
        seed=4401,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=False,
    )
    assert report["freeze_verification"]["fully_verified"] is False
    assert "examined_history_sha256" in report["freeze_verification"]["missing_pins"]


def test_manifest_records_the_colab_stream_setup(tmp_path):
    module = _load_manifest_module()
    history = tmp_path / "examined-history.json"
    _history(history, [{"from_id": "s00", "to_id": "s01"}], [])
    source, _quotes = _corpus()
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    pools = _evidence(source, [{"from_id": "s00", "to_id": "s01"}])
    pair_path = tmp_path / "pairs.json"
    _write(pair_path, list(pools[CLASS_SAME][:8]), list(pools[CLASS_LEXICAL][:4]))
    out = tmp_path / "colab.json"
    endpoint = "https://colab-freeze.invalid/v1"
    assert module.main([
        "--out", str(out),
        "--commit", "offline-fixture",
        "--colab",
        "--seed", "4401",
        "--source", str(source_path),
        "--pair-list", str(pair_path),
        "--examined-history", str(history),
        "--endpoint-base-url", endpoint,
    ]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["candidate_manifest_version"] == 2
    assert payload["freeze_kind"] == FREEZE_KIND_COMPLETE
    assert payload["model"] == COLAB_MODEL_ALIAS
    assert payload["client"] == "openai"
    assert payload["stream"] is True
    assert payload["timeout"] == COLAB_IDLE_TIMEOUT
    assert payload["stream_total_timeout_seconds"] == COLAB_STREAM_TOTAL_TIMEOUT
    assert payload["seed"] == 4401
    assert payload["model_identity"] == COLAB_MODEL_IDENTITY
    assert payload["model_identity"]["weights"] == COLAB_MODEL_WEIGHTS
    assert payload["model_identity"]["runtime"] == COLAB_RUNTIME
    assert payload["model_identity"]["runtime_version"] == COLAB_RUNTIME_VERSION
    assert str(payload["model_name"]).startswith("ChatOpenAI:")
    assert payload["fingerprints"]["draw_mode"] == DRAW_MODE_EXPLICIT
    assert payload["fingerprints"]["examined_history_sha256"] == load_examined_history(history)["sha256"]
    assert payload["fingerprints"]["pair_list_sha256"] == payload["pair_list_sha256"]
    assert set(payload["fingerprints"]) == set(COMPLETE_FINGERPRINTS)
    from automated_grounded_theory.exp_axial_w1 import (
        COLAB_MAX_TOKENS,
        build_experiment_model,
        colab_experiment_model_config,
        configured_timeout,
        _sha,
    )

    overlay = payload["colab_runtime"]
    assert overlay["endpoint"]["base_url"] == endpoint
    assert overlay["price_mode"] == "notional"
    assert overlay["real_spend_usd"] == 0.0
    assert payload["max_tokens"] == COLAB_MAX_TOKENS
    assert payload["runtime_profile"] == "colab"
    assert payload["export_manifest"]
    assert "not a verification" in payload["model_identity_note"]
    client = build_experiment_model(
        COLAB_MODEL_ALIAS,
        timeout=COLAB_IDLE_TIMEOUT,
        stream=True,
        stream_total_timeout_seconds=COLAB_STREAM_TOTAL_TIMEOUT,
        client="openai",
        identity=COLAB_MODEL_IDENTITY,
        max_tokens=COLAB_MAX_TOKENS,
        colab_overlay=overlay,
    )
    runtime = _sha(colab_experiment_model_config(client, timeout=configured_timeout(client, COLAB_IDLE_TIMEOUT), seed=4401))
    assert payload["model_config"] == runtime
    bare = build_experiment_model(
        COLAB_MODEL_ALIAS,
        timeout=COLAB_IDLE_TIMEOUT,
        stream=True,
        stream_total_timeout_seconds=COLAB_STREAM_TOTAL_TIMEOUT,
        client="openai",
        identity=COLAB_MODEL_IDENTITY,
    )
    assert _sha(experiment_model_config(bare, timeout=configured_timeout(bare, COLAB_IDLE_TIMEOUT), seed=4401)) != runtime
    seeded = tmp_path / "colab-seeded.json"
    assert module.main([
        "--out", str(seeded),
        "--commit", "offline-fixture",
        "--colab",
        "--source", str(source_path),
        "--examined-history", str(history),
        "--endpoint-base-url", endpoint,
    ]) == 0
    seeded_payload = json.loads(seeded.read_text(encoding="utf-8"))
    assert seeded_payload["draw_mode"] == DRAW_MODE_SEEDED
    assert seeded_payload["pair_list_sha256"] is None
    with pytest.raises(SystemExit, match="--source"):
        module.build_manifest(None, commit="offline-fixture", history_path=history)
    with pytest.raises(SystemExit, match="conflicts"):
        module.main([
            "--colab",
            "--timeout", "300",
            "--source", str(source_path),
            "--examined-history", str(history),
            "--endpoint-base-url", endpoint,
        ])


def test_frozen_colab_settings_are_enforced_at_runtime(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    pair_path = _pair_file(tmp_path, source, examined)
    identity = dict(COLAB_MODEL_IDENTITY)
    manifest, _coder = _complete_freeze(
        source,
        history,
        pair_path,
        identity=identity,
        stream=True,
        timeout=900.0,
        total=1800.0,
        seed=4401,
    )
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="model_identity"):
        verify_frozen_inputs(
            manifest,
            source,
            coder,
            history_path=history,
            pair_list_path=pair_path,
            seed=4401,
            commit="offline-fixture",
        )
    assert coder.proposal_calls == 0

    coder = _RejectingCoder()
    verified = verify_frozen_inputs(
        manifest,
        source,
        coder,
        history_path=history,
        pair_list_path=pair_path,
        seed=4401,
        commit="offline-fixture",
        model_identity=identity,
    )
    assert verified["fully_verified"] is True
    assert verified["settings"]["stream"] is True
    assert verified["settings"]["timeout"] == 900.0
    assert verified["settings"]["stream_total_timeout_seconds"] == 1800.0
    assert verified["settings"]["seed"] == 4401
    assert coder.proposal_calls == 0

    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="Frozen timeout differs"):
        verify_frozen_inputs(
            manifest,
            source,
            coder,
            history_path=history,
            pair_list_path=pair_path,
            seed=4401,
            commit="offline-fixture",
            request_timeout=300,
            model_identity=identity,
        )
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="Frozen seed differs"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints=manifest,
            seed=7,
            commit="offline-fixture",
            decision_mode="human",
            interrupt=False,
            pair_list_path=pair_path,
            model_identity=identity,
        )
    assert coder.proposal_calls == 0
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="stream_total_timeout_seconds"):
        verify_frozen_inputs(
            manifest,
            source,
            coder,
            history_path=history,
            pair_list_path=pair_path,
            seed=4401,
            commit="offline-fixture",
            stream_total_timeout_seconds=900,
            model_identity=identity,
        )


def test_resume_refuses_an_inconsistent_history_fingerprint(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver

    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    other = tmp_path / "examined-history-other.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    _history(other, examined + [{"from_id": "zz-earlier", "to_id": "yy-earlier"}], [])
    pair_path = _pair_file(tmp_path, source, examined)
    manifest, _coder = _complete_freeze(source, history, pair_path)
    saver = InMemorySaver()
    coder = _RejectingCoder()
    common = dict(
        history_path=history,
        frozen_fingerprints=manifest,
        seed=4401,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=True,
        checkpointer=saver,
        thread_id="freeze-resume",
        pair_list_path=pair_path,
    )
    paused = exp_axial_w1(source, coder, **common)
    assert paused["result"].interrupted is True
    other_manifest, _other_coder = _complete_freeze(source, other, pair_path)
    with pytest.raises((AxialCheckpointMismatch, AxialError), match="examined_history_sha256"):
        exp_axial_w1(
            source,
            coder,
            resuming=True,
            resume={"accept": True},
            **{**common, "history_path": other, "frozen_fingerprints": other_manifest},
        )
    resumed = exp_axial_w1(
        source,
        coder,
        resuming=True,
        resume={"accept": True},
        **common,
    )
    assert resumed["result"].interrupted is True
    assert resumed["fingerprints"]["examined_history_sha256"] == paused["fingerprints"]["examined_history_sha256"]


def test_an_omitted_seed_takes_the_frozen_seed(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    pair_path = _pair_file(tmp_path, source, examined)
    manifest, _coder = _complete_freeze(source, history, pair_path, seed=4401)
    report = exp_axial_w1(
        source,
        _RejectingCoder(),
        history_path=history,
        frozen_fingerprints=manifest,
        commit="offline-fixture",
        decision_mode="human",
        interrupt=False,
        pair_list_path=pair_path,
    )
    assert report["seed"] == 4401
    assert report["freeze_verification"]["fully_verified"] is True


def test_a_complete_colab_freeze_without_declared_identity_is_refused(tmp_path):
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    examined = [{"from_id": "s00", "to_id": "s01"}]
    _history(history, examined, [])
    pair_path = _pair_file(tmp_path, source, examined)
    manifest, _coder = _complete_freeze(source, history, pair_path)
    manifest["runtime_profile"] = "colab"
    manifest.pop("model_identity", None)
    coder = _RejectingCoder()
    with pytest.raises(AxialError, match="model_identity"):
        exp_axial_w1(
            source,
            coder,
            history_path=history,
            frozen_fingerprints=manifest,
            seed=4401,
            commit="offline-fixture",
            decision_mode="human",
            interrupt=False,
            pair_list_path=pair_path,
        )
    assert coder.proposal_calls == 0
