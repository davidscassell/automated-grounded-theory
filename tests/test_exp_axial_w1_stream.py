"""Offline SSE loopback for the opt-in exp-axial-w1 stream. No live call."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_openai import ChatOpenAI
from langchain_xai import ChatXAI

from automated_grounded_theory.axial import AxialProposalBatch, AxialRuntime, _messages, _repair_visit, _structured_call
from automated_grounded_theory.exp_axial_w1 import (
    FROZEN_TOKEN_PRICES,
    _sha,
    apply_experiment_sampling,
    build_experiment_model,
    configured_timeout,
    experiment_model_config,
    force_sdk_max_retries,
    startup_fingerprint,
    transport_sdk_retries,
)

VALID = '{"relationships":[],"nothing_to_propose":true}'
USAGE = {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}


def _event(content: str | None, finish: str | None, usage: dict | None) -> bytes:
    choice = {
        "index": 0,
        "delta": {} if content is None else {"content": content},
        "finish_reason": finish,
    }
    payload = {
        "id": "chatcmpl-offline",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "grok-4.20-0309-non-reasoning",
        "choices": [] if content is None and finish is None else [choice],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _completion(content: str) -> bytes:
    payload = {
        "id": "chatcmpl-offline",
        "object": "chat.completion",
        "created": 1,
        "model": "grok-4.20-0309-non-reasoning",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": USAGE,
    }
    return json.dumps(payload).encode("utf-8")


def _serve(mode: str, gap: float = 0.0):
    hits = {"n": 0, "bodies": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8", "replace")
            hits["n"] += 1
            hits["bodies"].append(json.loads(raw))
            repair = "REPAIR THIS OUTPUT" in raw or hits["n"] > 1
            if mode == "off":
                body = _completion(VALID)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if mode == "disconnect" and not repair:
                self.wfile.write(_event("{\"rel", None, None))
                self.wfile.flush()
                self.close_connection = True
                return
            if mode == "blank" and not repair:
                text = ""
            elif mode == "bad_json" and not repair:
                text = "not json at all"
            else:
                text = VALID
            pieces = [text[index:index + 12] for index in range(0, len(text), 12)] or [text]
            for piece in pieces:
                if gap:
                    time.sleep(gap)
                self.wfile.write(_event(piece, None, None))
                self.wfile.flush()
            self.wfile.write(_event("", "stop", None))
            self.wfile.flush()
            if mode != "no_usage":
                self.wfile.write(_event(None, None, USAGE))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, hits


def _client(kind: str, base_url: str, timeout: float, stream: bool):
    if kind == "openai":
        model = ChatOpenAI(model="gpt-4o-mini", api_key="dummy", base_url=base_url, timeout=timeout, max_retries=2)
    else:
        model = ChatXAI(
            model="grok-4.20-0309-non-reasoning",
            api_key="dummy",
            base_url=base_url,
            timeout=timeout,
            max_retries=2,
        )
    force_sdk_max_retries(model, timeout=timeout)
    apply_experiment_sampling(model, seed=4401)
    from automated_grounded_theory.exp_axial_w1 import apply_experiment_stream

    apply_experiment_stream(
        model,
        stream,
        idle_timeout=timeout if stream else None,
    )
    return model


def _messages_for_call():
    return _messages("axial_proposal", {
        "pairs": [{"from_id": "a", "to_id": "b"}],
        "categories": [],
        "passages": [{"passage_id": "p", "text": "Marker sits alone here"}],
    })


def _run(kind: str, mode: str, *, timeout: float = 10, runtime_timeout: float = 10, gap: float = 0.0, stream: bool = True):
    server, thread, hits = _serve(mode, gap=gap)

    async def _call():
        host, port = server.server_address
        model = _client(kind, f"http://{host}:{port}/v1", timeout, stream)
        assert transport_sdk_retries(model) == 0
        runtime = AxialRuntime(coder=model, request_timeout=runtime_timeout, provider_max_attempts=1)
        metadata = {
            "procedure": {"exp_axial_w1": {
                "enabled": True,
                "allowances": {"schema_repair": 6, "axial_proposal": 4},
                "token_prices": dict(FROZEN_TOKEN_PRICES),
            }},
        }
        result = await _structured_call(
            runtime,
            AxialProposalBatch,
            _messages_for_call(),
            kind="axial_proposal",
            metadata=metadata,
            stage="coding",
            attempt_repair=False,
        )
        if mode == "bad_json":
            assert result["repair_pending"] is True
            result = await _repair_visit(
                runtime,
                metadata,
                AxialProposalBatch,
                result["sent"],
                stage="coding",
                original_raw="not json at all",
                repairs_kind="axial_proposal",
            )
        return model, metadata, result

    try:
        model, metadata, result = asyncio.run(_call())
    finally:
        server.shutdown()
        thread.join(timeout=2)
    return hits, model, metadata, result


@pytest.mark.parametrize("kind", ["xai", "openai"])
def test_streamed_schema_with_usage_is_settled_exactly(kind):
    hits, _model, metadata, result = _run(kind, "valid")
    assert result["refused"] is False
    ledger = [row for row in metadata["exp_attempt_ledger"] if row.get("status") != "released"]
    assert hits["n"] == len(ledger) == 1
    row = ledger[0]
    assert row["status"] == "settled"
    assert row["provider_usage"]["input_tokens"] == 20
    assert row["provider_usage"]["output_tokens"] == 8
    assert row["settlement"]["dollars"] == pytest.approx(20 / 1_000_000 * 1.25 + 8 / 1_000_000 * 2.50)
    body = hits["bodies"][0]
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("kind", ["xai", "openai"])
def test_stream_without_a_usage_chunk_is_unknown_possible_spend(kind):
    hits, _model, metadata, result = _run(kind, "no_usage")
    assert result["refused"] is False
    ledger = metadata["exp_attempt_ledger"]
    assert hits["n"] == len(ledger) == 1
    row = ledger[0]
    assert row["status"] == "unknown"
    assert row["provider_usage"] is None
    assert row["settlement"]["dollars"] is None
    assert row["settlement"]["possible_dollars"] == row["reservation"]["dollars"]
    assert row["settlement"]["possible_dollars"] != 0


@pytest.mark.parametrize("kind", ["xai", "openai"])
def test_malformed_streamed_json_uses_schema_repair_inside_the_allowance(kind):
    hits, _model, metadata, result = _run(kind, "bad_json")
    assert result["refused"] is False
    ledger = [row for row in metadata["exp_attempt_ledger"] if row.get("status") in {"settled", "unknown", "failed"}]
    assert hits["n"] == len(ledger) == 2
    assert any(row["stage"] == "schema_repair" for row in ledger)
    assert ledger[0]["status"] == "settled"
    assert hits["n"] <= 6


@pytest.mark.parametrize("kind", ["xai", "openai"])
def test_a_mid_stream_disconnect_fails_once_and_is_not_retried(kind):
    hits, _model, metadata, result = _run(kind, "disconnect")
    assert result["refused"] is True
    assert str(result["reason"]).startswith("provider_error_")
    ledger = metadata["exp_attempt_ledger"]
    assert hits["n"] == 1
    assert len(ledger) == 1
    row = ledger[0]
    assert row["status"] == "failed"
    assert str(row["reason"]).startswith("provider_error_")
    assert row["provider_usage"] is None
    assert row["spend"] == "unknown/possible"
    assert row["settlement"]["dollars"] is None
    assert row["settlement"]["possible_dollars"] == row["reservation"]["dollars"]


@pytest.mark.parametrize("kind", ["xai", "openai"])
def test_a_slow_stream_completes_when_chunks_keep_arriving(kind):
    """Client idle is 0.35s. The limiter ceiling is 2s. Chunks every 0.2s finish."""
    started = time.perf_counter()
    hits, _model, metadata, result = _run(kind, "valid", timeout=0.35, runtime_timeout=2, gap=0.2)
    elapsed = time.perf_counter() - started
    assert elapsed > 0.35
    assert result["refused"] is False
    ledger = metadata["exp_attempt_ledger"]
    assert hits["n"] == len(ledger) == 1
    assert ledger[0]["status"] == "settled"


@pytest.mark.parametrize("kind", ["xai", "openai"])
def test_stream_off_matches_the_non_streaming_fingerprint_and_request(kind):
    plain = build_experiment_model()
    explicit = build_experiment_model(stream=False)
    assert experiment_model_config(plain, timeout=configured_timeout(plain, 300), seed=4401) == experiment_model_config(
        explicit, timeout=configured_timeout(explicit, 300), seed=4401
    )
    streamed = build_experiment_model(stream=True)
    streamed_config = experiment_model_config(streamed, timeout=configured_timeout(streamed, 300), seed=4401)
    plain_config = experiment_model_config(plain, timeout=configured_timeout(plain, 300), seed=4401)
    assert streamed_config != plain_config
    assert streamed_config["stream"] is True
    assert streamed_config["stream_options"] == {"include_usage": True}
    assert streamed_config["stream_total_timeout_seconds"] == 900.0
    assert streamed_config["settings"]["stream"] is True
    assert streamed_config["settings"]["stream_options"] == {"include_usage": True}
    assert streamed_config["settings"]["stream_total_timeout_seconds"] == 900.0
    assert "stream" not in plain_config
    assert "stream" not in plain_config["settings"]
    assert "stream_total_timeout_seconds" not in plain_config
    hits, model, metadata, result = _run(kind, "off", stream=False)
    assert result["refused"] is False
    body = hits["bodies"][0]
    assert body.get("stream") is not True
    ledger = metadata["exp_attempt_ledger"]
    assert hits["n"] == len(ledger) == 1
    assert ledger[0]["status"] == "settled"
    frozen = json.loads(open("tests/fixtures/exp_axial_w1_freeze.json", encoding="utf-8").read())
    current = startup_fingerprint(
        {"codebook": [], "passages": [], "segments": [], "raised_code_ids": []},
        streamed,
        commit="offline-fixture",
        timeout=300,
        seed=4401,
    )
    assert current["model_config"] != frozen["model_config"]
    assert current["prompts"] == frozen["prompts"]
    off = startup_fingerprint(
        {"codebook": [], "passages": [], "segments": [], "raised_code_ids": []},
        model,
        commit="offline-fixture",
        timeout=configured_timeout(model, 300),
        seed=4401,
    )
    assert off["prompts"] == frozen["prompts"]
    same_timeout = configured_timeout(plain, 300)
    assert _sha(experiment_model_config(build_experiment_model(), timeout=same_timeout, seed=4401)) == _sha(
        experiment_model_config(plain, timeout=same_timeout, seed=4401)
    )


@pytest.mark.parametrize("kind", ["xai", "openai"])
def test_a_blank_streamed_reply_keeps_the_usage_chunk(kind):
    hits, _model, metadata, _result = _run(kind, "blank")
    row = metadata["exp_attempt_ledger"][0]
    assert hits["n"] == len(metadata["exp_attempt_ledger"]) == 1
    assert row["status"] == "settled"
    assert row["provider_usage"]["input_tokens"] == 20
    assert row["provider_usage"]["output_tokens"] == 8
    assert row["settlement"]["dollars"] == pytest.approx(20 / 1_000_000 * 1.25 + 8 / 1_000_000 * 2.50)


def test_the_stream_flag_is_stored_on_the_model_and_does_not_leak():
    from automated_grounded_theory.backends import experiment_streaming, note_experiment_stream

    first = build_experiment_model(stream=True)
    second = build_experiment_model(stream=False)
    assert object.__getattribute__(first, "_agt_experiment_stream") is True
    assert experiment_streaming(first) is True
    assert experiment_streaming(second) is False
    note_experiment_stream(first, False)
    assert object.__getattribute__(first, "_agt_experiment_stream") is False
    assert experiment_streaming(first) is False
    assert experiment_streaming(second) is False


def test_streamed_response_format_matches_the_sdk_text():
    from openai.lib._parsing._completions import type_to_response_format_param

    from automated_grounded_theory.axial import (
        AxialCounterexampleBatch,
        AxialProposalBatch,
        AxialRelationDecisions,
        ModelSaturationDecision,
    )
    from automated_grounded_theory.exp_axial_w1 import _response_format_for

    for schema in (
        AxialProposalBatch,
        AxialCounterexampleBatch,
        AxialRelationDecisions,
        ModelSaturationDecision,
    ):
        sent = _response_format_for(schema, "json_schema", True)
        expected = type_to_response_format_param(schema)
        assert json.dumps(sent, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _schema_text(body: dict) -> str:
    name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name")
    if name == "ModelSaturationDecision":
        return '{"assessment":"not_saturated","rationale":"Still moving."}'
    if name == "AxialRelationDecisions":
        return '{"relationships":[]}'
    if name == "AxialCounterexampleBatch":
        return '{"counterexamples":[]}'
    return VALID


def _emit(handler, text: str, *, gap: float, keep_going: float | None) -> None:
    started = time.perf_counter()
    pieces = [text[index:index + 8] for index in range(0, len(text), 8)] or [""]
    while pieces:
        if keep_going is not None and time.perf_counter() - started > keep_going:
            return
        if gap:
            time.sleep(gap)
        handler.wfile.write(_event(pieces.pop(0), None, None))
        handler.wfile.flush()
    if keep_going is not None:
        while time.perf_counter() - started < keep_going:
            time.sleep(gap or 0.05)
            try:
                handler.wfile.write(_event("", None, None))
                handler.wfile.flush()
            except Exception:
                return
        return
    handler.wfile.write(_event("", "stop", None))
    handler.wfile.write(_event(None, None, USAGE))
    handler.wfile.write(b"data: [DONE]\n\n")
    handler.wfile.flush()


def _run_experiment(tmp_path, mode: str, *, idle: float, total: float):
    from automated_grounded_theory.exp_axial_w1 import exp_axial_w1
    from tests.test_exp_axial_w1 import _corpus, _history

    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    hits = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8", "replace")
            body = json.loads(raw)
            hits["n"] += 1
            first = hits["n"] == 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if mode == "silent" and first:
                time.sleep(1.0)
                return
            text = _schema_text(body)
            if mode == "progress" and first:
                _emit(self, text, gap=0.2, keep_going=None)
                return
            if mode == "ceiling" and first:
                _emit(self, text, gap=0.05, keep_going=3.0)
                return
            _emit(self, text, gap=0.0, keep_going=None)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    model = _client("xai", f"http://{host}:{port}/v1", idle, True)
    from automated_grounded_theory.exp_axial_w1 import apply_experiment_stream

    apply_experiment_stream(model, True, idle_timeout=idle, total_timeout=total)
    force_sdk_max_retries(model, timeout=idle)
    frozen = startup_fingerprint(
        source,
        model,
        commit="offline-fixture",
        timeout=configured_timeout(model, idle),
        seed=4401,
    )
    try:
        report = exp_axial_w1(
            source,
            model,
            history_path=history,
            frozen_fingerprints=frozen,
            seed=4401,
            commit="offline-fixture",
            decision_mode="llm",
            interrupt=False,
            stream=True,
            stream_total_timeout_seconds=total,
            request_timeout=idle,
        )
    finally:
        server.shutdown()
        thread.join(timeout=2)
    return hits, report


def _sent_rows(report):
    return [
        row for row in report["attempt_ledger"]
        if row.get("status") in {"settled", "failed", "unknown", "timeout"}
    ]


def test_a_progressing_stream_outlasts_the_idle_timeout_inside_exp_axial_w1(tmp_path):
    """Client timeout and the old runtime timeout are both 0.4s. The total ceiling is 3s."""
    started = time.perf_counter()
    hits, report = _run_experiment(tmp_path, "progress", idle=0.4, total=3.0)
    assert time.perf_counter() - started > 0.4
    sent = _sent_rows(report)
    assert hits["n"] == len(sent)
    assert sent[0]["status"] == "settled"
    assert sent[0].get("reason") != "provider_error_timeout"
    assert report.get("reason") != "provider_error_timeout"


def test_a_silence_before_response_headers_fails_at_the_create_idle_timeout():
    """The per-request timeout passed to create() is the idle gap.

    The transport client timeout is the long backstop. Dropping the timeout
    argument on create() lets this request wait out the 0.8s header delay.
    """
    from automated_grounded_theory.exp_axial_w1 import _assemble_streamed_message, apply_experiment_stream

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            time.sleep(0.8)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(_event(VALID, None, None))
            self.wfile.write(_event("", "stop", None))
            self.wfile.write(_event(None, None, USAGE))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    model = ChatXAI(
        model="grok-4.20-0309-non-reasoning",
        api_key="dummy",
        base_url=f"http://{host}:{port}/v1",
        timeout=5,
        max_retries=0,
    )
    force_sdk_max_retries(model, timeout=5)
    apply_experiment_stream(model, True, idle_timeout=0.3, total_timeout=5)
    started = time.perf_counter()
    try:
        with pytest.raises(Exception) as caught:
            asyncio.run(
                _assemble_streamed_message(
                    model,
                    _messages_for_call(),
                    schema=AxialProposalBatch,
                    method="json_schema",
                    strict=None,
                )
            )
        assert time.perf_counter() - started < 0.7
        err = caught.value
        detail = getattr(err, "_agt_timeout_detail", None)
        if detail is None and err.__cause__ is not None:
            detail = getattr(err.__cause__, "_agt_timeout_detail", None)
        assert detail["limit"] == "response_headers"
        assert detail["seconds_since_last_chunk"] is None
        assert detail["elapsed_seconds"] < 0.7
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_a_silent_stream_fails_at_the_idle_timeout_inside_exp_axial_w1(tmp_path):
    started = time.perf_counter()
    hits, report = _run_experiment(tmp_path, "silent", idle=0.4, total=2.5)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.5
    sent = _sent_rows(report)
    assert hits["n"] == len(sent) == 1
    assert sent[0]["status"] == "failed"
    assert sent[0]["reason"] == "provider_error_timeout"
    assert report["reason"] == "provider_error_timeout"


def test_request_timeout_is_read_when_the_run_starts(monkeypatch, tmp_path):
    """A patched EXPERIMENT_REQUEST_TIMEOUT is not stuck at the import-time 300."""
    import automated_grounded_theory.exp_axial_w1 as exp
    from tests.test_exp_axial_w1 import _corpus, _history

    monkeypatch.setattr(exp, "EXPERIMENT_REQUEST_TIMEOUT", 1234.0)
    monkeypatch.setattr(exp, "fingerprint_differences", lambda frozen, current: [])
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [], [])

    def _check(stream: bool, *, ceiling: float | None = None, wall: float | None = None) -> None:
        captured = {}

        def _stop(source_arg, model, *args, **kwargs):
            del source_arg, args
            captured["wall"] = kwargs.get("axial_request_timeout")
            captured["client"] = exp.transport_timeout(model)
            captured["during"] = float(model.request_timeout)
            raise exp.AxialError("stopped before the model call")

        monkeypatch.setattr(exp, "axial_code", _stop)
        model = ChatXAI(
            model="grok-4.20-0309-non-reasoning",
            api_key="dummy",
            timeout=11,
            max_retries=0,
        )
        assert float(model.request_timeout) == 11
        assert exp.transport_timeout(model) == 11
        kwargs = {
            "history_path": history,
            "frozen_fingerprints": {},
            "commit": "offline-fixture",
            "stream": stream,
        }
        if ceiling is not None:
            kwargs["stream_total_timeout_seconds"] = ceiling
        if stream and ceiling is None:
            with pytest.raises(exp.AxialError, match="greater than the client timeout"):
                exp.exp_axial_w1(source, model, **kwargs)
            assert "wall" not in captured
            return
        with pytest.raises(exp.AxialError, match="stopped before the model call"):
            exp.exp_axial_w1(source, model, **kwargs)
        assert captured["wall"] == wall
        assert captured["client"] == 1234.0
        assert captured["during"] == 1234.0
        assert float(model.request_timeout) == 1234.0
        assert exp.transport_timeout(model) == 1234.0

    _check(False, wall=1234.0)
    _check(True)
    _check(True, ceiling=2500.0, wall=2500.0)


@pytest.mark.parametrize("idle", [900.0, 1000.0, 1234.0])
def test_an_omitted_stream_ceiling_is_refused_when_idle_is_at_least_900(idle):
    """An omitted ceiling is 900. It must stay strictly above the idle gap."""
    import automated_grounded_theory.exp_axial_w1 as exp

    with pytest.raises(exp.AxialError, match="greater than the client timeout"):
        exp.exp_axial_w1(
            {},
            object(),
            history_path="unused",
            frozen_fingerprints={},
            stream=True,
            request_timeout=idle,
        )


def test_a_patched_idle_at_the_default_ceiling_does_not_resolve_equal(monkeypatch):
    import automated_grounded_theory.exp_axial_w1 as exp

    monkeypatch.setattr(exp, "EXPERIMENT_REQUEST_TIMEOUT", 900.0)
    with pytest.raises(exp.AxialError, match="greater than the client timeout"):
        exp.exp_axial_w1(
            {},
            object(),
            history_path="unused",
            frozen_fingerprints={},
            stream=True,
        )
    assert exp.resolved_stream_ceiling(300.0, None) == 900.0
    assert exp.resolved_stream_ceiling(899.0, None) == 900.0
    with pytest.raises(exp.AxialError, match="greater than the client timeout"):
        exp.resolved_stream_ceiling(900.0, None)
    with pytest.raises(exp.AxialError, match="greater than the client timeout"):
        exp.resolved_stream_ceiling(900.0, 900.0)


def test_non_stream_wall_cap_is_the_idle_timeout(monkeypatch, tmp_path):
    """A 300 second run keeps the wall at the idle timeout, not the 900 second ceiling."""
    import automated_grounded_theory.exp_axial_w1 as exp
    from tests.test_exp_axial_w1 import _corpus, _history

    monkeypatch.setattr(exp, "fingerprint_differences", lambda frozen, current: [])
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    captured = {}

    def _stop(source_arg, model, *args, **kwargs):
        del source_arg, args
        captured["wall"] = kwargs.get("axial_request_timeout")
        captured["client"] = exp.transport_timeout(model)
        captured["during"] = float(model.request_timeout)
        captured["streaming"] = exp.experiment_streaming(model)
        raise exp.AxialError("stopped before the model call")

    monkeypatch.setattr(exp, "axial_code", _stop)
    model = ChatXAI(
        model="grok-4.20-0309-non-reasoning",
        api_key="dummy",
        timeout=11,
        max_retries=0,
    )
    with pytest.raises(exp.AxialError, match="stopped before the model call"):
        exp.exp_axial_w1(
            source,
            model,
            history_path=history,
            frozen_fingerprints={},
            commit="offline-fixture",
            stream=False,
        )
    assert captured["streaming"] is False
    assert captured["wall"] == exp.EXPERIMENT_REQUEST_TIMEOUT == 300.0
    assert captured["wall"] != exp.EXPERIMENT_STREAM_TOTAL_TIMEOUT
    assert captured["client"] == 300.0
    assert captured["during"] == 300.0
    assert float(model.request_timeout) == 300.0
    assert exp.transport_timeout(model) == 300.0


def test_an_explicit_ceiling_of_1800_is_what_the_fingerprint_records(monkeypatch, tmp_path):
    """Idle 900 and an explicit ceiling of 1800 stay on the fingerprint.

    An omitted ceiling on the default 300 second idle stays 900, which is
    still above that idle gap. A streamed model with the ceiling removed does
    not match the recorded one.
    """
    import automated_grounded_theory.exp_axial_w1 as exp
    from tests.test_exp_axial_w1 import _corpus, _history

    compare = exp.fingerprint_differences
    monkeypatch.setattr(exp, "fingerprint_differences", lambda frozen, current: [])
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    captured = {}

    def _stop(source_arg, model, *args, **kwargs):
        del source_arg, args
        captured["wall"] = kwargs.get("axial_request_timeout")
        captured["client"] = exp.transport_timeout(model)
        raise exp.AxialError("stopped before the model call")

    monkeypatch.setattr(exp, "axial_code", _stop)

    def _model():
        return ChatXAI(
            model="grok-4.20-0309-non-reasoning",
            api_key="dummy",
            timeout=11,
            max_retries=0,
        )

    model = _model()
    with pytest.raises(exp.AxialError, match="stopped before the model call"):
        exp.exp_axial_w1(
            source,
            model,
            history_path=history,
            frozen_fingerprints={},
            commit="offline-fixture",
            stream=True,
        )
    assert captured["wall"] == 900.0
    assert captured["wall"] > captured["client"] == 300.0

    captured.clear()
    model = _model()
    with pytest.raises(exp.AxialError, match="stopped before the model call"):
        exp.exp_axial_w1(
            source,
            model,
            history_path=history,
            frozen_fingerprints={},
            commit="offline-fixture",
            stream=True,
            request_timeout=900,
            stream_total_timeout_seconds=1800,
        )
    assert captured["wall"] == 1800.0
    assert captured["client"] == 900.0
    recorded = exp.experiment_model_config(model, timeout=900.0, seed=4401)
    assert recorded["stream_total_timeout_seconds"] == 1800.0
    assert recorded["settings"]["stream_total_timeout_seconds"] == 1800.0
    assert recorded["timeout"] == 900.0
    pinned = exp._sha(recorded)
    object.__delattr__(model, "_agt_stream_total_timeout")
    bare = exp.experiment_model_config(model, timeout=900.0, seed=4401)
    assert "stream_total_timeout_seconds" not in bare
    assert "stream_total_timeout_seconds" not in bare["settings"]
    assert exp._sha(bare) != pinned
    assert compare(
        {"model_config": exp._sha(bare)},
        {"model_config": pinned},
    ) == ["model_config"]


def test_an_explicit_stream_ceiling_must_exceed_the_idle_timeout():
    import automated_grounded_theory.exp_axial_w1 as exp

    for ceiling in (5.0, 4.0):
        with pytest.raises(exp.AxialError, match="greater than the client timeout"):
            exp.exp_axial_w1(
                {},
                object(),
                history_path="unused",
                frozen_fingerprints={},
                stream=True,
                request_timeout=5,
                stream_total_timeout_seconds=ceiling,
            )


def test_schema_output_failure_keeps_blank_usage_only_for_a_stream():
    """Empty text with completion usage stays 0/0 unless the stream flag is set.

    Those five exception names are the cases whose usage changed when the
    blank-completion path applied to every graph. Off stream they stay 0/0.
    """
    from automated_grounded_theory.async_support import schema_output_failure

    names = (
        "LengthFinishReasonError",
        "ContentFilterFinishReasonError",
        "ValidationError",
        "JSONDecodeError",
        "OutputParserException",
    )

    def _error(name: str, *, streamed: bool):
        if name == "JSONDecodeError":
            exc = json.JSONDecodeError("blank", "", 0)
        else:
            exc = type(name, (Exception,), {})("blank")

        class _Usage:
            prompt_tokens = 20
            completion_tokens = 8
            total_tokens = 28

        class _Choice:
            class message:  # noqa: N801
                content = ""

        class _Completion:
            usage = _Usage()
            choices = [_Choice()]

        exc.completion = _Completion()
        if streamed:
            exc._agt_keep_completion_usage = True
        return exc

    for name in names:
        plain = schema_output_failure(_error(name, streamed=False))
        assert plain["raw"].usage_metadata["input_tokens"] == 0
        assert plain["raw"].usage_metadata["output_tokens"] == 0
        assert plain["reason"] == ("length_limit" if name == "LengthFinishReasonError" else "parse_failed")
    streamed = schema_output_failure(_error("JSONDecodeError", streamed=True))
    assert streamed["raw"].usage_metadata["input_tokens"] == 20
    assert streamed["raw"].usage_metadata["output_tokens"] == 8


def test_a_stream_past_the_total_ceiling_fails_as_a_timeout_inside_exp_axial_w1(tmp_path):
    started = time.perf_counter()
    hits, report = _run_experiment(tmp_path, "ceiling", idle=0.4, total=1.0)
    elapsed = time.perf_counter() - started
    assert elapsed > 0.8
    assert elapsed < 2.0
    sent = _sent_rows(report)
    assert hits["n"] == len(sent) == 1
    assert sent[0]["status"] == "failed"
    assert "timeout" in sent[0]["reason"]
    assert "timeout" in report["reason"]


def test_wait_for_labels_an_idle_gap_after_a_chunk():
    """The library wait between chunks is the idle_gap limit, not the ceiling."""
    import automated_grounded_theory.exp_axial_w1 as exp
    from automated_grounded_theory.backends import note_experiment_stream

    class _Chunk:
        def __init__(self):
            self.choices = [type("Choice", (), {"delta": type("Delta", (), {"content": "x"})(), "finish_reason": None})()]
            self.usage = None

    class _Iterator:
        def __init__(self):
            self.n = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            self.n += 1
            if self.n == 1:
                return _Chunk()
            await asyncio.sleep(2)
            return _Chunk()

        async def close(self):
            return None

    class _Model:
        def _get_request_payload(self, messages, **extra):
            del messages, extra
            return {"model": "offline", "messages": []}

        root_async_client = None

    model = _Model()
    note_experiment_stream(model, True, idle_timeout=0.2, total_timeout=5)
    model.root_async_client = type("Client", (), {
        "chat": type("Chat", (), {"completions": type("Completions", (), {
            "create": staticmethod(lambda **kwargs: _Iterator()),
        })()})(),
    })()

    async def _create_and_read():
        return await exp._assemble_streamed_message(model, [], schema=None, method="json_mode", strict=None)

    # create() must be async. Replace the staticmethod with a coroutine.
    class _Completions:
        async def create(self, **kwargs):
            assert kwargs.get("timeout") == 0.2
            return _Iterator()

    model.root_async_client.chat.completions = _Completions()
    started = time.perf_counter()
    with pytest.raises(TimeoutError) as caught:
        asyncio.run(_create_and_read())
    assert time.perf_counter() - started < 1
    detail = caught.value._agt_timeout_detail
    assert detail["limit"] == "idle_gap"
    assert detail["seconds_since_last_chunk"] >= 0.15
    assert detail["elapsed_seconds"] < 1


def test_timeout_diagnostic_fallback_labels():
    import automated_grounded_theory.exp_axial_w1 as exp
    from automated_grounded_theory.backends import note_experiment_stream

    class _Model:
        pass

    model = _Model()
    note_experiment_stream(model, True, idle_timeout=1, total_timeout=5)
    object.__setattr__(model, "_agt_stream_clock", {"started": time.perf_counter(), "last_chunk": None, "phase": "response_headers"})
    assert exp.timeout_diagnostic(model, TimeoutError("timed out"))["limit"] == "response_headers"
    object.__setattr__(model, "_agt_stream_clock", {"started": time.perf_counter(), "last_chunk": time.perf_counter(), "phase": "receiving"})
    assert exp.timeout_diagnostic(model, TimeoutError("timed out after 5s"))["limit"] == "stream_ceiling"
    assert exp.timeout_diagnostic(model, TimeoutError("The stream went idle before the choice finished."))["limit"] == "idle_gap"
    assert exp.timeout_diagnostic(model, type("ReadTimeout", (Exception,), {})("read"))["limit"] == "httpx_read"
    plain = _Model()
    assert exp.timeout_diagnostic(plain, TimeoutError("timed out after 1s")) is None


def test_a_streamed_timeout_policy_says_the_idle_gap_is_enforced():
    from automated_grounded_theory.async_support import timeout_policy

    plain = timeout_policy(run_timeout_seconds=300, idle_timeout_seconds=None, node_timeout_seconds=302)
    assert plain["idle_timeout_enforced"] is False
    assert plain["idle_timeout_enforcement"] == "not_feasible"
    assert "is not enforced" in plain["note"]
    streamed = timeout_policy(
        run_timeout_seconds=900,
        idle_timeout_seconds=300,
        node_timeout_seconds=902,
        idle_timeout_enforced=True,
    )
    assert streamed["run_timeout_seconds"] == 900
    assert streamed["idle_timeout_seconds"] == 300
    assert streamed["idle_timeout_enforced"] is True
    assert streamed["idle_timeout_enforcement"] == "stream_gap"
    assert "gap is enforced" in streamed["note"]
    assert "is not enforced" not in streamed["note"]


def test_a_streamed_run_passes_the_enforced_idle_gap(monkeypatch, tmp_path):
    import automated_grounded_theory.exp_axial_w1 as exp
    from tests.test_exp_axial_w1 import _corpus, _history

    monkeypatch.setattr(exp, "fingerprint_differences", lambda frozen, current: [])
    source, _quotes = _corpus()
    history = tmp_path / "examined-history.json"
    _history(history, [], [])
    captured = {}

    def _stop(source_arg, model, *args, **kwargs):
        del source_arg, model, args
        captured.update(kwargs)
        raise exp.AxialError("stopped before the model call")

    monkeypatch.setattr(exp, "axial_code", _stop)
    model = ChatXAI(model="grok-4.20-0309-non-reasoning", api_key="dummy", timeout=11, max_retries=0)
    with pytest.raises(exp.AxialError, match="stopped before the model call"):
        exp.exp_axial_w1(
            source,
            model,
            history_path=history,
            frozen_fingerprints={},
            commit="offline-fixture",
            stream=True,
            request_timeout=300,
            stream_total_timeout_seconds=900,
        )
    assert captured["axial_request_timeout"] == 900
    assert captured["idle_timeout"] == 300
    assert captured["idle_timeout_enforced"] is True
    captured.clear()
    plain = ChatXAI(model="grok-4.20-0309-non-reasoning", api_key="dummy", timeout=11, max_retries=0)
    with pytest.raises(exp.AxialError, match="stopped before the model call"):
        exp.exp_axial_w1(
            source,
            plain,
            history_path=history,
            frozen_fingerprints={},
            commit="offline-fixture",
            stream=False,
        )
    assert captured["axial_request_timeout"] == 300
    assert "idle_timeout_enforced" not in captured


def test_stream_timeout_history_names_the_limit_and_the_clocks():
    import automated_grounded_theory.exp_axial_w1 as exp

    class _Model:
        def _get_request_payload(self, messages, **extra):
            del messages, extra
            return {"model": "offline", "messages": []}

    from automated_grounded_theory.backends import note_experiment_stream

    model = _Model()
    note_experiment_stream(model, True, idle_timeout=0.25, total_timeout=2)

    class _Chunk:
        def __init__(self, text):
            self.choices = [type("Choice", (), {"delta": type("Delta", (), {"content": text})(), "finish_reason": None})()]
            self.usage = None

    class _ReadTimeout(Exception):
        pass

    class _Iterator:
        def __init__(self, fail):
            self.fail = fail
            self.sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.sent:
                self.sent = True
                return _Chunk("hi")
            raise self.fail

        async def close(self):
            return None

    class _Completions:
        def __init__(self, fail):
            self.fail = fail

        async def create(self, **kwargs):
            assert kwargs.get("timeout") == 0.25
            return _Iterator(self.fail)

    class _Client:
        def __init__(self, fail):
            self.chat = type("Chat", (), {"completions": _Completions(fail)})()

    model.root_async_client = _Client(_ReadTimeout("read timed out"))
    with pytest.raises(_ReadTimeout) as caught:
        asyncio.run(exp._assemble_streamed_message(model, [], schema=None, method="json_mode", strict=None))
    detail = caught.value._agt_timeout_detail
    assert detail["limit"] == "httpx_read"
    assert detail["elapsed_seconds"] >= 0
    assert detail["seconds_since_last_chunk"] is not None
    assert detail["seconds_since_last_chunk"] >= 0

    ceiling = TimeoutError("timed out after 2s")
    found = exp.timeout_diagnostic(model, ceiling)
    assert found["limit"] == "stream_ceiling"
    assert found["seconds_since_last_chunk"] is not None

    class _Plain:
        pass

    assert exp.timeout_diagnostic(_Plain(), TimeoutError("timed out")) is None
    metadata = {"procedure": {"exp_axial_w1": {"enabled": True}}}
    exp.record_provider_failure(metadata, "", "provider_error_timeout", stage="axial_proposal")
    assert set(metadata["provider_error_history"][0]) == {"reason", "stage"}
    exp.record_provider_failure(
        metadata,
        "",
        "provider_error_timeout",
        stage="axial_proposal",
        detail=found,
    )
    recorded = metadata["provider_error_history"][-1]
    assert recorded["limit"] == "stream_ceiling"
    assert "elapsed_seconds" in recorded
    assert "seconds_since_last_chunk" in recorded
