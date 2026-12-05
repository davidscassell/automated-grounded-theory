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
            if mode == "bad_json" and not repair:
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

    apply_experiment_stream(model, stream)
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
    started = time.perf_counter()
    hits, _model, metadata, result = _run(kind, "valid", timeout=0.35, runtime_timeout=5, gap=0.2)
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
    assert streamed_config["settings"]["stream"] is True
    assert streamed_config["settings"]["stream_options"] == {"include_usage": True}
    assert "stream" not in plain_config
    assert "stream" not in plain_config["settings"]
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
