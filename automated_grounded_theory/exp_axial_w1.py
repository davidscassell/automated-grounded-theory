"""Opt-in experiment ``exp-axial-w1``: a wider axial round of unexamined pairs.

The default axial planner is unchanged. This module runs only when the caller
asks for the experiment. Focused rereading is not part of it. The inputs it
reads are the caller's frozen corpus and a local examined-pair file. That file
is never written by this package and must not be committed.

``pair_list_path`` is opt-in. When it is omitted, the executed round stays the
seeded ``select_unexamined_draw``. When it is set, that path is a local JSON
file of the active draw counts (8 ``same_respondent`` and 4
``lexical_cross_case`` under the frozen prices). The seeded draw is not used.

No path here calls a paid or live model. The caller supplies the model. Tests
use a fake.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from automated_grounded_theory.axial import (
    AxialError,
    _KIND_PROMPTS,
    axial_code,
)
from automated_grounded_theory.backends import (
    _declared_setting,
    chat_model_settings,
    describe_model,
    experiment_stream_idle_timeout,
    experiment_stream_total_timeout,
    experiment_streaming,
)
from automated_grounded_theory.batching import estimate_tokens
from automated_grounded_theory.evaluation_plan import INPUT_USD_PER_MILLION, OUTPUT_USD_PER_MILLION
from automated_grounded_theory.decision_review import CITATION_GROUNDING_RULE
from automated_grounded_theory.records import POLICY_VERSION

logger = logging.getLogger(__name__)
from automated_grounded_theory.relationship_tiers import PATTERN_MIN_CASES, classify_pair_evidence

EXPERIMENT_ID = "exp-axial-w1"
DRAW_SAME_RESPONDENT = 16
DRAW_LEXICAL = 8
DEFAULT_SEED = 4401
EXPERIMENT_TEMPERATURE = 0.0
CODING_CALLS = 36
CODING_TOKENS = 216_000
REQUEST_INPUT_CAP = 6000
SHARED_RETRY_CALLS = 6
SATURATION_REVIEW_CALLS = 1
HARD_CAP_USD = 0.60
KILL_GUARD_USD = 0.55
REDUCE_STEP = 4
CLASS_SAME = "same_respondent"
CLASS_LEXICAL = "lexical_cross_case"
DRAW_MODE_SEEDED = "direct_seeded_draw"
DRAW_MODE_EXPLICIT = "explicit_pair_list"
_EXPLICIT_ENTRY_KEYS = frozenset({"from_id", "to_id", "evidence_class", "band"})
# Quotes and rationales in review payloads are already cut at 800 characters.
FIELD_CHAR_CAP = 800
LEXICAL_ELIGIBILITY_RULE = "lexical_cross_case_v1"
LEXICAL_ELIGIBILITY_STATEMENT = (
    "A lexical pair is eligible for this draw when it is absent from the examined-pair "
    "history and classify_pair_evidence places it in lexical_cross_case. That class requires "
    "a passage whose respondent is not an endpoint case and whose text contains at least two "
    "distinctive stems of each endpoint. pattern_min_cases does not admit or exclude the class. "
    "It still governs whether a finished relationship is downstream-eligible."
)
EXPERIMENT_MODEL_NAME = "grok-4.20-0309-non-reasoning"
# Frozen client timeout. The package default for other graphs stays 120.
EXPERIMENT_REQUEST_TIMEOUT = 300.0
# Elapsed ceiling for one streamed call when the caller does not pass one.
# It is used only when it is greater than the idle gap. A client timeout of
# 900 or more has to pass a greater ceiling; the run refuses to start otherwise.
EXPERIMENT_STREAM_TOTAL_TIMEOUT = 900.0
# Streamed Colab freeze. The alias is the name the OpenAI-compatible client
# sends. The weights file and llama.cpp build are recorded beside that alias
# and checked at runtime. They are not folded into ``model_config``, so an
# older Colab freeze that hashed only the client settings still matches.
COLAB_MODEL_ALIAS = "coding-model"
COLAB_MODEL_WEIGHTS = "Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf"
COLAB_RUNTIME = "llama.cpp"
COLAB_RUNTIME_VERSION = "b12189"
COLAB_IDLE_TIMEOUT = 900.0
COLAB_STREAM_TOTAL_TIMEOUT = 1800.0
COLAB_MAX_TOKENS = 2048
COLAB_PRICE_MODE = "notional"
COLAB_REAL_SPEND_USD = 0.0
COLAB_SERVER_LABEL = "llama.cpp (OpenAI-compatible, via ngrok)"
COLAB_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
COLAB_MODEL_IDENTITY = {
    "weights": COLAB_MODEL_WEIGHTS,
    "runtime": COLAB_RUNTIME,
    "runtime_version": COLAB_RUNTIME_VERSION,
    "alias": COLAB_MODEL_ALIAS,
}
RUNTIME_PROFILE_COLAB = "colab"
CANDIDATE_MANIFEST_VERSION_LEGACY = 1
CANDIDATE_MANIFEST_VERSION_COMPLETE = 2
FREEZE_KIND_COMPLETE = "complete"
FREEZE_KIND_LEGACY = "legacy"
DEFAULT_REQUEST_TIMEOUT = EXPERIMENT_REQUEST_TIMEOUT
FROZEN_TOKEN_PRICES = {
    "input_usd_per_million": INPUT_USD_PER_MILLION,
    "output_usd_per_million": OUTPUT_USD_PER_MILLION,
    "model": EXPERIMENT_MODEL_NAME,
    "source": "evaluation_plan.LIVE_PLAN prices",
}


def _canonical(payload: Any) -> str:
    """Same JSON encoding as a core match fingerprint."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _sha(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _pair_key(row: Mapping[str, Any] | Sequence[str]) -> tuple[str, str]:
    if isinstance(row, Mapping):
        left = str(row.get("from_id") or "")
        right = str(row.get("to_id") or "")
    else:
        left, right = str(row[0]), str(row[1])
    return tuple(sorted((left, right)))


def _package_repo() -> Path:
    """The repository that contains this package, not the process working directory."""
    return Path(__file__).resolve().parents[1]


def _all_prompts() -> dict[str, str]:
    from automated_grounded_theory.axial import _AXIAL_REVIEW_SYSTEM, _RELATION_REVIEW_INSTRUCTION
    from automated_grounded_theory.decision_review import SYSTEM as DECISION_SYSTEM

    prompts = {str(name): str(text) for name, text in _KIND_PROMPTS.items()}
    prompts["axial_review_system"] = _AXIAL_REVIEW_SYSTEM
    prompts["relation_review_instruction"] = _RELATION_REVIEW_INSTRUCTION
    prompts["decision_review_system"] = DECISION_SYSTEM
    return prompts


def policy_fingerprint(model: Any = None) -> str:
    """Eligibility, model, and prompts. A change here rejects reuse."""
    return _sha({
        "experiment": EXPERIMENT_ID,
        "policy_version": POLICY_VERSION,
        "pattern_min_cases": PATTERN_MIN_CASES,
        "one_document_one_respondent": False,
        "same_respondent_rule": "single_document_cooccurrence_1",
        "lexical_rule": LEXICAL_ELIGIBILITY_RULE,
        "evidence_order": ["same_passage", "same_respondent", "lexical_cross_case"],
        "model": describe_model(model) if model is not None else "",
        "prompts": _all_prompts(),
    })


def proposal_request_fingerprint(
    from_id: str,
    to_id: str,
    *,
    evidence: Sequence[Any] | None = None,
    model: Any = None,
    passage_ids: Sequence[str] | None = None,
) -> str:
    """Pair, evidence payload, model, and passage set.

    The evidence rows are the passages that would be sent. A different passage
    set or a different model is a different request.
    """
    left, right = _pair_key({"from_id": from_id, "to_id": to_id})
    rows = []
    for item in evidence or []:
        if isinstance(item, Mapping):
            rows.append({
                "passage_id": item.get("passage_id"),
                "doc_id": item.get("doc_id"),
                "text": item.get("text"),
            })
    rows.sort(key=lambda row: str(row.get("passage_id") or ""))
    ids = sorted({str(item) for item in (passage_ids or []) if str(item)} | {str(row.get("passage_id") or "") for row in rows if row.get("passage_id")})
    return _sha({
        "experiment": EXPERIMENT_ID,
        "from_id": left,
        "to_id": right,
        "evidence": rows,
        "model": describe_model(model) if model is not None else "",
        "passage_ids": ids,
    })


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(_package_repo()), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _as_book(codebook: Any) -> dict[str, dict]:
    from automated_grounded_theory.axial import _book

    return _book(codebook)


def _consider_sdk_client(obj: Any, found: list[Any], seen: set[int], depth: int = 0) -> None:
    if obj is None or depth > 5 or id(obj) in seen:
        return
    seen.add(id(obj))
    if hasattr(obj, "max_retries") and (hasattr(obj, "base_url") or hasattr(obj, "_base_url")):
        found.append(obj)
    inner = getattr(obj, "_client", None)
    if inner is not None and inner is not obj:
        _consider_sdk_client(inner, found, seen, depth + 1)


def sdk_transport_clients(model: Any) -> list[Any]:
    """OpenAI/xAI SDK clients that actually send HTTP. Not the LangChain wrapper."""
    found: list[Any] = []
    seen: set[int] = set()
    for name in ("root_client", "root_async_client", "client", "async_client"):
        _consider_sdk_client(getattr(model, name, None), found, seen)
    return found


def transport_sdk_retries(model: Any) -> int | None:
    """Retry count on the transport client. None when this model has no SDK client."""
    clients = sdk_transport_clients(model)
    if not clients:
        return None
    values = []
    for client in clients:
        try:
            values.append(int(client.max_retries))
        except (TypeError, ValueError):
            return None
    return max(values) if values else None


def transport_timeout(model: Any) -> float | None:
    """Timeout on the transport client, in seconds."""
    for client in sdk_transport_clients(model):
        value = getattr(client, "timeout", None)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return float(value)
        read = getattr(value, "read", None)
        if isinstance(read, (int, float)) and not isinstance(read, bool):
            return float(read)
    return None


def force_sdk_max_retries(model: Any, *, timeout: float | None = None) -> int:
    """Make the HTTP client send exactly one attempt, and set its timeout.

    The LangChain wrapper's ``max_retries`` is not the client that retries.
    The OpenAI/xAI SDK client inside ChatXAI is. The value returned here is
    read back from that transport client when one exists.
    """
    if model is None or isinstance(model, str):
        raise AxialError(
            "exp-axial-w1 refused to start. The chat model must expose max_retries so it can be set to 0."
        )
    try:
        setattr(model, "max_retries", 0)
    except Exception:
        try:
            object.__setattr__(model, "max_retries", 0)
        except Exception as exc:
            raise AxialError(
                "exp-axial-w1 refused to start. The chat model's max_retries could not be set to 0."
            ) from exc
    if timeout is not None:
        for name in ("request_timeout", "timeout"):
            fields = getattr(type(model), "model_fields", {})
            if name in fields or hasattr(model, name):
                try:
                    setattr(model, name, float(timeout))
                except Exception:
                    pass
    for client in sdk_transport_clients(model):
        try:
            client.max_retries = 0
        except Exception as exc:
            raise AxialError(
                "exp-axial-w1 refused to start. The SDK transport client's max_retries could not be set to 0."
            ) from exc
        if timeout is not None:
            try:
                client.timeout = float(timeout)
            except Exception as exc:
                raise AxialError(
                    "exp-axial-w1 refused to start. The SDK transport client's timeout could not be set."
                ) from exc
    recorded = transport_sdk_retries(model)
    if recorded is None:
        current = getattr(model, "max_retries", None)
        if current != 0:
            raise AxialError(
                f"exp-axial-w1 refused to start. SDK max_retries is {current!r}, not 0."
            )
        return 0
    if recorded != 0:
        raise AxialError(
            f"exp-axial-w1 refused to start. The transport client max_retries is {recorded}, not 0."
        )
    return recorded


def configured_timeout(model: Any, requested: float | None) -> float | None:
    """Timeout recorded from the transport client, otherwise the requested value."""
    found = transport_timeout(model) if model is not None and not isinstance(model, str) else None
    if found is not None:
        return found
    if model is not None and not isinstance(model, str):
        for name in ("timeout", "request_timeout"):
            value = getattr(model, name, None)
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                return float(value)
    if requested is None:
        return None
    return float(requested)


def resolved_stream_ceiling(idle: float, stream_total_timeout_seconds: float | None) -> float:
    """Elapsed ceiling for one streamed call. It is always above the idle gap.

    An omitted ceiling is ``EXPERIMENT_STREAM_TOTAL_TIMEOUT``, read here. When
    that is not greater than ``idle``, including a client timeout of 900 or
    more, the run refuses to start. An explicit ceiling has the same rule.
    The fingerprint then records this resolved value.
    """
    if stream_total_timeout_seconds is None:
        total = float(EXPERIMENT_STREAM_TOTAL_TIMEOUT)
    else:
        total = float(stream_total_timeout_seconds)
    if idle > 0 and total <= idle:
        raise AxialError(
            "stream_total_timeout_seconds must be greater than the client timeout. "
            f"The omitted ceiling is {float(EXPERIMENT_STREAM_TOTAL_TIMEOUT):g} seconds. "
            "The client timeout is the idle gap between chunks, including the wait "
            "for response headers. Pass a ceiling greater than that gap."
        )
    return total


def build_experiment_model(
    name: str = EXPERIMENT_MODEL_NAME,
    *,
    timeout: float = EXPERIMENT_REQUEST_TIMEOUT,
    api_key: str = "offline-no-call",
    stream: bool = False,
    stream_total_timeout_seconds: float | None = None,
    client: str = "xai",
    base_url: str | None = None,
    identity: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    colab_overlay: Mapping[str, Any] | None = None,
) -> Any:
    """A chat client configured offline. This does not call a provider.

    ``client`` is ``xai`` (the default ChatXAI client) or ``openai`` (an
    OpenAI-compatible client, including a local llama.cpp server). ``stream``
    defaults to false. The default client and its fingerprint stay the
    non-streaming client. ``timeout`` is the client timeout. On a streamed
    client it is the idle gap. An omitted ``stream_total_timeout_seconds`` is
    900 seconds, and that ceiling must be greater than the idle gap.
    ``identity`` is a caller-declared identity. It is not a probe of the
    server's weights, and it is not part of ``model_config``.
    ``colab_overlay`` adds the launcher fields the streamed Colab freeze hashes.
    """
    kind = str(client or "xai").strip().lower()
    kwargs: dict[str, Any] = {
        "model": name,
        "api_key": api_key,
        "max_retries": 2,
        "timeout": float(timeout),
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)
    if base_url:
        kwargs["base_url"] = str(base_url)
    if kind == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise AxialError(
                "exp-axial-w1 needs langchain-openai to build an OpenAI-compatible client."
            ) from exc
        model = ChatOpenAI(**kwargs)
    elif kind == "xai":
        from langchain_xai import ChatXAI

        model = ChatXAI(**kwargs)
    else:
        raise AxialError(f"Unknown experiment client {client!r}. Use 'xai' or 'openai'.")
    force_sdk_max_retries(model, timeout=float(timeout))
    apply_experiment_sampling(model, seed=DEFAULT_SEED)
    if stream:
        total = resolved_stream_ceiling(float(timeout), stream_total_timeout_seconds)
        apply_experiment_stream(model, True, idle_timeout=float(timeout), total_timeout=total)
    else:
        apply_experiment_stream(model, False)
    if identity:
        note_experiment_model_identity(model, identity)
    if colab_overlay:
        note_colab_runtime_overlay(model, colab_overlay)
    return model


def note_experiment_model_identity(model: Any, identity: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Attach the weights, runtime, and alias a freeze can pin.

    The chat client's model name is often only the alias. The GGUF file and
    the llama.cpp build are not otherwise visible to the fingerprint.
    """
    recorded = normalize_model_identity(identity)
    if model is None or isinstance(model, str):
        return recorded
    if recorded is None:
        try:
            object.__delattr__(model, "_agt_model_identity")
        except Exception:
            pass
        return None
    object.__setattr__(model, "_agt_model_identity", dict(recorded))
    return recorded


def experiment_model_identity(model: Any) -> dict[str, str] | None:
    """Identity attached by :func:`note_experiment_model_identity`, if any."""
    if model is None or isinstance(model, str):
        return None
    from automated_grounded_theory.backends import _model_attr

    return normalize_model_identity(_model_attr(model, "_agt_model_identity", None))


def normalize_model_identity(identity: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Canonical declared identity, or None when nothing was recorded.

    This is the identity the caller declared. It is not a check of the
    weights the server actually loaded.
    """
    if not isinstance(identity, Mapping):
        return None
    recorded = {
        "weights": str(identity.get("weights") or identity.get("model_file") or "").strip(),
        "runtime": str(identity.get("runtime") or "").strip(),
        "runtime_version": str(identity.get("runtime_version") or "").strip(),
        "alias": str(identity.get("alias") or identity.get("model_alias") or "").strip(),
    }
    if not any(recorded.values()):
        return None
    return recorded


def normalize_endpoint_base_url(url: str) -> str:
    """``scheme://host/path`` with userinfo, query, and fragment removed."""
    from urllib.parse import urlsplit, urlunsplit

    text = str(url or "").strip()
    if not text:
        raise AxialError("Colab endpoint base_url is required.")
    parts = urlsplit(text)
    if not parts.scheme or not parts.netloc:
        raise AxialError("Colab endpoint base_url must be scheme://host/path.")
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    path = parts.path or ""
    return urlunsplit((parts.scheme, host, path, "", ""))


def normalize_colab_runtime_overlay(overlay: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Canonical Colab overlay hashed into ``model_config``, or None."""
    if not isinstance(overlay, Mapping):
        return None
    endpoint_in = overlay.get("endpoint") if isinstance(overlay.get("endpoint"), Mapping) else overlay
    base_url = endpoint_in.get("base_url") if isinstance(endpoint_in, Mapping) else None
    if not base_url:
        raise AxialError("Colab runtime overlay needs endpoint.base_url.")
    headers = endpoint_in.get("extra_header_names") if isinstance(endpoint_in, Mapping) else None
    if headers is None:
        headers = overlay.get("extra_header_names") or []
    names = [str(item) for item in headers]
    extra_body = endpoint_in.get("extra_body") if isinstance(endpoint_in, Mapping) else None
    if extra_body is None:
        extra_body = overlay.get("extra_body")
    if extra_body is None:
        extra_body = dict(COLAB_EXTRA_BODY)
    if not isinstance(extra_body, Mapping):
        raise AxialError("Colab endpoint extra_body must be an object.")
    server = ""
    if isinstance(endpoint_in, Mapping):
        server = str(endpoint_in.get("server") or overlay.get("server") or COLAB_SERVER_LABEL)
    price_mode = str(overlay.get("price_mode") or COLAB_PRICE_MODE)
    if price_mode not in {"notional", "zero"}:
        raise AxialError("Colab price_mode must be 'notional' or 'zero'.")
    spend = overlay.get("real_spend_usd")
    if spend is None:
        spend = COLAB_REAL_SPEND_USD
    return {
        "endpoint": {
            "base_url": normalize_endpoint_base_url(str(base_url)),
            "extra_header_names": names,
            "extra_body": dict(extra_body),
            "server": server or COLAB_SERVER_LABEL,
        },
        "price_mode": price_mode,
        "real_spend_usd": float(spend),
    }


def note_colab_runtime_overlay(model: Any, overlay: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Attach the Colab launcher fields that ``experiment_model_config`` hashes."""
    recorded = normalize_colab_runtime_overlay(overlay) if overlay is not None else None
    if model is None or isinstance(model, str):
        return recorded
    if recorded is None:
        try:
            object.__delattr__(model, "_agt_colab_runtime_overlay")
        except Exception:
            pass
        return None
    object.__setattr__(model, "_agt_colab_runtime_overlay", dict(recorded))
    return recorded


def colab_runtime_overlay(model: Any) -> dict[str, Any] | None:
    """Overlay attached by :func:`note_colab_runtime_overlay`, if any."""
    if model is None or isinstance(model, str):
        return None
    from automated_grounded_theory.backends import _model_attr

    raw = _model_attr(model, "_agt_colab_runtime_overlay", None)
    return normalize_colab_runtime_overlay(raw) if isinstance(raw, Mapping) else None


def colab_experiment_model_config(
    model: Any,
    *,
    timeout: float | None,
    seed: int = DEFAULT_SEED,
    overlay: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``experiment_model_config`` plus the Colab launcher overlay.

    The launcher wraps the base object with ``endpoint``, ``price_mode``, and
    ``real_spend_usd``. This function is that wrap. The endpoint comes from
    the caller. This package does not hard-code a host.
    """
    if overlay is not None:
        note_colab_runtime_overlay(model, overlay)
    return experiment_model_config(model, timeout=timeout, seed=seed)


class _StreamingStructuredRunnable:
    """Stream one completion, then return the same shape structured output uses.

    The HTTP call is ``stream=true`` with ``stream_options.include_usage``.
    Chunks are assembled into one message. Parsing, repair, and the ledger
    stay on the existing path. The client timeout is the idle gap between
    chunks. The elapsed cap is ``stream_total_timeout_seconds``, enforced by
    the caller's wall deadline, not by this idle gap.
    """

    def __init__(self, model: Any, schema: Any, include_raw: bool, method: str, strict: Any) -> None:
        self.model = model
        self.schema = schema
        self.include_raw = include_raw
        self.method = method
        self.strict = strict

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        del config, kwargs
        message = await _assemble_streamed_message(
            self.model,
            messages,
            schema=self.schema,
            method=self.method,
            strict=self.strict,
        )
        parsed, error = _parse_assembled(message, self.schema)
        if error is not None:
            # Raising keeps the limiter from caching a parse failure as a hit.
            # The existing schema-output path then settles this response and repairs it.
            raise _stream_parse_error(message, error)
        if self.include_raw:
            return {"raw": message, "parsed": parsed, "parsing_error": None}
        return parsed

    def invoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        del config, kwargs
        raise AxialError("exp-axial-w1 streaming is async. The call was not sent.")


def _stream_parse_error(message: Any, error: BaseException) -> json.JSONDecodeError:
    """A finished stream whose text is not the schema. Usage stays on the error."""
    text = str(getattr(message, "content", "") or "")
    usage = getattr(message, "usage_metadata", None) or {}
    exc = json.JSONDecodeError(str(error), text, 0)
    prompt = int(usage.get("input_tokens") or 0)
    completion = int(usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or 0) or prompt + completion

    class _Usage:
        prompt_tokens = prompt
        completion_tokens = completion
        total_tokens = total

    class _Choice:
        class message:  # noqa: N801
            content = text

    class _Completion:
        usage = _Usage()
        choices = [_Choice()]

    exc.completion = _Completion()
    exc._agt_keep_completion_usage = True
    return exc


def _parse_assembled(message: Any, schema: Any) -> tuple[Any, BaseException | None]:
    from automated_grounded_theory.async_support import _model_from_text, _raw_text

    try:
        return _model_from_text(_raw_text(message), schema), None
    except ValueError as exc:
        return None, exc


def _response_format_for(schema: Any, method: str, strict: Any) -> dict[str, Any] | None:
    """The response format the non-streaming client sends for this schema.

    ``chat.completions.create(stream=True)`` cannot take a Pydantic class.
    ``type_to_response_format_param`` is the converter that client uses, so
    the streamed schema text is the same text.
    """
    if method == "json_mode":
        return {"type": "json_object"}
    if method != "json_schema" or schema is None:
        return None
    from openai.lib._parsing._completions import type_to_response_format_param

    del strict
    return dict(type_to_response_format_param(schema))


def _async_completions(model: Any) -> Any:
    client = getattr(model, "root_async_client", None)
    if client is None:
        client = getattr(model, "async_client", None)
    if client is None:
        raise AxialError("exp-axial-w1 streaming needs the model's async client.")
    return client.chat.completions


def _chunk_text(chunk: Any) -> str:
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    content = getattr(delta, "content", None)
    if isinstance(content, str):
        return content
    return ""


def _chunk_finished(chunk: Any) -> bool:
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return False
    return bool(getattr(choices[0], "finish_reason", None))


def _usage_from_chunk(chunk: Any) -> dict[str, int] | None:
    usage = getattr(chunk, "usage", None)
    if usage is None:
        return None
    if isinstance(usage, Mapping):
        data = usage
    else:
        data = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
    if data.get("prompt_tokens") is None and data.get("completion_tokens") is None and data.get("total_tokens") is None:
        return None
    prompt = int(data.get("prompt_tokens") or 0)
    completion = int(data.get("completion_tokens") or 0)
    total = int(data.get("total_tokens") or 0) or prompt + completion
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": total,
        "cached_tokens": 0,
    }


async def _assemble_streamed_message(
    model: Any,
    messages: Any,
    *,
    schema: Any,
    method: str,
    strict: Any,
) -> Any:
    """Read SSE until the choice finishes. A dropped stream is a transport error."""
    import asyncio

    from langchain_core.messages import AIMessage

    response_format = _response_format_for(schema, method, strict)
    extra: dict[str, Any] = {"stream": True, "stream_options": {"include_usage": True}}
    if response_format is not None:
        extra["response_format"] = response_format
    payload = model._get_request_payload(messages, **extra)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    # The SDK timeout is the idle gap: a silence before the response headers,
    # or between chunks, fails at this value. It is not the elapsed ceiling.
    # The wall deadline remains the total, and the socket backstop stays
    # slightly past that ceiling for a call the deadline has already abandoned.
    idle = experiment_stream_idle_timeout(model)
    if idle is None:
        found = configured_timeout(model, None)
        idle = float(found) if isinstance(found, (int, float)) and not isinstance(found, bool) and float(found) > 0 else None
    started = time.perf_counter()
    last_chunk: float | None = None

    def _clock(phase: str) -> None:
        object.__setattr__(
            model,
            "_agt_stream_clock",
            {"started": started, "last_chunk": last_chunk, "phase": phase},
        )

    def _stamp(exc: BaseException, limit: str) -> BaseException:
        now = time.perf_counter()
        _clock(limit)
        try:
            exc._agt_timeout_detail = {
                "limit": limit,
                "elapsed_seconds": round(now - started, 6),
                "seconds_since_last_chunk": None if last_chunk is None else round(now - last_chunk, 6),
            }
        except Exception:
            pass
        return exc

    _clock("response_headers")
    create_kwargs = dict(payload)
    if idle is not None and idle > 0:
        create_kwargs["timeout"] = idle
    stream = None
    from automated_grounded_theory.async_support import is_timeout

    try:
        stream = await _async_completions(model).create(**create_kwargs)
    except Exception as exc:
        if is_timeout(exc):
            _stamp(exc, "response_headers")
        if provider_failure_reason(exc) is None and not isinstance(exc, (TimeoutError, ConnectionError)):
            raise ConnectionError("The stream did not open.") from exc
        raise
    parts: list[str] = []
    usage: dict[str, int] | None = None
    finished = False
    iterator = stream.__aiter__()
    try:
        while True:
            try:
                if idle is None:
                    chunk = await iterator.__anext__()
                else:
                    chunk = await asyncio.wait_for(iterator.__anext__(), idle)
            except StopAsyncIteration:
                break
            except TimeoutError as exc:
                raised = TimeoutError("The stream went idle before the choice finished.")
                _stamp(raised, "idle_gap")
                raise raised from exc
            except Exception as exc:
                if is_timeout(exc):
                    _stamp(exc, "httpx_read")
                elif provider_failure_reason(exc) is None and not isinstance(exc, (TimeoutError, ConnectionError)):
                    raise ConnectionError("The stream disconnected.") from exc
                raise
            last_chunk = time.perf_counter()
            _clock("receiving")
            piece = _chunk_text(chunk)
            if piece:
                parts.append(piece)
            found = _usage_from_chunk(chunk)
            if found is not None:
                usage = found
            if _chunk_finished(chunk):
                finished = True
    finally:
        closer = getattr(stream, "close", None) if stream is not None else None
        if closer is not None:
            result = closer()
            if hasattr(result, "__await__"):
                await result
    if not finished:
        raise ConnectionError("The stream ended before the choice finished.")
    if usage is None:
        return AIMessage(content="".join(parts))
    return AIMessage(content="".join(parts), usage_metadata=usage)


def apply_experiment_stream(
    model: Any,
    enabled: bool = False,
    *,
    idle_timeout: float | None = None,
    total_timeout: float | None = None,
) -> None:
    """Turn streaming on or off. Off leaves the model's call path unchanged.

    On replaces ``with_structured_output`` with a runner that streams, assembles
    one message, and returns it for the existing parser. ``idle_timeout`` is
    the gap between chunks. ``total_timeout`` is the elapsed ceiling the wall
    deadline must use. ``max_retries`` is not changed here.
    """
    from automated_grounded_theory.backends import note_experiment_stream

    if model is None or isinstance(model, str):
        return
    note_experiment_stream(
        model,
        bool(enabled),
        idle_timeout=idle_timeout,
        total_timeout=total_timeout,
    )
    original = getattr(model, "_agt_structured_output", None)
    if not enabled:
        if original is not None:
            object.__setattr__(model, "with_structured_output", original)
        return
    if original is None:
        original = model.with_structured_output
        object.__setattr__(model, "_agt_structured_output", original)

    def with_structured_output(*args: Any, **kwargs: Any) -> Any:
        schema = args[0] if args else kwargs.get("schema")
        return _StreamingStructuredRunnable(
            model,
            schema,
            bool(kwargs.get("include_raw")),
            str(kwargs.get("method") or "json_schema"),
            kwargs.get("strict"),
        )

    object.__setattr__(model, "with_structured_output", with_structured_output)


def apply_experiment_sampling(model: Any, *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Set the temperature and seed the experiment sends, before the fingerprint.

    The run sets temperature 0 and the draw seed on the model. Hashing the
    model before that records neither, so a second call with the same object
    no longer matches the fingerprint from the first call. A caller temperature
    other than 0 is replaced and returned as ``temperature_override``.
    """
    override = None
    if model is not None and not isinstance(model, str):
        from automated_grounded_theory.backends import _MISSING, _declared_setting

        previous = _declared_setting(model, "temperature")
        if previous is not _MISSING and previous is not None and not isinstance(previous, bool):
            try:
                if float(previous) != float(EXPERIMENT_TEMPERATURE):
                    override = {"from": previous, "to": EXPERIMENT_TEMPERATURE}
                    logger.warning(
                        "exp-axial-w1 set temperature to %s. The caller had set %s.",
                        EXPERIMENT_TEMPERATURE,
                        previous,
                    )
            except (TypeError, ValueError):
                override = {"from": previous, "to": EXPERIMENT_TEMPERATURE}
        for name, value in (("temperature", EXPERIMENT_TEMPERATURE), ("seed", int(seed))):
            try:
                setattr(model, name, value)
            except Exception:
                try:
                    object.__setattr__(model, name, value)
                except Exception:
                    pass
    return {"temperature": EXPERIMENT_TEMPERATURE, "seed": int(seed), "temperature_override": override}


def experiment_model_config(model: Any, *, timeout: float | None, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Model, settings, SDK retries, and timeout. The manifest uses this too."""
    if model is None:
        described = EXPERIMENT_MODEL_NAME
        settings: dict[str, Any] = {"model": EXPERIMENT_MODEL_NAME}
        retries = 0
    elif isinstance(model, str):
        described = describe_model(model)
        settings = chat_model_settings(model)
        retries = 0
    else:
        described = describe_model(model)
        settings = chat_model_settings(model)
        recorded = transport_sdk_retries(model)
        current = recorded if recorded is not None else getattr(model, "max_retries", 0)
        try:
            retries = int(current)
        except (TypeError, ValueError):
            retries = current
    config = {
        "model": described,
        "settings": settings,
        "sdk_max_retries": retries,
        "timeout": timeout,
        "temperature": EXPERIMENT_TEMPERATURE,
        "seed": int(seed),
        "prices": {
            "input_usd_per_million": FROZEN_TOKEN_PRICES["input_usd_per_million"],
            "output_usd_per_million": FROZEN_TOKEN_PRICES["output_usd_per_million"],
        },
    }
    if experiment_streaming(model):
        config["stream"] = True
        config["stream_options"] = {"include_usage": True}
        # Record only a ceiling this model already resolved. Filling 900 in
        # here would let a model fingerprinted without a ceiling match a run
        # that applied the default.
        total = experiment_stream_total_timeout(model)
        if total is not None:
            config["stream_total_timeout_seconds"] = total
    overlay = colab_runtime_overlay(model)
    if overlay is not None:
        config["endpoint"] = dict(overlay["endpoint"])
        config["price_mode"] = overlay["price_mode"]
        config["real_spend_usd"] = overlay["real_spend_usd"]
    return config


def startup_fingerprint(
    source: Mapping[str, Any],
    model: Any,
    *,
    commit: str | None = None,
    timeout: float | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Commit, export manifest, model config, prompts, and eligibility rules.

    The export manifest is the axial evidence hash, which already accepts a
    list codebook. Prompts include the review prompts. The commit is read
    from this package's repository.
    """
    from automated_grounded_theory.axial import _evidence_source_hash

    apply_experiment_sampling(model, seed=int(seed))
    book = _as_book(source.get("codebook"))
    normalized = dict(source)
    normalized["codebook"] = book
    raised = [str(item) for item in (source.get("raised_code_ids") or (source.get("metadata") or {}).get("raised_code_ids") or [])]
    manifest = _sha({
        "evidence": _evidence_source_hash(normalized),
        "raised_code_ids": sorted(raised),
        "code_ids": sorted(book),
    })
    eligibility = _sha({
        "pattern_min_cases": PATTERN_MIN_CASES,
        "one_document_one_respondent": False,
        "policy_version": POLICY_VERSION,
        "experiment": EXPERIMENT_ID,
        "lexical_rule": LEXICAL_ELIGIBILITY_RULE,
        "citation_grounding_rule": CITATION_GROUNDING_RULE,
    })
    return {
        "commit": _git_commit() if commit is None else str(commit),
        "export_manifest": manifest,
        "model_config": _sha(experiment_model_config(model, timeout=timeout, seed=int(seed))),
        "prompts": _sha(_all_prompts()),
        "eligibility_rules": eligibility,
    }


_REQUIRED_FINGERPRINTS = ("commit", "export_manifest", "model_config", "prompts", "eligibility_rules")
_OPTIONAL_FINGERPRINTS = ("draw_mode", "pair_list_sha256", "examined_history_sha256")
COMPLETE_FINGERPRINTS = _REQUIRED_FINGERPRINTS + _OPTIONAL_FINGERPRINTS
_FREEZE_SETTING_KEYS = (
    "stream",
    "timeout",
    "stream_total_timeout_seconds",
    "seed",
    "model",
    "model_name",
    "client",
    "runtime_profile",
    "max_tokens",
    "price_mode",
)


def _fingerprint_pin(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def fingerprint_differences(frozen: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """Fingerprint names that disagree.

    The five startup fingerprints are always compared. ``draw_mode``,
    ``pair_list_sha256``, and ``examined_history_sha256`` are compared when
    the frozen mapping records a non-empty value. A seeded manifest omits
    the draw fields. An older manifest that does not pin the examined-history
    file omits that digest. An omitted frozen field is not a mismatch.

    This helper is the legacy comparison. A complete structured freeze is
    checked by :func:`verify_frozen_inputs`, which requires every pin.
    """
    mismatched = [name for name in _REQUIRED_FINGERPRINTS if frozen.get(name) != current.get(name)]
    for name in _OPTIONAL_FINGERPRINTS:
        pinned = _fingerprint_pin(frozen.get(name))
        if not pinned:
            continue
        if pinned != _fingerprint_pin(current.get(name)):
            mismatched.append(name)
    return mismatched


def _mapping_or_empty(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _freeze_sources(frozen: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split a freeze into the raw object, the fingerprints block, and top-level pins."""
    raw = _mapping_or_empty(frozen)
    block = _mapping_or_empty(raw.get("fingerprints"))
    return raw, block, raw


def _pin_from_freeze(raw: Mapping[str, Any], block: Mapping[str, Any], name: str) -> tuple[bool, Any]:
    """Return whether ``name`` is pinned, preferring the fingerprints block.

    Recent Colab manifests stored only the five base keys in ``fingerprints``
    and left ``examined_history_sha256`` at the top level. A top-level pin
    still counts. An omitted field is not a pin.
    """
    if name in block:
        return True, block.get(name)
    if name in raw and name != "fingerprints":
        value = raw.get(name)
        if name in _OPTIONAL_FINGERPRINTS and not _fingerprint_pin(value) and name != "pair_list_sha256":
            if value is None or value == "":
                return False, None
        if name in _REQUIRED_FINGERPRINTS or name in _OPTIONAL_FINGERPRINTS:
            return True, value
    return False, None


def freeze_kind(frozen: Mapping[str, Any] | None) -> str:
    """``complete`` for a structured freeze, otherwise ``legacy``."""
    raw = _mapping_or_empty(frozen)
    if str(raw.get("freeze_kind") or "") == FREEZE_KIND_COMPLETE:
        return FREEZE_KIND_COMPLETE
    try:
        version = int(raw.get("candidate_manifest_version") or 0)
    except (TypeError, ValueError):
        version = 0
    if version >= CANDIDATE_MANIFEST_VERSION_COMPLETE:
        return FREEZE_KIND_COMPLETE
    raw_pins, block, _top = _freeze_sources(raw)
    present = []
    for name in COMPLETE_FINGERPRINTS:
        pinned, _value = _pin_from_freeze(raw_pins, block, name)
        if pinned:
            present.append(name)
    if set(present) >= set(COMPLETE_FINGERPRINTS):
        return FREEZE_KIND_COMPLETE
    return FREEZE_KIND_LEGACY


def collect_frozen_pins(frozen: Mapping[str, Any] | None) -> dict[str, Any]:
    """Every pin the freeze actually records, from the block or the top level."""
    raw, block, _top = _freeze_sources(frozen)
    pins: dict[str, Any] = {}
    for name in COMPLETE_FINGERPRINTS:
        pinned, value = _pin_from_freeze(raw, block, name)
        if pinned:
            pins[name] = value
    return pins


def collect_frozen_settings(frozen: Mapping[str, Any] | None) -> dict[str, Any]:
    """Stream, timeout, seed, and identity recorded on a candidate manifest."""
    raw = _mapping_or_empty(frozen)
    settings: dict[str, Any] = {}
    for name in _FREEZE_SETTING_KEYS:
        if name in raw and raw.get(name) is not None:
            settings[name] = raw.get(name)
    identity = normalize_model_identity(raw.get("model_identity") if isinstance(raw.get("model_identity"), Mapping) else None)
    if identity is not None:
        settings["model_identity"] = identity
    return settings


def missing_complete_pins(frozen: Mapping[str, Any] | None) -> list[str]:
    """Complete-freeze pins that are absent. ``pair_list_sha256`` may be null."""
    raw, block, _top = _freeze_sources(frozen)
    missing = []
    for name in COMPLETE_FINGERPRINTS:
        pinned, value = _pin_from_freeze(raw, block, name)
        if not pinned:
            missing.append(name)
            continue
        if name == "pair_list_sha256":
            continue
        if name == "draw_mode" and not _fingerprint_pin(value):
            missing.append(name)
            continue
        if name != "pair_list_sha256" and name in _REQUIRED_FINGERPRINTS and not _fingerprint_pin(value):
            missing.append(name)
        if name == "examined_history_sha256" and not _fingerprint_pin(value):
            missing.append(name)
    if str(raw.get("runtime_profile") or "") == RUNTIME_PROFILE_COLAB:
        identity = normalize_model_identity(raw.get("model_identity") if isinstance(raw.get("model_identity"), Mapping) else None)
        if identity is None:
            missing.append("model_identity")
        overlay = raw.get("colab_runtime") if isinstance(raw.get("colab_runtime"), Mapping) else None
        if overlay is None:
            missing.append("colab_runtime")
    return missing


def complete_fingerprint_differences(frozen_pins: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """Every complete pin, including a seeded freeze whose pair-list digest is empty."""
    mismatched = []
    for name in COMPLETE_FINGERPRINTS:
        if _fingerprint_pin(frozen_pins.get(name)) != _fingerprint_pin(current.get(name)):
            mismatched.append(name)
    return mismatched


def startup_preflight_fingerprints(
    current: Mapping[str, Any],
    *,
    history_sha256: str,
    pair_list_path: str | Path | None = None,
    relation_review_output_cap: int | None = None,
) -> dict[str, Any]:
    """Five startup fingerprints plus the draw and history pins this run stamps.

    ``examined_history_sha256`` is the examined-history file this run will
    read. ``draw_mode`` is always the effective mode. ``pair_list_sha256`` is
    the canonical list digest for an explicit list, otherwise empty.
    """
    stamped = dict(current)
    stamped["examined_history_sha256"] = str(history_sha256)
    if pair_list_path is not None:
        scope = reduce_scope(relation_review_output_cap=relation_review_output_cap)["reduced_scope"]
        parsed = parse_explicit_pair_list(
            pair_list_path,
            same_count=int(scope["same_respondent"]),
            lexical_count=int(scope["lexical_cross_case"]),
        )
        stamped["draw_mode"] = DRAW_MODE_EXPLICIT
        stamped["pair_list_sha256"] = parsed["pair_list_sha256"]
    else:
        stamped["draw_mode"] = DRAW_MODE_SEEDED
        stamped["pair_list_sha256"] = ""
    return stamped


def effective_fingerprints(compared: Mapping[str, Any]) -> dict[str, Any]:
    """The eight fingerprints a report persists, including the history digest."""
    recorded = {}
    for name in COMPLETE_FINGERPRINTS:
        value = compared.get(name)
        recorded[name] = "" if value is None else value
    return recorded


def resolve_frozen_runtime_settings(
    frozen: Mapping[str, Any] | None,
    *,
    stream: bool = False,
    request_timeout: float | None = None,
    stream_total_timeout_seconds: float | None = None,
    seed: int | None = DEFAULT_SEED,
) -> dict[str, Any]:
    """Apply settings a freeze recorded, and refuse a caller value that disagrees.

    A freeze that records streaming turns streaming on when the caller left
    the default. An explicit caller timeout, ceiling, or seed that disagrees
    with the freeze is refused. An omitted caller timeout, ceiling, or seed
    takes the frozen value. An omitted seed with no frozen seed is 4401.
    """
    recorded = collect_frozen_settings(frozen)
    resolved_stream = bool(stream)
    if "stream" in recorded:
        frozen_stream = bool(recorded["stream"])
        if stream and not frozen_stream:
            raise AxialError(
                "exp-axial-w1 refused to start. The freeze records streaming off, and this run asked to stream."
            )
        resolved_stream = frozen_stream
    resolved_timeout = request_timeout
    if "timeout" in recorded:
        frozen_timeout = float(recorded["timeout"])
        if request_timeout is not None and float(request_timeout) != frozen_timeout:
            raise AxialError(
                "exp-axial-w1 refused to start. Frozen timeout differs: "
                f"freeze {frozen_timeout:g}, run {float(request_timeout):g}."
            )
        resolved_timeout = frozen_timeout
    resolved_total = stream_total_timeout_seconds
    if "stream_total_timeout_seconds" in recorded:
        frozen_total = float(recorded["stream_total_timeout_seconds"])
        if stream_total_timeout_seconds is not None and float(stream_total_timeout_seconds) != frozen_total:
            raise AxialError(
                "exp-axial-w1 refused to start. Frozen stream_total_timeout_seconds differs: "
                f"freeze {frozen_total:g}, run {float(stream_total_timeout_seconds):g}."
            )
        resolved_total = frozen_total
    resolved_seed = DEFAULT_SEED if seed is None else int(seed)
    if "seed" in recorded:
        frozen_seed = int(recorded["seed"])
        if seed is not None and int(seed) != frozen_seed:
            raise AxialError(
                "exp-axial-w1 refused to start. Frozen seed differs: "
                f"freeze {frozen_seed}, run {int(seed)}."
            )
        resolved_seed = frozen_seed
    return {
        "stream": resolved_stream,
        "request_timeout": resolved_timeout,
        "stream_total_timeout_seconds": resolved_total,
        "seed": resolved_seed,
        "recorded": recorded,
    }


def _identity_differences(
    frozen: Mapping[str, Any] | None,
    model: Any,
    model_identity: Mapping[str, Any] | None = None,
) -> list[str]:
    recorded = collect_frozen_settings(frozen).get("model_identity")
    if not recorded:
        return []
    current = normalize_model_identity(model_identity) or experiment_model_identity(model)
    if current is None:
        return ["model_identity"]
    mismatched = [name for name, value in recorded.items() if str(current.get(name) or "") != str(value or "")]
    return ["model_identity"] if mismatched else []


def prepare_experiment_runtime(
    model: Any,
    *,
    stream: bool,
    request_timeout: float | None,
    stream_total_timeout_seconds: float | None,
    seed: int,
) -> dict[str, Any]:
    """Apply stream, retries, sampling, and timeouts. Does not call the model."""
    idle = float(EXPERIMENT_REQUEST_TIMEOUT if request_timeout is None else request_timeout)
    streaming = bool(stream) or experiment_streaming(model)
    total = None
    if streaming:
        total = resolved_stream_ceiling(idle, stream_total_timeout_seconds)
        apply_experiment_stream(model, True, idle_timeout=idle, total_timeout=total)
    else:
        apply_experiment_stream(model, False)
    sdk_max_retries = force_sdk_max_retries(model, timeout=idle)
    sampling = apply_experiment_sampling(model, seed=int(seed))
    run_timeout = configured_timeout(model, idle)
    return {
        "idle": idle,
        "streaming": streaming,
        "stream_total_timeout_seconds": total,
        "sdk_max_retries": sdk_max_retries,
        "sampling": sampling,
        "timeout": run_timeout,
        "seed": int(seed),
    }


def verify_frozen_inputs(
    frozen: Mapping[str, Any],
    source: Mapping[str, Any],
    model: Any,
    *,
    history_path: str | Path,
    pair_list_path: str | Path | None = None,
    seed: int | None = None,
    commit: str | None = None,
    stream: bool = False,
    request_timeout: float | None = None,
    stream_total_timeout_seconds: float | None = None,
    model_identity: Mapping[str, Any] | None = None,
    colab_overlay: Mapping[str, Any] | None = None,
    relation_review_output_cap: int | None = None,
    prepare: bool = True,
) -> dict[str, Any]:
    """Verify every frozen input before a model call.

    This is the public interface an external launcher shares with
    :func:`exp_axial_w1`. Pass the full candidate manifest, not only the five
    base fingerprints. A complete structured freeze must pin the base
    fingerprints, draw mode, pair-list digest, and examined-history digest.
    A missing or mismatched required pin raises ``AxialError``.

    An older freeze keeps a compatibility path: pins that are present are
    checked, including a history digest stored at the top level, and the
    result is not marked fully verified. ``prepare`` applies the same stream,
    retry, sampling, and timeout setup the run uses, so the model-config hash
    matches. It does not send a request.
    """
    if model_identity is not None:
        note_experiment_model_identity(model, model_identity)
    recorded_overlay = None
    raw_frozen = _mapping_or_empty(frozen)
    if isinstance(raw_frozen.get("colab_runtime"), Mapping):
        recorded_overlay = raw_frozen.get("colab_runtime")
    if colab_overlay is not None:
        note_colab_runtime_overlay(model, colab_overlay)
    if recorded_overlay is not None:
        current_overlay = colab_runtime_overlay(model)
        expected_overlay = normalize_colab_runtime_overlay(recorded_overlay)
        if current_overlay != expected_overlay:
            raise AxialError(
                "exp-axial-w1 refused to start. Frozen fingerprints differ: colab_runtime"
            )
    resolved = resolve_frozen_runtime_settings(
        frozen,
        stream=stream,
        request_timeout=request_timeout,
        stream_total_timeout_seconds=stream_total_timeout_seconds,
        seed=seed,
    )
    runtime = None
    if prepare:
        runtime = prepare_experiment_runtime(
            model,
            stream=bool(resolved["stream"]),
            request_timeout=resolved["request_timeout"],
            stream_total_timeout_seconds=resolved["stream_total_timeout_seconds"],
            seed=int(resolved["seed"]),
        )
        timeout = runtime["timeout"]
        seed_used = int(runtime["seed"])
    else:
        timeout = request_timeout
        seed_used = int(resolved["seed"])
    current = startup_fingerprint(source, model, commit=commit, timeout=timeout, seed=seed_used)
    history = load_examined_history(history_path)
    cap = relation_review_output_cap
    if cap is None:
        cap = persisted_relation_review_output_cap(
            resolve_relation_review_output_cap(configured_completion_cap(model))
        )
    compared = startup_preflight_fingerprints(
        current,
        history_sha256=str(history["sha256"]),
        pair_list_path=pair_list_path,
        relation_review_output_cap=cap,
    )
    kind = freeze_kind(frozen)
    pins = collect_frozen_pins(frozen)
    missing = missing_complete_pins(frozen) if kind == FREEZE_KIND_COMPLETE else [
        name for name in COMPLETE_FINGERPRINTS if name not in pins
    ]
    if kind == FREEZE_KIND_COMPLETE:
        absent = missing_complete_pins(frozen)
        if absent:
            raise AxialError(
                "exp-axial-w1 refused to start. Complete freeze is missing pins: " + ", ".join(absent)
            )
        mismatched = complete_fingerprint_differences(pins, compared)
    else:
        mismatched = fingerprint_differences(pins, compared)
    identity_mismatch = _identity_differences(frozen, model, model_identity)
    if identity_mismatch:
        mismatched = list(mismatched) + identity_mismatch
    if mismatched:
        raise AxialError(
            "exp-axial-w1 refused to start. Frozen fingerprints differ: " + ", ".join(mismatched)
        )
    checked = [name for name in COMPLETE_FINGERPRINTS if name in pins]
    fully_verified = kind == FREEZE_KIND_COMPLETE and not missing and not identity_mismatch
    if collect_frozen_settings(frozen).get("model_identity") and "model_identity" not in checked:
        checked.append("model_identity")
    report = {
        "kind": kind,
        "fully_verified": fully_verified,
        "missing_pins": missing,
        "checked_pins": checked,
        "fingerprints": effective_fingerprints(compared),
        "history_sha256": str(history["sha256"]),
        "settings": {
            "stream": bool(resolved["stream"]),
            "timeout": None if runtime is None else runtime["timeout"],
            "stream_total_timeout_seconds": None if runtime is None else runtime["stream_total_timeout_seconds"],
            "seed": seed_used,
        },
        "note": (
            "Every complete pin matched."
            if fully_verified
            else (
                "This freeze is not a complete structured freeze. "
                "Pins that were present were checked. Missing pins were not verified."
            )
        ),
    }
    if runtime is not None:
        report["runtime"] = runtime
        report["compared"] = compared
        report["history"] = history
    return report


def split_preserving_ratio(total: int) -> tuple[int, int]:
    """Keep the 16:8 ratio as nearly as an integer split allows.

    Same-respondent pairs take two thirds, rounded half up. A positive total
    keeps both classes when it can.
    """
    total = max(0, int(total))
    if total == 0:
        return 0, 0
    same = (total * 2 + 1) // 3
    lexical = total - same
    if total >= 2 and same == 0:
        same, lexical = 1, total - 1
    if total >= 2 and lexical == 0:
        lexical, same = 1, total - 1
    return same, lexical


def _prices(token_prices: Mapping[str, Any] | None = None) -> tuple[float, float]:
    """Frozen model rates. A caller price does not replace them."""
    del token_prices
    return float(FROZEN_TOKEN_PRICES["input_usd_per_million"]), float(FROZEN_TOKEN_PRICES["output_usd_per_million"])


def _stage_max_output() -> dict[str, int]:
    """Worst-case output of one call, in the character heuristic.

    Each text field is the 800-character cap already used when a review quote
    is truncated. The figure is that stage's max output for the preflight.
    """
    blob = "m" * FIELD_CHAR_CAP
    payloads = {
        "axial_proposal": {
            "relationships": [{
                "from_id": "c" * 32,
                "to_id": "c" * 32,
                "paradigm_role": "intervening_condition",
                "statement": blob,
                "passage_id": "p" * 32,
                "quote": blob,
                "quote_from": blob,
                "quote_to": blob,
                "case_quotes": [{"passage_id": "p" * 32, "quote": blob, "endpoint": "both"}],
            }],
            "nothing_to_propose": False,
        },
        "statement_copy_retry": None,
        "axial_counterexample": {
            "counterexamples": [{
                "relationship_id": "r" * 32,
                "passage_id": "p" * 32,
                "judgment": "contradicts",
                "quote": blob,
                "rationale": blob,
            }],
        },
        "axial_relation_review": {
            "relationships": [{
                "relationship_id": "r" * 32,
                "disposition": "accepted",
                "paradigm_role": "intervening_condition",
                "rationale": blob,
            }],
        },
        "axial_saturation_review": {
            "assessment": "not_saturated",
            "rationale": blob,
        },
        "axial_core_review": {
            "decision": "select",
            "abstention_reason": "insufficient_evidence",
            "core_id": "c" * 32,
            "rationale": blob,
        },
    }
    payloads["statement_copy_retry"] = payloads["axial_proposal"]
    payloads["schema_repair"] = payloads["axial_proposal"]
    return {name: estimate_tokens(json.dumps(body, ensure_ascii=False)) for name, body in payloads.items()}


STAGE_MAX_OUTPUT = _stage_max_output()
_COMPLETION_CAP_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def _positive_token_cap(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = int(value)
    if number <= 0:
        return None
    return number


def configured_completion_cap(model: Any) -> int | None:
    """Largest positive chat completion cap configured on the model.

    The names are ``max_tokens``, ``max_completion_tokens``, and
    ``max_output_tokens``, on the model or in ``model_kwargs``. None means
    no cap is configured. A class default of None is not a cap.
    """
    if model is None or isinstance(model, str):
        return None
    found: list[int] = []
    for name in _COMPLETION_CAP_FIELDS:
        number = _positive_token_cap(_declared_setting(model, name))
        if number is not None:
            found.append(number)
    kwargs = _declared_setting(model, "model_kwargs")
    if isinstance(kwargs, Mapping):
        for name in _COMPLETION_CAP_FIELDS:
            number = _positive_token_cap(kwargs.get(name))
            if number is not None:
                found.append(number)
    if not found:
        return None
    return max(found)


def resolve_relation_review_output_cap(model_cap: int | None) -> int:
    """Relation-review output reservation.

    321 is the character heuristic. A positive completion cap raises it to
    that cap. A missing or non-positive cap stays at the heuristic. The
    heuristic is not a hard bound on the provider.
    """
    heuristic = int(STAGE_MAX_OUTPUT["axial_relation_review"])
    cap = _positive_token_cap(model_cap)
    if cap is None:
        return heuristic
    return max(heuristic, cap)


def stage_output_allowance(stage: str, spec: Mapping[str, Any] | None = None) -> int:
    """Output tokens reserved for one call of ``stage``.

    Only ``axial_relation_review`` reads ``relation_review_output_cap`` from
    the experiment spec. Every other stage stays on the character heuristic.
    """
    base = int(STAGE_MAX_OUTPUT.get(stage) or STAGE_MAX_OUTPUT["axial_proposal"])
    if stage != "axial_relation_review" or not isinstance(spec, Mapping):
        return base
    if "relation_review_output_cap" not in spec:
        return base
    return resolve_relation_review_output_cap(spec.get("relation_review_output_cap"))


def workload_calls(same: int, lexical: int) -> dict[str, Any]:
    """Worst-case calls. Retries are one shared pool of six.

    Relation review is one call per proposed row, because a row that fills the
    request is not packed with another. Counterexamples are one per row. A
    counterexample that does not fit the coding ceiling is required_but_blocked.
    """
    pairs = max(0, int(same)) + max(0, int(lexical))
    retries = SHARED_RETRY_CALLS if pairs else 0
    relation = pairs
    counter_required = pairs
    call_room = max(0, CODING_CALLS - pairs - retries)
    token_room = max(0, (CODING_TOKENS // REQUEST_INPUT_CAP) - pairs - retries) if REQUEST_INPUT_CAP else 0
    counter_fit = min(counter_required, call_room, token_room)
    blocked = max(0, counter_required - counter_fit)
    # Relation review is not part of the coding ceiling. Its allowance is the
    # row count, so a fat row still has its own call.
    relation_fit = relation
    relation_shortfall = 0
    return {
        "axial_proposal": pairs,
        "statement_copy_retry": retries,
        "axial_counterexample": counter_fit,
        "axial_counterexample_required": counter_required,
        "axial_counterexample_required_but_blocked": blocked,
        "axial_relation_review": relation_fit,
        "axial_relation_review_required": relation,
        "axial_relation_review_shortfall": relation_shortfall,
        "axial_saturation_review": SATURATION_REVIEW_CALLS if pairs else 0,
    }


def preflight_workload(
    same: int,
    lexical: int,
    *,
    token_prices: Mapping[str, Any] | None = None,
    per_call_input: int = REQUEST_INPUT_CAP,
    core_candidates: int = 0,
    relation_review_output_cap: int | None = None,
) -> dict[str, Any]:
    """Worst case against the coding ceiling and the frozen dollar cap.

    Input is the per-request cap. Output is that stage's max output. Dollars
    use the frozen model rates, $1.25 per million input and $2.50 per million
    output. ``token_prices`` does not replace those rates. Core selection is
    not part of this experiment, so ``core_candidates`` is ignored and the
    preflight has no core line.
    """
    del token_prices, core_candidates
    allowance_spec = (
        None
        if relation_review_output_cap is None
        else {"relation_review_output_cap": relation_review_output_cap}
    )
    calls = dict(workload_calls(same, lexical))
    repair_calls = max(
        0,
        CODING_CALLS
        - int(calls["axial_proposal"])
        - int(calls["statement_copy_retry"])
        - int(calls["axial_counterexample"]),
    )
    calls["schema_repair"] = repair_calls
    sent = {
        "axial_proposal": int(calls["axial_proposal"]),
        "statement_copy_retry": int(calls["statement_copy_retry"]),
        "axial_counterexample": int(calls["axial_counterexample"]),
        "schema_repair": repair_calls,
        "axial_relation_review": int(calls["axial_relation_review"]),
        "axial_saturation_review": int(calls["axial_saturation_review"]),
    }
    per_call = max(0, int(per_call_input))
    input_tokens = {name: count * per_call for name, count in sent.items()}
    stage_max = {
        name: stage_output_allowance(name, allowance_spec) for name in STAGE_MAX_OUTPUT
    }
    output_tokens = {name: count * stage_max[name] for name, count in sent.items()}
    coding_names = ("axial_proposal", "statement_copy_retry", "axial_counterexample", "schema_repair")
    coding_calls = sum(sent[name] for name in coding_names)
    coding_input = sum(input_tokens[name] for name in coding_names)
    total_input = sum(input_tokens.values())
    total_output = sum(output_tokens.values())
    in_rate, out_rate = _prices()
    input_dollars = round(total_input / 1_000_000 * in_rate, 6)
    output_dollars = round(total_output / 1_000_000 * out_rate, 6)
    dollars = round(input_dollars + output_dollars, 6)
    coding_ok = coding_calls <= CODING_CALLS and coding_input <= CODING_TOKENS
    blocked = int(calls["axial_counterexample_required_but_blocked"])
    relation_shortfall = int(calls["axial_relation_review_shortfall"])
    dollar_ok = dollars <= HARD_CAP_USD
    kill_ok = dollars <= KILL_GUARD_USD
    fits = bool(coding_ok and dollar_ok and kill_ok and blocked == 0 and relation_shortfall == 0)
    reasons = []
    if not coding_ok:
        reasons.append("coding_ceiling")
    if blocked:
        reasons.append("counterexample_required_but_blocked")
    if relation_shortfall:
        reasons.append("relation_review_shortfall")
    if not dollar_ok:
        reasons.append("dollar_hard_cap")
    if not kill_ok:
        reasons.append("kill_guard")
    return {
        "experiment": EXPERIMENT_ID,
        "same_respondent": int(same),
        "lexical_cross_case": int(lexical),
        "pairs": int(same) + int(lexical),
        "calls": calls,
        "calls_sent": sent,
        "coding_calls": coding_calls,
        "coding_input_tokens": coding_input,
        "input_tokens_by_stage": input_tokens,
        "output_tokens_by_stage": output_tokens,
        "stage_max_output": stage_max,
        "total_calls": sum(sent.values()),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "per_call_input_tokens": per_call,
        "prices": dict(FROZEN_TOKEN_PRICES),
        "input_dollars": input_dollars,
        "output_dollars": output_dollars,
        "dollars": dollars,
        "hard_cap_usd": HARD_CAP_USD,
        "kill_guard_usd": KILL_GUARD_USD,
        "coding_call_ceiling": CODING_CALLS,
        "coding_token_ceiling": CODING_TOKENS,
        "fits_coding_ceiling": coding_ok,
        "fits_dollar_cap": dollar_ok,
        "fits_kill_guard": kill_ok,
        "counterexample_required_but_blocked": blocked,
        "relation_review_shortfall": relation_shortfall,
        "fits": fits,
        "reasons": reasons,
        "note": (
            "Worst case prices every sent call at the 6000-token input cap and at that "
            "stage's max output. Rates are the frozen model config: $1.25 per million "
            "input tokens and $2.50 per million output tokens. A counterexample that "
            "does not fit the coding ceiling is required_but_blocked. Relation review "
            "is one call per row and is not limited by the coding ceiling. Core "
            "selection is not requested. The call total can exceed the coding-only "
            "ceiling because relation review and saturation are separate."
        ),
    }


def reduce_scope(
    token_prices: Mapping[str, Any] | None = None,
    *,
    per_call_input: int = REQUEST_INPUT_CAP,
    core_candidates: int = 0,
    relation_review_output_cap: int | None = None,
) -> dict[str, Any]:
    """Shrink the 16+8 draw by four pairs until the worst case fits.

    The class ratio stays as close to 2:1 as the integer split allows. The
    original 16+8 preflight is kept either way.
    """
    same, lexical = DRAW_SAME_RESPONDENT, DRAW_LEXICAL
    original = preflight_workload(
        same,
        lexical,
        token_prices=token_prices,
        per_call_input=per_call_input,
        core_candidates=core_candidates,
        relation_review_output_cap=relation_review_output_cap,
    )
    steps = [original]
    current = original
    while current["fits"] is False and (same + lexical) >= REDUCE_STEP:
        total = same + lexical - REDUCE_STEP
        same, lexical = split_preserving_ratio(total)
        current = preflight_workload(
            same,
            lexical,
            token_prices=token_prices,
            per_call_input=per_call_input,
            core_candidates=core_candidates,
            relation_review_output_cap=relation_review_output_cap,
        )
        steps.append(current)
        if total == 0:
            break
    return {
        "original": original,
        "reduced": current,
        "steps": steps,
        "reduced_scope": {
            "same_respondent": same,
            "lexical_cross_case": lexical,
            "pairs": same + lexical,
        },
        "scope_changed": (same, lexical) != (DRAW_SAME_RESPONDENT, DRAW_LEXICAL),
    }


def load_examined_history(path: str | Path) -> dict[str, Any]:
    """Read the local exclusion file. This function does not write it."""
    place = Path(path)
    if not place.is_file():
        raise AxialError(f"Examined-pair history was not found at {place}.")
    try:
        payload = json.loads(place.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AxialError(f"Examined-pair history is not JSON: {place}.") from exc
    if not isinstance(payload, dict):
        raise AxialError("Examined-pair history must be a JSON object.")
    examined = []
    for row in payload.get("examined_pairs") or []:
        if isinstance(row, Mapping):
            key = _pair_key(row)
            if key[0] and key[1]:
                examined.append({"from_id": key[0], "to_id": key[1]})
    spend = payload.get("historical_expenditure")
    if not isinstance(spend, Mapping):
        spend = {"calls": None, "input_tokens": None, "dollars": None}
    reuse = [dict(row) for row in (payload.get("reuse") or []) if isinstance(row, Mapping)]
    return {
        "path": str(place),
        "sha256": _sha(payload),
        "examined_pairs": examined,
        "historical_expenditure": {
            "calls": spend.get("calls"),
            "input_tokens": spend.get("input_tokens"),
            "dollars": spend.get("dollars"),
            "note": (
                "Historical expenditure is prior spend. It is not added to this run."
            ),
        },
        "reuse": reuse,
    }


def _endpoint_cases(source: Mapping[str, Any]) -> dict[str, set[str]]:
    from automated_grounded_theory.relationship_tiers import case_id_of

    passages = {
        str(row.get("passage_id") or ""): row
        for row in (source.get("passages") or [])
        if isinstance(row, Mapping)
    }
    found: dict[str, set[str]] = {}
    for segment in source.get("segments") or []:
        if not isinstance(segment, Mapping):
            continue
        code_id = str(segment.get("code_id") or "")
        passage = passages.get(str(segment.get("passage_id") or ""))
        if not code_id or not isinstance(passage, Mapping):
            continue
        case_id = case_id_of(passage)
        if case_id:
            found.setdefault(code_id, set()).add(case_id)
    return found


def _with_original_cases(rows: Sequence[Mapping[str, Any]], cases: Mapping[str, set[str]]) -> list[dict[str, Any]]:
    annotated = []
    for row in rows:
        item = dict(row)
        left = cases.get(str(item.get("from_id") or ""), set())
        right = cases.get(str(item.get("to_id") or ""), set())
        item["original_case_ids"] = sorted(left | right)
        annotated.append(item)
    return annotated


def _eligible_pools(
    evidence: Mapping[str, Any],
    examined: set[tuple[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    by_class = evidence.get("by_class") if isinstance(evidence.get("by_class"), Mapping) else {}
    same: list[dict[str, Any]] = []
    for row in by_class.get(CLASS_SAME) or []:
        if not isinstance(row, Mapping):
            continue
        key = _pair_key(row)
        if not key[0] or not key[1] or key in examined:
            continue
        if int(row.get("document_cooccurrence") or 0) != 1:
            continue
        same.append({"from_id": key[0], "to_id": key[1], "band": CLASS_SAME, "evidence_class": CLASS_SAME})
    lexical: list[dict[str, Any]] = []
    for row in by_class.get(CLASS_LEXICAL) or []:
        if not isinstance(row, Mapping):
            continue
        key = _pair_key(row)
        if not key[0] or not key[1] or key in examined:
            continue
        lexical.append({"from_id": key[0], "to_id": key[1], "band": CLASS_LEXICAL, "evidence_class": CLASS_LEXICAL})
    same.sort(key=lambda row: (row["from_id"], row["to_id"]))
    lexical.sort(key=lambda row: (row["from_id"], row["to_id"]))
    return {CLASS_SAME: same, CLASS_LEXICAL: lexical}


def lexical_eligibility_report(
    evidence: Mapping[str, Any],
    examined_pairs: Sequence[Mapping[str, Any]],
    lexical_rows: Sequence[Mapping[str, Any]],
    *,
    required: int = DRAW_LEXICAL,
) -> dict[str, Any]:
    """Whether each lexical pair is unexamined and in the existing class.

    The rule is ``lexical_cross_case_v1``. A pair that fails it is listed.
    The caller does not replace it with another class.
    """
    examined = {_pair_key(row) for row in examined_pairs if isinstance(row, Mapping)}
    by_class = evidence.get("by_class") if isinstance(evidence.get("by_class"), Mapping) else {}
    class_keys = {_pair_key(row) for row in (by_class.get(CLASS_LEXICAL) or []) if isinstance(row, Mapping)}
    meeting = []
    failed = []
    for row in lexical_rows:
        if not isinstance(row, Mapping):
            continue
        key = _pair_key(row)
        unexamined = key not in examined
        in_class = key in class_keys
        record = {"from_id": key[0], "to_id": key[1], "previously_unexamined": unexamined, "in_class": in_class}
        if unexamined and in_class:
            meeting.append(record)
        else:
            failed.append(record)
    return {
        "rule": LEXICAL_ELIGIBILITY_RULE,
        "statement": LEXICAL_ELIGIBILITY_STATEMENT,
        "pattern_min_cases_is_the_rule": False,
        "required": int(required),
        "meeting_rule": len(meeting),
        "eligible": len(meeting) >= int(required) and not failed,
        "failed": failed,
    }


def select_unexamined_draw(
    evidence: Mapping[str, Any],
    examined_pairs: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    same_count: int = DRAW_SAME_RESPONDENT,
    lexical_count: int = DRAW_LEXICAL,
) -> dict[str, Any]:
    """Seeded draw of unexamined single-document and lexical pairs.

    A short class stops the draw. Pairs are not borrowed from the other class.
    """
    examined = {_pair_key(row) for row in examined_pairs if isinstance(row, Mapping)}
    pools = _eligible_pools(evidence, examined)
    shortfall = {}
    if len(pools[CLASS_SAME]) < int(same_count):
        shortfall[CLASS_SAME] = {
            "needed": int(same_count),
            "available": len(pools[CLASS_SAME]),
        }
    if len(pools[CLASS_LEXICAL]) < int(lexical_count):
        shortfall[CLASS_LEXICAL] = {
            "needed": int(lexical_count),
            "available": len(pools[CLASS_LEXICAL]),
        }
    lexical_report = lexical_eligibility_report(
        evidence, examined_pairs, pools[CLASS_LEXICAL], required=int(lexical_count),
    )
    if shortfall or lexical_report["eligible"] is False:
        return {
            "status": "stopped",
            "reason": "class_shortfall" if shortfall else "lexical_ineligible",
            "seed": int(seed),
            "shortfall": shortfall,
            "lexical_eligibility": lexical_report,
            "available": {name: len(rows) for name, rows in pools.items()},
            "round": [],
            "note": (
                "A class had fewer unexamined eligible pairs than the draw, or a lexical "
                "pair missed lexical_cross_case_v1. The run stops. Pairs are not taken from the other class."
            ),
        }
    rng = random.Random(int(seed))
    same = rng.sample(pools[CLASS_SAME], int(same_count))
    lexical = rng.sample(pools[CLASS_LEXICAL], int(lexical_count))
    drawn_report = lexical_eligibility_report(evidence, examined_pairs, lexical, required=int(lexical_count))
    if drawn_report["eligible"] is False:
        return {
            "status": "stopped",
            "reason": "lexical_ineligible",
            "seed": int(seed),
            "shortfall": {},
            "lexical_eligibility": drawn_report,
            "available": {name: len(rows) for name, rows in pools.items()},
            "round": [],
            "note": "A drawn lexical pair is not unexamined and eligible. It is not replaced.",
        }
    return {
        "status": "selected",
        "reason": "",
        "seed": int(seed),
        "shortfall": {},
        "lexical_eligibility": drawn_report,
        "available": {name: len(rows) for name, rows in pools.items()},
        "sampled": {CLASS_SAME: same, CLASS_LEXICAL: lexical},
        "round": list(same) + list(lexical),
    }


def _pair_label(key: tuple[str, str]) -> str:
    return f"{key[0]} / {key[1]}"


def canonical_explicit_pair_list(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, list[dict[str, str]]]:
    """File order, with each pair's endpoints sorted.

    This is the object whose SHA-256 is ``pair_list_sha256``. Key order inside
    the JSON digest follows :func:`_canonical` (``sort_keys=True``).
    """
    payload: dict[str, list[dict[str, str]]] = {}
    for name in (CLASS_SAME, CLASS_LEXICAL):
        rows = []
        for row in groups.get(name) or []:
            left, right = _pair_key(row)
            rows.append({"from_id": left, "to_id": right})
        payload[name] = rows
    return payload


def explicit_pair_list_sha256(groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """SHA-256 of the canonical pair list. The raw file bytes are not hashed."""
    return _sha(canonical_explicit_pair_list(groups))


def _explicit_entry(row: Any, *, name: str, index: int) -> tuple[str, str]:
    label = f"{name}[{index}]"
    if not isinstance(row, Mapping):
        raise AxialError(f"Explicit pair list: {label} must be an object with from_id and to_id.")
    unknown = sorted(set(row) - _EXPLICIT_ENTRY_KEYS)
    if unknown:
        raise AxialError(f"Explicit pair list: {label} has unknown keys: {', '.join(unknown)}.")
    left = row.get("from_id")
    right = row.get("to_id")
    if not isinstance(left, str) or not left.strip():
        raise AxialError(f"Explicit pair list: {label} needs a non-empty string from_id.")
    if not isinstance(right, str) or not right.strip():
        raise AxialError(f"Explicit pair list: {label} needs a non-empty string to_id.")
    left = left.strip()
    right = right.strip()
    if left == right:
        raise AxialError(f"Explicit pair list: {label} pairs two copies of {left}.")
    for field in ("evidence_class", "band"):
        if field in row and str(row.get(field) or "") != name:
            raise AxialError(
                f"Explicit pair list: {label} {field} is {row.get(field)!r}, not {name}."
            )
    return _pair_key({"from_id": left, "to_id": right})


def parse_explicit_pair_list(
    path: str | Path,
    *,
    same_count: int,
    lexical_count: int,
) -> dict[str, Any]:
    """Read and structurally validate an explicit pair-list file.

    The file is a JSON object with exactly two keys, ``same_respondent`` and
    ``lexical_cross_case``. Each value is a list of objects ``{"from_id",
    "to_id"}``. Counts must match the active draw. Pool membership is checked
    separately, against the run's export and examined-pair history.

    This function does not sample and does not call a model.
    """
    place = Path(path)
    if not place.is_file():
        raise AxialError(f"Explicit pair list was not found at {place}.")
    try:
        payload = json.loads(place.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AxialError(f"Explicit pair list is not JSON: {place}.") from exc
    if not isinstance(payload, dict):
        raise AxialError("Explicit pair list must be a JSON object.")
    unknown = sorted(set(payload) - {CLASS_SAME, CLASS_LEXICAL})
    if unknown:
        raise AxialError("Explicit pair list has unknown keys: " + ", ".join(unknown) + ".")
    missing = [name for name in (CLASS_SAME, CLASS_LEXICAL) if name not in payload]
    if missing:
        raise AxialError("Explicit pair list is missing " + " and ".join(missing) + ".")
    required = {CLASS_SAME: int(same_count), CLASS_LEXICAL: int(lexical_count)}
    groups: dict[str, list[dict[str, str]]] = {}
    seen: dict[tuple[str, str], str] = {}
    for name in (CLASS_SAME, CLASS_LEXICAL):
        rows = payload.get(name)
        if not isinstance(rows, list):
            raise AxialError(f"Explicit pair list: {name} must be a list.")
        if len(rows) != required[name]:
            raise AxialError(
                f"Explicit pair list: {name} must contain {required[name]} pairs; the file has {len(rows)}."
            )
        parsed = []
        for index, row in enumerate(rows):
            key = _explicit_entry(row, name=name, index=index)
            if key in seen:
                raise AxialError(
                    f"Explicit pair list: duplicate pair {_pair_label(key)} "
                    f"in {name} (already listed under {seen[key]})."
                )
            seen[key] = name
            parsed.append({"from_id": key[0], "to_id": key[1]})
        groups[name] = parsed
    canonical = canonical_explicit_pair_list(groups)
    return {
        "path": str(place),
        "groups": groups,
        "canonical": canonical,
        "pair_list_sha256": _sha(canonical),
        "counts": dict(required),
    }


def _class_membership(evidence: Mapping[str, Any]) -> dict[str, set[tuple[str, str]]]:
    """Pair keys ``classify_pair_evidence`` placed in each class, examined or not."""
    by_class = evidence.get("by_class") if isinstance(evidence.get("by_class"), Mapping) else {}
    found: dict[str, set[tuple[str, str]]] = {CLASS_SAME: set(), CLASS_LEXICAL: set()}
    for name in found:
        for row in by_class.get(name) or []:
            if not isinstance(row, Mapping):
                continue
            key = _pair_key(row)
            if key[0] and key[1]:
                found[name].add(key)
    return found


def select_explicit_pair_list(
    evidence: Mapping[str, Any],
    examined_pairs: Sequence[Mapping[str, Any]],
    parsed: Mapping[str, Any],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Turn a parsed pair list into the executed round, or raise.

    Every pair must be distinct, unexamined, and in that stratum's eligible
    pool. A failure raises ``AxialError`` and does not substitute another pair.
    """
    examined = {_pair_key(row) for row in examined_pairs if isinstance(row, Mapping)}
    pools = _eligible_pools(evidence, examined)
    pool_keys = {name: {_pair_key(row) for row in rows} for name, rows in pools.items()}
    pool_rows = {name: {_pair_key(row): row for row in rows} for name, rows in pools.items()}
    membership = _class_membership(evidence)
    groups = parsed.get("groups") if isinstance(parsed.get("groups"), Mapping) else {}
    chosen: dict[str, list[dict[str, Any]]] = {CLASS_SAME: [], CLASS_LEXICAL: []}
    for name in (CLASS_SAME, CLASS_LEXICAL):
        for row in groups.get(name) or []:
            if not isinstance(row, Mapping):
                raise AxialError(f"Explicit pair list: {name} contains a malformed entry.")
            key = _pair_key(row)
            label = _pair_label(key)
            if key in examined:
                raise AxialError(
                    f"Explicit pair list: pair {label} is already examined and is not in "
                    f"the eligible unexamined {name} pool."
                )
            if key not in pool_keys.get(name, set()):
                other = CLASS_LEXICAL if name == CLASS_SAME else CLASS_SAME
                if key in membership.get(other, set()) or key in pool_keys.get(other, set()):
                    raise AxialError(
                        f"Explicit pair list: pair {label} is not in the eligible unexamined "
                        f"{name} pool. It is {other}."
                    )
                raise AxialError(
                    f"Explicit pair list: pair {label} is not in the eligible unexamined {name} pool."
                )
            chosen[name].append(dict(pool_rows[name][key]))
    lexical_report = lexical_eligibility_report(
        evidence,
        examined_pairs,
        chosen[CLASS_LEXICAL],
        required=len(chosen[CLASS_LEXICAL]),
    )
    if lexical_report["eligible"] is False:
        failed = lexical_report.get("failed") or []
        first = failed[0] if failed else {}
        label = _pair_label((str(first.get("from_id") or ""), str(first.get("to_id") or "")))
        raise AxialError(
            f"Explicit pair list: pair {label} does not meet {LEXICAL_ELIGIBILITY_RULE}."
        )
    return {
        "status": "selected",
        "reason": "",
        "seed": int(seed),
        "shortfall": {},
        "lexical_eligibility": lexical_report,
        "available": {name: len(rows) for name, rows in pools.items()},
        "sampled": chosen,
        "round": list(chosen[CLASS_SAME]) + list(chosen[CLASS_LEXICAL]),
        "draw_mode": DRAW_MODE_EXPLICIT,
        "pair_list_sha256": str(parsed.get("pair_list_sha256") or ""),
    }


def resolve_explicit_pair_list(
    path: str | Path,
    evidence: Mapping[str, Any],
    examined_pairs: Sequence[Mapping[str, Any]],
    *,
    same_count: int,
    lexical_count: int,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Parse, check the pools, and return provenance plus the executed draw."""
    parsed = parse_explicit_pair_list(path, same_count=same_count, lexical_count=lexical_count)
    draw = select_explicit_pair_list(evidence, examined_pairs, parsed, seed=seed)
    return {
        "path": parsed["path"],
        "pair_list_sha256": parsed["pair_list_sha256"],
        "canonical": parsed["canonical"],
        "draw": draw,
    }


def explicit_draw_resume_conflict(saved: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """Refuse a resume that mixes a seeded draw with an explicit pair list.

    An older seeded checkpoint omits ``draw_mode`` and ``pair_list_sha256``.
    That absence still matches a seeded resume. A different mode, a different
    pair-list hash, a different examined-history digest, or a different
    recorded fingerprint does not. ``allow_changes`` does not override this.
    """
    def spec_of(procedure: Mapping[str, Any]) -> Mapping[str, Any]:
        spec = procedure.get("exp_axial_w1") if isinstance(procedure.get("exp_axial_w1"), Mapping) else {}
        return spec if isinstance(spec, Mapping) else {}

    def stamp(procedure: Mapping[str, Any]) -> tuple[str, str, str]:
        spec = spec_of(procedure)
        mode = str(spec.get("draw_mode") or "")
        digest = str(spec.get("pair_list_sha256") or "")
        history = str(spec.get("examined_history_sha256") or "")
        fingerprints = spec.get("fingerprints") if isinstance(spec.get("fingerprints"), Mapping) else {}
        if not history:
            history = str(fingerprints.get("examined_history_sha256") or "")
        return mode, digest, history

    saved_mode, saved_hash, saved_history = stamp(saved)
    current_mode, current_hash, current_history = stamp(current)
    if not saved_mode and current_mode == DRAW_MODE_SEEDED:
        saved_mode = DRAW_MODE_SEEDED
    if not current_mode and saved_mode == DRAW_MODE_SEEDED:
        current_mode = DRAW_MODE_SEEDED
    conflicts = []
    if saved_mode or current_mode or saved_hash or current_hash:
        if saved_mode != current_mode:
            conflicts.append("procedure.exp_axial_w1.draw_mode")
        if saved_hash != current_hash:
            conflicts.append("procedure.exp_axial_w1.pair_list_sha256")
    if saved_history and current_history and saved_history != current_history:
        conflicts.append("procedure.exp_axial_w1.examined_history_sha256")
    saved_fps = spec_of(saved).get("fingerprints") if isinstance(spec_of(saved).get("fingerprints"), Mapping) else {}
    current_fps = spec_of(current).get("fingerprints") if isinstance(spec_of(current).get("fingerprints"), Mapping) else {}
    if saved_fps and current_fps:
        for name in COMPLETE_FINGERPRINTS:
            if name not in saved_fps:
                continue
            if _fingerprint_pin(saved_fps.get(name)) != _fingerprint_pin(current_fps.get(name)):
                label = f"procedure.exp_axial_w1.fingerprints.{name}"
                if label not in conflicts and f"procedure.exp_axial_w1.{name}" not in conflicts:
                    conflicts.append(label)
    return conflicts


def _take_prefix(draw: Mapping[str, Any], same: int, lexical: int) -> list[dict[str, Any]]:
    sampled = draw.get("sampled") if isinstance(draw.get("sampled"), Mapping) else {}
    same_rows = list(sampled.get(CLASS_SAME) or [])[: int(same)]
    lexical_rows = list(sampled.get(CLASS_LEXICAL) or [])[: int(lexical)]
    return same_rows + lexical_rows


def _content_identity(row: Mapping[str, Any]) -> dict[str, Any]:
    """Stable relationship identity. Per-run relationship ids are not part of it."""
    return {
        "from_id": str(row.get("from_id") or ""),
        "to_id": str(row.get("to_id") or ""),
        "statement": str(row.get("statement") or ""),
        "quote": str(row.get("quote") or ""),
        "evidence_tier": row.get("evidence_tier"),
        "downstream_eligible": row.get("downstream_eligible") is True,
        "paradigm_role": str(row.get("paradigm_role") or ""),
        "document_count": row.get("document_count"),
    }


def core_snapshot(relationships: Sequence[Any], codebook: Mapping[str, Any] | None) -> dict[str, Any]:
    """Eligible content identities and the per-category counts core selection uses."""
    rows = [row for row in relationships if isinstance(row, Mapping) and not row.get("synthetic")]
    eligible = [_content_identity(row) for row in rows if row.get("downstream_eligible") is True]
    eligible.sort(key=_canonical)
    book = _as_book(codebook)
    counts = {}
    for code_id in book:
        counts[str(code_id)] = sum(
            1
            for row in rows
            if row.get("downstream_eligible") is True
            and str(code_id) in {str(row.get("from_id") or ""), str(row.get("to_id") or "")}
        )
    return {"eligible_relationships": eligible, "category_counts": counts}


def core_differs(current: Mapping[str, Any], baseline: Mapping[str, Any] | None) -> bool | None:
    """Content comparison kept for inspection. This experiment does not call it.

    Core selection is not requested. A difference here does not reserve a core
    call or start selective coding. ``eligible_ids`` is ignored.
    """
    if not isinstance(baseline, Mapping):
        return None
    baseline_rows = baseline.get("eligible_relationships")
    current_rows = current.get("eligible_relationships")
    if not isinstance(baseline_rows, list):
        baseline_rows = []
    if not isinstance(current_rows, list):
        current_rows = []
    if [_canonical(row) for row in baseline_rows] != [_canonical(row) for row in current_rows]:
        return True
    base_counts = baseline.get("category_counts") if isinstance(baseline.get("category_counts"), Mapping) else {}
    current_counts = current.get("category_counts") if isinstance(current.get("category_counts"), Mapping) else {}
    keys = set(str(key) for key in base_counts) | set(str(key) for key in current_counts)
    for key in keys:
        if int(base_counts.get(key) or 0) != int(current_counts.get(key) or 0):
            return True
    return False


def _class_metrics() -> dict[str, Any]:
    return {
        "new_pairs_examined": None,
        "grounded_assertions": None,
        "grounded_assertions_per_pair": None,
        "reviewer_accepted": None,
        "reviewer_rejected": None,
        "downstream_eligible": None,
        "supporting_cases": None,
        "additional_supporting_cases": None,
        "eligibility_failures_by_reason": None,
        "counterexample_calls": None,
        "counterexample_returned": None,
        "counterexample_relevant": None,
        "counterexample_relevant_unfiltered": None,
        "counterexample_valid_test_false": None,
        "counterexample_valid_test_missing": None,
        "counterexample_relevance": None,
        "counterexample_relevance_unfiltered": None,
        "input_tokens": None,
        "dollars": None,
        "elapsed_seconds": None,
    }


def _disposition(row: Mapping[str, Any]) -> str:
    return str(
        row.get("reviewer_disposition") or row.get("human_disposition") or row.get("disposition") or ""
    ).strip().casefold()


def _reviewer_disposition(row: Mapping[str, Any]) -> str:
    """The reviewer's own decision. A pre-review disposition is not that decision."""
    if row.get("reviewer_decided") is not True and not str(row.get("reviewer_disposition") or "").strip():
        return ""
    return str(row.get("reviewer_disposition") or "").strip().casefold()


def _anchored_endpoint_names(row: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for item in row.get("endpoint_anchoring") or []:
        if isinstance(item, Mapping) and item.get("anchored") is True:
            name = str(item.get("endpoint") or "").strip()
            if name:
                names.add(name)
    return names


def _tier_number(row: Mapping[str, Any]) -> int | None:
    value = row.get("evidence_tier")
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def relation_review_decision(row: Mapping[str, Any]) -> tuple[str, str]:
    """Deterministic dry-run review. It does not depend on a seed or a call counter.

    Tier 0 is rejected. Tier 1 stays proposed. Tier 2 is accepted only when
    both endpoints are anchored, and rejected otherwise. The offline fixture
    gets those two tier-2 rows from the witness passages for ``x0``/``y0`` and
    ``x1``/``y1``. Tier 3 and above stay proposed. This function never returns
    ``verified``. A boolean, a missing tier, or a value ``int()`` cannot parse
    stays proposed. A numeric string or a float is converted with ``int()``,
    so ``"2"`` and ``2.7`` are tier 2. The decision is not rewritten later.
    """
    tier = _tier_number(row)
    anchored = _anchored_endpoint_names(row)
    both = {"from", "to"} <= anchored
    if tier == 1:
        return "proposed", "Tier 1 is a hypothesis. It is not accepted."
    if tier == 2 and both:
        return (
            "accepted",
            "Tier 2 has both endpoints anchored. Accepting it records pattern_supported. It is not a cause.",
        )
    if tier == 2:
        return "rejected", "Tier 2 does not have both endpoints anchored. It is not accepted."
    if tier == 0:
        return "rejected", "Tier 0 is category evidence, not a relationship."
    if tier is None:
        return "proposed", "The tier is missing. It is not treated as supported or verified."
    return "proposed", f"Tier {tier} is not verified here. The reviewer does not set verified."


def relation_review_left_proposed(
    relationships: Sequence[Any],
    round_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rows the reviewer left proposed, overall and per class.

    The count uses ``reviewer_disposition`` only. A proposal-stage disposition
    of proposed is not a reviewer decision. No decision leaves the count null.
    """
    by_pair: dict[tuple[str, str], str] = {}
    for row in round_rows or []:
        if isinstance(row, Mapping):
            by_pair[_pair_key(row)] = str(row.get("evidence_class") or row.get("band") or "")
    proposed = {CLASS_SAME: 0, CLASS_LEXICAL: 0}
    seen = {CLASS_SAME: False, CLASS_LEXICAL: False}
    other = 0
    any_decision = False
    for row in relationships or []:
        if not isinstance(row, Mapping) or row.get("synthetic"):
            continue
        disposition = _reviewer_disposition(row)
        if not disposition:
            continue
        any_decision = True
        evidence_class = by_pair.get(_pair_key(row), "")
        if evidence_class not in proposed:
            if disposition == "proposed":
                other += 1
            continue
        seen[evidence_class] = True
        if disposition == "proposed":
            proposed[evidence_class] += 1
    if not any_decision:
        return {
            "left_proposed": None,
            "by_class": {name: {"left_proposed": None} for name in (CLASS_SAME, CLASS_LEXICAL)},
        }
    return {
        "left_proposed": proposed[CLASS_SAME] + proposed[CLASS_LEXICAL] + other,
        "by_class": {
            name: {"left_proposed": proposed[name] if seen[name] else None}
            for name in (CLASS_SAME, CLASS_LEXICAL)
        },
    }


def assertion_is_grounded(row: Mapping[str, Any]) -> bool:
    """Anchored, validated quote under the evidence-tier rules.

    The reviewer's disposition and ``downstream_eligible`` are not consulted.
    Both endpoints must be anchored by a verbatim quote, and the evidence tier
    must have been assigned. Disputed and unaccepted rows can still be grounded.
    """
    if not isinstance(row, Mapping) or row.get("synthetic"):
        return False
    flags = {str(item) for item in (row.get("flags") or [])}
    if "quotes_not_in_cited_passage" in flags:
        return False
    if str(row.get("evidence_condition") or "") == "unanchored":
        return False
    ends = [item for item in (row.get("endpoint_anchoring") or []) if isinstance(item, Mapping)]
    if len(ends) < 2 or any(item.get("anchored") is not True for item in ends):
        return False
    for item in ends:
        if str(item.get("reason") or "") in {"quote_not_verbatim", "missing_quote"}:
            return False
        if not str(item.get("quote") or "").strip():
            return False
    return _tier_number(row) is not None


def _evidence_failure_reasons(row: Mapping[str, Any]) -> list[str]:
    """Specific eligibility causes. ``accepted`` and ``ineligible`` are not used."""
    if row.get("downstream_eligible") is True:
        return []
    found: list[str] = []

    def add(reason: str) -> None:
        if reason and reason not in {"accepted", "ineligible"} and reason not in found:
            found.append(reason)

    blocks = row.get("eligibility_blocks")
    if isinstance(blocks, list):
        for block in blocks:
            add(str(block or "").strip())
    flags = {str(item) for item in (row.get("flags") or [])}
    tier = _tier_number(row)
    if tier is None or tier < 2:
        add("tier_below_min_cases")
    if str(row.get("evidence_condition") or "") == "disputed" or "disputed" in flags:
        add("disputed")
    ends = [item for item in (row.get("endpoint_anchoring") or []) if isinstance(item, Mapping)]
    anchored = len(ends) >= 2 and all(item.get("anchored") is True for item in ends)
    if (
        not anchored
        or str(row.get("evidence_condition") or "") == "unanchored"
        or "quotes_not_in_cited_passage" in flags
    ):
        add("no_anchored_quote")
    if _disposition(row) not in {"accepted", "verified"}:
        add("not_accepted")
    return found


def _cited_passage_identity(row: Mapping[str, Any]) -> set[str]:
    """Respondent or document of the cited passage itself.

    Supporting cases that happen to contain the passage are extra evidence.
    When none of them lists it, the passage's own respondent and document
    still name the cited case.
    """
    keys = _case_identity_keys(row)
    cited = str(row.get("passage_id") or "")
    for loc in row.get("quote_locations") or []:
        if not isinstance(loc, Mapping):
            continue
        located = str(loc.get("passage_id") or loc.get("quote_passage_id") or "")
        if cited and located and located != cited:
            continue
        keys |= _case_identity_keys(loc)
    return keys


def _case_identity_keys(case: Mapping[str, Any]) -> set[str]:
    """Respondent, else document. Several fields can name the same case."""
    keys = set()
    for name in ("case_id", "respondent_id", "participant_id", "respondent", "participant", "doc_id", "document_id"):
        value = str(case.get(name) or "").strip()
        if value:
            keys.add(value)
    return keys


def _supporting_case_counts(rows: Sequence[Mapping[str, Any]]) -> tuple[int | None, int | None]:
    """All supporting cases, and cases that newly support the relationship.

    A case is additional when it quotes both endpoints and is not the cited
    case. Identity is the respondent when the case names one, otherwise the
    document, matching case_id_of. A case that shares that identity is the
    cited case even when its passages are different.
    """
    known = False
    supporting = 0
    additional = 0
    for row in rows:
        cases = row.get("supporting_cases")
        if not isinstance(cases, list):
            continue
        known = True
        cited = str(row.get("passage_id") or "")
        cited_identity = _cited_passage_identity(row)
        for case in cases:
            if not isinstance(case, Mapping):
                continue
            passage_ids = {str(item) for item in (case.get("passage_ids") or []) if str(item)}
            if cited and cited in passage_ids:
                cited_identity |= _case_identity_keys(case)
                for quote in case.get("quotes") or []:
                    if isinstance(quote, Mapping) and str(quote.get("passage_id") or "") == cited:
                        cited_identity |= _case_identity_keys(quote)
        for case in cases:
            if not isinstance(case, Mapping) or not case.get("case_id"):
                continue
            supporting += 1
            if case.get("both_endpoints") is not True:
                continue
            if cited_identity and (_case_identity_keys(case) & cited_identity):
                continue
            additional += 1
    if not known:
        return None, None
    return supporting, additional


def build_metrics(
    *,
    round_rows: Sequence[Mapping[str, Any]],
    relationships: Sequence[Any],
    prompt_log: Sequence[Any],
    elapsed_seconds: float | None,
    token_prices: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Per-class metrics. A figure that was not computed stays null."""
    by_pair: dict[tuple[str, str], str] = {}
    for row in round_rows:
        if isinstance(row, Mapping):
            key = _pair_key(row)
            by_pair[key] = str(row.get("evidence_class") or row.get("band") or "")
    classes = (CLASS_SAME, CLASS_LEXICAL)
    examined = {name: 0 for name in classes}
    seen_pairs: set[tuple[str, str]] = set()
    grounded = {name: 0 for name in classes}
    accepted = {name: 0 for name in classes}
    rejected = {name: 0 for name in classes}
    eligible = {name: 0 for name in classes}
    supporting = {name: 0 for name in classes}
    additional = {name: 0 for name in classes}
    support_known = {name: False for name in classes}
    failures: dict[str, dict[str, int]] = {name: {} for name in classes}
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in relationships:
        if not isinstance(row, Mapping) or row.get("synthetic"):
            continue
        key = _pair_key(row)
        if by_pair.get(key) in examined:
            grouped.setdefault(key, []).append(row)
    for key, rows in grouped.items():
        evidence_class = by_pair.get(key)
        if evidence_class not in examined or key in seen_pairs:
            continue
        seen_pairs.add(key)
        examined[evidence_class] += 1
        grounded[evidence_class] += sum(1 for row in rows if assertion_is_grounded(row))
        accepted[evidence_class] += sum(1 for row in rows if _disposition(row) in {"accepted", "verified"})
        rejected[evidence_class] += sum(1 for row in rows if _disposition(row) in {"rejected", "reject"})
        eligible[evidence_class] += sum(1 for row in rows if row.get("downstream_eligible") is True)
        if any(_disposition(row) in {"rejected", "reject"} for row in rows):
            failures[evidence_class]["reviewer_rejected"] = failures[evidence_class].get("reviewer_rejected", 0) + 1
        if not any(row.get("downstream_eligible") is True for row in rows):
            pair_reasons: list[str] = []
            for row in rows:
                for reason in _evidence_failure_reasons(row):
                    if reason not in pair_reasons:
                        pair_reasons.append(reason)
            for reason in pair_reasons:
                failures[evidence_class][reason] = failures[evidence_class].get(reason, 0) + 1
        support_n, extra_n = _supporting_case_counts(rows)
        if support_n is not None and extra_n is not None:
            support_known[evidence_class] = True
            supporting[evidence_class] += support_n
            additional[evidence_class] += extra_n
    in_rate, _out_rate = _prices(token_prices)
    tokens = {name: 0 for name in classes}
    tokens_known = {name: False for name in classes}
    for entry in prompt_log or []:
        if not isinstance(entry, Mapping):
            continue
        status = str(entry.get("status") or "")
        if status in {"omitted", "deferred", "refused", "not_sent", "reused"}:
            continue
        usage = entry.get("usage") if isinstance(entry.get("usage"), Mapping) else {}
        if usage.get("input_tokens") is None:
            continue
        pair_rows = entry.get("pairs") if isinstance(entry.get("pairs"), list) else []
        evidence_class = ""
        for pair in pair_rows:
            if isinstance(pair, Mapping):
                evidence_class = by_pair.get(_pair_key(pair), "")
                if evidence_class:
                    break
        if evidence_class not in tokens:
            continue
        tokens[evidence_class] += int(usage.get("input_tokens") or 0)
        tokens_known[evidence_class] = True
    relevance = {name: None for name in classes}
    reports = []
    by_class = {}
    for name in classes:
        metrics = _class_metrics()
        count = examined[name]
        if count:
            metrics["new_pairs_examined"] = count
            metrics["grounded_assertions"] = grounded[name]
            metrics["grounded_assertions_per_pair"] = round(grounded[name] / count, 4)
            metrics["reviewer_accepted"] = accepted[name]
            metrics["reviewer_rejected"] = rejected[name]
            metrics["downstream_eligible"] = eligible[name]
            metrics["eligibility_failures_by_reason"] = dict(failures[name])
        if support_known[name]:
            metrics["supporting_cases"] = supporting[name]
            metrics["additional_supporting_cases"] = additional[name]
        metrics["counterexample_relevance"] = relevance[name]
        if tokens_known[name]:
            metrics["input_tokens"] = tokens[name]
            if in_rate is not None:
                metrics["dollars"] = round(tokens[name] / 1_000_000 * in_rate, 6)
        if elapsed_seconds is not None and count:
            share = count / max(1, sum(examined.values()))
            metrics["elapsed_seconds"] = round(float(elapsed_seconds) * share, 6)
        by_class[name] = metrics
        reports.append(metrics)
    total_examined = sum(examined.values())
    overall = _class_metrics()
    if total_examined:
        overall["new_pairs_examined"] = total_examined
        overall["grounded_assertions"] = sum(grounded.values())
        overall["grounded_assertions_per_pair"] = round(sum(grounded.values()) / total_examined, 4)
        overall["reviewer_accepted"] = sum(accepted.values())
        overall["reviewer_rejected"] = sum(rejected.values())
        overall["downstream_eligible"] = sum(eligible.values())
        merged: dict[str, int] = {}
        for name in classes:
            for reason, count in failures[name].items():
                merged[reason] = merged.get(reason, 0) + count
        overall["eligibility_failures_by_reason"] = merged
    if any(support_known.values()):
        overall["supporting_cases"] = sum(supporting.values())
        overall["additional_supporting_cases"] = sum(additional.values())
    if any(tokens_known.values()):
        overall["input_tokens"] = sum(tokens.values())
        if in_rate is not None:
            overall["dollars"] = round(sum(tokens.values()) / 1_000_000 * in_rate, 6)
    if elapsed_seconds is not None:
        overall["elapsed_seconds"] = round(float(elapsed_seconds), 6)
    overall["counterexample_relevance"] = None
    return {"by_class": by_class, "overall": overall}


def _relevance_rate(numerator: int, returned: int) -> float | None:
    """Relevant assessments over returned assessments. No return stays null."""
    if returned == 0:
        return None
    return round(numerator / returned, 4)


def counterexample_relevance_by_class(
    judgments: Sequence[Mapping[str, Any]],
    round_rows: Sequence[Mapping[str, Any]],
    *,
    calls_by_class: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Calls, returned assessments, and relevant assessments stay separate.

    ``counterexample_relevance`` is the headline. It counts a supports,
    contradicts, or qualifies judgment only when ``valid_test`` is truthy, the
    same rule as the axial summary. ``relevant_unfiltered`` keeps that count
    without the check. For those labels,
    ``relevant_unfiltered - relevant_assessments`` equals
    ``valid_test_false + valid_test_missing``. False is the boolean false.
    Missing is absent or any other non-true value. Irrelevant judgments stay
    in the returned denominator and are not part of that split. The
    denominator does not change. A rate is null only when no assessment was
    returned.
    """
    from automated_grounded_theory.relationship_tiers import _relevant_label_valid_test_bucket

    by_pair = {}
    for row in round_rows:
        if isinstance(row, Mapping):
            by_pair[_pair_key(row)] = str(row.get("evidence_class") or row.get("band") or "")
    counts = {
        CLASS_SAME: {"calls": 0, "returned": 0, "relevant": 0, "unfiltered": 0, "valid_test_false": 0, "valid_test_missing": 0},
        CLASS_LEXICAL: {"calls": 0, "returned": 0, "relevant": 0, "unfiltered": 0, "valid_test_false": 0, "valid_test_missing": 0},
    }
    if isinstance(calls_by_class, Mapping):
        for name, count in calls_by_class.items():
            if name in counts:
                counts[name]["calls"] = int(count or 0)
    for row in judgments:
        if not isinstance(row, Mapping) or row.get("synthetic"):
            continue
        evidence_class = by_pair.get(_pair_key(row))
        if evidence_class not in counts:
            continue
        judgment = str(row.get("judgment") or "")
        if not judgment:
            continue
        counts[evidence_class]["returned"] += 1
        bucket = _relevant_label_valid_test_bucket(row)
        if bucket is None:
            continue
        counts[evidence_class]["unfiltered"] += 1
        if bucket == "headline":
            counts[evidence_class]["relevant"] += 1
        elif bucket == "false":
            counts[evidence_class]["valid_test_false"] += 1
        else:
            counts[evidence_class]["valid_test_missing"] += 1
    report = {}
    for name, item in counts.items():
        returned = int(item["returned"])
        report[name] = {
            "calls": int(item["calls"]),
            "returned_assessments": returned,
            "relevant_assessments": int(item["relevant"]),
            "relevant_unfiltered": int(item["unfiltered"]),
            "valid_test_false": int(item["valid_test_false"]),
            "valid_test_missing": int(item["valid_test_missing"]),
            "counterexample_relevance": _relevance_rate(int(item["relevant"]), returned),
            "counterexample_relevance_unfiltered": _relevance_rate(int(item["unfiltered"]), returned),
        }
    returned_total = sum(item["returned"] for item in counts.values())
    relevant_total = sum(item["relevant"] for item in counts.values())
    unfiltered_total = sum(item["unfiltered"] for item in counts.values())
    false_total = sum(item["valid_test_false"] for item in counts.values())
    missing_total = sum(item["valid_test_missing"] for item in counts.values())
    report["overall"] = {
        "calls": sum(item["calls"] for item in counts.values()),
        "returned_assessments": returned_total,
        "relevant_assessments": relevant_total,
        "relevant_unfiltered": unfiltered_total,
        "valid_test_false": false_total,
        "valid_test_missing": missing_total,
        "counterexample_relevance": _relevance_rate(relevant_total, returned_total),
        "counterexample_relevance_unfiltered": _relevance_rate(unfiltered_total, returned_total),
    }
    return report


def apply_experiment_procedure(procedure: dict[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Install the experiment allowances. Package defaults are not edited here."""
    allowances = spec.get("allowances") if isinstance(spec.get("allowances"), Mapping) else {}
    procedure = dict(procedure)
    procedure["exp_axial_w1"] = dict(spec)
    procedure["max_axial_review_calls"] = CODING_CALLS
    procedure["max_axial_review_tokens"] = CODING_TOKENS
    procedure["propose_calls"] = int(allowances.get("axial_proposal") or 0)
    procedure["statement_copy_retry_calls"] = int(allowances.get("statement_copy_retry") or 0)
    procedure["counterexample_calls"] = int(allowances.get("axial_counterexample") or 0)
    procedure["allowance_transfers"] = []
    procedure["reallocated_propose_calls"] = False
    procedure["counterexample_token_reserve"] = procedure["counterexample_calls"] * REQUEST_INPUT_CAP
    procedure["allowance_split_note"] = (
        "exp-axial-w1 gives proposals, retries, and counterexamples separate allowances. "
        "Calls are not moved between them. The coding ceiling for this experiment is "
        f"{CODING_CALLS} calls and {CODING_TOKENS} tokens. Package defaults stay 8 calls and 24000 tokens."
    )
    return procedure


LEDGER_KEY = "exp_attempt_ledger"
DISPATCHED_ATTEMPT = {"settled", "timeout", "unknown", "failed"}
TERMINAL_PAIR_STATUS = {
    "attempted",
    "successfully_examined",
    "empty_response",
    "failed",
    "budget_blocked",
    "provider_stopped",
}


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _worst_case_call_cost(stage: str, input_estimate: int, output_allowance: int) -> float:
    in_rate, out_rate = _prices()
    output = max(0, int(output_allowance))
    return max(0, int(input_estimate)) / 1_000_000 * in_rate + output / 1_000_000 * out_rate


def provider_error_code(exc: BaseException) -> int | None:
    """HTTP status from a provider error, including its cause chain."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for name in ("status_code", "code"):
            value = getattr(current, name, None)
            if isinstance(value, int) and not isinstance(value, bool) and 400 <= value <= 599:
                return value
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599:
            return status
        current = current.__cause__ or current.__context__
    return None


def _provider_error_slug(exc: BaseException) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in type(exc).__name__).strip("_").lower() or "error"


def _is_transport_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    module = type(exc).__module__.lower()
    transport = any(token in module for token in ("httpx", "openai", "httpcore", "requests", "urllib", "xai", "langchain"))
    named = any(token in name for token in ("timeout", "connect", "connection", "network", "protocol", "transport"))
    return bool(transport and named)


def provider_failure_reason(exc: BaseException) -> str | None:
    """Reason for an HTTP or transport failure. None for other exceptions.

    The reason names the status code or the exception type. 500 and 429 are
    not the only codes. Timeouts and connection failures are included.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        code = provider_error_code(current)
        if code is not None:
            return f"provider_error_{code}"
        if isinstance(current, TimeoutError):
            return "provider_error_timeout"
        if _is_transport_error(current):
            return f"provider_error_{_provider_error_slug(current)}"
        current = current.__cause__ or current.__context__
    return None


def timeout_diagnostic(model: Any, exc: BaseException) -> dict[str, Any] | None:
    """Which streamed limit fired. None keeps a non-stream history entry unchanged."""
    if not experiment_streaming(model):
        return None
    detail = getattr(exc, "_agt_timeout_detail", None)
    if isinstance(detail, Mapping):
        return {
            "limit": str(detail.get("limit") or ""),
            "elapsed_seconds": detail.get("elapsed_seconds"),
            "seconds_since_last_chunk": detail.get("seconds_since_last_chunk"),
        }
    from automated_grounded_theory.async_support import is_timeout

    if not is_timeout(exc):
        return None
    clock = None
    try:
        clock = object.__getattribute__(model, "_agt_stream_clock")
    except Exception:
        clock = None
    if not isinstance(clock, Mapping):
        return None
    now = time.perf_counter()
    started = clock.get("started")
    last = clock.get("last_chunk")
    text = str(exc)
    if text.startswith("timed out after"):
        limit = "stream_ceiling"
    elif "went idle" in text:
        limit = "idle_gap"
    elif str(clock.get("phase") or "") == "response_headers":
        limit = "response_headers"
    else:
        limit = "httpx_read"
    return {
        "limit": limit,
        "elapsed_seconds": None if started is None else round(now - float(started), 6),
        "seconds_since_last_chunk": None if last is None else round(now - float(last), 6),
    }


def record_provider_failure(
    metadata: dict[str, Any],
    attempt_id: str,
    reason: str,
    *,
    stage: str,
    detail: Mapping[str, Any] | None = None,
) -> None:
    """Settle the open attempt as failed possible spend and keep the stop.

    The reservation stays possible spend. Provider usage stays null. The
    history keeps the reason after a later resume clears the current stop.
    A streamed timeout may add the limit, the elapsed time, and the seconds
    since the last chunk. Without that detail the entry stays reason and stage.
    """
    if attempt_id:
        settle_attempt(metadata, attempt_id, known=False, failed=True)
        row = _find_attempt(metadata, attempt_id)
        if isinstance(row, dict):
            row["reason"] = reason
            row["spend"] = "unknown/possible"
    history = [item for item in (metadata.get("provider_error_history") or []) if isinstance(item, dict)]
    entry: dict[str, Any] = {"reason": reason, "stage": stage}
    if detail:
        entry["limit"] = detail.get("limit")
        entry["elapsed_seconds"] = detail.get("elapsed_seconds")
        entry["seconds_since_last_chunk"] = detail.get("seconds_since_last_chunk")
    history.append(entry)
    metadata["provider_error_history"] = history
    metadata["provider_error_stage"] = stage
    metadata["axial_stop"] = reason
    metadata["stop"] = reason
    metadata["status"] = "incomplete"
    metadata["complete"] = False


def schema_repair_block(metadata: Mapping[str, Any]) -> str | None:
    """The repair allowance is exhausted. None means a repair may be sent."""
    spec = _experiment_spec(metadata)
    if spec is None:
        return None
    allowances = spec.get("allowances") if isinstance(spec.get("allowances"), Mapping) else {}
    if allowances.get("schema_repair") is None:
        return None
    allowance = int(allowances["schema_repair"])
    sent = sum(
        1
        for row in _ledger_rows(metadata)
        if str(row.get("stage") or "") == "schema_repair"
        and str(row.get("status") or "") in DISPATCHED_ATTEMPT | {"reserved"}
    )
    if sent >= allowance:
        return "schema_repair_allowance_exhausted"
    return None


def _experiment_spec(metadata: Mapping[str, Any]) -> Mapping[str, Any] | None:
    procedure = metadata.get("procedure") if isinstance(metadata.get("procedure"), Mapping) else {}
    spec = procedure.get("exp_axial_w1")
    if isinstance(spec, Mapping) and spec.get("enabled"):
        return spec
    return None


def _ledger_rows(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = metadata.get(LEDGER_KEY)
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


# ``budget`` is the spelling older checkpoints used for candidates left unsearched.
LEGACY_UNSEARCHED_COUNTEREXAMPLE_STOP = "budget"
COUNTEREXAMPLE_BUDGET_STOP = "counterexample_budget"
_UNSEARCHED_COUNTEREXAMPLE_LABELS = {LEGACY_UNSEARCHED_COUNTEREXAMPLE_STOP, COUNTEREXAMPLE_BUDGET_STOP}
_CODING_CEILING_STOPS = {"token_allowance", "call_allowance", "request_budget"}
_DOLLAR_GUARD_STOPS = {"kill_guard", "hard_cap"}


def persisted_relation_review_output_cap(resolved: int) -> int | None:
    """Store a completion cap only when it raises the relation-review reservation.

    321 is the library heuristic. Omitting the field keeps a no-cap experiment
    spec aligned with the graph from before the field existed. A stored 321 is
    still accepted by ``stage_output_allowance`` and reserves the same figure.
    """
    heuristic = int(STAGE_MAX_OUTPUT["axial_relation_review"])
    number = int(resolved)
    if number == heuristic:
        return None
    return number


def _rename_legacy_unsearched_label(row: Any) -> None:
    if isinstance(row, dict) and row.get("no_call_reason") == LEGACY_UNSEARCHED_COUNTEREXAMPLE_STOP:
        row["no_call_reason"] = COUNTEREXAMPLE_BUDGET_STOP


def rename_legacy_unsearched_counterexample_budget(
    metadata: Mapping[str, Any],
    relationships: Sequence[Any] | None = None,
) -> None:
    """Spell the unsearched-candidate label as ``counterexample_budget``.

    Older checkpoints used ``budget``. That word is not a dollar or call stop.
    The search itself is unchanged. Package runs that are not this experiment
    keep the old spelling.
    """
    if isinstance(metadata, dict):
        relevance = metadata.get("axial_counterexample_relevance")
        if isinstance(relevance, dict):
            _rename_legacy_unsearched_label(relevance)
            by_relationship = relevance.get("by_relationship")
            if isinstance(by_relationship, dict):
                for row in by_relationship.values():
                    _rename_legacy_unsearched_label(row)
        outcomes = metadata.get("stage_outcomes")
        if isinstance(outcomes, dict):
            stage = outcomes.get("counterexamples")
            if isinstance(stage, dict) and stage.get("reason") == LEGACY_UNSEARCHED_COUNTEREXAMPLE_STOP:
                stage["reason"] = COUNTEREXAMPLE_BUDGET_STOP
    for row in relationships or []:
        if isinstance(row, dict):
            _rename_legacy_unsearched_label(row.get("negative_case_search_record"))


def _unsearched_counterexample_candidates(metadata: Mapping[str, Any]) -> bool:
    relevance = metadata.get("axial_counterexample_relevance")
    if isinstance(relevance, Mapping) and str(relevance.get("no_call_reason") or "") in _UNSEARCHED_COUNTEREXAMPLE_LABELS:
        return True
    outcomes = metadata.get("stage_outcomes")
    stage = outcomes.get("counterexamples") if isinstance(outcomes, Mapping) else None
    return isinstance(stage, Mapping) and str(stage.get("reason") or "") in _UNSEARCHED_COUNTEREXAMPLE_LABELS


def _ledger_dollar_guard(metadata: Mapping[str, Any]) -> str:
    for row in reversed(_ledger_rows(metadata)):
        reason = str(row.get("reason") or "")
        if str(row.get("status") or "") == "budget_blocked" and reason in _DOLLAR_GUARD_STOPS:
            return reason
    return ""


def _run_terminal(status: str, stop: str, complete: bool, stop_detail: str) -> dict[str, Any]:
    return {"status": status, "stop": stop, "complete": complete, "stop_detail": stop_detail}


def experiment_run_status(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Status and stop shared by the experiment report and the graph checkpoint.

    ``completed`` means the round finished. ``complete`` is true. ``stop`` is
    empty, or ``counterexample_budget`` when plausible counterexample
    candidates were left unsearched. That label is not a dollar or call stop.
    A finish after a cleared provider error keeps an empty stop: a leftover
    stage is not copied onto the run. The stage reason still names
    ``counterexample_budget`` when candidates were left.

    ``budget_limited`` means a live coding ceiling stopped the run. ``complete``
    is false. ``stop`` is ``token_allowance``, ``call_allowance``, or
    ``request_budget``.

    ``incomplete`` means a provider error, unreviewed relations, ``kill_guard``,
    or ``hard_cap``. ``complete`` is false. A later human saturation decision
    closes a round that already recorded a dollar-guard block, so that round
    stays ``completed``.

    ``budget`` on an older checkpoint is the same unsearched-candidate fact as
    ``counterexample_budget``.
    """
    rename_legacy_unsearched_counterexample_budget(metadata)
    axial_stop = str(metadata.get("axial_stop") or "")
    relation_incomplete = str(metadata.get("relation_review_incomplete") or "")
    unreviewed = metadata.get("relation_unreviewed_rows") or []
    history = [item for item in (metadata.get("provider_error_history") or []) if isinstance(item, Mapping)]
    human_closed = isinstance(metadata.get("researcher_saturation"), Mapping)
    if axial_stop.startswith("provider_error") or relation_incomplete or unreviewed:
        stop = axial_stop or relation_incomplete or str(metadata.get("decision_stop") or "") or "unreviewed_relations"
        detail = "provider_error" if str(stop).startswith("provider_error") else "unreviewed_relations"
        if str(stop) == "review_error":
            detail = "provider_error"
        return _run_terminal("incomplete", stop, False, detail)
    if axial_stop in _DOLLAR_GUARD_STOPS:
        return _run_terminal("incomplete", axial_stop, False, "dollar_guard")
    if axial_stop in _CODING_CEILING_STOPS:
        return _run_terminal("budget_limited", axial_stop, False, "coding_ceiling")
    guard = "" if human_closed else _ledger_dollar_guard(metadata)
    if guard:
        return _run_terminal("incomplete", guard, False, "dollar_guard")
    if history and not axial_stop:
        return _run_terminal("completed", "", True, "")
    if _unsearched_counterexample_candidates(metadata):
        return _run_terminal("completed", COUNTEREXAMPLE_BUDGET_STOP, True, "unsearched_counterexample_candidates")
    return _run_terminal("completed", "", True, "")


def _ledger_figures(rows: Sequence[Mapping[str, Any]]) -> tuple[float, float, float, bool]:
    """Known expenditure, possible exposure, unresolved reservations, and unknown flag.

    A reservation is possible exposure while it is open. It is not expenditure.
    A timeout is possible spend. Unknown provider usage stays out of expenditure.
    """
    known = 0.0
    possible = 0.0
    unresolved = 0.0
    unknown = False
    for row in rows:
        status = str(row.get("status") or "")
        reservation = row.get("reservation") if isinstance(row.get("reservation"), Mapping) else {}
        reserved = _number(reservation.get("dollars"))
        settlement = row.get("settlement") if isinstance(row.get("settlement"), Mapping) else {}
        if status == "reserved":
            unresolved += reserved
            possible += reserved
            continue
        if status in {"budget_blocked", "not_sent", "released"}:
            continue
        if status == "timeout" or row.get("timed_out") is True:
            unknown = True
            possible += _number(settlement.get("possible_dollars")) or reserved
            continue
        usage = row.get("provider_usage")
        if usage is None or status == "unknown":
            unknown = True
            possible += _number(settlement.get("possible_dollars")) or reserved
            continue
        spent = _number(settlement.get("dollars"))
        known += spent
        possible += spent
    return known, possible, unresolved, unknown


def restore_spend_from_ledger(metadata: dict[str, Any]) -> dict[str, Any]:
    """Rebuild spend from the ledger. A restart does not zero a recorded attempt.

    Caller-supplied counters captured before the first ledger row stay as a
    baseline. They are prior exposure, not a second copy of the ledger.
    """
    if "exp_baseline_locked" not in metadata:
        metadata["exp_baseline_spent"] = _number(metadata.get("exp_dollars_spent"))
        metadata["exp_baseline_possible"] = _number(metadata.get("exp_possible_dollars"))
        metadata["exp_baseline_locked"] = True
    known, possible, unresolved, unknown = _ledger_figures(_ledger_rows(metadata))
    baseline_spent = _number(metadata.get("exp_baseline_spent"))
    baseline_possible = max(_number(metadata.get("exp_baseline_possible")), baseline_spent)
    metadata["exp_dollars_spent"] = round(baseline_spent + known, 6)
    metadata["exp_possible_dollars"] = round(baseline_possible + possible, 6)
    metadata["exp_unresolved_reservation_dollars"] = round(unresolved, 6)
    if unknown:
        metadata["exp_spend_unknown"] = True
    return metadata


def _exposure(metadata: Mapping[str, Any]) -> float:
    if isinstance(metadata, dict):
        restore_spend_from_ledger(metadata)
    return max(_number(metadata.get("exp_possible_dollars")), _number(metadata.get("exp_dollars_spent")))


def dispatch_spend_gate(
    metadata: Mapping[str, Any],
    stage: str,
    input_estimate: int,
) -> str | None:
    """Stop before a call when the kill guard or the hard cap would be crossed.

    Exposure is settled usage plus open reservations plus timeout possible
    spend. The next reservation prices input and the stage's max output.
    Relation review reads the cap persisted on the experiment spec.
    """
    spec = _experiment_spec(metadata)
    if spec is None:
        return None
    pricing = stage if stage in STAGE_MAX_OUTPUT else "axial_proposal"
    allowance = stage_output_allowance(pricing, spec)
    nxt = _worst_case_call_cost(pricing, input_estimate, allowance)
    exposure = _exposure(metadata)
    if exposure + nxt > HARD_CAP_USD:
        return "hard_cap"
    if exposure + nxt > KILL_GUARD_USD:
        return "kill_guard"
    return None


def _next_attempt_id(metadata: dict[str, Any]) -> str:
    seq = int(metadata.get("exp_attempt_seq") or 0) + 1
    metadata["exp_attempt_seq"] = seq
    return f"exp-{seq}"


def _append_attempt(metadata: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    rows = metadata.get(LEDGER_KEY)
    if not isinstance(rows, list):
        rows = []
        metadata[LEDGER_KEY] = rows
    rows.append(row)
    restore_spend_from_ledger(metadata)
    return row


def reserve_attempt(
    metadata: dict[str, Any],
    stage: str,
    input_estimate: int,
    *,
    payload_fingerprint: str,
    allowance_stage: str | None = None,
    attempt_id: str | None = None,
    evidence_class: str | None = None,
) -> dict[str, Any]:
    """Hold input plus maximum output cost before a billable attempt is sent.

    A refused attempt is ``budget_blocked`` and takes no reservation. An open
    reservation is not expenditure. Provider usage stays null until settlement.
    The output allowance comes from ``stage_output_allowance`` and the
    experiment spec. ``allowance_stage`` selects which stage the helper
    prices, which is how a schema repair keeps the repaired stage's output
    figure while the ledger row stays ``schema_repair``. A caller cannot pass
    a token count.
    """
    spec = _experiment_spec(metadata)
    if spec is None:
        return {"status": "not_applicable", "attempt_id": "", "stage": stage}
    recorded = stage if stage in STAGE_MAX_OUTPUT else "axial_proposal"
    priced = allowance_stage if allowance_stage in STAGE_MAX_OUTPUT else recorded
    allowance = stage_output_allowance(priced, spec)
    estimate = max(0, int(input_estimate))
    # The reservation is the stage ceiling, not the smaller request estimate.
    # Settled usage above this ceiling is an overshoot and is flagged.
    bound_input = max(estimate, REQUEST_INPUT_CAP)
    blocked = dispatch_spend_gate(metadata, priced, bound_input)
    identifier = attempt_id or _next_attempt_id(metadata)
    if blocked:
        return _append_attempt(metadata, {
            "attempt_id": identifier,
            "stage": stage,
            "payload_fingerprint": str(payload_fingerprint),
            "status": "budget_blocked",
            "reason": blocked,
            "estimated_input": estimate,
            "output_allowance": allowance,
            "provider_usage": None,
            "reservation": None,
            "settlement": None,
            "overshoot": None,
            "evidence_class": evidence_class or None,
        })
    dollars = round(_worst_case_call_cost(priced, bound_input, allowance), 6)
    return _append_attempt(metadata, {
        "attempt_id": identifier,
        "stage": stage,
        "payload_fingerprint": str(payload_fingerprint),
        "status": "reserved",
        "reason": "",
        "estimated_input": estimate,
        "output_allowance": allowance,
        "provider_usage": None,
        "reservation": {
            "input_tokens": bound_input,
            "output_tokens": allowance,
            "dollars": dollars,
        },
        "settlement": None,
        "evidence_class": evidence_class or None,
    })


def _find_attempt(metadata: Mapping[str, Any], attempt_id: str) -> dict[str, Any] | None:
    for row in _ledger_rows(metadata):
        if str(row.get("attempt_id") or "") == str(attempt_id):
            return row
    return None


def settle_attempt(
    metadata: dict[str, Any],
    attempt_id: str,
    *,
    usage: Mapping[str, Any] | None = None,
    known: bool = False,
    timed_out: bool = False,
    failed: bool = False,
    released: bool = False,
) -> dict[str, Any] | None:
    """Close one reservation. An estimate is not written as provider usage."""
    if _experiment_spec(metadata) is None:
        return None
    row = _find_attempt(metadata, attempt_id)
    if row is None or str(row.get("status") or "") != "reserved":
        return row
    reservation = row.get("reservation") if isinstance(row.get("reservation"), Mapping) else {}
    reserved = _number(reservation.get("dollars"))
    if released:
        row["status"] = "released"
        row["reason"] = str(row.get("reason") or "not_sent")
        row["provider_usage"] = None
        row["reservation"] = None
        row["settlement"] = None
        restore_spend_from_ledger(metadata)
        return row
    if timed_out:
        row["status"] = "timeout"
        row["timed_out"] = True
        row["reason"] = "timeout"
        row["provider_usage"] = None
        row["settlement"] = {"dollars": None, "possible_dollars": round(reserved, 6), "kind": "timeout"}
        metadata["exp_spend_unknown"] = True
        restore_spend_from_ledger(metadata)
        return row
    if not known:
        row["status"] = "failed" if failed else "unknown"
        row["reason"] = str(row.get("reason") or row["status"])
        row["provider_usage"] = None
        row["settlement"] = {"dollars": None, "possible_dollars": round(reserved, 6), "kind": row["status"]}
        metadata["exp_spend_unknown"] = True
        restore_spend_from_ledger(metadata)
        return row
    in_rate, out_rate = _prices()
    input_n = int((usage or {}).get("input_tokens") or 0)
    output_n = int((usage or {}).get("output_tokens") or 0)
    spent = input_n / 1_000_000 * in_rate + output_n / 1_000_000 * out_rate
    reserved_input = int(reservation.get("input_tokens") or 0)
    reserved_output = int(reservation.get("output_tokens") or 0)
    row["status"] = "settled"
    row["provider_usage"] = {"input_tokens": input_n, "output_tokens": output_n}
    row["settlement"] = {"dollars": round(spent, 6), "possible_dollars": round(spent, 6), "kind": "usage"}
    extra_input = max(0, input_n - reserved_input)
    extra_output = max(0, output_n - reserved_output)
    if extra_input or extra_output:
        row["overshoot"] = {
            "input_tokens": extra_input,
            "output_tokens": extra_output,
            "dollars": round(max(0.0, spent - reserved), 6),
        }
    else:
        row["overshoot"] = None
    restore_spend_from_ledger(metadata)
    return row


def account_call_spend(
    metadata: dict[str, Any],
    stage: str,
    usage: Mapping[str, Any] | None,
    *,
    known: bool,
    timed_out: bool = False,
    input_estimate: int = REQUEST_INPUT_CAP,
) -> None:
    """Settle the open reservation for ``stage``, or record one attempt if none was held.

    A timeout is possible spend. Missing usage stays null and is not expenditure.
    """
    if _experiment_spec(metadata) is None:
        return
    open_row = None
    for row in reversed(_ledger_rows(metadata)):
        if str(row.get("stage") or "") == stage and str(row.get("status") or "") == "reserved":
            open_row = row
            break
    if open_row is None:
        open_row = reserve_attempt(
            metadata,
            stage,
            int(input_estimate),
            payload_fingerprint=_sha({"stage": stage, "unreserved_settlement": int(metadata.get("exp_attempt_seq") or 0)}),
        )
        if str(open_row.get("status") or "") != "reserved":
            return
    settle_attempt(
        metadata,
        str(open_row.get("attempt_id") or ""),
        usage=usage,
        known=known,
        timed_out=timed_out,
        failed=not known and not timed_out,
    )


def payload_fingerprint(payload: Any) -> str:
    return _sha(payload)


def proposal_gate(metadata: Mapping[str, Any], payload: Mapping[str, Any], estimate: int) -> dict[str, Any] | None:
    """Reuse a matching proposal, or refuse when the kill guard would trip.

    None means the caller should send the request.
    """
    procedure = metadata.get("procedure") if isinstance(metadata.get("procedure"), Mapping) else {}
    spec = procedure.get("exp_axial_w1")
    if not isinstance(spec, Mapping) or not spec.get("enabled"):
        return None
    pairs = [row for row in (payload.get("pairs") or []) if isinstance(row, Mapping)]
    if len(pairs) != 1:
        return None
    pair = pairs[0]
    passages = [row for row in (payload.get("passages") or []) if isinstance(row, Mapping)]
    model_name = str(spec.get("model") or "")
    request_fp = proposal_request_fingerprint(
        str(pair.get("from_id") or ""),
        str(pair.get("to_id") or ""),
        evidence=passages,
        model=model_name,
        passage_ids=[str(row.get("passage_id") or "") for row in passages],
    )
    policy_fp = str(spec.get("policy_fingerprint") or policy_fingerprint(model_name))
    ledger = metadata.get("exp_axial_w1_reuse_ledger")
    if not isinstance(ledger, list):
        ledger = []
        if isinstance(metadata, dict):
            metadata["exp_axial_w1_reuse_ledger"] = ledger
    for record in spec.get("reuse") or []:
        if not isinstance(record, Mapping):
            continue
        if _pair_key(record) != _pair_key(pair):
            continue
        request_ok = str(record.get("request_fingerprint") or "") == request_fp
        policy_ok = str(record.get("policy_fingerprint") or "") == policy_fp
        if request_ok and policy_ok:
            ledger.append({
                "from_id": _pair_key(pair)[0],
                "to_id": _pair_key(pair)[1],
                "decision": "accepted",
                "request_fingerprint": request_fp,
                "policy_fingerprint": policy_fp,
            })
            stored = record.get("relationships")
            if not isinstance(stored, list):
                one = record.get("relationship")
                stored = [one] if isinstance(one, Mapping) else []
            drafts = []
            for item in stored:
                if not isinstance(item, Mapping):
                    continue
                draft = dict(item)
                draft.setdefault("from_id", pair.get("from_id"))
                draft.setdefault("to_id", pair.get("to_id"))
                drafts.append(draft)
            return {
                "refused": False,
                "unparsed": False,
                "repair_pending": False,
                "reason": "",
                "parsed": {"relationships": drafts, "nothing_to_propose": not drafts},
                "usage": {},
                "sent": [],
                "audits": [{
                    "kind": "axial_proposal",
                    "status": "reused",
                    "reason": "request_and_policy_fingerprints_match",
                    "messages": [],
                    "parsed": {"relationships": drafts},
                    "usage": {},
                    "estimated_input_tokens": 0,
                    "pairs": [_pair_record(pair)],
                }],
            }
        ledger.append({
            "from_id": _pair_key(pair)[0],
            "to_id": _pair_key(pair)[1],
            "decision": "rejected",
            "request_match": request_ok,
            "policy_match": policy_ok,
            "request_fingerprint": request_fp,
            "policy_fingerprint": policy_fp,
            "passage_ids": [str(row.get("passage_id") or "") for row in passages],
        })
        break
    stop = dispatch_spend_gate(metadata, "axial_proposal", estimate)
    if stop:
        if isinstance(metadata, dict):
            reserve_attempt(
                metadata,
                "axial_proposal",
                int(estimate),
                payload_fingerprint=payload_fingerprint({"pairs": [_pair_record(pair)], "estimate": int(estimate)}),
            )
        return {
            "refused": True,
            "unparsed": False,
            "repair_pending": False,
            "reason": stop,
            "parsed": {},
            "usage": {},
            "sent": [],
            "audits": [{
                "kind": "axial_proposal",
                "status": "not_sent",
                "reason": stop,
                "messages": [],
                "parsed": {},
                "usage": {},
                "estimated_input_tokens": int(estimate),
            }],
        }
    return None


def _pair_record(pair: Mapping[str, Any]) -> dict[str, str]:
    key = _pair_key(pair)
    return {"from_id": key[0], "to_id": key[1]}


def pair_evidence_class(metadata: Mapping[str, Any], pairs: Sequence[Any]) -> str | None:
    """The one class shared by these pairs. Mixed or unknown pairs stay unattributed."""
    spec = _experiment_spec(metadata)
    if spec is None:
        return None
    by_pair = {}
    for row in spec.get("round") or []:
        if isinstance(row, Mapping):
            by_pair[_pair_key(row)] = str(row.get("evidence_class") or row.get("band") or "")
    labels = []
    for pair in pairs or []:
        if not isinstance(pair, Mapping):
            continue
        label = by_pair.get(_pair_key(pair))
        if label:
            labels.append(label)
    unique = {label for label in labels if label}
    if len(unique) == 1:
        return next(iter(unique))
    return None


def note_provider_spend(metadata: dict[str, Any], usage: Mapping[str, Any] | None, *, stage: str = "axial_proposal") -> None:
    """Settlement is recorded at dispatch. This hook must not charge the attempt again."""
    del metadata, usage, stage


def _allowances_for(same: int, lexical: int) -> dict[str, int]:
    calls = workload_calls(same, lexical)
    proposals = int(calls["axial_proposal"])
    retries = int(calls["statement_copy_retry"])
    counters = int(calls["axial_counterexample_required"])
    return {
        "axial_proposal": proposals,
        "statement_copy_retry": retries,
        "axial_counterexample": counters,
        "axial_relation_review": int(calls["axial_relation_review_required"]),
        "axial_saturation_review": int(calls["axial_saturation_review"]),
        "schema_repair": max(0, CODING_CALLS - proposals - retries - counters),
    }


def _core_record() -> dict[str, Any]:
    return {
        "status": "not_requested",
        "reason": "evaluated separately",
        "calls": 0,
        "dollars": 0,
    }


def _close_without_calls(report: dict[str, Any], *, status: str, reason: str) -> dict[str, Any]:
    report["status"] = status
    report["reason"] = reason
    report["model_calls"] = 0
    report["round"] = []
    report["core"] = _core_record()
    report["saturation"] = {"status": "not_applicable", "reason": reason, "calls": 0}
    report["saturation_review"] = {"assessment": None, "rationale": None}
    report["pair_outcomes"] = []
    report["new_spend"] = {
        "calls": 0,
        "input_tokens": 0,
        "dollars": 0,
        "elapsed_seconds": 0,
        "note": "No call was sent. A reservation was not opened.",
    }
    return report


def _empty_scope_status(universe_n: int, draw: Mapping[str, Any]) -> str:
    available = draw.get("available") if isinstance(draw.get("available"), Mapping) else {}
    same_n = int(available.get(CLASS_SAME) or 0)
    lexical_n = int(available.get(CLASS_LEXICAL) or 0)
    if int(universe_n) <= 0 or (same_n == 0 and lexical_n == 0):
        return "no_work"
    return "preflight_blocked"


def _pair_status_rank(status: str) -> int:
    return {
        "budget_blocked": 1,
        "provider_stopped": 1,
        "attempted": 2,
        "failed": 3,
        "empty_response": 4,
        "successfully_examined": 5,
    }.get(status, 0)


def _provider_stop_reason(stop_reason: str, provider_stops: Sequence[Any] | None) -> str:
    """The provider error that skipped a pair, including one a resume cleared.

    The live stop wins. Otherwise the newest proposal-stage history entry is
    used, then any other stored provider error. An empty result means no
    provider stop was recorded.
    """
    if str(stop_reason).startswith("provider_error"):
        return str(stop_reason)
    fallback = ""
    for item in reversed(list(provider_stops or [])):
        if not isinstance(item, Mapping):
            continue
        reason = str(item.get("reason") or "")
        if not reason.startswith("provider_error"):
            continue
        stage = str(item.get("stage") or "")
        if stage in {"", "axial_proposal", "coding", "schema_repair"}:
            return reason
        fallback = fallback or reason
    return fallback


def pair_outcomes(
    round_rows: Sequence[Mapping[str, Any]],
    relationships: Sequence[Any],
    prompt_log: Sequence[Any],
    *,
    reuse_ledger: Sequence[Any] | None = None,
    pair_terminal_status: Mapping[str, Any] | None = None,
    stop_reason: str = "",
    provider_stops: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """One terminal status for every selected pair.

    ``successfully_examined`` is a stored or returned relationship, including
    a reused proposal. A selected pair that produced no relationship used to
    disappear from the examined count. It is now ``empty_response``, ``failed``,
    ``budget_blocked``, or ``attempted``.
    """
    order: list[tuple[str, str]] = []
    classes: dict[tuple[str, str], str] = {}
    for row in round_rows:
        if not isinstance(row, Mapping):
            continue
        key = _pair_key(row)
        if not key[0] or not key[1] or key in classes:
            continue
        classes[key] = str(row.get("evidence_class") or row.get("band") or "")
        order.append(key)
    status: dict[tuple[str, str], str] = {}
    reasons: dict[tuple[str, str], str] = {}
    repair_validated: set[tuple[str, str]] = set()

    def put(key: tuple[str, str], label: str, reason: str) -> None:
        if key not in classes or label not in TERMINAL_PAIR_STATUS:
            return
        current = status.get(key)
        if current is None or _pair_status_rank(label) >= _pair_status_rank(current):
            status[key] = label
            reasons[key] = reason

    def pair_keys(pairs: Sequence[Any]) -> list[tuple[str, str]]:
        found = []
        for pair in pairs:
            if isinstance(pair, Mapping):
                found.append(_pair_key(pair))
        return found

    for row in reuse_ledger or []:
        if isinstance(row, Mapping) and str(row.get("decision") or "") == "accepted":
            put(_pair_key(row), "successfully_examined", "reused")
    budget_reasons = {"kill_guard", "hard_cap", "call_allowance", "token_allowance", "dollar_allowance", "budget"}
    open_pairs: list[tuple[str, str]] = []
    for entry in prompt_log or []:
        if not isinstance(entry, Mapping):
            continue
        kind = str(entry.get("kind") or entry.get("checkpoint") or "")
        entry_pairs = pair_keys(entry.get("pairs") if isinstance(entry.get("pairs"), list) else [])
        if kind == "schema_repair":
            touched = entry_pairs or open_pairs
            entry_status = str(entry.get("status") or "")
            repair_reason = str(entry.get("reason") or "")
            if repair_reason == "schema_repair_allowance_exhausted":
                for key in touched:
                    put(key, "failed", "schema_repair_allowance_exhausted")
                continue
            if entry_status in {"validated", "settled"} or (
                entry_status not in {"not_sent", "omitted", "refused", "parse_failed", "schema_unparsed", "error"}
                and entry.get("parsed")
            ):
                repair_validated.update(key for key in touched if key in classes)
            elif entry_status in {"schema_unparsed", "error", "parse_failed"}:
                for key in touched:
                    why = "parse_failed_after_schema_repair" if key in repair_validated else "parse_failed"
                    put(key, "failed", why)
            continue
        if kind not in {"axial_proposal", "statement_copy_retry"} and entry.get("statement_copy_retry") is not True:
            continue
        if entry_pairs:
            open_pairs = entry_pairs
        entry_status = str(entry.get("status") or "")
        reason = str(entry.get("reason") or "")
        response = entry.get("response") if isinstance(entry.get("response"), Mapping) else {}
        parsed = entry.get("parsed") if isinstance(entry.get("parsed"), Mapping) else {}
        for key in entry_pairs:
            if reason == "schema_repair_allowance_exhausted" or reason.startswith("provider_error_"):
                put(key, "failed", reason)
            elif entry_status in {"not_sent", "omitted", "refused", "deferred"} and reason in budget_reasons:
                put(key, "budget_blocked", reason or "budget_blocked")
            elif entry_status == "reused":
                put(key, "successfully_examined", "reused")
            elif entry_status in {"schema_unparsed", "error", "parse_failed"}:
                if not str(reasons.get(key) or "").startswith("provider_error_"):
                    why = "parse_failed_after_schema_repair" if key in repair_validated else "parse_failed"
                    put(key, "failed", why)
            elif response.get("nothing_to_propose") is True or parsed.get("nothing_to_propose") is True:
                put(key, "empty_response", "nothing_to_propose")
            elif entry_status not in {"omitted", "deferred", "refused", "not_sent"}:
                put(key, "attempted", "call_sent")
    stored = pair_terminal_status if isinstance(pair_terminal_status, Mapping) else {}
    for label, value in stored.items():
        parts = str(label).split("|")
        if len(parts) != 2:
            continue
        if str(value) == "nothing_to_propose":
            key = (parts[0], parts[1]) if parts[0] <= parts[1] else (parts[1], parts[0])
            put(key, "empty_response", "nothing_to_propose")
    for row in relationships:
        if not isinstance(row, Mapping) or row.get("synthetic"):
            continue
        key = _pair_key(row)
        if key in classes:
            put(key, "successfully_examined", reasons.get(key) if reasons.get(key) == "reused" else "relationship_recorded")
    # A provider stop is applied before the allowance default. A resume clears
    # the live stop and leaves the error in history; that history is the reason.
    # An explicit budget stop keeps its own reason.
    provider_reason = "" if stop_reason in budget_reasons else _provider_stop_reason(stop_reason, provider_stops)
    if provider_reason:
        for key in order:
            if key not in status:
                put(key, "provider_stopped", provider_reason)
    if stop_reason in budget_reasons or any(value == "budget_blocked" for value in status.values()):
        for key in order:
            if key not in status:
                put(key, "budget_blocked", stop_reason if stop_reason in budget_reasons else "budget_blocked")
    for key in order:
        if key not in status:
            put(key, "budget_blocked", stop_reason if stop_reason in budget_reasons else "call_allowance")
    for key in order:
        if status.get(key) == "failed" and key in repair_validated and reasons.get(key) == "parse_failed":
            reasons[key] = "parse_failed_after_schema_repair"
    rows = []
    for key in order:
        rows.append({
            "from_id": key[0],
            "to_id": key[1],
            "evidence_class": classes[key],
            "status": status.get(key) or "failed",
            "reason": reasons.get(key) or "parse_failed",
        })
    return rows


def _counterexample_calls_by_class(
    prompt_log: Sequence[Any],
    relationships: Sequence[Any],
    round_rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    by_pair = {}
    for row in round_rows:
        if isinstance(row, Mapping):
            by_pair[_pair_key(row)] = str(row.get("evidence_class") or row.get("band") or "")
    by_relationship = {}
    for row in relationships:
        if isinstance(row, Mapping) and row.get("relationship_id"):
            by_relationship[str(row.get("relationship_id"))] = by_pair.get(_pair_key(row), "")
    counts = {CLASS_SAME: 0, CLASS_LEXICAL: 0}
    for entry in prompt_log or []:
        if not isinstance(entry, Mapping) or str(entry.get("kind") or "") != "axial_counterexample":
            continue
        if str(entry.get("status") or "") in {"not_sent", "omitted", "refused", "reused", "deferred"}:
            continue
        text = json.dumps(entry.get("messages") or [], ensure_ascii=False, default=str)
        evidence_class = ""
        for relationship_id, label in by_relationship.items():
            if relationship_id and relationship_id in text:
                evidence_class = label
                break
        if evidence_class in counts:
            counts[evidence_class] += 1
    return counts


def _optional_text(value: Any) -> str | None:
    """A returned string, or null. An empty string is not a value."""
    if isinstance(value, str) and value.strip():
        return value
    return None


def persist_saturation_review(metadata: dict[str, Any]) -> dict[str, Any]:
    """Copy the saturation assessment and rationale onto metadata.

    ``model_saturation`` is the live record and is not what a stored report
    keeps. This copy is. A later report reads it when the live record is
    absent. A missing assessment or rationale stays null.
    """
    model = metadata.get("model_saturation") if isinstance(metadata.get("model_saturation"), Mapping) else None
    existing = metadata.get("exp_saturation_review") if isinstance(metadata.get("exp_saturation_review"), Mapping) else None
    source = model if model is not None else existing
    record = {
        "assessment": None if source is None else _optional_text(source.get("assessment")),
        "rationale": None if source is None else _optional_text(source.get("rationale")),
    }
    metadata["exp_saturation_review"] = record
    return record


def _saved_saturation(metadata: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The live saturation record, or the copy stored for a later report."""
    model = metadata.get("model_saturation")
    if isinstance(model, Mapping):
        return model
    saved = metadata.get("exp_saturation_review")
    if isinstance(saved, Mapping):
        return saved
    return None


def saturation_record(
    metadata: Mapping[str, Any],
    ledger: Sequence[Mapping[str, Any]],
    *,
    interrupted: bool = False,
    interrupt_kind: str = "",
) -> dict[str, Any]:
    """The planned saturation review ran, or the report says why it did not."""
    rows = [row for row in ledger if str(row.get("stage") or "") == "axial_saturation_review"]
    blocked = [row for row in rows if str(row.get("status") or "") == "budget_blocked"]
    dispatched = [row for row in rows if str(row.get("status") or "") in DISPATCHED_ATTEMPT]
    human = metadata.get("researcher_saturation") if isinstance(metadata.get("researcher_saturation"), Mapping) else None
    source = _saved_saturation(metadata)
    assessment = None if source is None else _optional_text(source.get("assessment"))
    rationale = None if source is None else _optional_text(source.get("rationale"))
    live_model = isinstance(metadata.get("model_saturation"), Mapping)
    if dispatched or live_model or assessment is not None or rationale is not None:
        return {
            "status": "executed",
            "reason": assessment,
            "calls": len(dispatched),
            "actor": "llm",
        }
    if human:
        return {
            "status": "executed",
            "reason": str(human.get("decision") or ""),
            "calls": 0,
            "actor": str(human.get("actor") or "human"),
        }
    if blocked:
        return {"status": "blocked", "reason": str(blocked[-1].get("reason") or "blocked"), "calls": 0}
    stop = str(metadata.get("decision_stop") or metadata.get("axial_stop") or "")
    if stop in {"kill_guard", "hard_cap", "call_allowance", "token_allowance"}:
        return {"status": "blocked", "reason": stop, "calls": 0}
    if interrupted and interrupt_kind == "thematic_saturation":
        return {"status": "not_applicable", "reason": "awaiting_saturation_resume", "calls": 0}
    if interrupted:
        return {"status": "not_applicable", "reason": "run_interrupted_before_saturation", "calls": 0}
    return {"status": "not_applicable", "reason": "saturation_review_did_not_run", "calls": 0}


def ledger_measured_spend(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Tokens and dollars from every dispatched attempt. Unknown usage stays null."""
    input_tokens = 0
    output_tokens = 0
    dollars = 0.0
    saw = False
    for row in rows:
        if str(row.get("status") or "") not in DISPATCHED_ATTEMPT:
            continue
        saw = True
        usage = row.get("provider_usage")
        settlement = row.get("settlement") if isinstance(row.get("settlement"), Mapping) else {}
        if not isinstance(usage, Mapping) or settlement.get("dollars") is None:
            return {"input_tokens": None, "output_tokens": None, "dollars": None}
        input_tokens += int(usage.get("input_tokens") or 0)
        output_tokens += int(usage.get("output_tokens") or 0)
        dollars += float(settlement["dollars"])
    if not saw:
        return {"input_tokens": 0, "output_tokens": 0, "dollars": 0.0}
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "dollars": round(dollars, 6),
    }


def _empty_class_spend() -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "dollars": 0.0,
        "possible_dollars": 0.0,
        "unknown": False,
        "settled": {"input_tokens": 0, "output_tokens": 0, "dollars": 0.0},
    }


def ledger_class_spend(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Settled and possible spend by pair class, plus an unattributed bucket.

    A bucket that contains an attempt with unknown usage has null tokens and
    dollars. Settled usage and possible spend stay on the bucket and add up
    across buckets. A run with no dispatched attempt returns null.
    """
    buckets = {
        CLASS_SAME: _empty_class_spend(),
        CLASS_LEXICAL: _empty_class_spend(),
        "unattributed": _empty_class_spend(),
    }
    saw = False
    for row in rows:
        if str(row.get("status") or "") not in DISPATCHED_ATTEMPT:
            continue
        saw = True
        label = str(row.get("evidence_class") or "")
        if label not in {CLASS_SAME, CLASS_LEXICAL}:
            label = "unattributed"
        bucket = buckets[label]
        usage = row.get("provider_usage") if isinstance(row.get("provider_usage"), Mapping) else None
        settlement = row.get("settlement") if isinstance(row.get("settlement"), Mapping) else {}
        known = usage is not None and settlement.get("dollars") is not None
        if not known:
            bucket["unknown"] = True
            possible = settlement.get("possible_dollars")
            if possible is None:
                reservation = row.get("reservation") if isinstance(row.get("reservation"), Mapping) else {}
                possible = reservation.get("dollars")
            bucket["possible_dollars"] = round(bucket["possible_dollars"] + _number(possible), 6)
            continue
        settled = bucket["settled"]
        settled["input_tokens"] += int(usage.get("input_tokens") or 0)
        settled["output_tokens"] += int(usage.get("output_tokens") or 0)
        settled["dollars"] = round(settled["dollars"] + float(settlement["dollars"]), 6)
    if not saw:
        return None
    for bucket in buckets.values():
        settled = bucket["settled"]
        if bucket["unknown"]:
            bucket["input_tokens"] = None
            bucket["output_tokens"] = None
            bucket["dollars"] = None
        else:
            bucket["input_tokens"] = settled["input_tokens"]
            bucket["output_tokens"] = settled["output_tokens"]
            bucket["dollars"] = settled["dollars"]
    return buckets


def experiment_allowance_report(metadata: Mapping[str, Any], prompt_log: Sequence[Any]) -> dict[str, Any]:
    """Schema repairs are their own stage. No reserved stage is over 100% consumed."""
    reserved_source = metadata.get("allowance_reserved") if isinstance(metadata.get("allowance_reserved"), Mapping) else {}
    spec = _experiment_spec(metadata)
    allowances = spec.get("allowances") if isinstance(spec, Mapping) and isinstance(spec.get("allowances"), Mapping) else {}
    reserved = dict(reserved_source)
    if "schema_repair" not in reserved and allowances.get("schema_repair") is not None:
        reserved["schema_repair"] = int(allowances["schema_repair"])
    consumed = {name: 0 for name in (
        "axial_proposal",
        "statement_copy_retry",
        "schema_repair",
        "axial_counterexample",
        "axial_relation_review",
        "axial_saturation_review",
    )}
    for row in prompt_log or []:
        if not isinstance(row, Mapping):
            continue
        status = str(row.get("status") or "")
        if status in {"omitted", "deferred", "refused", "not_sent", "reused"}:
            continue
        kind = str(row.get("kind") or row.get("checkpoint") or "")
        if kind == "schema_repair" or row.get("repairs_kind"):
            if kind == "schema_repair":
                consumed["schema_repair"] += 1
                continue
        if row.get("statement_copy_retry") is True or kind == "statement_copy_retry":
            consumed["statement_copy_retry"] += 1
        elif kind == "axial_proposal":
            consumed["axial_proposal"] += 1
        elif kind == "axial_counterexample":
            consumed["axial_counterexample"] += 1
        elif kind in {"axial_relation_review", "axial_saturation_review"} or row.get("checkpoint") in {
            "axial_relation_review",
            "axial_saturation_review",
        }:
            name = kind if kind in consumed else str(row.get("checkpoint") or "")
            if name in consumed:
                consumed[name] += 1
    stages = []
    for name, used in consumed.items():
        reserved_n = None if reserved.get(name) is None else int(reserved.get(name))
        stages.append({
            "stage": name,
            "reserved": reserved_n,
            "consumed": used,
            "within_allowance": reserved_n is None or used <= reserved_n,
        })
    return {"stages": stages, "within_allowance": all(row["within_allowance"] for row in stages)}


def _overshoot_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    flagged = []
    for row in rows:
        overshoot = row.get("overshoot")
        if not isinstance(overshoot, Mapping):
            continue
        flagged.append({
            "attempt_id": row.get("attempt_id"),
            "stage": row.get("stage"),
            "overshoot": dict(overshoot),
        })
    if not flagged:
        return None
    return {"attempts": len(flagged), "rows": flagged}


def spend_from_ledger(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Expenditure is settled known usage. Reservations and estimates are not."""
    if isinstance(metadata, dict):
        restore_spend_from_ledger(metadata)
    rows = _ledger_rows(metadata)
    dispatched = [row for row in rows if str(row.get("status") or "") in DISPATCHED_ATTEMPT]
    unknown = bool(metadata.get("exp_spend_unknown"))
    return {
        "calls": len(dispatched),
        "input_tokens": None if any(row.get("provider_usage") is None for row in dispatched) else sum(
            int((row.get("provider_usage") or {}).get("input_tokens") or 0) for row in dispatched
        ),
        "dollars": None if unknown else metadata.get("exp_dollars_spent"),
        "possible_dollars": metadata.get("exp_possible_dollars"),
        "unresolved_reservation_dollars": metadata.get("exp_unresolved_reservation_dollars"),
        "note": (
            "calls counts dispatched attempts. A reservation is not expenditure. "
            "An estimate is not usage. A timeout is possible spend and leaves dollars null. "
            "A resumed result is not a new attempt. "
            "possible_dollars is total exposure, including settled spend. "
            "metrics.overall.unknown_possible_dollars is only the unknown part."
        ),
    }


def exp_axial_w1(
    source: Mapping[str, Any],
    model: Any,
    *,
    history_path: str | Path,
    frozen_fingerprints: Mapping[str, Any],
    baseline_core: Mapping[str, Any] | None = None,
    token_prices: Mapping[str, Any] | None = None,
    seed: int | None = None,
    commit: str | None = None,
    stream: bool = False,
    stream_total_timeout_seconds: float | None = None,
    request_timeout: float | None = None,
    pair_list_path: str | Path | None = None,
    model_identity: Mapping[str, Any] | None = None,
    colab_overlay: Mapping[str, Any] | None = None,
    **axial_kwargs: Any,
) -> dict[str, Any]:
    """Run the experiment offline against the caller's model.

    The default axial entry point is not this function. Focused coding is not
    called. A fingerprint mismatch raises before a model call. ``stream``
    defaults to false. Turning it on changes the model fingerprint.

    ``request_timeout`` is the client timeout, read from
    ``EXPERIMENT_REQUEST_TIMEOUT`` when omitted. Off stream, it is also the
    elapsed limit. On stream, it is only the idle gap between chunks, including
    the wait for response headers. An omitted ``stream_total_timeout_seconds``
    is 900 seconds. The run refuses to start when that ceiling is not greater
    than the idle gap.

    ``pair_list_path`` is opt-in. Omit it and the executed round stays
    ``select_unexamined_draw``. Set it to a local JSON file of the active
    draw counts and that file is the round. A bad file raises before a model
    call. ``frozen_fingerprints`` may be the five base keys, a legacy
    candidate manifest, or a complete structured freeze. Verification uses
    :func:`verify_frozen_inputs`. A complete freeze must pin draw mode, the
    pair-list digest, and the examined-history digest. An older freeze still
    starts when the pins it records match, and the report does not call that
    fully verified.
    """
    if int(axial_kwargs.get("pattern_min_cases", PATTERN_MIN_CASES) or PATTERN_MIN_CASES) != PATTERN_MIN_CASES:
        raise AxialError("exp-axial-w1 does not change pattern_min_cases.")
    if bool(axial_kwargs.get("one_document_one_respondent", False)):
        raise AxialError("exp-axial-w1 keeps one_document_one_respondent off.")
    verified = verify_frozen_inputs(
        frozen_fingerprints,
        source,
        model,
        history_path=history_path,
        pair_list_path=pair_list_path,
        seed=seed,
        commit=commit,
        stream=bool(stream),
        request_timeout=request_timeout,
        stream_total_timeout_seconds=stream_total_timeout_seconds,
        model_identity=model_identity,
        colab_overlay=colab_overlay,
        prepare=True,
    )
    runtime = verified["runtime"]
    idle = float(runtime["idle"])
    streaming = bool(runtime["streaming"])
    if streaming:
        total = float(runtime["stream_total_timeout_seconds"])
        axial_kwargs["axial_request_timeout"] = total
        axial_kwargs["idle_timeout"] = idle
        axial_kwargs["idle_timeout_enforced"] = True
    else:
        axial_kwargs["axial_request_timeout"] = idle
    sdk_max_retries = runtime["sdk_max_retries"]
    sampling = runtime["sampling"]
    run_timeout = runtime["timeout"]
    seed = int(runtime["seed"])
    history = verified["history"]
    compared = verified["compared"]
    current = {name: compared[name] for name in _REQUIRED_FINGERPRINTS}
    fingerprints = dict(verified["fingerprints"])
    freeze_verification = {
        "kind": verified["kind"],
        "fully_verified": verified["fully_verified"],
        "missing_pins": list(verified["missing_pins"]),
        "checked_pins": list(verified["checked_pins"]),
        "note": verified["note"],
    }
    from automated_grounded_theory.relationship_tiers import selection_restricts_to_raised

    book = _as_book(source.get("codebook"))
    meta = source.get("metadata") if isinstance(source.get("metadata"), Mapping) else {}
    if source.get("raised_code_ids") is not None and "raised_code_ids" not in meta:
        meta = dict(meta)
        meta["raised_code_ids"] = list(source.get("raised_code_ids") or [])
    category_ids = list(book)
    restricted = selection_restricts_to_raised(meta)
    if restricted:
        raised = {str(item) for item in (meta.get("raised_code_ids") or [])}
        category_ids = [item for item in category_ids if item in raised]
    evidence = classify_pair_evidence(
        category_ids,
        source.get("passages") or [],
        source.get("segments") or [],
        book,
        pattern_min_cases=PATTERN_MIN_CASES,
    )
    universe_n = len(category_ids)
    relation_cap = persisted_relation_review_output_cap(
        resolve_relation_review_output_cap(configured_completion_cap(model))
    )
    reduction = reduce_scope(
        token_prices,
        core_candidates=universe_n,
        relation_review_output_cap=relation_cap,
    )
    explicit = None
    if pair_list_path is None:
        draw = select_unexamined_draw(evidence, history["examined_pairs"], seed=int(seed))
    else:
        scope = reduction["reduced_scope"]
        explicit = resolve_explicit_pair_list(
            pair_list_path,
            evidence,
            history["examined_pairs"],
            same_count=int(scope["same_respondent"]),
            lexical_count=int(scope["lexical_cross_case"]),
            seed=int(seed),
        )
        draw = explicit["draw"]
    report = {
        "experiment": EXPERIMENT_ID,
        "seed": int(seed),
        "history_path": history["path"],
        "historical_expenditure": history["historical_expenditure"],
        "preflight": reduction,
        "universe": {
            "codebook_codes": len(book),
            "raised_codes": universe_n if restricted else None,
            "restricted_to_raised": restricted,
            "pair_universe": universe_n * (universe_n - 1) // 2,
            "same_respondent_unexamined": (draw.get("available") or {}).get(CLASS_SAME),
            "lexical_unexamined": (draw.get("available") or {}).get(CLASS_LEXICAL),
            "note": "pair_universe is raised_codes * (raised_codes - 1) / 2 when the selection limits the pool, otherwise the codebook size.",
        },
        "draw": {
            key: draw[key]
            for key in ("status", "reason", "shortfall", "available", "seed", "lexical_eligibility")
            if key in draw
        },
        "draw_method": DRAW_MODE_SEEDED if explicit is None else DRAW_MODE_EXPLICIT,
        "new_spend": {"calls": 0, "input_tokens": 0, "dollars": 0, "elapsed_seconds": 0},
        "core": _core_record(),
        "sdk_max_retries": sdk_max_retries,
        "timeout": run_timeout,
        "temperature_override": sampling["temperature_override"],
        "fingerprints": fingerprints,
        "freeze_verification": freeze_verification,
        "examined_history_sha256": fingerprints["examined_history_sha256"],
    }
    if explicit is not None:
        report["draw_mode"] = DRAW_MODE_EXPLICIT
        report["pair_list_sha256"] = explicit["pair_list_sha256"]
        report["pair_list_path"] = explicit["path"]
    del baseline_core
    if draw["status"] != "selected":
        reason = str(draw.get("reason") or "class_shortfall")
        return _close_without_calls(report, status=_empty_scope_status(universe_n, draw), reason=reason)
    scope = reduction["reduced_scope"]
    if reduction["reduced"]["fits"] is not True:
        return _close_without_calls(report, status="preflight_blocked", reason="workload_does_not_fit")
    if explicit is None:
        direct = select_unexamined_draw(
            evidence,
            history["examined_pairs"],
            seed=int(seed),
            same_count=int(scope["same_respondent"]),
            lexical_count=int(scope["lexical_cross_case"]),
        )
    else:
        direct = draw
    if direct["status"] != "selected":
        report["draw"] = {
            key: direct[key]
            for key in ("status", "reason", "shortfall", "available", "seed", "lexical_eligibility")
            if key in direct
        }
        return _close_without_calls(
            report,
            status=_empty_scope_status(universe_n, direct),
            reason=str(direct.get("reason") or "class_shortfall"),
        )
    chosen = _with_original_cases(list(direct.get("round") or []), _endpoint_cases({**source, "codebook": book}))
    if explicit is None:
        report["executed_draw"] = {
            "method": DRAW_MODE_SEEDED,
            "seed": int(seed),
            "lexical_eligibility": direct.get("lexical_eligibility"),
            "note": (
                "The executed round is a seeded sample of the fitting scope. "
                "It is not a prefix of the 16+8 sample."
            ),
        }
    else:
        report["executed_draw"] = {
            "method": DRAW_MODE_EXPLICIT,
            "seed": int(seed),
            "pair_list_sha256": explicit["pair_list_sha256"],
            "lexical_eligibility": direct.get("lexical_eligibility"),
            "note": (
                "The executed round is the supplied pair list of the fitting scope. "
                "It is not a seeded sample. draw_mode explicit_pair_list and "
                "pair_list_sha256 distinguish it from a blind random discovery run."
            ),
        }
    allowances = _allowances_for(scope["same_respondent"], scope["lexical_cross_case"])
    spec = {
        "id": EXPERIMENT_ID,
        "enabled": True,
        "seed": int(seed),
        "round": chosen,
        "allowances": allowances,
        "reuse": history["reuse"],
        "model": describe_model(model),
        "policy_fingerprint": policy_fingerprint(model),
        "token_prices": dict(FROZEN_TOKEN_PRICES),
        "hard_cap_usd": HARD_CAP_USD,
        "kill_guard_usd": KILL_GUARD_USD,
        "provider_max_attempts": 1,
        "provider_retries": "disabled",
        "sdk_max_retries": sdk_max_retries,
        "timeout": run_timeout,
        "provider_retry_note": (
            "Provider retries and the chat model's max_retries are 0. "
            "Quote-copy retries and schema repairs are dispatched through the accounted pool."
        ),
        "examined_history_sha256": fingerprints["examined_history_sha256"],
        "fingerprints": dict(fingerprints),
        "freeze_kind": freeze_verification["kind"],
    }
    if explicit is not None:
        spec["draw_mode"] = DRAW_MODE_EXPLICIT
        spec["pair_list_sha256"] = explicit["pair_list_sha256"]
    if relation_cap is not None:
        spec["relation_review_output_cap"] = relation_cap
    axial_kwargs.pop("provider_max_attempts", None)
    started = time.perf_counter()
    result = axial_code(
        source,
        model,
        seed=int(seed),
        max_axial_review_calls=CODING_CALLS,
        max_axial_review_tokens=CODING_TOKENS,
        axial_token_budget=REQUEST_INPUT_CAP,
        pattern_min_cases=PATTERN_MIN_CASES,
        one_document_one_respondent=False,
        batch_size=1,
        examined_pairs=history["examined_pairs"],
        max_decision_calls=int(allowances["axial_relation_review"]),
        provider_max_attempts=1,
        experiment=spec,
        **{key: value for key, value in axial_kwargs.items() if key not in {"max_decision_calls", "provider_max_attempts"}},
    )
    elapsed = time.perf_counter() - started
    relationships = list(result.relationships or [])
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    if isinstance(metadata, dict):
        restore_spend_from_ledger(metadata)
    ledger = _ledger_rows(metadata)
    outcomes = pair_outcomes(
        chosen,
        relationships,
        list(result.prompt_log or []),
        reuse_ledger=list(metadata.get("exp_axial_w1_reuse_ledger") or []),
        pair_terminal_status=metadata.get("pair_terminal_status") if isinstance(metadata.get("pair_terminal_status"), Mapping) else {},
        stop_reason=str(metadata.get("axial_stop") or metadata.get("decision_stop") or ""),
        provider_stops=[item for item in (metadata.get("provider_error_history") or []) if isinstance(item, dict)],
    )
    metrics = build_metrics(
        round_rows=chosen,
        relationships=relationships,
        prompt_log=list(result.prompt_log or []),
        elapsed_seconds=elapsed,
        token_prices=FROZEN_TOKEN_PRICES,
    )
    judgments = []
    relationship_class = {}
    for row in chosen:
        relationship_class[_pair_key(row)] = str(row.get("evidence_class") or row.get("band") or "")
    for row in relationships:
        if not isinstance(row, Mapping) or row.get("synthetic"):
            continue
        evidence_class = relationship_class.get(_pair_key(row), "")
        for verdict in row.get("counterexamples") or []:
            if isinstance(verdict, Mapping) and not verdict.get("synthetic"):
                judgments.append({**dict(verdict), "from_id": row.get("from_id"), "to_id": row.get("to_id"), "evidence_class": evidence_class})
    call_counts = _counterexample_calls_by_class(list(result.prompt_log or []), relationships, chosen)
    relevance = counterexample_relevance_by_class(judgments, chosen, calls_by_class=call_counts)
    for name in (CLASS_SAME, CLASS_LEXICAL):
        detail = relevance.get(name) if isinstance(relevance.get(name), Mapping) else {}
        metrics["by_class"][name]["counterexample_calls"] = detail.get("calls")
        metrics["by_class"][name]["counterexample_returned"] = detail.get("returned_assessments")
        metrics["by_class"][name]["counterexample_relevant"] = detail.get("relevant_assessments")
        metrics["by_class"][name]["counterexample_relevant_unfiltered"] = detail.get("relevant_unfiltered")
        metrics["by_class"][name]["counterexample_valid_test_false"] = detail.get("valid_test_false")
        metrics["by_class"][name]["counterexample_valid_test_missing"] = detail.get("valid_test_missing")
        metrics["by_class"][name]["counterexample_relevance"] = detail.get("counterexample_relevance")
        metrics["by_class"][name]["counterexample_relevance_unfiltered"] = detail.get("counterexample_relevance_unfiltered")
    overall_detail = relevance.get("overall") if isinstance(relevance.get("overall"), Mapping) else {}
    metrics["overall"]["counterexample_calls"] = overall_detail.get("calls")
    metrics["overall"]["counterexample_returned"] = overall_detail.get("returned_assessments")
    metrics["overall"]["counterexample_relevant"] = overall_detail.get("relevant_assessments")
    metrics["overall"]["counterexample_relevant_unfiltered"] = overall_detail.get("relevant_unfiltered")
    metrics["overall"]["counterexample_valid_test_false"] = overall_detail.get("valid_test_false")
    metrics["overall"]["counterexample_valid_test_missing"] = overall_detail.get("valid_test_missing")
    metrics["overall"]["counterexample_relevance"] = overall_detail.get("counterexample_relevance")
    metrics["overall"]["counterexample_relevance_unfiltered"] = overall_detail.get("counterexample_relevance_unfiltered")
    examined = sum(1 for row in outcomes if row.get("status") == "successfully_examined")
    metrics["overall"]["new_pairs_examined"] = examined
    metrics["overall"]["selected_pairs"] = len(outcomes)
    by_status: dict[str, int] = {}
    for row in outcomes:
        by_status[str(row.get("status") or "")] = by_status.get(str(row.get("status") or ""), 0) + 1
    spend = spend_from_ledger(metadata)
    spend["elapsed_seconds"] = round(elapsed, 6)
    blocked = [
        row for row in ledger
        if str(row.get("status") or "") == "budget_blocked" and str(row.get("stage") or "") != "axial_proposal"
    ]
    if isinstance(metadata, dict):
        saturation_review = persist_saturation_review(metadata)
    else:
        saturation_review = {"assessment": None, "rationale": None}
    report.update({
        "status": (
            "interrupted" if result.interrupted
            else "incomplete" if str(metadata.get("axial_stop") or "").startswith("provider_error")
            else "completed"
        ),
        "round": chosen,
        "allowances": allowances,
        "reuse_ledger": list(metadata.get("exp_axial_w1_reuse_ledger") or []),
        "attempt_ledger": ledger,
        "pair_outcomes": outcomes,
        "pair_coverage": {
            "selected": len(outcomes),
            "successfully_examined": examined,
            "by_status": by_status,
            "note": (
                "new_pairs_examined counts successfully_examined pairs. "
                "A selected pair with no relationship previously disappeared from that count. "
                "It now has a terminal status: attempted, empty_response, failed, or budget_blocked."
            ),
        },
        "metrics": metrics,
        "counterexamples": overall_detail,
        "core": _core_record(),
        "saturation_review": saturation_review,
        "exp_saturation_review": saturation_review,
        "saturation": saturation_record(
            metadata,
            ledger,
            interrupted=bool(result.interrupted) and not metadata.get("researcher_saturation"),
            interrupt_kind=str((result.interrupt_payload or {}).get("kind") or "") if isinstance(result.interrupt_payload, Mapping) else "",
        ),
        "guard_exhaustion": None if not blocked else {
            "stage": blocked[-1].get("stage"),
            "reason": blocked[-1].get("reason"),
            "attempt_id": blocked[-1].get("attempt_id"),
            "during_execution": True,
        },
        "result": result,
        "new_spend": spend,
        "provider_retries": "disabled",
        "provider_max_attempts": 1,
        "sdk_max_retries": sdk_max_retries,
        "timeout": run_timeout,
        "reservation_overshoot": _overshoot_report(ledger),
    })
    measured = ledger_measured_spend(ledger)
    metrics["overall"]["input_tokens"] = measured["input_tokens"]
    metrics["overall"]["output_tokens"] = measured["output_tokens"]
    metrics["overall"]["dollars"] = measured["dollars"]
    class_spend = ledger_class_spend(ledger)
    if class_spend is not None:
        for name in (CLASS_SAME, CLASS_LEXICAL):
            metrics["by_class"][name]["input_tokens"] = class_spend[name]["input_tokens"]
            metrics["by_class"][name]["output_tokens"] = class_spend[name]["output_tokens"]
            metrics["by_class"][name]["dollars"] = class_spend[name]["dollars"]
            metrics["by_class"][name]["settled_spend"] = dict(class_spend[name]["settled"])
            metrics["by_class"][name]["unknown_possible_dollars"] = class_spend[name]["possible_dollars"]
        unattributed = dict(class_spend["unattributed"])
        unattributed["settled_spend"] = dict(unattributed["settled"])
        unattributed["unknown_possible_dollars"] = unattributed["possible_dollars"]
        metrics["unattributed"] = unattributed
        metrics["overall"]["settled_spend"] = {
            "input_tokens": sum(class_spend[name]["settled"]["input_tokens"] for name in class_spend),
            "output_tokens": sum(class_spend[name]["settled"]["output_tokens"] for name in class_spend),
            "dollars": round(sum(class_spend[name]["settled"]["dollars"] for name in class_spend), 6),
        }
        metrics["overall"]["unknown_possible_dollars"] = round(
            sum(class_spend[name]["possible_dollars"] for name in class_spend),
            6,
        )
    review = relation_review_left_proposed(relationships, chosen)
    metrics["overall"]["left_proposed"] = review["left_proposed"]
    for name in (CLASS_SAME, CLASS_LEXICAL):
        metrics["by_class"][name]["left_proposed"] = review["by_class"][name]["left_proposed"]
    report["metrics"] = metrics
    report["relation_review"] = review
    report["allowance_accounting"] = experiment_allowance_report(metadata, list(result.prompt_log or []))
    history = [item for item in (metadata.get("provider_error_history") or []) if isinstance(item, dict)]
    if result.interrupted:
        report["status"] = "interrupted"
        report["stop"] = str(metadata.get("stop") or "")
        report["complete"] = False
        report["stop_detail"] = ""
    else:
        rename_legacy_unsearched_counterexample_budget(metadata, relationships)
        terminal = experiment_run_status(metadata)
        report["status"] = terminal["status"]
        report["stop"] = terminal["stop"]
        report["complete"] = terminal["complete"]
        report["stop_detail"] = terminal["stop_detail"]
        if terminal["status"] == "incomplete" and terminal["stop"]:
            report["reason"] = terminal["stop"]
    report["provider_error_history"] = history
    if measured["dollars"] is not None:
        report["new_spend"]["dollars"] = measured["dollars"]
        report["new_spend"]["input_tokens"] = measured["input_tokens"]
    return report
