"""Serving-endpoint provenance capture at the OpenRouter provider boundary.

Per-response serving-endpoint provenance for OpenRouter runs. OpenRouter's
response body carries a ``provider`` field naming the upstream endpoint that
served each call (e.g. "Z.AI", "AtlasCloud"). The run records only the served
MODEL identity (``model_used``/``turn_models``), so the provider pin's own
documented confound (TEXT_AUDIT content-audit layers on the z-ai/baidu/
siliconflow/gmicloud endpoints — see the ``model_args`` block of
``configs/glm-5.3.yaml``) cannot be
stratified by serving endpoint. This module records it per call.

What inspect-ai 0.3.287 captures (verified in the installed source and
in a live run log):

* ``model_output_from_openai`` (``inspect_ai/model/_openai.py`` ~line 1170)
  copies only model/choices/usage/``response_id`` into ``ModelOutput`` —
  ``ModelOutput.metadata`` (``inspect_ai/model/_model_output.py`` ~line 304)
  stays ``None`` on the OpenRouter path, so the response's ``provider`` never
  reaches ``ModelOutput`` or the ModelEvent's ``output``.
* The raw response survives ONLY in ``ModelEvent.call.response``:
  ``OpenAICompatibleAPI.generate`` records ``completion.model_dump()``
  (``openai_compatible.py``), and the OpenAI SDK keeps unknown body fields
  (``openai/_models.py``: ``model_config = ConfigDict(extra="allow")``, so
  ``provider`` lives in ``model_extra`` / attribute access and is included by
  ``model_dump()``). Verified in a live MiMo run log: the model event has
  ``call.response.provider == "Xiaomi"`` alongside ``id``/``created``.
  ``call`` retention is not a contract we want to hang the record on.

Route chosen: a tiny wrap of ``OpenRouterAPI.generate`` (the response ->
(ModelOutput, ModelCall) boundary) that copies the response's ``provider``
into ``ModelOutput.metadata["served_provider"]`` plus the cheap request
identity (``response_id``, ``response_created``) from the same raw response.
This mirrors inspect's OWN post-hoc pattern at the same seam
(``_apply_cache_creation_usage`` in ``_providers/openrouter.py``). Metadata
rides on ``ModelOutput``, so every recorder (ReAct
``_record_response_evidence``, bridge ``_BridgePhaseController`` scans,
``cli_refusal_evidence``) and every serialized ModelEvent sees it uniformly.

Null contract: when the response carries no ``provider`` (some routes do not
return it), ``served_provider`` is recorded as ``None`` — never inferred from
the request's provider pin or the model name.

Defenses: install is idempotent, feature-detected (no ``OpenRouterAPI`` or no
``generate`` -> no-op), and the enrichment itself is best-effort
(try/except: provenance capture must never fail a generate). Pinned by
``tests/test_served_provider_provenance.py``.

Fallback join path (analysis-only, NOT implemented here): OpenRouter's
generation API ``GET /api/v1/generation?id=<gen-id>`` returns the per-request
``provider_name`` (plus per-attempt ``provider_responses``) retrospectively,
and the OpenRouter generation id is the join key — the generation id is the
response ``id`` (``ModelOutput.response_id`` / ``ModelEvent.call.response.id``,
pattern ``gen-...``). So logs without this capture can be stratified per
request by re-querying OpenRouter per response id (rate-limited; analysis
fallback).
"""

from __future__ import annotations

import logging
from typing import Any

from inspect_ai.model._model_output import ModelOutput

logger = logging.getLogger(__name__)

_METADATA_PROVIDER_KEY = "served_provider"
_METADATA_RESPONSE_ID_KEY = "response_id"
_METADATA_CREATED_KEY = "response_created"
# OpenRouter response-body field naming the serving endpoint.
_RESPONSE_PROVIDER_FIELD = "provider"


def served_provider_of(output: Any) -> str | None:
    """The serving endpoint recorded on a ``ModelOutput``, else ``None``.

    Explicit null contract: ``None`` means "the response carried no provider
    field" (or predates capture) — never inferred from the request pin.
    """
    metadata = getattr(output, "metadata", None)
    if isinstance(metadata, dict):
        value = metadata.get(_METADATA_PROVIDER_KEY)
        if isinstance(value, str):
            return value
    return None


def _apply_served_provider(output: ModelOutput, call: Any) -> None:
    """Copy serving-endpoint/request identity from the raw response into metadata.

    ``call.response`` is the raw response dict the provider boundary recorded
    (``ModelCall.set_response(completion.model_dump())``). A response without
    a ``provider`` field records ``served_provider: None`` (checked-and-absent,
    never guessed); no response dict at all leaves the output untouched.
    """
    response = getattr(call, "response", None)
    if not isinstance(response, dict):
        return
    metadata = dict(getattr(output, "metadata", None) or {})
    provider = response.get(_RESPONSE_PROVIDER_FIELD)
    metadata[_METADATA_PROVIDER_KEY] = provider if isinstance(provider, str) else None
    response_id = response.get("id")
    if isinstance(response_id, str):
        metadata[_METADATA_RESPONSE_ID_KEY] = response_id
    created = response.get("created")
    if isinstance(created, (int, float)):
        metadata[_METADATA_CREATED_KEY] = created
    output.metadata = metadata


def _wrap_generate(api_cls: Any) -> bool:
    """Wrap ``api_cls.generate`` to capture provenance. Returns success."""
    orig = getattr(api_cls, "generate", None)
    if not callable(orig):
        return False
    if getattr(orig, "_served_provider_capture", False):
        return True  # already installed (idempotent)

    async def generate_with_served_provider(self, input, tools, tool_choice, config):
        result = await orig(self, input, tools, tool_choice, config)
        try:
            if isinstance(result, tuple):
                output, call = result
                if isinstance(output, ModelOutput):
                    _apply_served_provider(output, call)
        except Exception:  # noqa: BLE001 — provenance capture must never fail a generate
            logger.debug("served-provider capture failed", exc_info=True)
        return result

    generate_with_served_provider._served_provider_capture = True
    api_cls.generate = generate_with_served_provider
    return True


def install_served_provider_capture() -> bool:
    """Install the OpenRouter provider-boundary wrap. Idempotent, best-effort.

    Returns True when the wrap is in place, False when the inspect stack does
    not expose the expected seam (feature-detect: never raises).
    """
    try:
        from inspect_ai.model._providers.openrouter import OpenRouterAPI

        return _wrap_generate(OpenRouterAPI)
    except Exception:  # noqa: BLE001 — feature-detect, never raise
        logger.debug("served-provider capture not installed", exc_info=True)
        return False
