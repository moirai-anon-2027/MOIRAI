"""Provider router for Moirai agents (Clotho, Lachesis, Atropos, Arbiter) with scrubbed traces."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
import json
import os
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
import httpx

from .ir import ModelCallTrace
from .safe_io import (
    sanitize_public_model_name,
    sanitize_unicode_scalar,
    scrub_sensitive_text,
    valid_endpoint_url,
)

AGENT_ROLES = ("architect", "lachesis", "clotho", "atropos", "arbiter")

ROLE_SYSTEM_PROMPTS: dict[str, str] = {
    "architect": (
        "You are Moirai's World & Narrative Architect. Construct cohesive story bibles, "
        "sharp character voices, rigorous world invariants, epistemic secrets, and Chekhov hooks. "
        "Avoid generic fantasy/sci-fi clichés; ground settings in concrete institutional and physical detail."
    ),
    "lachesis": (
        "You are Lachesis, Moirai's Counterfactual Plot Measurer. Propose distinct, non-redundant "
        "chapter branches with concrete scene beats, causal state transitions, epistemic updates, "
        "and foreshadowing progressions."
    ),
    "clotho": (
        "You are Clotho, Moirai's Literary Scene Weaver. Write vivid, psychologically grounded "
        "long-form fiction strictly confined to the POV character's epistemic horizon. "
        "Show subtext through gesture, acoustics, and concrete objects; never summarize emotions or leak omniscient facts."
    ),
    "atropos": (
        "You are Atropos, Moirai's Epistemic & Canon Prosecutor. Audit chapter drafts with "
        "surgical rigor for perspective leaks (POV acting on unrevealed secrets), timeline or inventory "
        "contradictions, and synthetic AI clichés."
    ),
    "arbiter": (
        "You are Moirai's Editorial Arbiter. Evaluate candidate narrative branches for dramatic tension, "
        "causal inevitability, character agency, and structural payoff."
    ),
}

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

_ACTIVE_TRACES: ContextVar[list[ModelCallTrace] | None] = ContextVar(
    "moirai_active_traces",
    default=None,
)


@dataclass(frozen=True)
class RoleEndpoint:
    role: str
    api_format: str
    base_url: str
    api_key: str
    model: str
    ready: bool
    reason: str = ""

    @property
    def public_model(self) -> str:
        if self.api_format == "demo":
            return "showcase/precompiled-ledger"
        return sanitize_public_model_name(self.model)

    def public_status(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "api_format": self.api_format,
            "public_model": self.public_model,
            "ready": self.ready,
            "status": "ready" if self.ready else (self.reason or "missing_credentials"),
        }


@dataclass
class RuntimeConfig:
    demo: bool = False
    default_base_url: str = "https://api.openai.com/v1"
    default_api_key: str = ""
    default_model: str = "gpt-5.6-sol"
    default_format: str = "openai"
    timeout_seconds: float = 120.0
    max_attempts: int = 3
    backoff_base: float = 0.6
    max_concurrency: int = 6
    endpoints: dict[str, RoleEndpoint] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        *,
        demo: bool = False,
        env: dict[str, str] | None = None,
        dotenv_path: Path | None = None,
    ) -> RuntimeConfig:
        merged: dict[str, str] = {}
        if dotenv_path is None:
            candidate = Path.cwd() / ".env"
            if candidate.is_file():
                dotenv_path = candidate
        if dotenv_path and dotenv_path.is_file():
            for k, v in dotenv_values(dotenv_path).items():
                if isinstance(k, str) and isinstance(v, str):
                    merged[k] = v
        for k, v in (env if env is not None else os.environ).items():
            if isinstance(k, str) and isinstance(v, str):
                merged[k] = v

        demo_flag = demo or merged.get("MOIRAI_DEMO", "").strip().lower() in {"1", "true", "yes"}
        base_url = (
            merged.get("MOIRAI_BASE_URL")
            or merged.get("OPENAI_BASE_URL")
            or merged.get("OPENROUTER_BASE_URL")
            or "https://api.openai.com/v1"
        ).strip()
        api_key = (
            merged.get("MOIRAI_API_KEY")
            or merged.get("OPENAI_API_KEY")
            or merged.get("OPENROUTER_API_KEY")
            or merged.get("ANTHROPIC_API_KEY")
            or ""
        ).strip()
        model = (
            merged.get("MOIRAI_MODEL")
            or merged.get("OPENAI_MODEL")
            or merged.get("OPENROUTER_MODEL")
            or "gpt-5.6-sol"
        ).strip()
        api_format = (merged.get("MOIRAI_API_FORMAT") or "openai").strip().lower()
        if api_format not in {"openai", "anthropic"}:
            api_format = "openai"

        timeout_s = _parse_float(merged.get("MOIRAI_TIMEOUT_SECONDS"), 120.0, 5.0, 600.0)
        attempts = int(_parse_float(merged.get("MOIRAI_MAX_ATTEMPTS"), 3.0, 1.0, 6.0))
        concurrency = int(_parse_float(merged.get("MOIRAI_MAX_CONCURRENCY"), 6.0, 1.0, 32.0))

        endpoints: dict[str, RoleEndpoint] = {}
        for role in AGENT_ROLES:
            prefix = f"MOIRAI_{role.upper()}_"
            r_url = (merged.get(f"{prefix}BASE_URL") or base_url).strip()
            r_key = (merged.get(f"{prefix}API_KEY") or api_key).strip()
            r_model = (merged.get(f"{prefix}MODEL") or model).strip()
            r_fmt = (merged.get(f"{prefix}FORMAT") or api_format).strip().lower()
            if demo_flag:
                endpoints[role] = RoleEndpoint(
                    role=role,
                    api_format="demo",
                    base_url="",
                    api_key="",
                    model="showcase/precompiled-ledger",
                    ready=True,
                )
                continue
            url_ok = valid_endpoint_url(r_url, require_confidential_transport=True)
            key_ok = bool(r_key) or _is_loopback_url(r_url)
            ready = url_ok and key_ok and bool(r_model) and r_fmt in {"openai", "anthropic"}
            reason = ""
            if not url_ok:
                reason = "invalid_or_insecure_base_url"
            elif not key_ok:
                reason = "missing_api_key"
            elif not r_model:
                reason = "missing_model"
            endpoints[role] = RoleEndpoint(
                role=role,
                api_format=r_fmt if r_fmt in {"openai", "anthropic"} else "openai",
                base_url=r_url.rstrip("/"),
                api_key=r_key,
                model=r_model,
                ready=ready,
                reason=reason,
            )

        return cls(
            demo=demo_flag,
            default_base_url=base_url,
            default_api_key=api_key,
            default_model=model,
            default_format=api_format,
            timeout_seconds=timeout_s,
            max_attempts=attempts,
            max_concurrency=concurrency,
            endpoints=endpoints,
        )

    def public_health(self) -> dict[str, Any]:
        statuses = [ep.public_status() for ep in self.endpoints.values()]
        all_ready = all(item["ready"] for item in statuses)
        return {
            "mode": "demo" if self.demo else "live",
            "ready": all_ready,
            "roles": statuses,
        }


def _parse_float(raw: str | None, default: float, lo: float, hi: float) -> float:
    if not raw:
        return default
    try:
        val = float(raw)
        if not (lo <= val <= hi):
            return default
        return val
    except ValueError:
        return default


def _is_loopback_url(url: str) -> bool:
    return url.startswith("http://localhost") or url.startswith("http://127.0.0.1")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from model output, tolerating fenced markdown blocks."""
    cleaned = sanitize_unicode_scalar(raw_text or "").strip()
    if not cleaned:
        raise ValueError("Empty response when JSON object was expected.")

    # Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Try direct parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Balanced-brace scan for first outer JSON object
    start = cleaned.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start : idx + 1]
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                        break
    raise ValueError("Could not locate a valid JSON object in model output.")


class ModelRouter:
    """Dispatches prompts to role-configured LLM endpoints with scrubbed observability."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig.from_env()
        self._semaphore = asyncio.Semaphore(self.config.max_concurrency)
        self.last_traces: list[ModelCallTrace] = []
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            limits = httpx.Limits(
                max_connections=max(16, self.config.max_concurrency),
                max_keepalive_connections=max(12, self.config.max_concurrency),
            )
            self._client = httpx.AsyncClient(
                timeout=self.config.timeout_seconds,
                limits=limits,
            )
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def begin_trace_scope(self):
        return _ACTIVE_TRACES.set([])

    def end_trace_scope(self, token) -> list[ModelCallTrace]:
        recorded = list(_ACTIVE_TRACES.get() or [])
        _ACTIVE_TRACES.reset(token)
        self.last_traces = recorded
        return recorded

    def current_traces(self) -> list[ModelCallTrace]:
        cur = _ACTIVE_TRACES.get()
        return list(cur) if cur is not None else list(self.last_traces)

    def _append_trace(self, trace: ModelCallTrace) -> None:
        cur = _ACTIVE_TRACES.get()
        if cur is not None:
            cur.append(trace)
        else:
            self.last_traces.append(trace)

    async def complete(
        self,
        *,
        role: str,
        stage: str,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> str:
        endpoint = self.config.endpoints.get(role) or next(iter(self.config.endpoints.values()))
        sys_text = system_prompt or ROLE_SYSTEM_PROMPTS.get(role, ROLE_SYSTEM_PROMPTS["clotho"])
        started = time.perf_counter()
        call_id = uuid.uuid4().hex[:10]

        if self.config.demo or endpoint.api_format == "demo":
            raise RuntimeError(
                "Live model generation is disabled in showcase demo mode. "
                "Configure MOIRAI_API_KEY in .env and run without --demo to generate new chapters."
            )
        if not endpoint.ready:
            trace = ModelCallTrace(
                call_id=call_id,
                stage=stage,
                agent_role=role,
                public_model=endpoint.public_model,
                attempts=1,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                prompt_chars=len(user_prompt),
                response_chars=0,
                error_kind=endpoint.reason or "provider_not_ready",
            )
            self._append_trace(trace)
            raise RuntimeError(f"Provider for role '{role}' is not ready ({endpoint.reason}).")

        last_err = "unknown_error"
        last_status: int | None = None
        attempts_used = 0

        async with self._semaphore:
            client = self._get_client()
            for attempt in range(1, self.config.max_attempts + 1):
                attempts_used = attempt
                try:
                    if endpoint.api_format == "anthropic":
                        text, status = await self._call_anthropic(
                            client,
                            endpoint,
                            sys_text,
                            user_prompt,
                            temperature,
                            max_tokens,
                        )
                    else:
                        text, status = await self._call_openai(
                            client,
                            endpoint,
                            sys_text,
                            user_prompt,
                            temperature,
                            max_tokens,
                        )
                    trace = ModelCallTrace(
                        call_id=call_id,
                        stage=stage,
                        agent_role=role,
                        public_model=endpoint.public_model,
                        attempts=attempts_used,
                        latency_ms=round((time.perf_counter() - started) * 1000, 2),
                        prompt_chars=len(user_prompt),
                        response_chars=len(text),
                        status_code=status,
                    )
                    self._append_trace(trace)
                    return text
                except httpx.HTTPStatusError as exc:
                    last_status = exc.response.status_code
                    last_err = f"http_{last_status}"
                    if last_status not in _RETRYABLE_STATUS or attempt >= self.config.max_attempts:
                        break
                except (httpx.RequestError, ValueError) as exc:
                    last_err = scrub_sensitive_text(type(exc).__name__)
                    if attempt >= self.config.max_attempts:
                        break

                delay = min(10.0, self.config.backoff_base * (2 ** (attempt - 1))) + random.uniform(
                    0.1, 0.45
                )
                await asyncio.sleep(delay)

        trace = ModelCallTrace(
            call_id=call_id,
            stage=stage,
            agent_role=role,
            public_model=endpoint.public_model,
            attempts=attempts_used,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            prompt_chars=len(user_prompt),
            response_chars=0,
            status_code=last_status,
            error_kind=last_err,
        )
        self._append_trace(trace)
        raise RuntimeError(f"Model call failed for stage '{stage}' ({last_err}).")

    async def complete_json(
        self,
        *,
        role: str,
        stage: str,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        raw = await self.complete(
            role=role,
            stage=stage,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return extract_json_object(raw)

    @staticmethod
    async def _call_openai(
        client: httpx.AsyncClient,
        endpoint: RoleEndpoint,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int]:
        headers = {"Content-Type": "application/json"}
        if endpoint.api_key:
            headers["Authorization"] = f"Bearer {endpoint.api_key}"
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": [
                {"role": "system", "content": sanitize_unicode_scalar(system_prompt)},
                {"role": "user", "content": sanitize_unicode_scalar(user_prompt)},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if any(tok in endpoint.model.lower() for tok in ("5.6", "6.1")):
            payload["reasoning_effort"] = "low"
        elif "claude" in endpoint.model.lower():
            payload["max_tokens"] = min(6400, max(2800, max_tokens + 1500))
        resp = await client.post(f"{endpoint.base_url}/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError("Empty choices in OpenAI-compatible response")
        msg = choices[0].get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        text = _strip_thinking_blocks(sanitize_unicode_scalar(str(content)))
        if not text:
            raise ValueError("Blank text in OpenAI-compatible response")
        return text, resp.status_code

    @staticmethod
    async def _call_anthropic(
        client: httpx.AsyncClient,
        endpoint: RoleEndpoint,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": endpoint.api_key,
        }
        url = (
            f"{endpoint.base_url}/messages"
            if not endpoint.base_url.endswith("/messages")
            else endpoint.base_url
        )
        payload = {
            "model": endpoint.model,
            "system": sanitize_unicode_scalar(system_prompt),
            "messages": [{"role": "user", "content": sanitize_unicode_scalar(user_prompt)}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()
        blocks = body.get("content") or []
        parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        text = _strip_thinking_blocks(sanitize_unicode_scalar("\n".join(parts)))
        if not text:
            raise ValueError("Blank text in Anthropic response")
        return text, resp.status_code


def _strip_thinking_blocks(text: str) -> str:
    """Excise any proxy-injected <thinking>...</thinking> or <think>...</think> CoT traces."""
    cleaned = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    if "</thinking>" in cleaned.lower():
        cleaned = re.split(r"</thinking>", cleaned, flags=re.IGNORECASE)[-1]
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    if "<thinking>" in cleaned.lower():
        cleaned = re.split(r"<thinking>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip()
