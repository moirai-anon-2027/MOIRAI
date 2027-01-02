"""Hardened I/O, secret scrubbing, path confinement, and Unicode/terminal sanitizers."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

MAX_JSON_DEPTH = 40
MAX_JSON_ITEMS = 250_000

PUBLIC_REDACTED = "[redacted]"

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")

_HIGH_RISK_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-(?:or-v1-|ant-)?[A-Za-z0-9_-]{8,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{20,}|"
    r"hf_[A-Za-z0-9]{20,}|sk_(?:live|test)_[A-Za-z0-9]{16,}|"
    r"npm_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{20,}|"
    r"AIza[0-9A-Za-z_-]{30,}|AKIA[A-Z0-9]{16}|"
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r")(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)

_AUTH_HEADER_RE = re.compile(
    r"\b(?:Authorization[ \t]*[:=][ \t]*)?(?:Bearer|Basic|Token|ApiKey)[ \t]+['\"]?[^\s,'\"]{6,}",
    flags=re.IGNORECASE,
)

_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"[A-Za-z0-9_.-]*(?:api[_ .-]?key|access[_ .-]?token|client[_ .-]?secret|secret|password|passwd)"
    r")[ \t]*([:=])[ \t]*([^\s,;\"']{4,})",
    flags=re.IGNORECASE,
)

_URL_USERINFO_RE = re.compile(r"(https?://)[^\s/@?#]+@", flags=re.IGNORECASE)

_WORKSTATION_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9_.-]+(?:/[^\s\"')>\]]*)?|/Users/[A-Za-z0-9_.-]+(?:/[^\s\"')>\]]*)?|[A-Za-z]:\\[Users\\]+[^\s\"')>\]]*)"
)

_TERMINAL_ESCAPE_RE = re.compile(
    r"(?:"
    r"\x1b\][^\x07]*(?:\x07|\x1b\\|$)"
    r"|\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b[PX^_].*?(?:\x1b\\|$)"
    r"|\x1b[ -/]*[@-~]"
    r"|\x9b[0-?]*[ -/]*[@-~]"
    r"|\x9d.*?(?:\x9c|$)"
    r")",
    flags=re.DOTALL,
)

_BIDI_CONTROLS = (
    frozenset({0x061C, 0x200E, 0x200F})
    | frozenset(range(0x202A, 0x202F))
    | frozenset(range(0x2066, 0x206A))
)

_PUBLIC_PROVIDER_HOSTS = frozenset(
    {
        "api.openai.com",
        "openrouter.ai",
        "api.anthropic.com",
        "api.deepseek.com",
        "generativelanguage.googleapis.com",
        "localhost",
        "127.0.0.1",
    }
)


def sanitize_unicode_scalar(value: str) -> str:
    """Replace isolated UTF-16 surrogate code points with U+FFFD."""
    return "".join(
        "\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in value
    )


def sanitize_terminal_text(value: object) -> str:
    """Strip terminal escape sequences and bidi-spoofing controls from untrusted text."""
    text = sanitize_unicode_scalar(str(value))
    text = _TERMINAL_ESCAPE_RE.sub("", text)
    return "".join(
        ch
        for ch in text
        if ch in {"\n", "\t"}
        or (ord(ch) >= 0x20 and not 0x7F <= ord(ch) <= 0x9F and ord(ch) not in _BIDI_CONTROLS)
    )


def scrub_sensitive_text(value: str) -> str:
    """Remove API keys, auth headers, private proxy URLs, and workstation paths."""
    text = sanitize_unicode_scalar(value)
    text = unicodedata.normalize("NFC", text)
    # Decode URL-encoded shadows if present for inspection
    decoded_probe = unquote(text)
    if _HIGH_RISK_SECRET_RE.search(decoded_probe) and not _HIGH_RISK_SECRET_RE.search(text):
        return PUBLIC_REDACTED

    text = _HIGH_RISK_SECRET_RE.sub(PUBLIC_REDACTED, text)
    text = _AUTH_HEADER_RE.sub(f"Authorization: {PUBLIC_REDACTED}", text)
    text = _CREDENTIAL_ASSIGNMENT_RE.sub(rf"\1\2{PUBLIC_REDACTED}", text)
    text = _URL_USERINFO_RE.sub(r"\1", text)
    text = _WORKSTATION_PATH_RE.sub("[local-path]", text)

    def _scrub_url(match: re.Match[str]) -> str:
        raw_url = match.group(0)
        try:
            parsed = urlparse(raw_url)
            host = (parsed.hostname or "").lower()
            if host and host not in _PUBLIC_PROVIDER_HOSTS and not host.endswith(".github.com"):
                return "[provider-endpoint]"
        except ValueError:
            return "[provider-endpoint]"
        return raw_url

    text = re.sub(r"https?://[^\s\"')>\]]+", _scrub_url, text)
    return text


def valid_endpoint_url(base_url: str, *, require_confidential_transport: bool = True) -> bool:
    """Validate HTTP(S) base URL without embedded userinfo, query, or fragment."""
    if not isinstance(base_url, str) or not base_url.strip():
        return False
    try:
        parsed = urlparse(base_url.strip())
        hostname = parsed.hostname or ""
        _ = parsed.port
    except (TypeError, ValueError):
        return False
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
    ):
        return False
    if not require_confidential_transport or parsed.scheme.lower() == "https":
        return True
    if hostname.lower() == "localhost":
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


def sanitize_public_model_name(model_id: str) -> str:
    """Return a clean model identifier safe for public traces and JSON storage."""
    raw = sanitize_unicode_scalar(model_id or "").strip()
    if not raw or _HIGH_RISK_SECRET_RE.search(raw) or "://" in raw or "@" in raw:
        return "custom-model"
    cleaned = re.sub(r"[^A-Za-z0-9._:/+-]", "", raw)
    return cleaned[:80] if cleaned else "custom-model"


def validate_safe_slug(slug: str) -> str:
    """Enforce lowercase safe project identifiers free of traversal or Windows device names."""
    candidate = sanitize_unicode_scalar(str(slug)).strip().lower()
    if not _SAFE_SLUG_RE.match(candidate):
        raise ValueError(f"Invalid identifier {slug!r}: use 2-63 lowercase [a-z0-9_-] characters.")
    stem = candidate.split(".")[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Identifier {slug!r} collides with a reserved OS device name.")
    return candidate


def ensure_confined_path(root: Path, target: Path) -> Path:
    """Verify target stays strictly inside root without traversing symlinks."""
    root_resolved = root.resolve()
    # Reject symlinks anywhere along existing path components inside root
    current = root
    if current.is_symlink():
        raise ValueError("Storage root must not be a symbolic link.")
    rel_parts = target.resolve().relative_to(root_resolved).parts
    probe = root_resolved
    for part in rel_parts:
        if part in {".", ".."}:
            raise ValueError("Relative traversal segments are forbidden.")
        probe = probe / part
        if probe.exists() and probe.is_symlink():
            raise ValueError(f"Refusing to follow symbolic link: {probe.name}")
    return probe


def sanitize_json_value(value: Any, *, scrub_secrets: bool = False) -> Any:
    """Copy a JSON-compatible tree while validating depth, finiteness, and Unicode scalars."""
    active: set[int] = set()
    count = 0

    def visit(item: Any, depth: int) -> Any:
        nonlocal count
        if depth > MAX_JSON_DEPTH:
            raise ValueError("JSON structure exceeds maximum nesting depth")
        count += 1
        if count > MAX_JSON_ITEMS:
            raise ValueError("JSON structure exceeds maximum item count")
        if item is None or isinstance(item, bool) or isinstance(item, int):
            return item
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("JSON floating-point values must be finite")
            return item
        if isinstance(item, str):
            return scrub_sensitive_text(item) if scrub_secrets else sanitize_unicode_scalar(item)

        ident = id(item)
        if ident in active:
            raise ValueError("Cyclic references cannot be serialized to JSON")
        active.add(ident)
        try:
            if isinstance(item, Mapping):
                out: dict[str, Any] = {}
                for k, v in item.items():
                    if not isinstance(k, str):
                        raise ValueError("JSON object keys must be strings")
                    clean_k = sanitize_unicode_scalar(k)
                    out[clean_k] = visit(v, depth + 1)
                return out
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
                return [visit(child, depth + 1) for child in item]
        finally:
            active.remove(ident)
        raise ValueError(f"Unsupported JSON value type: {type(item).__name__}")

    return visit(value, 0)


def atomic_write_text(root: Path, target: Path, content: str) -> None:
    """Write UTF-8 text atomically within confined root via same-directory temp rename."""
    root.mkdir(parents=True, exist_ok=True)
    safe_target = ensure_confined_path(root, target)
    safe_target.parent.mkdir(parents=True, exist_ok=True)
    clean_text = sanitize_unicode_scalar(content)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{safe_target.name}.",
        suffix=".tmp",
        dir=str(safe_target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(clean_text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(str(tmp_path), 0o644)
        os.replace(str(tmp_path), str(safe_target))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(root: Path, target: Path, payload: Any, *, scrub_secrets: bool = True) -> None:
    """Validate and atomically persist formatted UTF-8 JSON inside root."""
    clean_payload = sanitize_json_value(payload, scrub_secrets=scrub_secrets)
    rendered = json.dumps(clean_payload, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(root, target, rendered)


class _EncodingSafeStream:
    """Wrap narrow-encoding console streams (e.g., Windows GBK) so output never crashes."""

    def __init__(self, stream: Any, encoding: str) -> None:
        self._stream = stream
        self._encoding = encoding

    def write(self, text: str) -> int:
        safe = text.encode(self._encoding, errors="backslashreplace").decode(self._encoding)
        return self._stream.write(safe)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _wrap_safe_stream(stream: Any) -> Any:
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(errors="backslashreplace")
            return stream
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    encoding = getattr(stream, "encoding", None)
    if encoding:
        return _EncodingSafeStream(stream, encoding)
    return stream


def configure_safe_console_streams() -> None:
    """Prevent UnicodeEncodeError across POSIX and legacy Windows terminals."""
    sys.stdout = _wrap_safe_stream(sys.stdout)
    sys.stderr = _wrap_safe_stream(sys.stderr)
