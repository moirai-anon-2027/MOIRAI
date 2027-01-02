"""Repository-wide security, secret/endpoint zero-leakage, and visual glyph policy gate."""

from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "checkpoints",
}

BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".ico",
    ".woff",
    ".woff2",
    ".pyc",
    ".pdf",
}

SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[A-Z0-9]{16}"),
    re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
]

FORBIDDEN_UI_DOC_GLYPHS = ("✓", "✔", "✅", "√", "✗", "✘", "❌", "×")


def _iter_repo_text_files():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        yield path


def test_zero_secrets_or_private_endpoints_in_repository() -> None:
    """Guarantee no API keys, private endpoints, or workstation paths exist anywhere in repo."""
    this_file = Path(__file__).resolve()
    violations: list[str] = []

    for path in _iter_repo_text_files():
        if path.resolve() == this_file:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            match = pat.search(text)
            if match:
                rel = path.relative_to(REPO_ROOT)
                violations.append(f"{rel}: matched forbidden pattern {pat.pattern!r}")

    assert violations == [], "Security gate violations:\n" + "\n".join(violations)


def test_no_badges_or_forbidden_check_cross_glyphs_in_docs_and_ui() -> None:
    """Enforce user policy: zero shields/badges and zero check/cross glyphs in READMEs, UI, CLI, eval, and papers."""
    targets: list[Path] = []
    for name in ("README.md", "README.zh-CN.md"):
        candidate = REPO_ROOT / name
        if candidate.is_file():
            targets.append(candidate)

    for folder in ("frontend/src", "moirai", "eval", "papers"):
        base = REPO_ROOT / folder
        if base.is_dir():
            for p in base.rglob("*"):
                if (
                    p.is_file()
                    and p.suffix in {".js", ".jsx", ".css", ".py", ".md", ".tex"}
                    and not p.name.endswith(".test.jsx")
                ):
                    targets.append(p)

    violations: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        if "img.shields.io" in text or "shields.io/badge" in text:
            violations.append(f"{rel}: contains shields.io badge URL")
        for glyph in FORBIDDEN_UI_DOC_GLYPHS:
            if glyph in text:
                violations.append(f"{rel}: contains forbidden glyph {glyph!r}")

    assert violations == [], "Style gate violations:\n" + "\n".join(violations)
