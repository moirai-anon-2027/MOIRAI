"""Confined, atomic persistence store for Moirai novel projects and bundled showcases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ir import NovelProject
from .mnemosyne import MnemosyneLedger
from .safe_io import (
    atomic_write_json,
    ensure_confined_path,
    validate_safe_slug,
)

SHOWCASE_DIR = Path(__file__).resolve().parent / "showcase"


class NovelStore:
    """Manages reading, listing, and atomic Saga commits of NovelProject ledgers."""

    def __init__(self, root: Path | None = None, *, include_showcase: bool = True) -> None:
        self.root = (root or (Path.cwd() / "data" / "novels")).resolve()
        self.include_showcase = include_showcase

    def save(self, project: NovelProject) -> Path:
        slug = validate_safe_slug(project.id)
        project.id = slug
        target = self.root / f"{slug}.json"
        atomic_write_json(self.root, target, project.model_dump(mode="json"), scrub_secrets=True)
        return target

    def load(self, novel_id: str) -> NovelProject:
        slug = validate_safe_slug(novel_id)
        user_file = self._safe_user_file(slug)
        if user_file is not None and user_file.is_file():
            raw = json.loads(user_file.read_text(encoding="utf-8"))
            return NovelProject.model_validate(raw)

        if self.include_showcase and SHOWCASE_DIR.is_dir():
            showcase_file = SHOWCASE_DIR / f"{slug}.json"
            if showcase_file.is_file() and not showcase_file.is_symlink():
                raw = json.loads(showcase_file.read_text(encoding="utf-8"))
                return NovelProject.model_validate(raw)

        raise FileNotFoundError(f"Novel project '{slug}' not found.")

    def delete(self, novel_id: str) -> bool:
        slug = validate_safe_slug(novel_id)
        user_file = self._safe_user_file(slug)
        if user_file is not None and user_file.is_file():
            user_file.unlink()
            return True
        return False

    def list_summaries(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        if self.root.is_dir() and not self.root.is_symlink():
            for path in sorted(self.root.glob("*.json")):
                if path.is_symlink():
                    continue
                summary = self._summarize_file(path, source="workspace")
                if summary:
                    seen[summary["id"]] = summary

        if self.include_showcase and SHOWCASE_DIR.is_dir():
            for path in sorted(SHOWCASE_DIR.glob("*.json")):
                if path.is_symlink():
                    continue
                summary = self._summarize_file(path, source="showcase")
                if summary and summary["id"] not in seen:
                    seen[summary["id"]] = summary

        items = list(seen.values())
        items.sort(key=lambda item: (0 if item["source"] == "workspace" else 1, item["id"]))
        return items

    def _safe_user_file(self, slug: str) -> Path | None:
        if not self.root.exists():
            return self.root / f"{slug}.json"
        return ensure_confined_path(self.root, self.root / f"{slug}.json")

    @staticmethod
    def _summarize_file(path: Path, *, source: str) -> dict[str, Any] | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            proj = NovelProject.model_validate(raw)
            ledger = MnemosyneLedger(proj)
            chain_valid, _ = ledger.verify_merkle_chain()
            total_units = sum(ch.style_metrics.length_units for ch in proj.chapters)
            intercepts = sum(len(ch.audit_findings) for ch in proj.chapters)
            return {
                "id": proj.id,
                "title": proj.title,
                "subtitle": proj.subtitle,
                "language": proj.language,
                "genre": proj.genre,
                "logline": proj.logline,
                "arc_curve": proj.arc_curve,
                "chapters_written": len(proj.chapters),
                "planned_chapters": proj.planned_chapters,
                "total_length_units": total_units,
                "character_count": len(proj.characters),
                "fact_count": len(proj.facts),
                "hook_count": len(proj.hooks),
                "audit_intercepts": intercepts,
                "merkle_verified": chain_valid,
                "head_merkle": proj.chapters[-1].merkle_hash[:16] if proj.chapters else "genesis",
                "source": source,
                "is_showcase": proj.is_showcase or (source == "showcase"),
                "updated_at": proj.updated_at or proj.created_at,
            }
        except Exception:
            return None
