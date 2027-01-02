"""FastAPI REST & Editorial Studio Server for Moirai."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import APP_NAME, APP_VERSION
from .engine import MoiraiEngine
from .lachesis import LachesisPlanner
from .mnemosyne import MnemosyneLedger
from .providers import ModelRouter, RuntimeConfig
from .store import NovelStore


class BootstrapRequest(BaseModel):
    premise: str = Field(..., min_length=10, max_length=2400)
    language: str = Field(default="en", pattern="^(en|zh)$")
    genre: str = Field(default="Speculative Mystery", max_length=80)
    planned_chapters: int = Field(default=4, ge=2, le=24)
    arc_curve: str = Field(default="mystery_escalation", max_length=40)
    novel_id: str | None = Field(default=None, max_length=60)


class WriteChapterRequest(BaseModel):
    selected_branch_id: str | None = Field(default=None, max_length=80)
    chapter_title: str | None = Field(default=None, max_length=160)
    context_budget_chars: int = Field(default=6400, ge=1200, le=24000)


def create_app(
    *,
    demo: bool | None = None,
    store_root: Path | None = None,
) -> FastAPI:
    cfg = RuntimeConfig.from_env(demo=bool(demo))
    router = ModelRouter(cfg)
    store = NovelStore(root=store_root, include_showcase=True)
    engine = MoiraiEngine(store=store, router=router, config=cfg)

    app = FastAPI(
        title=f"{APP_NAME} Narrative Engine API",
        version=APP_VERSION,
        description=(
            "Epistemic-constrained autonomous long-form novel engine uniting "
            "Mnemosyne, Lachesis, Clotho, and Atropos."
        ),
    )

    cors_raw = os.environ.get(
        "MOIRAI_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    )
    origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        health = cfg.public_health()
        novels = store.list_summaries()
        return {
            "app": APP_NAME,
            "version": APP_VERSION,
            **health,
            "novel_count": len(novels),
        }

    @app.get("/api/live")
    def get_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/api/novels")
    def list_novels() -> dict[str, Any]:
        return {"novels": store.list_summaries()}

    @app.get("/api/novels/{novel_id}")
    def get_novel(novel_id: str) -> dict[str, Any]:
        try:
            proj = store.load(novel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        ledger = MnemosyneLedger(proj)
        chain_ok, chain_errors = ledger.verify_merkle_chain()
        max_ch = len(proj.chapters)
        return {
            "project": proj.model_dump(mode="json"),
            "verification": {
                "merkle_chain_intact": chain_ok,
                "merkle_errors": chain_errors,
            },
            "latest_world_state": ledger.project_world_state(max_ch),
            "latest_epistemic": ledger.serialize_epistemic_snapshot(max_ch),
            "foreshadow_ledger": ledger.ranked_foreshadow_ledger(max_ch + 1),
        }

    @app.get("/api/novels/{novel_id}/state")
    def get_novel_state(
        novel_id: str,
        chapter: int | None = Query(default=None, ge=0),
    ) -> dict[str, Any]:
        try:
            proj = store.load(novel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        ledger = MnemosyneLedger(proj)
        return ledger.project_world_state(chapter)

    @app.get("/api/novels/{novel_id}/epistemic")
    def get_novel_epistemic(
        novel_id: str,
        chapter: int | None = Query(default=None, ge=0),
    ) -> dict[str, Any]:
        try:
            proj = store.load(novel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        ledger = MnemosyneLedger(proj)
        target = chapter if chapter is not None else len(proj.chapters)
        return ledger.serialize_epistemic_snapshot(target)

    @app.get("/api/novels/{novel_id}/hooks")
    def get_novel_hooks(
        novel_id: str,
        chapter: int | None = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        try:
            proj = store.load(novel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        ledger = MnemosyneLedger(proj)
        target = chapter if chapter is not None else (len(proj.chapters) + 1)
        return {"chapter": target, "hooks": ledger.ranked_foreshadow_ledger(target)}

    @app.get("/api/novels/{novel_id}/audit")
    def audit_novel(novel_id: str) -> dict[str, Any]:
        try:
            proj = store.load(novel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return engine.audit_existing_project(proj)

    @app.get("/api/novels/{novel_id}/context-preview")
    def preview_context_pack(
        novel_id: str,
        chapter: int = Query(default=1, ge=1),
        budget_chars: int = Query(default=6400, ge=1200, le=24000),
    ) -> dict[str, Any]:
        try:
            proj = store.load(novel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        ledger = MnemosyneLedger(proj)
        planner = LachesisPlanner(proj, ledger)
        existing = next((c for c in proj.chapters if c.chapter_num == chapter), None)
        if existing and existing.context_pack:
            return existing.context_pack.model_dump(mode="json")
        if existing and existing.candidate_branches:
            branch = next(
                (b for b in existing.candidate_branches if b.selected),
                existing.candidate_branches[0],
            )
            return planner.compile_submodular_context(chapter, branch, budget_chars).model_dump(
                mode="json"
            )
        raise HTTPException(status_code=404, detail=f"No branch context available for chapter {chapter}.")

    @app.get("/api/novels/{novel_id}/export", response_class=PlainTextResponse)
    def export_novel_markdown(novel_id: str) -> str:
        try:
            proj = store.load(novel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return engine.export_markdown(proj)

    @app.post("/api/novels/bootstrap")
    async def bootstrap_novel_endpoint(req: BootstrapRequest) -> dict[str, Any]:
        if cfg.demo:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Server is running in showcase demo mode (--demo). "
                    "Configure MOIRAI_API_KEY in .env and start without --demo for live novel generation."
                ),
            )
        try:
            proj = await engine.bootstrap_novel(
                premise=req.premise,
                language="zh" if req.language == "zh" else "en",
                genre=req.genre,
                planned_chapters=req.planned_chapters,
                novel_id=req.novel_id,
                arc_curve=req.arc_curve,
            )
            return {"project": proj.model_dump(mode="json")}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/novels/{novel_id}/plan")
    async def plan_next_chapter(novel_id: str) -> dict[str, Any]:
        if cfg.demo:
            raise HTTPException(
                status_code=400,
                detail="Showcase demo mode uses pre-compiled branches; inspect chapters directly or run live mode.",
            )
        try:
            proj = store.load(novel_id)
            branches = await engine.propose_chapter_branches(proj)
            return {
                "chapter_num": len(proj.chapters) + 1,
                "branches": [b.model_dump(mode="json") for b in branches],
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/novels/{novel_id}/write")
    async def write_chapter_endpoint(novel_id: str, req: WriteChapterRequest) -> dict[str, Any]:
        if cfg.demo:
            raise HTTPException(
                status_code=400,
                detail="Showcase demo mode uses pre-compiled chapters; configure MOIRAI_API_KEY for live generation.",
            )
        try:
            proj = store.load(novel_id)
            if proj.is_showcase:
                # Clone into workspace before mutating a bundled showcase novel
                proj = proj.model_copy(deep=True)
                proj.is_showcase = False
            chapter = await engine.write_next_chapter(
                proj,
                selected_branch_id=req.selected_branch_id,
                chapter_title=req.chapter_title,
                context_budget_chars=req.context_budget_chars,
            )
            return {"chapter": chapter.model_dump(mode="json"), "novel_id": proj.id}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    # Mount compiled React Studio frontend if built
    dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="studio-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and dist_dir.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file))
            raise HTTPException(status_code=404, detail="Studio UI bundle not found")

    return app


app = create_app(demo=os.environ.get("MOIRAI_DEMO", "").lower() in {"1", "true", "yes"})
