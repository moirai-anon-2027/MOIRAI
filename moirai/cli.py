"""Moirai Command-Line Interface (CLI)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Sequence

import uvicorn

from . import APP_NAME, APP_VERSION
from .engine import MoiraiEngine
from .mcp_server import MoiraiMCPServer
from .mnemosyne import MnemosyneLedger
from .providers import ModelRouter, RuntimeConfig
from .safe_io import configure_safe_console_streams, sanitize_terminal_text
from .server import create_app
from .store import NovelStore


def _out(line: str = "") -> None:
    print(sanitize_terminal_text(line))


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--demo",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Run in zero-key showcase mode with pre-compiled bilingual novels",
    )
    common.add_argument(
        "--store-dir",
        type=str,
        default=argparse.SUPPRESS,
        help="Custom workspace directory for novel JSON ledgers (default: ./data/novels)",
    )

    parser = argparse.ArgumentParser(
        prog="moirai",
        parents=[common],
        description=(
            f"{APP_NAME} v{APP_VERSION} — Epistemic-Constrained Autonomous Long-Form Novel Engine & Studio"
        ),
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", parents=[common], help="Start FastAPI server and Editorial Narrative Studio")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")

    sub.add_parser("status", parents=[common], help="Inspect role endpoint readiness and ledger summary")
    sub.add_parser("list", parents=[common], help="List workspace and bundled showcase novel projects")

    p_inspect = sub.add_parser("inspect", parents=[common], help="Display chapter overview and Merkle ledger summary")
    p_inspect.add_argument("novel_id", help="Novel slug identifier")

    p_state = sub.add_parser("state", parents=[common], help="Time-travel inspect Mnemosyne world state at chapter t")
    p_state.add_argument("novel_id", help="Novel slug identifier")
    p_state.add_argument("--chapter", "-c", type=int, default=None, help="Target chapter number")
    p_state.add_argument("--json", action="store_true", help="Emit raw JSON")

    p_ep = sub.add_parser(
        "epistemic", parents=[common], help="Inspect character-by-secret belief matrix K_t(a, f) and dramatic irony"
    )
    p_ep.add_argument("novel_id", help="Novel slug identifier")
    p_ep.add_argument("--chapter", "-c", type=int, default=None, help="Target chapter number")
    p_ep.add_argument("--json", action="store_true", help="Emit raw JSON")

    p_audit = sub.add_parser(
        "audit", parents=[common], help="Run Atropos continuity, epistemic leak, and SHA-256 Merkle chain audit"
    )
    p_audit.add_argument("novel_id", help="Novel slug identifier")
    p_audit.add_argument("--json", action="store_true", help="Emit raw JSON")

    p_init = sub.add_parser("init", parents=[common], help="Bootstrap a new novel story bible from a premise")
    p_init.add_argument("premise", help="Core story premise or high-concept seed")
    p_init.add_argument("--lang", choices=["en", "zh"], default="en", help="Novel prose language")
    p_init.add_argument("--genre", default="Speculative Mystery", help="Genre descriptor")
    p_init.add_argument("--chapters", type=int, default=4, help="Planned chapter count")
    p_init.add_argument("--id", dest="novel_id", default=None, help="Optional ASCII slug")

    p_plan = sub.add_parser(
        "plan", parents=[common], help="Run Lachesis counterfactual plot branch sandbox for the next chapter"
    )
    p_plan.add_argument("novel_id", help="Novel slug identifier")

    p_write = sub.add_parser(
        "write", parents=[common], help="Run autonomous Lachesis -> Clotho -> Atropos -> Mnemosyne chapter generation"
    )
    p_write.add_argument("novel_id", help="Novel slug identifier")
    p_write.add_argument("--count", "-n", type=int, default=1, help="Number of chapters to write")
    p_write.add_argument("--branch", default=None, help="Explicit branch_id for first chapter")

    p_export = sub.add_parser("export", parents=[common], help="Export full manuscript and provenance certificate")
    p_export.add_argument("novel_id", help="Novel slug identifier")
    p_export.add_argument("--out", "-o", default=None, help="Output Markdown path")

    sub.add_parser("mcp", parents=[common], help="Run zero-dependency JSON-RPC 2.0 Stdio MCP server")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_safe_console_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    demo_mode = bool(getattr(args, "demo", False))
    raw_store_dir = getattr(args, "store_dir", None)
    store_root = Path(raw_store_dir).resolve() if raw_store_dir else None
    store = NovelStore(root=store_root, include_showcase=True)
    cfg = RuntimeConfig.from_env(demo=demo_mode)
    router = ModelRouter(cfg)
    engine = MoiraiEngine(store=store, router=router, config=cfg)

    cmd = args.command or "list"

    if cmd == "serve":
        _out(
            f"{APP_NAME} v{APP_VERSION} Studio listening on http://{args.host}:{args.port} "
            f"[mode={'demo' if demo_mode else 'live'}]"
        )
        fastapi_app = create_app(demo=demo_mode, store_root=store_root)
        uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="info")
        return 0

    if cmd == "mcp":
        mcp = MoiraiMCPServer(demo=demo_mode, store=store)
        mcp.serve_stdio()
        return 0

    if cmd == "status":
        health = cfg.public_health()
        novels = store.list_summaries()
        _out(f"{APP_NAME} v{APP_VERSION} | Runtime Mode: {health['mode']} | Ready: {health['ready']}")
        _out("-" * 72)
        for role_info in health["roles"]:
            _out(
                f"  Role {role_info['role']:<10} | Format: {role_info['api_format']:<9} | "
                f"Model: {role_info['public_model']:<28} | State: {role_info['status']}"
            )
        _out("-" * 72)
        _out(f"Available Novel Ledgers: {len(novels)}")
        return 0

    if cmd == "list":
        summaries = store.list_summaries()
        if not summaries:
            _out("No novel ledgers found.")
            return 0
        _out(f"{APP_NAME} Ledger Catalog ({len(summaries)} projects)")
        _out("=" * 86)
        for item in summaries:
            integrity = "VERIFIED" if item["merkle_verified"] else "DRIFT"
            unit_label = "chars" if item["language"] == "zh" else "words"
            _out(
                f"  {item['id']:<24} | [{item['language'].upper()}] {item['title']} "
                f"({item['chapters_written']}/{item['planned_chapters']} ch, "
                f"{item['total_length_units']} {unit_label}, Merkle: {integrity})"
            )
            _out(f"    Genre: {item['genre']} | Source: {item['source']} | Head: {item['head_merkle']}")
        return 0

    try:
        if cmd == "inspect":
            proj = store.load(args.novel_id)
            ledger = MnemosyneLedger(proj)
            chain_ok, _ = ledger.verify_merkle_chain()
            _out(f"{proj.title} ({proj.id})")
            if proj.subtitle:
                _out(f"  {proj.subtitle}")
            _out(
                f"  Language: {proj.language} | Genre: {proj.genre} | "
                f"Merkle Chain: {'INTACT' if chain_ok else 'BROKEN'}"
            )
            _out(f"  Logline: {proj.logline}")
            _out("-" * 86)
            for ch in proj.chapters:
                gate = "CLEAN" if ch.audit_passed else "FLAGGED"
                _out(
                    f"  Ch.{ch.chapter_num:02d} {ch.title} | POV: {ch.pov_character} | "
                    f"Tension: {ch.achieved_tension:.2f}/{ch.target_tension:.2f} | "
                    f"Audit: {gate} (rounds={ch.audit_rounds}, intercepts={len(ch.audit_findings)}) | "
                    f"Hash: {ch.merkle_hash[:12]}"
                )
            return 0

        if cmd == "state":
            proj = store.load(args.novel_id)
            ledger = MnemosyneLedger(proj)
            snap = ledger.project_world_state(args.chapter)
            if args.json:
                _out(json.dumps(snap, ensure_ascii=False, indent=2))
                return 0
            _out(
                f"Mnemosyne Materialized World State — {proj.title} @ Chapter {snap['chapter']} "
                f"(events replayed: {snap['applied_event_count']})"
            )
            _out("-" * 82)
            for cid, cinfo in snap["characters"].items():
                inv = ", ".join(cinfo["inventory"]) if cinfo["inventory"] else "none"
                _out(
                    f"  {cinfo['name']} ({cid}) | Location: {cinfo['location']} | "
                    f"Status: {cinfo['status']} | Inventory: {inv}"
                )
            return 0

        if cmd == "epistemic":
            proj = store.load(args.novel_id)
            ledger = MnemosyneLedger(proj)
            ch = args.chapter if args.chapter is not None else len(proj.chapters)
            snap = ledger.serialize_epistemic_snapshot(ch)
            if args.json:
                _out(json.dumps(snap, ensure_ascii=False, indent=2))
                return 0
            _out(f"Bipartite Epistemic Belief Matrix K_t(a, f) — {proj.title} @ Chapter {ch}")
            _out("-" * 82)
            for row in snap["rows"]:
                summary = ", ".join(
                    f"{fid}={cell['belief'].upper()}" for fid, cell in row["cells"].items()
                )
                _out(f"  {row['character_name']} ({row['character_id']}): {summary}")
            if snap["dramatic_irony"]:
                _out("\nActive Dramatic Irony Pairs:")
                for pair in snap["dramatic_irony"][:8]:
                    note = (
                        f" (false belief: {pair['false_belief']})" if pair["false_belief"] else ""
                    )
                    _out(
                        f"  - [{pair['fact_id']}] {pair['knower_name']} KNOWS truth while "
                        f"{pair['unaware_name']} is {pair['unaware_state'].upper()}{note}"
                    )
            return 0

        if cmd == "audit":
            proj = store.load(args.novel_id)
            report = engine.audit_existing_project(proj)
            if args.json:
                _out(json.dumps(report, ensure_ascii=False, indent=2))
                return 0
            _out(
                f"Atropos Verification Report — {report['title']} | "
                f"Merkle Intact: {report['merkle_chain_intact']} | "
                f"All Chapters Clean: {report['all_chapters_clean']}"
            )
            _out("-" * 82)
            for ca in report["chapter_audits"]:
                _out(
                    f"  Ch.{ca['chapter_num']:02d} {ca['title']} | "
                    f"Rounds: {ca['audit_rounds']} | "
                    f"Intercepts Resolved: {ca['resolved_intercepts']}/{ca['historical_intercepts']} | "
                    f"Final State: {'VERIFIED' if ca['final_clean'] else 'VIOLATION'}"
                )
            return 0

        if cmd == "init":
            proj = asyncio.run(
                engine.bootstrap_novel(
                    premise=args.premise,
                    language=args.lang,
                    genre=args.genre,
                    planned_chapters=args.chapters,
                    novel_id=args.novel_id,
                )
            )
            _out(f"Bootstrapped '{proj.title}' (id={proj.id}, chapters_planned={proj.planned_chapters})")
            return 0

        if cmd == "plan":
            proj = store.load(args.novel_id)
            branches = asyncio.run(engine.propose_chapter_branches(proj))
            _out(f"Lachesis Counterfactual Branches for Chapter {len(proj.chapters) + 1}:")
            for b in branches:
                tag = "SELECTED" if b.selected else "CANDIDATE"
                _out(
                    f"  [{tag}] {b.branch_id} — {b.label} (Composite={b.scores.composite:.3f}, "
                    f"Pace={b.scores.pacing_alignment:.2f}, Debt={b.scores.foreshadow_relief:.2f}, "
                    f"Irony={b.scores.dramatic_irony:.2f})"
                )
                _out(f"    POV: {b.pov_character} @ {b.location_id} | {b.premise}")
            return 0

        if cmd == "write":
            proj = store.load(args.novel_id)
            if proj.is_showcase:
                proj = proj.model_copy(deep=True)
                proj.is_showcase = False
            for idx in range(max(1, args.count)):
                rec = asyncio.run(
                    engine.write_next_chapter(
                        proj,
                        selected_branch_id=args.branch if idx == 0 else None,
                    )
                )
                _out(
                    f"Committed Chapter {rec.chapter_num}: {rec.title} | "
                    f"Length: {rec.style_metrics.length_units} | "
                    f"Audit Rounds: {rec.audit_rounds} | Merkle: {rec.merkle_hash[:16]}"
                )
            return 0

        if cmd == "export":
            proj = store.load(args.novel_id)
            md = engine.export_markdown(proj)
            if args.out:
                out_path = Path(args.out).resolve()
                out_path.write_text(md, encoding="utf-8")
                _out(f"Exported manuscript to {out_path}")
            else:
                _out(md)
            return 0

    except Exception as exc:
        print(sanitize_terminal_text(f"Error: {exc}"), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
