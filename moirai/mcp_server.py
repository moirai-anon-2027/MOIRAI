"""Zero-Dependency JSON-RPC 2.0 Stdio MCP Server for Moirai."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from . import APP_NAME, APP_VERSION
from .engine import MoiraiEngine
from .lachesis import LachesisPlanner
from .mnemosyne import MnemosyneLedger
from .providers import ModelRouter, RuntimeConfig
from .store import NovelStore

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS_MANIFEST: list[dict[str, Any]] = [
    {
        "name": "moirai_list_novels",
        "description": "List all workspace and bundled showcase novel ledgers with Merkle verification status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "moirai_world_state",
        "description": "Replay Mnemosyne WorldEvents up to a target chapter to inspect entity locations, statuses, and inventories.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "novel_id": {"type": "string"},
                "chapter": {"type": "integer", "minimum": 0},
            },
            "required": ["novel_id"],
        },
    },
    {
        "name": "moirai_epistemic_matrix",
        "description": "Query the bipartite character-by-secret epistemic belief matrix K_t(a, f) and dramatic irony pairs at chapter t.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "novel_id": {"type": "string"},
                "chapter": {"type": "integer", "minimum": 0},
            },
            "required": ["novel_id"],
        },
    },
    {
        "name": "moirai_foreshadow_ledger",
        "description": "Inspect Chekhov foreshadowing hooks ranked by logistic urgency debt U(h, c).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "novel_id": {"type": "string"},
                "chapter": {"type": "integer", "minimum": 1},
            },
            "required": ["novel_id"],
        },
    },
    {
        "name": "moirai_pack_pov_context",
        "description": "Compile a POV-filtered submodular context pack masking unrevealed K- secrets under a strict character budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "novel_id": {"type": "string"},
                "chapter": {"type": "integer", "minimum": 1},
                "budget_chars": {"type": "integer", "minimum": 800, "maximum": 32000},
            },
            "required": ["novel_id", "chapter"],
        },
    },
    {
        "name": "moirai_audit_novel",
        "description": "Run Atropos deterministic epistemic, continuity, cliché, and SHA-256 Merkle chain verification across a novel.",
        "inputSchema": {
            "type": "object",
            "properties": {"novel_id": {"type": "string"}},
            "required": ["novel_id"],
        },
    },
    {
        "name": "moirai_write_chapter",
        "description": "Run the autonomous Lachesis -> Clotho -> Atropos -> Mnemosyne pipeline to plan, weave, verify, and commit the next chapter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "novel_id": {"type": "string"},
                "selected_branch_id": {"type": "string"},
            },
            "required": ["novel_id"],
        },
    },
]

RESOURCES_MANIFEST: list[dict[str, Any]] = [
    {
        "uri": "moirai://catalog",
        "name": "Moirai Novel Catalog",
        "mimeType": "application/json",
        "description": "Summary of all workspace and showcase novel ledgers.",
    },
    {
        "uri": "moirai://architecture",
        "name": "Moirai Subsystem Specification",
        "mimeType": "text/markdown",
        "description": "Overview of Mnemosyne, Lachesis, Clotho, and Atropos invariants.",
    },
]


class MoiraiMCPServer:
    """Stdio JSON-RPC 2.0 server supporting both NDJSON and Content-Length framing."""

    def __init__(self, *, demo: bool = False, store: NovelStore | None = None) -> None:
        self.config = RuntimeConfig.from_env(demo=demo)
        self.store = store or NovelStore()
        self.engine = MoiraiEngine(store=self.store, router=ModelRouter(self.config), config=self.config)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications require no response
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": APP_NAME.lower(), "version": APP_VERSION},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS_MANIFEST}
            elif method == "resources/list":
                result = {"resources": RESOURCES_MANIFEST}
            elif method == "resources/read":
                result = self._read_resource(str(params.get("uri") or ""))
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                args = params.get("arguments") or {}
                payload = self._dispatch_tool(tool_name, args)
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, ensure_ascii=False, indent=2),
                        }
                    ],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "moirai://catalog":
            text = json.dumps(self.store.list_summaries(), ensure_ascii=False, indent=2)
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
        if uri == "moirai://architecture":
            doc = (
                "# Moirai Architecture\n\n"
                "1. Mnemosyne: Event-sourced WorldEvents, Bipartite Epistemic Matrix K_t(a, f), Chekhov Debt Ledger, SHA-256 Merkle chain.\n"
                "2. Lachesis: Counterfactual multi-branch plot sandbox and POV-filtered submodular context compiler.\n"
                "3. Clotho: Beat choreography, literary prose synthesis, and burstiness/cadence refinement.\n"
                "4. Atropos: Deterministic + semantic perspective leak, continuity, and anti-cliché verification gate.\n"
            )
            return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": doc}]}
        raise ValueError(f"Unknown resource URI: {uri}")

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "moirai_list_novels":
            return {"novels": self.store.list_summaries()}

        novel_id = str(args.get("novel_id") or "")
        project = self.store.load(novel_id)
        ledger = MnemosyneLedger(project)

        if name == "moirai_world_state":
            ch = args.get("chapter")
            return ledger.project_world_state(int(ch) if ch is not None else None)

        if name == "moirai_epistemic_matrix":
            ch = int(args["chapter"]) if args.get("chapter") is not None else len(project.chapters)
            return ledger.serialize_epistemic_snapshot(ch)

        if name == "moirai_foreshadow_ledger":
            ch = int(args["chapter"]) if args.get("chapter") is not None else (len(project.chapters) + 1)
            return {"novel_id": project.id, "chapter": ch, "hooks": ledger.ranked_foreshadow_ledger(ch)}

        if name == "moirai_pack_pov_context":
            ch_num = int(args["chapter"])
            budget = int(args.get("budget_chars") or 6400)
            planner = LachesisPlanner(project, ledger)
            existing = next((c for c in project.chapters if c.chapter_num == ch_num), None)
            if existing and existing.candidate_branches:
                branch = next(
                    (b for b in existing.candidate_branches if b.selected),
                    existing.candidate_branches[0],
                )
            else:
                pov = project.characters[0].id if project.characters else "protagonist"
                loc = project.locations[0].id if project.locations else "origin"
                from .ir import PlotBranch

                branch = PlotBranch(
                    branch_id=f"ch{ch_num}-probe",
                    label=f"Chapter {ch_num}",
                    pov_character=pov,
                    present_characters=[c.id for c in project.characters[:2]],
                    location_id=loc,
                )
            pack = planner.compile_submodular_context(ch_num, branch, budget_chars=budget)
            return pack.model_dump(mode="json")

        if name == "moirai_audit_novel":
            return self.engine.audit_existing_project(project)

        if name == "moirai_write_chapter":
            sel = args.get("selected_branch_id")
            rec = asyncio.run(
                self.engine.write_next_chapter(
                    project,
                    selected_branch_id=str(sel) if sel else None,
                )
            )
            return {
                "chapter_num": rec.chapter_num,
                "title": rec.title,
                "merkle_hash": rec.merkle_hash,
                "audit_passed": rec.audit_passed,
                "audit_rounds": rec.audit_rounds,
                "length_units": rec.style_metrics.length_units,
            }

        raise ValueError(f"Unknown tool: {name}")

    def serve_stdio(self) -> None:
        """Run blocking stdio loop auto-detecting Content-Length headers or NDJSON lines."""
        stdin = sys.stdin.buffer
        stdout = sys.stdout.buffer

        while True:
            first_line = stdin.readline()
            if not first_line:
                break
            stripped = first_line.strip()
            if not stripped:
                continue

            use_headers = stripped.lower().startswith(b"content-length:")
            if use_headers:
                length = int(stripped.split(b":", 1)[1].strip())
                # Consume remaining headers up to blank line
                while True:
                    hdr = stdin.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                raw_body = stdin.read(length)
            else:
                raw_body = stripped

            try:
                req = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                _write_stdio_message(stdout, err_resp, framed=use_headers)
                continue

            resp = self.handle_request(req)
            if resp is not None:
                _write_stdio_message(stdout, resp, framed=use_headers)


def _write_stdio_message(stdout: Any, message: dict[str, Any], *, framed: bool) -> None:
    encoded = json.dumps(message, ensure_ascii=False).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stdout.write(header + encoded)
    else:
        stdout.write(encoded + b"\n")
    stdout.flush()
