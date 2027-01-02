"""Integration tests for FastAPI endpoints, CLI commands, GBK console safety, and Stdio MCP."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from moirai.cli import main as cli_main
from moirai.ir import (
    ChapterRecord,
    CharacterSpec,
    EpistemicFact,
    ForeshadowHook,
    LocationSpec,
    NovelProject,
)
from moirai.mcp_server import MoiraiMCPServer
from moirai.mnemosyne import GENESIS_MERKLE_HASH, MnemosyneLedger
from moirai.safe_io import _wrap_safe_stream, scrub_sensitive_text, validate_safe_slug
from moirai.server import create_app
from moirai.store import NovelStore


def _seed_temp_store(tmp_path: Path) -> NovelStore:
    store = NovelStore(root=tmp_path, include_showcase=False)
    prose = "Clara adjusted the vernier micrometer beneath the amber lamp."
    h1 = MnemosyneLedger.compute_chapter_merkle_hash(
        prev_hash=GENESIS_MERKLE_HASH,
        chapter_num=1,
        final_prose=prose,
        events=[],
        epistemic=[],
        hooks_updated=[],
    )
    proj = NovelProject(
        id="unit-chronicle",
        title="Unit Chronicle",
        subtitle="Sub-Kelvin Notes",
        language="en",
        genre="Mystery",
        logline="A test chronicle.",
        planned_chapters=2,
        characters=[
            CharacterSpec(id="clara", name="Clara", initial_location="lab", initial_status="active")
        ],
        locations=[LocationSpec(id="lab", name="Optics Lab")],
        facts=[
            EpistemicFact(
                fact_id="f1",
                title=" Calibration Offset",
                ground_truth="Offset is 11ms.",
                secrecy_level=0.8,
                forbidden_keywords=["11ms secret"],
            )
        ],
        hooks=[
            ForeshadowHook(
                hook_id="h1",
                title="Loose screw",
                planted_chapter=1,
                min_payoff_chapter=2,
                max_payoff_chapter=2,
            )
        ],
        chapters=[
            ChapterRecord(
                chapter_num=1,
                title="Watch One",
                pov_character="clara",
                location_id="lab",
                final_prose=prose,
                prev_merkle_hash=GENESIS_MERKLE_HASH,
                merkle_hash=h1,
            )
        ],
    )
    store.save(proj)
    return store


def test_fastapi_demo_endpoints(tmp_path: Path) -> None:
    _seed_temp_store(tmp_path)
    app = create_app(demo=True, store_root=tmp_path)
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert health["mode"] == "demo"
    assert health["ready"] is True

    novels = client.get("/api/novels").json()["novels"]
    assert any(n["id"] == "unit-chronicle" for n in novels)

    detail = client.get("/api/novels/unit-chronicle").json()
    assert detail["verification"]["merkle_chain_intact"] is True
    assert detail["project"]["title"] == "Unit Chronicle"

    ep = client.get("/api/novels/unit-chronicle/epistemic?chapter=1").json()
    assert len(ep["rows"]) == 1

    audit = client.get("/api/novels/unit-chronicle/audit").json()
    assert audit["merkle_chain_intact"] is True
    assert audit["all_chapters_clean"] is True

    md = client.get("/api/novels/unit-chronicle/export").text
    assert "# Unit Chronicle" in md
    assert "Watch One" in md

    # Live mutation blocked in demo mode
    res_block = client.post(
        "/api/novels/bootstrap",
        json={"premise": "A new test novel premise that is long enough."},
    )
    assert res_block.status_code == 400


def test_cli_commands_and_gbk_stream_safety(tmp_path: Path, capsys) -> None:
    _seed_temp_store(tmp_path)
    sdir = str(tmp_path)

    assert cli_main(["status", "--demo", "--store-dir", sdir]) == 0
    assert cli_main(["list", "--demo", "--store-dir", sdir]) == 0
    assert cli_main(["inspect", "unit-chronicle", "--demo", "--store-dir", sdir]) == 0
    assert cli_main(["state", "unit-chronicle", "--demo", "--store-dir", sdir]) == 0
    assert cli_main(["epistemic", "unit-chronicle", "--demo", "--store-dir", sdir]) == 0
    assert cli_main(["audit", "unit-chronicle", "--demo", "--store-dir", sdir]) == 0

    captured = capsys.readouterr().out
    assert "Unit Chronicle" in captured
    assert "INTACT" in captured

    # Verify narrow-encoding Windows GBK stream never raises UnicodeEncodeError
    raw_bytes = io.BytesIO()
    gbk_writer = io.TextIOWrapper(raw_bytes, encoding="gbk")
    safe = _wrap_safe_stream(gbk_writer)
    safe.write("Moirai — 潮汐司天监 · non-GBK symbol \u2699\n")
    safe.flush()
    assert len(raw_bytes.getvalue()) > 10


def test_zero_dep_mcp_server_protocol(tmp_path: Path) -> None:
    store = _seed_temp_store(tmp_path)
    mcp = MoiraiMCPServer(demo=True, store=store)

    init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "moirai"

    tools_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert "moirai_epistemic_matrix" in tool_names
    assert "moirai_audit_novel" in tool_names

    call_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "moirai_audit_novel", "arguments": {"novel_id": "unit-chronicle"}},
        }
    )
    assert call_resp["result"]["isError"] is False
    assert "merkle_chain_intact" in call_resp["result"]["content"][0]["text"]


def test_secret_scrubber_and_slug_validation() -> None:
    fake_tok = "sk-" + "unit_test_placeholder_987654321"
    leaked = f"Key {fake_tok} at https://private-gateway.example.xyz/v1 from /home/alice/work"
    cleaned = scrub_sensitive_text(leaked)
    assert "unit_test_placeholder" not in cleaned
    assert "private-gateway.example.xyz" not in cleaned
    assert "/home/alice" not in cleaned

    with pytest.raises(ValueError):
        validate_safe_slug("../escape")
    with pytest.raises(ValueError):
        validate_safe_slug("con")
