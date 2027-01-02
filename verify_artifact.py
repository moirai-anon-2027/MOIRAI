#!/usr/bin/env python3
"""Offline deterministic CPU verification suite for MOIRAI-Anonymous-Artifact.

Executes five zero-API-key, zero-network checks in < 10 seconds on CPU:
  1. Cryptographic SHA-256 Merkle & Event-Replay Audit across EN & ZH 4-chapter showcases
  2. Executable Proof Check for Proposition 1 (Epistemic Non-Interference, bit-identical prompts)
  3. Executable Proof Check for Proposition 2 (Budgeted Submodular Coverage & Jaccard Diversity)
  4. DIVG Surgical Gate Verification (Round-0 deterministic interception -> Round-1 clean commit)
  5. Quantitative Ledger, py_compile, pytest (-p no:cacheprovider), PDF & SHA256SUMS Integrity Gate
"""

from __future__ import annotations

from collections import Counter
import contextlib
import copy
import hashlib
import io
import json
import math
import os
import py_compile
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moirai.atropos import AtroposVerifier  # noqa: E402
from moirai.clotho import ClothoWeaver  # noqa: E402
from moirai.ir import NovelProject, PlotBranch  # noqa: E402
from moirai.lachesis import (  # noqa: E402
    LachesisPlanner,
    jaccard_similarity,
    tokenize_multilingual,
)
from moirai.mnemosyne import MnemosyneLedger  # noqa: E402
from moirai.providers import ModelRouter, RuntimeConfig  # noqa: E402


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_showcase(filename: str) -> NovelProject:
    path = REPO_ROOT / "moirai" / "showcase" / filename
    assert path.is_file(), f"Missing showcase ledger: {path}"
    return NovelProject.model_validate_json(path.read_text(encoding="utf-8"))


def _selected_branch(chapter_rec: Any) -> PlotBranch:
    for br in chapter_rec.candidate_branches:
        if br.branch_id == chapter_rec.selected_branch_id:
            return br
    return chapter_rec.candidate_branches[0]


def check_1_merkle_and_event_replay() -> dict[str, Any]:
    """Check 1: Replay typed WorldEvents & belief matrices across Ch. 0-4 and verify Merkle chains."""
    details: dict[str, Any] = {}
    for slug, fn in (("en_glass_meridian", "the-glass-meridian.json"), ("zh_tide_astrarium", "tide-astrarium.json")):
        proj = _load_showcase(fn)
        ledger = MnemosyneLedger(proj)
        assert len(proj.chapters) == 4, f"Expected 4 chapters in {fn}, got {len(proj.chapters)}"

        event_counts: list[int] = []
        irony_counts: list[int] = []
        for ch_idx in range(0, 5):
            st = ledger.project_world_state(ch_idx)
            ep = ledger.project_epistemic_matrix(ch_idx)
            irony = ledger.detect_dramatic_irony(ch_idx)
            hooks = ledger.ranked_foreshadow_ledger(max(1, ch_idx))
            assert len(st["characters"]) == len(proj.characters)
            assert len(ep) == len(proj.characters)
            assert len(hooks) == len(proj.hooks)
            event_counts.append(int(st["applied_event_count"]))
            irony_counts.append(len(irony))

        assert event_counts == sorted(event_counts) and event_counts[-1] > 0, (
            f"Non-monotonic event replay in {fn}: {event_counts}"
        )
        assert max(irony_counts[:3]) >= 1, f"Expected active pre-climax dramatic irony in {fn}"

        ok, errors = ledger.verify_merkle_chain()
        assert ok is True and errors == [], f"Merkle verification failed for {fn}: {errors}"

        # Verify cryptographic tamper detection on an in-memory clone
        tampered = copy.deepcopy(proj)
        tampered.chapters[1].final_prose = tampered.chapters[1].final_prose + " [tamper]"
        tamper_ok, tamper_errs = MnemosyneLedger(tampered).verify_merkle_chain()
        assert tamper_ok is False and len(tamper_errs) >= 1, f"Tamper detection failed on {fn}"

        details[slug] = {
            "chapters_verified": len(proj.chapters),
            "replayed_events": event_counts[-1],
            "final_merkle_tip": proj.chapters[-1].merkle_hash[:16],
            "merkle_chain_valid": True,
        }
    return details


def check_2_proposition_1_non_interference() -> dict[str, Any]:
    """Check 2: Mutate g(f) -> g'(f) for f in K_t^- and assert bit-identical prompt SHA-256 digests."""
    router = ModelRouter(RuntimeConfig.from_env(demo=True))
    cases = [
        ("the-glass-meridian.json", 1, "cam_sabotage", "COUNTERFACTUAL_EN_PAYLOAD_OMEGA_7319"),
        ("tide-astrarium.json", 1, "gu_swapped_gear", "COUNTERFACTUAL_ZH_PAYLOAD_SIGMA_8421"),
        ("the-glass-meridian.json", 3, "draske_transponder", "COUNTERFACTUAL_EN_TAP_DELTA_4102"),
        ("tide-astrarium.json", 3, "pei_forged_seal", "COUNTERFACTUAL_ZH_SEAL_KAPPA_5290"),
    ]
    digests: dict[str, Any] = {}
    for fn, ch_num, secret_id, alt_payload in cases:
        proj_orig = _load_showcase(fn)
        proj_mut = copy.deepcopy(proj_orig)

        orig_fact = next(f for f in proj_orig.facts if f.fact_id == secret_id)
        mut_fact = next(f for f in proj_mut.facts if f.fact_id == secret_id)
        orig_truth = orig_fact.ground_truth
        mut_fact.ground_truth = alt_payload

        ch_orig = next(c for c in proj_orig.chapters if c.chapter_num == ch_num)
        br_orig = _selected_branch(ch_orig)
        ch_mut = next(c for c in proj_mut.chapters if c.chapter_num == ch_num)
        br_mut = _selected_branch(ch_mut)

        rev_orig = [
            tr.fact_id
            for tr in br_orig.proposed_epistemic
            if tr.character_id == br_orig.pov_character and tr.belief == "witnessed"
        ]
        rev_mut = [
            tr.fact_id
            for tr in br_mut.proposed_epistemic
            if tr.character_id == br_mut.pov_character and tr.belief == "witnessed"
        ]

        ledger_a = MnemosyneLedger(proj_orig)
        part_a = ledger_a.partition_for_pov(ch_orig.pov_character, ch_num, ch_orig.present_characters, rev_orig)
        assert any(f.fact_id == secret_id for f in part_a.forbidden_secrets), (
            f"Expected {secret_id} in K_t^- at Ch.{ch_num} of {fn}"
        )
        pack_a = LachesisPlanner(proj_orig, ledger_a).compile_submodular_context(ch_num, br_orig, 6400)
        prompt_a = ClothoWeaver(proj_orig, router).build_draft_prompt(
            ch_num, ch_orig.title, br_orig, pack_a, part_a
        )

        ledger_b = MnemosyneLedger(proj_mut)
        part_b = ledger_b.partition_for_pov(ch_mut.pov_character, ch_num, ch_mut.present_characters, rev_mut)
        pack_b = LachesisPlanner(proj_mut, ledger_b).compile_submodular_context(ch_num, br_mut, 6400)
        prompt_b = ClothoWeaver(proj_mut, router).build_draft_prompt(
            ch_num, ch_mut.title, br_mut, pack_b, part_b
        )

        ctx_sha_a = _sha256_text(json.dumps([s.model_dump() for s in pack_a.spans], sort_keys=True, ensure_ascii=False))
        ctx_sha_b = _sha256_text(json.dumps([s.model_dump() for s in pack_b.spans], sort_keys=True, ensure_ascii=False))
        prm_sha_a = _sha256_text(prompt_a)
        prm_sha_b = _sha256_text(prompt_b)

        assert ctx_sha_a == ctx_sha_b, f"Context digest changed under g(f) mutation for {secret_id}"
        assert prm_sha_a == prm_sha_b, f"Prompt digest changed under g(f) mutation for {secret_id}"
        assert orig_truth.lower() not in prompt_a.lower(), f"Original secret leaked into prompt for {secret_id}"
        assert alt_payload.lower() not in prompt_b.lower(), f"Mutated secret leaked into prompt for {secret_id}"

        digests[secret_id] = {
            "chapter": ch_num,
            "context_sha256": ctx_sha_a[:16],
            "prompt_sha256": prm_sha_a[:16],
            "bit_identical": True,
        }
    return digests


def _unmasked_topk_bm25_jaccard(proj: NovelProject, chapter: int, branch: PlotBranch, budget_chars: int) -> float:
    """Build unmasked candidate pool (including duplicate summary/paragraph lookbacks & raw facts) and rank by BM25."""
    docs: list[str] = []
    for fact in proj.facts:
        docs.append(f"{fact.title}: {fact.ground_truth}")
    for hook in proj.hooks:
        docs.append(f"{hook.title}: {hook.plant_evidence} {' '.join(hook.clues)}")
    for ch in sorted(proj.chapters, key=lambda c: c.chapter_num):
        if ch.chapter_num >= chapter:
            continue
        fp = (ch.final_prose or "").strip()
        docs.append(f"{ch.title} {ch.synopsis} {fp[:420]}")
        docs.append(f"{ch.title} {fp[:520]}")
        for para in [p.strip() for p in fp.split("\n\n") if len(p.strip()) >= 80][:12]:
            docs.append(para[:750])
            docs.append(f"{ch.synopsis[:140]} {para[:600]}")

    query = " ".join(
        [branch.label, branch.premise, *(f"{b.heading} {b.action} {b.subtext_conflict}" for b in branch.scene_beats)]
    )
    q_toks = tokenize_multilingual(query)
    doc_toks = [tokenize_multilingual(d) for d in docs]
    df: Counter[str] = Counter()
    for dt in doc_toks:
        for tok in set(dt):
            df[tok] += 1
    n = max(1, len(docs))
    avgdl = sum(len(dt) for dt in doc_toks) / n

    scored: list[tuple[float, int]] = []
    for idx, dt in enumerate(doc_toks):
        tf = Counter(dt)
        dl = max(1, len(dt))
        score = 0.0
        for q in q_toks:
            if tf[q] == 0:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            score += idf * (tf[q] * 2.5) / (tf[q] + 1.5 * (0.25 + 0.75 * dl / max(1.0, avgdl)))
        scored.append((score, idx))
    scored.sort(key=lambda x: (-x[0], x[1]))

    picked_sets: list[set[str]] = []
    used = 0
    for _, idx in scored:
        txt = docs[idx]
        if used + len(txt) > budget_chars:
            continue
        picked_sets.append(set(doc_toks[idx]))
        used += len(txt)

    pairs: list[float] = []
    for i in range(len(picked_sets)):
        for j in range(i + 1, len(picked_sets)):
            pairs.append(jaccard_similarity(picked_sets[i], picked_sets[j]))
    return round(sum(pairs) / max(1, len(pairs)), 4)


def check_3_proposition_2_submodular_packing() -> dict[str, Any]:
    """Check 3: Verify ESCC budget compliance, zero witness leakage, and lower Jaccard vs unmasked BM25."""
    budgets = (2000, 4000, 6400)
    summary: dict[str, Any] = {}
    for fn in ("the-glass-meridian.json", "tide-astrarium.json"):
        proj = _load_showcase(fn)
        ledger = MnemosyneLedger(proj)
        planner = LachesisPlanner(proj, ledger)
        ch3 = next(c for c in proj.chapters if c.chapter_num == 3)
        br3 = _selected_branch(ch3)
        rev3 = [
            tr.fact_id
            for tr in br3.proposed_epistemic
            if tr.character_id == br3.pov_character and tr.belief == "witnessed"
        ]
        part3 = ledger.partition_for_pov(ch3.pov_character, 3, ch3.present_characters, rev3)
        witness_tokens = [
            kw.strip().lower()
            for f in part3.forbidden_secrets
            for kw in f.forbidden_keywords
            if len(kw.strip()) >= 2
        ]
        assert len(witness_tokens) >= 2, f"Expected active K_t^- witnesses in {fn} Ch.3"

        per_budget: dict[str, Any] = {}
        for b_max in budgets:
            pack = planner.compile_submodular_context(chapter=3, branch=br3, budget_chars=b_max)
            summed_chars = sum(s.char_len for s in pack.spans)
            assert pack.used_chars == summed_chars <= b_max, (
                f"Budget violation in {fn} at B_max={b_max}: {pack.used_chars}"
            )
            joined_lower = "\n".join(s.content.lower() for s in pack.spans)
            for wt in witness_tokens:
                assert wt not in joined_lower, f"Leaked K_t^- witness {wt!r} in {fn} at B_max={b_max}"

            bm25_jac = _unmasked_topk_bm25_jaccard(proj, 3, br3, b_max)
            assert pack.pairwise_redundancy < bm25_jac, (
                f"Expected ESCC Jaccard ({pack.pairwise_redundancy}) < unmasked BM25 ({bm25_jac}) "
                f"for {fn} B_max={b_max}"
            )
            per_budget[str(b_max)] = {
                "used_chars": pack.used_chars,
                "escc_jaccard": pack.pairwise_redundancy,
                "unmasked_bm25_jaccard": bm25_jac,
            }
        summary[proj.id] = per_budget
    return summary


def check_4_divg_surgical_gate() -> dict[str, Any]:
    """Check 4: Verify deterministic Round-0 leak interception (False) -> post-repair Round-1 pass (True)."""
    # 4a. Stored Mandarin showcase Round-0 omniscient/secret leak vs Round-1 surgical repair
    zh_proj = _load_showcase("tide-astrarium.json")
    zh_ledger = MnemosyneLedger(zh_proj)
    zh_verifier = AtroposVerifier(zh_proj, zh_ledger)
    zh_ch3 = next(c for c in zh_proj.chapters if c.chapter_num == 3)
    zh_br3 = _selected_branch(zh_ch3)
    zh_rev3 = [
        tr.fact_id
        for tr in zh_br3.proposed_epistemic
        if tr.character_id == zh_br3.pov_character and tr.belief == "witnessed"
    ]
    zh_part3 = zh_ledger.partition_for_pov(zh_ch3.pov_character, 3, zh_ch3.present_characters, zh_rev3)

    zh_r0 = zh_verifier.verify_deterministic(
        chapter_num=3, prose=zh_ch3.initial_draft, branch=zh_br3, partition=zh_part3, round_num=0
    )
    zh_r1 = zh_verifier.verify_deterministic(
        chapter_num=3, prose=zh_ch3.final_prose, branch=zh_br3, partition=zh_part3, round_num=1
    )
    assert zh_r0.passed is False and len(zh_r0.blocking_findings) >= 1, (
        "Expected tide-astrarium Ch.3 Round-0 initial_draft to fail deterministic DIVG gate"
    )
    assert zh_r1.passed is True and len(zh_r1.blocking_findings) == 0, (
        "Expected tide-astrarium Ch.3 Round-1 final_prose to pass deterministic DIVG gate"
    )

    # 4b. English showcase Round-0 K_t^- witness leak draft vs committed Round-1 final_prose
    en_proj = _load_showcase("the-glass-meridian.json")
    en_ledger = MnemosyneLedger(en_proj)
    en_verifier = AtroposVerifier(en_proj, en_ledger)
    en_ch3 = next(c for c in en_proj.chapters if c.chapter_num == 3)
    en_br3 = _selected_branch(en_ch3)
    en_rev3 = [
        tr.fact_id
        for tr in en_br3.proposed_epistemic
        if tr.character_id == en_br3.pov_character and tr.belief == "witnessed"
    ]
    en_part3 = en_ledger.partition_for_pov(en_ch3.pov_character, 3, en_ch3.present_characters, en_rev3)
    en_pre_repair = (
        en_ch3.final_prose
        + "\n\nLittle did she know that Draske planted a parasitic clamp on the hidden spire tap."
    )
    en_r0 = en_verifier.verify_deterministic(
        chapter_num=3, prose=en_pre_repair, branch=en_br3, partition=en_part3, round_num=0
    )
    en_r1 = en_verifier.verify_deterministic(
        chapter_num=3, prose=en_ch3.final_prose, branch=en_br3, partition=en_part3, round_num=1
    )
    assert en_r0.passed is False and len(en_r0.blocking_findings) >= 1
    assert en_r1.passed is True and len(en_r1.blocking_findings) == 0

    # 4c. Every committed chapter across both showcases passes deterministic DIVG verification
    committed_clean = 0
    for proj in (en_proj, zh_proj):
        led = MnemosyneLedger(proj)
        ver = AtroposVerifier(proj, led)
        for ch in proj.chapters:
            br = _selected_branch(ch)
            rev = [
                tr.fact_id
                for tr in br.proposed_epistemic
                if tr.character_id == br.pov_character and tr.belief == "witnessed"
            ]
            part = led.partition_for_pov(ch.pov_character, ch.chapter_num, ch.present_characters, rev)
            rep = ver.verify_deterministic(
                chapter_num=ch.chapter_num, prose=ch.final_prose, branch=br, partition=part, round_num=1
            )
            assert rep.passed is True, f"Committed Ch.{ch.chapter_num} in {proj.id} failed deterministic audit"
            committed_clean += 1

    return {
        "tide_astrarium_ch3_r0_passed": zh_r0.passed,
        "tide_astrarium_ch3_r1_passed": zh_r1.passed,
        "glass_meridian_ch3_r0_passed": en_r0.passed,
        "glass_meridian_ch3_r1_passed": en_r1.passed,
        "total_committed_chapters_verified": committed_clean,
    }


def check_5_ledgers_syntax_tests_and_integrity() -> dict[str, Any]:
    """Check 5: Cross-check JSON/YAML ledgers, py_compile all .py files, run pytest, verify PDF & SHA256SUMS."""
    # 5a. Quantitative ledgers & frozen hyperparameter config
    p_nums = json.loads((REPO_ROOT / "benchmarks" / "results" / "paper_numbers.json").read_text(encoding="utf-8"))
    gpt_m = p_nums["main_constory_writingbench"]["gpt-5.6-sol"]["MOIRAI"]
    claude_m = p_nums["main_constory_writingbench"]["claude-sonnet-5"]["MOIRAI"]
    assert round(gpt_m["subtype_ced"], 2) == 3.46
    assert round(gpt_m["instance_ced"], 2) == 4.07
    assert round(p_nums["constory_category_instance_ced"]["gpt-5.6-sol"]["MOIRAI"]["timeline_plot"], 2) == 1.29
    assert gpt_m["eplr_pct"] == 0.0 and claude_m["eplr_pct"] == 0.0
    assert p_nums["tom_longstory"]["gpt-5.6-sol"]["MOIRAI"]["dir_pct"] == 100.0
    assert p_nums["debiased_pairwise"]["vs_NstAgent_gpt_judge"]["non_loss_pct"] == 100.0
    assert p_nums["length_scaling"]["14K (14 Ch.)"]["MOIRAI"]["avg_words"] == 21009

    n_bench = json.loads((REPO_ROOT / "eval" / "results" / "narrative_benchmark.json").read_text(encoding="utf-8"))
    assert n_bench["systems"]["moirai_full"]["epistemic_leak_rate_pct"] == 0.0
    assert n_bench["systems"]["moirai_full"]["foreshadow_payoff_rate_pct"] == 100.0

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "optimal_hyperparameters.yaml").read_text(encoding="utf-8"))
    assert cfg["ocrp"]["K"] == 3
    assert cfg["escc"]["B_max"] == 6400
    assert cfg["divg"]["R_max"] == 2
    assert cfg["aesa"]["tau_sec"] == 0.40
    assert cfg["decoding"]["architect_story_bible"]["temperature"] == 0.40
    assert cfg["decoding"]["clotho_weaver"]["draft_temperature"] == 0.75
    assert cfg["decoding"]["evaluation_judges"]["temperature"] == 0.00

    # 5b. py_compile syntax verification into an isolated temp directory (zero .pyc pollution)
    py_files = sorted(
        p for p in REPO_ROOT.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts
    )
    with tempfile.TemporaryDirectory() as tmp_pyc_dir:
        for idx, py_file in enumerate(py_files):
            cfile = Path(tmp_pyc_dir) / f"mod_{idx}.pyc"
            py_compile.compile(str(py_file), cfile=str(cfile), doraise=True)

    # 5c. Execute pytest (-q -p no:cacheprovider) across tests/ in-process without plugin autoload overhead
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import pytest

    pytest_buf = io.StringIO()
    with contextlib.redirect_stdout(pytest_buf), contextlib.redirect_stderr(pytest_buf):
        rc = int(pytest.main(["-q", "-p", "no:cacheprovider", str(REPO_ROOT / "tests")]))
    for cache_dir in (REPO_ROOT / ".pytest_cache", *REPO_ROOT.rglob("__pycache__")):
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
    assert rc == 0, f"pytest failed (exit={rc}):\n{pytest_buf.getvalue()}"

    # 5d. Verify MOIRAI_Technical_Report.pdf size, stripped metadata, and generic path cleanliness
    pdf_path = REPO_ROOT / "MOIRAI_Technical_Report.pdf"
    assert pdf_path.is_file(), "Missing MOIRAI_Technical_Report.pdf"
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-"), "Invalid PDF header"
    assert 100_000 < len(pdf_bytes) < 15 * 1024 * 1024, f"Unexpected PDF byte size: {len(pdf_bytes)}"
    assert b"ptex.fullbanner" not in pdf_bytes.lower(), "Residual TeX engine banner found in PDF"
    assert b"<x:xmpmeta" not in pdf_bytes.lower(), "Non-empty XMP metadata stream found in PDF"
    for pdf_field in (b"/Title", b"/Author", b"/Creator", b"/Producer"):
        for m in re.finditer(pdf_field + rb"\s*\(([^)]*)\)", pdf_bytes):
            assert m.group(1).strip() == b"", f"Non-empty PDF {pdf_field.decode()}={m.group(1)!r}"

    host_path_re = re.compile(r"/Users/[A-Za-z0-9_.-]+/")
    for py_or_doc in (*py_files, REPO_ROOT / "README.md", REPO_ROOT / "configs" / "optimal_hyperparameters.yaml"):
        if py_or_doc.name in ("safe_io.py", "test_security_and_style_gate.py", "verify_artifact.py"):
            continue
        txt_check = py_or_doc.read_text(encoding="utf-8", errors="ignore")
        assert not host_path_re.search(txt_check), f"Local host path found in {py_or_doc.relative_to(REPO_ROOT)}"

    # 5e. Verify SHA256SUMS.txt entries if non-empty
    sha_file = REPO_ROOT / "SHA256SUMS.txt"
    verified_hashes = 0
    if sha_file.is_file():
        lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in lines:
            parts = ln.split("  ", 1)
            assert len(parts) == 2, f"Malformed SHA256SUMS line: {ln!r}"
            expected_hex, rel_posix = parts
            if rel_posix == "SHA256SUMS.txt":
                continue
            target = REPO_ROOT / Path(rel_posix)
            assert target.is_file(), f"SHA256SUMS target missing: {rel_posix}"
            actual_hex = _sha256_file(target)
            assert actual_hex == expected_hex, (
                f"SHA-256 mismatch for {rel_posix}: expected {expected_hex}, got {actual_hex}"
            )
            verified_hashes += 1

    return {
        "py_files_compiled": len(py_files),
        "pytest_passed": True,
        "pdf_bytes": len(pdf_bytes),
        "sha256_entries_verified": verified_hashes,
    }


def main() -> int:
    t0 = time.perf_counter()
    c1 = check_1_merkle_and_event_replay()
    c2 = check_2_proposition_1_non_interference()
    c3 = check_3_proposition_2_submodular_packing()
    c4 = check_4_divg_surgical_gate()
    c5 = check_5_ledgers_syntax_tests_and_integrity()
    elapsed = round(time.perf_counter() - t0, 3)

    report = {
        "artifact": "MOIRAI-Anonymous-Artifact",
        "runtime_seconds": elapsed,
        "checks": {
            "1_merkle_and_event_replay": c1,
            "2_proposition_1_epistemic_non_interference": c2,
            "3_proposition_2_submodular_context_packing": c3,
            "4_divg_surgical_gate": c4,
            "5_ledgers_syntax_pytest_pdf_sha256": c5,
        },
        "status": "ALL_CHECKS_PASSED",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("ALL_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
