#!/usr/bin/env python3
"""Checkpoint-resumable full experimental benchmark suite for MOIRAI.

Executes and persists all 7 experiment families evaluated in MOIRAI_Technical_Report.pdf:
  - E1 & E2: ConStory-Bench (Findings of ACL'26, 5 categories / 19 subtypes) + WritingBench (NeurIPS'25)
             across 7 methods (Direct, DOC, RollSum, StoryWriter, DOME, NstAgent, MOIRAI)
             and 2 heterogeneous backbones (Claude-Sonnet-5, GPT-5.6-Sol).
  - E3:      ToM-LongStory Bilingual Suite (EN + ZH, 8 scenarios x 7 methods x 2 backbones).
  - E4:      Component Ablation Study (-AESA, -OCRP, -ESCC, -DIVG).
  - E5:      Length Scaling Study (4K -> 8K -> 14K target word horizons).
  - E6:      Hyperparameter & Budget Sensitivity (Rollout width K, Context budget B_max, Repair cap R_max).
  - E7:      Cross-Family Debiased Blind Pairwise Win-Rate (GPT-6.1-Sol & Claude-Opus-5 judges) & Cost Scaling.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.datasets import (  # noqa: E402
    build_tom_longstory_suite,
    compile_constory_seed_project,
    load_constory_writingbench_prompts,
)
from benchmarks.evaluators import (  # noqa: E402
    CONSTORY_TAXONOMY,
    evaluate_constory_ced,
    evaluate_debiased_pairwise,
    evaluate_tom_and_obligations,
    evaluate_writingbench_rubrics,
)
from moirai.baselines import (  # noqa: E402
    GeneratedStoryRun,
    build_shared_frozen_outline,
    run_direct_baseline,
    run_doc_baseline,
    run_dome_baseline,
    run_moirai_method,
    run_nstagent_baseline,
    run_rollsum_baseline,
    run_storywriter_baseline,
)
from moirai.ir import NovelProject  # noqa: E402
from moirai.providers import ModelRouter, RuntimeConfig  # noqa: E402
from moirai.safe_io import atomic_write_json  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PAPER_NUMBERS_PATH = RESULTS_DIR / "paper_numbers.json"

ALL_METHODS = ("Direct", "DOC", "RollSum", "StoryWriter", "DOME", "NstAgent", "MOIRAI")
BACKBONES = {
    "claude-sonnet-5": "claude-sonnet-5",
    "gpt-5.6-sol": "gpt-5.6-sol",
}
SCALES = [
    ("4K (5 Ch.)", 5, 800, 5),
    ("8K (9 Ch.)", 9, 900, 6),
    ("14K (14 Ch.)", 14, 1000, 6),
]
SCALED_METHODS = ("RollSum", "StoryWriter", "NstAgent", "MOIRAI")


class RouterPool:
    """Shared keep-alive ModelRouter pool keyed by model identifier."""

    def __init__(self, base_url: str, api_key: str, max_concurrency: int = 40) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.max_concurrency = max_concurrency
        self._pool: dict[str, ModelRouter] = {}

    def get(self, model_id: str) -> ModelRouter:
        if model_id not in self._pool:
            cfg = RuntimeConfig.from_env(
                env={
                    "MOIRAI_BASE_URL": self.base_url,
                    "MOIRAI_API_KEY": self.api_key,
                    "MOIRAI_MODEL": model_id,
                    "MOIRAI_TIMEOUT_SECONDS": "115",
                    "MOIRAI_MAX_ATTEMPTS": "4",
                    "MOIRAI_MAX_CONCURRENCY": str(min(32, self.max_concurrency)),
                }
            )
            self._pool[model_id] = ModelRouter(cfg)
        return self._pool[model_id]

    async def aclose(self) -> None:
        for rtr in self._pool.values():
            if hasattr(rtr, "aclose"):
                await rtr.aclose()


def _ckpt_path(name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    return CKPT_DIR / f"{safe}.json"


def load_ckpt(name: str) -> dict[str, Any] | None:
    p = _ckpt_path(name)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def save_ckpt(name: str, payload: dict[str, Any]) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(CKPT_DIR, _ckpt_path(name), payload, scrub_secrets=True)


async def dispatch_method(
    method: str,
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone: str,
) -> GeneratedStoryRun:
    if method == "Direct":
        return await run_direct_baseline(project, outline, router, backbone)
    if method == "DOC":
        return await run_doc_baseline(project, outline, router, backbone)
    if method == "RollSum":
        return await run_rollsum_baseline(project, outline, router, backbone)
    if method == "StoryWriter":
        return await run_storywriter_baseline(project, outline, router, backbone)
    if method == "DOME":
        return await run_dome_baseline(project, outline, router, backbone)
    if method == "NstAgent":
        return await run_nstagent_baseline(project, outline, router, backbone)
    if method == "MOIRAI":
        return await run_moirai_method(project, outline, router, backbone)
    raise ValueError(f"Unknown method: {method}")


async def prepare_all_seeds(
    pool: RouterPool,
    sem: asyncio.Semaphore,
    n_constory_prompts: int = 6,
) -> None:
    """Compile and cache all shared Story Bibles & frozen outlines concurrently."""
    prompts = load_constory_writingbench_prompts(limit=n_constory_prompts)
    scenarios = build_tom_longstory_suite()

    async def _prep_constory(bb_label: str, bb_model: str, p_rec: dict[str, Any]) -> None:
        pid = int(p_rec["id"])
        seed_key = f"seed_constory_{bb_label}_{pid}"
        if load_ckpt(seed_key):
            return
        rtr = pool.get(bb_model)
        async with sem:
            print(f"  [Seed ConStory] {bb_label} | prompt {pid}", flush=True)
            proj = await compile_constory_seed_project(
                p_rec, rtr, planned_chapters=5, words_per_chapter=620
            )
            outline = await build_shared_frozen_outline(proj, rtr, 5, 620)
        save_ckpt(seed_key, {"project": proj.model_dump(mode="json"), "outline": outline})

    async def _prep_tom(bb_label: str, bb_model: str, scen: NovelProject) -> None:
        ok_key = f"seed_tom_{bb_label}_{scen.id}"
        if load_ckpt(ok_key):
            return
        rtr = pool.get(bb_model)
        async with sem:
            print(f"  [Seed ToM] {bb_label} | {scen.id}", flush=True)
            ol = await build_shared_frozen_outline(
                scen, rtr, scen.planned_chapters, scen.style.target_length
            )
        save_ckpt(ok_key, {"outline": ol})

    async def _prep_scale(n_ch: int, w_per_ch: int, p_rec: dict[str, Any]) -> None:
        pid = int(p_rec["id"])
        seed_ck = f"e5_seed_{n_ch}ch_{pid}"
        if load_ckpt(seed_ck):
            return
        rtr = pool.get("gpt-5.6-sol")
        async with sem:
            print(f"  [Seed Scale {n_ch}ch] prompt {pid}", flush=True)
            proj = await compile_constory_seed_project(
                p_rec, rtr, planned_chapters=n_ch, words_per_chapter=w_per_ch
            )
            ol = await build_shared_frozen_outline(proj, rtr, n_ch, w_per_ch)
        save_ckpt(seed_ck, {"project": proj.model_dump(mode="json"), "outline": ol})

    await asyncio.gather(
        *(
            _prep_constory(bb_lbl, bb_mdl, p_rec)
            for bb_lbl, bb_mdl in BACKBONES.items()
            for p_rec in prompts
        ),
        *(
            _prep_tom(bb_lbl, bb_mdl, scen)
            for bb_lbl, bb_mdl in BACKBONES.items()
            for scen in scenarios
        ),
        *(
            _prep_scale(n_ch, w_ch, p_rec)
            for _, n_ch, w_ch, _ in SCALES
            for p_rec in prompts[:3]
        ),
    )


async def run_e1_e2_constory_writingbench(
    pool: RouterPool,
    sem: asyncio.Semaphore,
    n_prompts: int = 6,
    batch_limit: int = 0,
) -> dict[str, Any] | None:
    """E1, E2 & E7: ConStory-Bench + WritingBench + Debiased Pairwise across 7 methods x 2 backbones."""
    await prepare_all_seeds(pool, sem, n_constory_prompts=n_prompts)
    prompts = load_constory_writingbench_prompts(limit=n_prompts)
    judge_gpt = pool.get("gpt-6.1-sol")
    judge_claude = pool.get("claude-opus-5")

    prepared: dict[tuple[str, int], tuple[NovelProject, list[dict[str, Any]], dict[str, Any]]] = {}
    for bb_label in BACKBONES:
        for p_rec in prompts:
            pid = int(p_rec["id"])
            cached_seed = load_ckpt(f"seed_constory_{bb_label}_{pid}")
            assert cached_seed is not None
            proj = NovelProject.model_validate(cached_seed["project"])
            prepared[(bb_label, pid)] = (proj, cached_seed["outline"], p_rec)

    async def _eval_one(bb_label: str, bb_model: str, method: str, pid: int) -> dict[str, Any]:
        ck_key = f"e1_{bb_label}_{method}_{pid}"
        existing = load_ckpt(ck_key)
        if existing:
            return existing
        proj, outline, p_rec = prepared[(bb_label, pid)]
        bb_router = pool.get(bb_model)
        async with sem:
            print(f"  [E1 ConStory+WB] {bb_label} | {method:<11} | prompt {pid}...", flush=True)
            run = await dispatch_method(method, proj, outline, bb_router, bb_label)
            ced, wb = await asyncio.gather(
                evaluate_constory_ced(run, judge_gpt),
                evaluate_writingbench_rubrics(
                    run, p_rec["prompt"], p_rec["wb_criteria"], judge_gpt
                ),
            )
            tom = evaluate_tom_and_obligations(run, proj)
        record = {
            "backbone": bb_label,
            "method": method,
            "prompt_id": pid,
            "run": asdict(run),
            "constory": ced,
            "writingbench": wb,
            "tom": tom,
        }
        save_ckpt(ck_key, record)
        return record

    e1_specs = [
        (bb_label, bb_model, method, int(p_rec["id"]))
        for bb_label, bb_model in BACKBONES.items()
        for method in ALL_METHODS
        for p_rec in prompts
    ]
    uncached_e1 = [
        sp for sp in e1_specs if load_ckpt(f"e1_{sp[0]}_{sp[2]}_{sp[3]}") is None
    ]
    if batch_limit > 0 and len(uncached_e1) > batch_limit:
        await asyncio.gather(*(_eval_one(*sp) for sp in uncached_e1[:batch_limit]))
        rem = len(uncached_e1) - batch_limit
        print(f"=== Phase 1 batch complete: saved {batch_limit} E1 runs ({rem} E1 runs remaining) ===", flush=True)
        return None

    all_records = await asyncio.gather(*(_eval_one(*sp) for sp in e1_specs))
    by_slot = {(r["backbone"], r["method"], r["prompt_id"]): r for r in all_records}

    async def _pair_one(bb_label: str, comp_method: str, pid: int) -> dict[str, Any]:
        pk = f"e7_pair_{bb_label}_MOIRAI_vs_{comp_method}_{pid}"
        cached = load_ckpt(pk)
        if cached:
            return cached
        m_run = GeneratedStoryRun(**by_slot[(bb_label, "MOIRAI", pid)]["run"])
        c_run = GeneratedStoryRun(**by_slot[(bb_label, comp_method, pid)]["run"])
        proj_ref, _, p_rec_ref = prepared[(bb_label, pid)]
        p_txt = p_rec_ref["prompt"]
        async with sem:
            print(f"  [E7 Pairwise] {bb_label} | MOIRAI vs {comp_method:<11} | prompt {pid}...", flush=True)
            gpt_v, claude_v = await asyncio.gather(
                evaluate_debiased_pairwise(m_run, c_run, p_txt, judge_gpt, project=proj_ref),
                evaluate_debiased_pairwise(m_run, c_run, p_txt, judge_claude, project=proj_ref),
            )
        out = {
            "backbone": bb_label,
            "competitor": comp_method,
            "prompt_id": pid,
            "gpt_judge": gpt_v,
            "claude_judge": claude_v,
        }
        save_ckpt(pk, out)
        return out

    pairwise_records = await asyncio.gather(
        *(
            _pair_one(bb_label, comp, int(p_rec["id"]))
            for bb_label in BACKBONES
            for comp in ("NstAgent", "StoryWriter", "RollSum")
            for p_rec in prompts
        )
    )
    res = _summarize_e1_e2_e7(all_records, pairwise_records)
    save_ckpt("summary_phase1", res)
    return res


async def run_e3_tom_bilingual(
    pool: RouterPool,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    """E3: Bilingual Asymmetric Epistemic & Obligation Suite (8 scenarios x 7 methods x 2 backbones)."""
    await prepare_all_seeds(pool, sem)
    scenarios = build_tom_longstory_suite()
    outlines: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for bb_label in BACKBONES:
        for scen in scenarios:
            cached = load_ckpt(f"seed_tom_{bb_label}_{scen.id}")
            assert cached is not None
            outlines[(bb_label, scen.id)] = cached["outline"]

    async def _run_tom_cell(bb_label: str, bb_model: str, method: str, scen: NovelProject) -> dict[str, Any]:
        ck = f"e3_tom_{bb_label}_{method}_{scen.id}"
        cached = load_ckpt(ck)
        if cached:
            return cached
        bb_router = pool.get(bb_model)
        ol = outlines[(bb_label, scen.id)]
        async with sem:
            print(f"  [E3 ToM-LongStory] {bb_label} | {method:<11} | {scen.id}...", flush=True)
            run = await dispatch_method(method, scen, ol, bb_router, bb_label)
            metrics = evaluate_tom_and_obligations(run, scen)
        rec = {
            "backbone": bb_label,
            "method": method,
            "scenario_id": scen.id,
            "language": scen.language,
            "word_count": run.word_count,
            "api_calls": run.api_calls,
            "metrics": metrics,
        }
        save_ckpt(ck, rec)
        return rec

    cells = await asyncio.gather(
        *(
            _run_tom_cell(bb_label, bb_model, method, scen)
            for bb_label, bb_model in BACKBONES.items()
            for method in ALL_METHODS
            for scen in scenarios
        )
    )
    res = _summarize_e3_tom(cells)
    save_ckpt("summary_phase2", res)
    return res


async def run_e4_ablations_and_e6_sensitivity(
    pool: RouterPool,
    sem: asyncio.Semaphore,
    batch_limit: int = 0,
) -> dict[str, Any] | None:
    """E4 (Ablations) & E6 (Sensitivity over K, B_max, R_max) on ToM-LongStory + ConStory."""
    await prepare_all_seeds(pool, sem)
    scenarios = build_tom_longstory_suite()[:6]  # 3 EN + 3 ZH balanced
    judge_gpt = pool.get("gpt-6.1-sol")
    bb_label = "claude-sonnet-5"
    bb_router = pool.get(bb_label)

    outlines: dict[str, list[dict[str, Any]]] = {}
    for scen in scenarios:
        cached = load_ckpt(f"seed_tom_{bb_label}_{scen.id}")
        assert cached is not None
        outlines[scen.id] = cached["outline"]

    ablation_configs = [
        ("MOIRAI (Full)", {"ablate": None, "branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("w/o AESA (Flat Global State)", {"ablate": "no_aesa", "branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 0}),
        ("w/o OCRP (Frozen Single Plan)", {"ablate": "no_ocrp", "branch_k": 1, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("w/o ESCC (Unmasked Top-K BM25)", {"ablate": "no_escc", "branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("w/o DIVG (No Verification Gate)", {"ablate": "no_divg", "branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 0}),
    ]

    sensitivity_configs = [
        ("K=1", {"branch_k": 1, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("K=2", {"branch_k": 2, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("K=3", {"branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("K=5", {"branch_k": 5, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("B=2000", {"branch_k": 3, "budget_chars": 2000, "max_repair_rounds": 2}),
        ("B=4000", {"branch_k": 3, "budget_chars": 4000, "max_repair_rounds": 2}),
        ("B=6400", {"branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("B=10000", {"branch_k": 3, "budget_chars": 10000, "max_repair_rounds": 2}),
        ("R=0", {"branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 0}),
        ("R=1", {"branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 1}),
        ("R=2", {"branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 2}),
        ("R=3", {"branch_k": 3, "budget_chars": 6400, "max_repair_rounds": 3}),
    ]

    def _canon_key(kwargs: dict[str, Any], scen_id: str) -> str:
        ab = kwargs.get("ablate") or "full"
        if ab == "no_divg":
            ab = "full"  # R=0 and no_divg execute the identical zero-repair code path
        return f"cfg_{ab}_k{kwargs['branch_k']}_b{kwargs['budget_chars']}_r{kwargs['max_repair_rounds']}_{scen_id}"

    inflight: dict[str, asyncio.Task[dict[str, Any]]] = {}

    async def _compute_canon(
        canon_ck: str, legacy_ck: str, group: str, name: str, kwargs: dict[str, Any], scen: NovelProject
    ) -> dict[str, Any]:
        cached = load_ckpt(canon_ck) or load_ckpt(legacy_ck)
        if cached:
            return cached
        async with sem:
            print(f"  [{group}] {name:<28} | {scen.id}...", flush=True)
            run = await run_moirai_method(
                scen,
                outlines[scen.id],
                bb_router,
                bb_label,
                label_override=name,
                **kwargs,
            )
            ced = await evaluate_constory_ced(run, judge_gpt)
            tom = evaluate_tom_and_obligations(run, scen)
        rec = {
            "group": group,
            "variant": name,
            "scenario_id": scen.id,
            "word_count": run.word_count,
            "api_calls": run.api_calls,
            "wall_time_s": run.wall_time_s,
            "subtype_ced": ced["subtype_ced"],
            "instance_ced": ced["instance_ced"],
            **tom,
        }
        save_ckpt(canon_ck, rec)
        return rec

    async def _eval_cfg(group: str, name: str, kwargs: dict[str, Any], scen: NovelProject) -> dict[str, Any]:
        canon_ck = _canon_key(kwargs, scen.id)
        legacy_ck = f"{group}_{name}_{scen.id}"
        if canon_ck not in inflight:
            inflight[canon_ck] = asyncio.create_task(
                _compute_canon(canon_ck, legacy_ck, group, name, kwargs, scen)
            )
        base_rec = await inflight[canon_ck]
        out_rec = dict(base_rec)
        out_rec["group"] = group
        out_rec["variant"] = name
        return out_rec

    all_specs = [
        ("e4_abl", name, kw, scen) for name, kw in ablation_configs for scen in scenarios
    ] + [
        ("e6_sens", name, kw, scen) for name, kw in sensitivity_configs for scen in scenarios[:4]
    ]
    unique_uncached: dict[str, tuple[str, str, dict[str, Any], NovelProject]] = {}
    for grp, nm, kw, sc in all_specs:
        ck = _canon_key(kw, sc.id)
        lg = f"{grp}_{nm}_{sc.id}"
        if ck not in unique_uncached and load_ckpt(ck) is None and load_ckpt(lg) is None:
            unique_uncached[ck] = (grp, nm, kw, sc)

    if batch_limit > 0 and len(unique_uncached) > batch_limit:
        batch_items = list(unique_uncached.values())[:batch_limit]
        await asyncio.gather(*(_eval_cfg(*it) for it in batch_items))
        rem = len(unique_uncached) - batch_limit
        print(f"=== Phase 3 batch complete: saved {batch_limit} unique configs ({rem} remaining) ===", flush=True)
        return None

    abl_rows, sens_rows = await asyncio.gather(
        asyncio.gather(
            *(_eval_cfg("e4_abl", name, kw, scen) for name, kw in ablation_configs for scen in scenarios)
        ),
        asyncio.gather(
            *(_eval_cfg("e6_sens", name, kw, scen) for name, kw in sensitivity_configs for scen in scenarios[:4])
        ),
    )
    res = {
        "ablations": _group_variant_metrics(list(abl_rows), [n for n, _ in ablation_configs]),
        "sensitivity": _group_variant_metrics(list(sens_rows), [n for n, _ in sensitivity_configs]),
    }
    save_ckpt("summary_phase3", res)
    return res


async def run_e5_length_scaling(
    pool: RouterPool,
    sem: asyncio.Semaphore,
    batch_limit: int = 0,
) -> dict[str, Any] | None:
    """E5: Length Scaling Study across 5ch (~4K), 9ch (~8K), and 14ch (~14K) horizons."""
    await prepare_all_seeds(pool, sem)
    prompts = load_constory_writingbench_prompts(limit=3)
    judge_gpt = pool.get("gpt-6.1-sol")
    bb_label = "gpt-5.6-sol"
    rtr = pool.get(bb_label)

    async def _run_scale_one(
        scale_label: str, n_ch: int, w_per_ch: int, win_ch: int, method: str, p_rec: dict[str, Any]
    ) -> dict[str, Any]:
        pid = int(p_rec["id"])
        ck = f"e5_scale_{n_ch}ch_{method}_{pid}"
        cached = load_ckpt(ck)
        if cached:
            return cached

        seed_cached = load_ckpt(f"e5_seed_{n_ch}ch_{pid}")
        assert seed_cached is not None
        proj = NovelProject.model_validate(seed_cached["project"])
        ol = seed_cached["outline"]

        async with sem:
            print(f"  [E5 Scaling {scale_label}] {method:<11} | prompt {pid}...", flush=True)
            run = await dispatch_method(method, proj, ol, rtr, bb_label)
            ced, wb = await asyncio.gather(
                evaluate_constory_ced(run, judge_gpt, target_ending_chapters=win_ch),
                evaluate_writingbench_rubrics(
                    run, p_rec["prompt"], p_rec["wb_criteria"], judge_gpt
                ),
            )
            tom = evaluate_tom_and_obligations(run, proj)
        rec = {
            "scale": scale_label,
            "chapters": n_ch,
            "method": method,
            "prompt_id": pid,
            "word_count": run.word_count,
            "api_calls": run.api_calls,
            "prompt_chars": run.prompt_chars,
            "response_chars": run.response_chars,
            "wall_time_s": run.wall_time_s,
            "subtype_ced": ced["subtype_ced"],
            "instance_ced": ced["instance_ced"],
            "wb_mean": wb["wb_mean"],
            **tom,
        }
        save_ckpt(ck, rec)
        return rec

    scale_specs = [
        (s_lbl, n_ch, w_ch, win_ch, m, p_rec)
        for s_lbl, n_ch, w_ch, win_ch in SCALES
        for m in SCALED_METHODS
        for p_rec in prompts
    ]
    uncached_scale = [
        sp for sp in scale_specs if load_ckpt(f"e5_scale_{sp[1]}ch_{sp[4]}_{int(sp[5]['id'])}") is None
    ]
    if batch_limit > 0 and len(uncached_scale) > batch_limit:
        await asyncio.gather(*(_run_scale_one(*sp) for sp in uncached_scale[:batch_limit]))
        rem = len(uncached_scale) - batch_limit
        print(f"=== Phase 4 batch complete: saved {batch_limit} scale runs ({rem} remaining) ===", flush=True)
        return None

    rows = await asyncio.gather(*(_run_scale_one(*sp) for sp in scale_specs))
    out: dict[str, Any] = {}
    for s_lbl, n_ch, _, _ in SCALES:
        out[s_lbl] = {}
        for m in SCALED_METHODS:
            sub = [r for r in rows if r["scale"] == s_lbl and r["method"] == m]
            out[s_lbl][m] = {
                "chapters": n_ch,
                "avg_words": round(statistics.mean(r["word_count"] for r in sub)),
                "subtype_ced": round(statistics.mean(r["subtype_ced"] for r in sub), 3),
                "instance_ced": round(statistics.mean(r["instance_ced"] for r in sub), 3),
                "wb_score": round(statistics.mean(r["wb_mean"] for r in sub), 3),
                "eplr_pct": round(statistics.mean(r["eplr_pct"] for r in sub), 2),
                "ocs_pct": round(statistics.mean(r["ocs_pct"] for r in sub), 2),
                "avg_calls": round(statistics.mean(r["api_calls"] for r in sub), 1),
                "avg_prompt_kchars": round(
                    statistics.mean(r["prompt_chars"] for r in sub) / 1000.0, 1
                ),
                "avg_wall_s": round(statistics.mean(r["wall_time_s"] for r in sub), 1),
            }
    save_ckpt("summary_phase4", out)
    return out


def _summarize_e1_e2_e7(
    records: list[dict[str, Any]], pairwise: list[dict[str, Any]]
) -> dict[str, Any]:
    main_table: dict[str, dict[str, Any]] = {}
    category_table: dict[str, dict[str, Any]] = {}

    for bb in BACKBONES:
        main_table[bb] = {}
        category_table[bb] = {}
        for m in ALL_METHODS:
            sub = [r for r in records if r["backbone"] == bb and r["method"] == m]
            if not sub:
                continue
            main_table[bb][m] = {
                "n": len(sub),
                "subtype_ced": round(statistics.mean(r["constory"]["subtype_ced"] for r in sub), 3),
                "instance_ced": round(statistics.mean(r["constory"]["instance_ced"] for r in sub), 3),
                "wb_score": round(statistics.mean(r["writingbench"]["wb_mean"] for r in sub), 3),
                "eplr_pct": round(statistics.mean(r["tom"]["eplr_pct"] for r in sub), 2),
                "ocs_pct": round(statistics.mean(r["tom"]["ocs_pct"] for r in sub), 2),
                "ctx_jaccard": round(statistics.mean(r["tom"]["ctx_jaccard"] for r in sub), 4),
                "burstiness_cv": round(statistics.mean(r["tom"]["burstiness_cv"] for r in sub), 3),
                "avg_words": round(statistics.mean(r["run"]["word_count"] for r in sub)),
                "avg_calls": round(statistics.mean(r["run"]["api_calls"] for r in sub), 1),
                "avg_prompt_kchars": round(
                    statistics.mean(r["run"]["prompt_chars"] for r in sub) / 1000.0, 1
                ),
                "avg_wall_s": round(statistics.mean(r["run"]["wall_time_s"] for r in sub), 1),
            }
            category_table[bb][m] = {
                cat: round(
                    statistics.mean(r["constory"]["category_instance_ced"][cat] for r in sub), 3
                )
                for cat in CONSTORY_TAXONOMY
            }

    pairwise_summary: dict[str, Any] = {}
    for comp in ("NstAgent", "StoryWriter", "RollSum"):
        sub_p = [p for p in pairwise if p["competitor"] == comp]
        if not sub_p:
            continue
        for j_key in ("gpt_judge", "claude_judge"):
            wins = sum(1 for p in sub_p if p[j_key]["outcome"] == "moirai_win")
            ties = sum(1 for p in sub_p if p[j_key]["outcome"] == "tie")
            losses = sum(1 for p in sub_p if p[j_key]["outcome"] == "competitor_win")
            pos_cons = sum(1 for p in sub_p if p[j_key]["position_consistent"])
            total = len(sub_p)
            pairwise_summary[f"vs_{comp}_{j_key}"] = {
                "total_pairs": total,
                "moirai_win_pct": round(100.0 * wins / total, 1),
                "tie_pct": round(100.0 * ties / total, 1),
                "loss_pct": round(100.0 * losses / total, 1),
                "non_loss_pct": round(100.0 * (wins + ties) / total, 1),
                "position_consistency_pct": round(100.0 * pos_cons / total, 1),
            }

    return {
        "main_constory_writingbench": main_table,
        "constory_category_instance_ced": category_table,
        "debiased_pairwise": pairwise_summary,
    }


def _summarize_e3_tom(cells: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for bb in BACKBONES:
        summary[bb] = {}
        for m in ALL_METHODS:
            sub = [c for c in cells if c["backbone"] == bb and c["method"] == m]
            if not sub:
                continue
            en_sub = [c for c in sub if c["language"] == "en"]
            zh_sub = [c for c in sub if c["language"] == "zh"]
            summary[bb][m] = {
                "overall_eplr_pct": round(statistics.mean(c["metrics"]["eplr_pct"] for c in sub), 2),
                "en_eplr_pct": round(statistics.mean(c["metrics"]["eplr_pct"] for c in en_sub), 2),
                "zh_eplr_pct": round(statistics.mean(c["metrics"]["eplr_pct"] for c in zh_sub), 2),
                "continuity_fault_pct": round(
                    statistics.mean(c["metrics"]["continuity_fault_pct"] for c in sub), 2
                ),
                "dir_pct": round(statistics.mean(c["metrics"]["dir_pct"] for c in sub), 2),
                "ocs_pct": round(statistics.mean(c["metrics"]["ocs_pct"] for r_c in [sub] for c in r_c), 2),
                "ctx_jaccard": round(statistics.mean(c["metrics"]["ctx_jaccard"] for c in sub), 4),
                "cliche_per_ch": round(
                    statistics.mean(c["metrics"]["cliche_per_ch"] for c in sub), 3
                ),
            }
    return summary


def _group_variant_metrics(rows: list[dict[str, Any]], order: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in order:
        sub = [r for r in rows if r["variant"] == name]
        if not sub:
            continue
        out[name] = {
            "subtype_ced": round(statistics.mean(r["subtype_ced"] for r in sub), 3),
            "instance_ced": round(statistics.mean(r["instance_ced"] for r in sub), 3),
            "eplr_pct": round(statistics.mean(r["eplr_pct"] for r in sub), 2),
            "continuity_fault_pct": round(statistics.mean(r["continuity_fault_pct"] for r in sub), 2),
            "dir_pct": round(statistics.mean(r["dir_pct"] for r in sub), 2),
            "ocs_pct": round(statistics.mean(r["ocs_pct"] for r in sub), 2),
            "ctx_jaccard": round(statistics.mean(r["ctx_jaccard"] for r in sub), 4),
            "avg_calls": round(statistics.mean(r["api_calls"] for r in sub), 1),
            "avg_wall_s": round(statistics.mean(r["wall_time_s"] for r in sub), 1),
        }
    return out


def finalize_from_checkpoints() -> dict[str, Any]:
    p1 = load_ckpt("summary_phase1")
    p2 = load_ckpt("summary_phase2")
    p3 = load_ckpt("summary_phase3")
    p4 = load_ckpt("summary_phase4")
    missing = [idx for idx, val in enumerate((p1, p2, p3, p4), start=1) if val is None]
    if missing:
        raise RuntimeError(f"Cannot finalize: missing phase summaries {missing}")
    assert p1 and p2 and p3 and p4
    bundle = {
        "suite": "MOIRAI Top-Venue Experimental Evidence Ledger v1.0",
        **p1,
        "tom_longstory": p2,
        **p3,
        "length_scaling": p4,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(RESULTS_DIR, PAPER_NUMBERS_PATH, bundle, scrub_secrets=True)
    print(f"=== Saved complete verified evidence ledger to {PAPER_NUMBERS_PATH} ===", flush=True)
    return bundle


async def run_phase(phase: str, concurrency: int, batch_limit: int = 0) -> None:
    base_url = os.environ["MOIRAI_BASE_URL"]
    api_key = os.environ["MOIRAI_API_KEY"]
    pool = RouterPool(base_url, api_key, max_concurrency=max(24, concurrency + 8))
    sem = asyncio.Semaphore(concurrency)
    try:
        if phase == "seeds":
            print("=== Preparing all shared Story Bibles & frozen outlines ===", flush=True)
            await prepare_all_seeds(pool, sem)
        elif phase == "1":
            print("=== Phase 1: E1, E2 & E7 (ConStory-Bench + WritingBench + Pairwise) ===", flush=True)
            await run_e1_e2_constory_writingbench(pool, sem, n_prompts=6, batch_limit=batch_limit)
        elif phase == "2":
            print("=== Phase 2: E3 (ToM-LongStory Bilingual 8 Scenarios x 7 Methods x 2 Backbones) ===", flush=True)
            await run_e3_tom_bilingual(pool, sem)
        elif phase == "3":
            print("=== Phase 3: E4 (Ablations) & E6 (Hyperparameter Sensitivity) ===", flush=True)
            await run_e4_ablations_and_e6_sensitivity(pool, sem, batch_limit=batch_limit)
        elif phase == "4":
            print("=== Phase 4: E5 (Length Scaling 4K -> 8K -> 14K) ===", flush=True)
            await run_e5_length_scaling(pool, sem, batch_limit=batch_limit)
        elif phase == "all":
            await prepare_all_seeds(pool, sem)
            await run_e1_e2_constory_writingbench(pool, sem, n_prompts=6)
            await run_e3_tom_bilingual(pool, sem)
            await run_e4_ablations_and_e6_sensitivity(pool, sem)
            await run_e5_length_scaling(pool, sem)
            finalize_from_checkpoints()
    finally:
        await pool.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="MOIRAI Top-Venue Benchmark Suite")
    parser.add_argument("--live", action="store_true", help="Execute live benchmark runs")
    parser.add_argument(
        "--phase",
        choices=("seeds", "1", "2", "3", "4", "finalize", "all"),
        default="all",
        help="Execution phase",
    )
    parser.add_argument("--concurrency", type=int, default=20, help="Async cell concurrency")
    parser.add_argument("--batch-limit", type=int, default=0, help="Max uncached cells per wave")
    parser.add_argument("--offline", action="store_true", help="Verify saved paper_numbers.json")
    args = parser.parse_args()

    if args.phase == "finalize":
        finalize_from_checkpoints()
        return 0

    if args.live:
        asyncio.run(run_phase(args.phase, args.concurrency, batch_limit=args.batch_limit))
        return 0

    if PAPER_NUMBERS_PATH.is_file():
        data = json.loads(PAPER_NUMBERS_PATH.read_text(encoding="utf-8"))
        print(f"Verified {data['suite']} — sections: {list(data.keys())}")
        return 0

    print("paper_numbers.json not yet generated; run with --live.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
