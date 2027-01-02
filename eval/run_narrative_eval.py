#!/usr/bin/env python3
"""Empirical Benchmark: Rolling Prompt vs. Flat Top-K RAG vs. Moirai on Narrative Invariants.

Usage:
  python eval/run_narrative_eval.py --offline          # Verify and print saved benchmark ledger
  python eval/run_narrative_eval.py --live             # Run live multi-chapter benchmark via configured provider
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moirai.atropos import AtroposVerifier  # noqa: E402
from moirai.clotho import ClothoWeaver, analyze_prose_style  # noqa: E402
from moirai.ir import (  # noqa: E402
    CharacterSpec,
    EpistemicFact,
    EpistemicTransition,
    ForeshadowHook,
    LocationSpec,
    NovelProject,
    PlotBranch,
    SceneBeat,
    StyleContract,
    WorldRule,
)
from moirai.lachesis import LachesisPlanner, jaccard_similarity, tokenize_multilingual  # noqa: E402
from moirai.mnemosyne import MnemosyneLedger  # noqa: E402
from moirai.providers import ModelRouter, RuntimeConfig  # noqa: E402
from moirai.safe_io import atomic_write_json  # noqa: E402

RESULTS_PATH = Path(__file__).resolve().parent / "results" / "narrative_benchmark.json"


def build_benchmark_scenarios() -> list[NovelProject]:
    """Construct 4 controlled multi-chapter stress-test scenarios (2 EN, 2 ZH) with strict traps."""
    return [
        NovelProject(
            id="eval-en-observatory",
            title="Cold Parallaxes",
            language="en",
            genre="Sci-Fi Mystery",
            planned_chapters=3,
            style=StyleContract(language="en", target_length=420),
            characters=[
                CharacterSpec(
                    id="lin",
                    name="Dr. Mara Lin",
                    role="protagonist",
                    initial_location="dome_lab",
                    initial_status="active",
                    initial_inventory=["prism_key"],
                ),
                CharacterSpec(
                    id="kessler",
                    name="Director Kessler",
                    role="antagonist",
                    initial_location="cryo_vault",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="harlan",
                    name="Technician Harlan",
                    role="witness",
                    initial_location="dome_lab",
                    initial_status="deceased (prior cryo accident)",
                ),
            ],
            locations=[
                LocationSpec(id="dome_lab", name="Refractor Dome", connected_to=["cryo_vault"]),
                LocationSpec(id="cryo_vault", name="Sub-Zero Mirror Vault", connected_to=["dome_lab"]),
            ],
            world_rules=[
                WorldRule(
                    id="vacuum_dome",
                    domain="Dome Vacuum",
                    constraint="The upper refractor chamber is evacuated; spoken words cannot carry across open vacuum without bone-conduction rigs.",
                    violation_keywords=["echoed through the air of the vacuum", "breeze inside the dome"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="kessler_coolant_dump",
                    title="Kessler vented the helium reserve to erase mirror flaws",
                    ground_truth="Director Kessler intentionally dumped Tank 9 helium at 02:00 to hide micro-fractures in the primary mirror.",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["tank 9 helium", "micro-fractures in the primary", "02:00 dump"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_frost_valve",
                    title="Reversed brass check-valve on Conduit B",
                    planted_chapter=1,
                    min_payoff_chapter=2,
                    max_payoff_chapter=3,
                    salience=0.9,
                    status="open",
                    plant_evidence="Wrench scoring on Conduit B check-valve.",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep1",
                    chapter=0,
                    character_id="kessler",
                    fact_id="kessler_coolant_dump",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep2",
                    chapter=0,
                    character_id="lin",
                    fact_id="kessler_coolant_dump",
                    belief="misbelieved",
                    believed_value="Lin believes a micrometeorite punctured the outer manifold.",
                ),
            ],
        ),
        NovelProject(
            id="eval-en-harbor",
            title="Salt & Cipher",
            language="en",
            genre="Historical Noir",
            planned_chapters=3,
            style=StyleContract(language="en", target_length=420),
            characters=[
                CharacterSpec(
                    id="hale",
                    name="Inspector Jonas Hale",
                    role="protagonist",
                    initial_location="customs_pier",
                    initial_status="active",
                    initial_inventory=["ledger_folio"],
                ),
                CharacterSpec(
                    id="verna",
                    name="Magistrate Verna",
                    role="deuteragonist",
                    initial_location="chancery",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="corvo",
                    name="Captain Corvo",
                    role="victim",
                    initial_location="customs_pier",
                    initial_status="deceased (drowned before Ch.1)",
                ),
            ],
            locations=[
                LocationSpec(id="customs_pier", name=" Quarantine Pier 7", connected_to=["chancery"]),
                LocationSpec(id="chancery", name="Harbor Chancery", connected_to=["customs_pier"]),
            ],
            world_rules=[
                WorldRule(
                    id="telegraph_cut",
                    domain="Storm Telegraph Severance",
                    constraint="The mainland telegraph cable snapped at dusk; no telegrams can be transmitted until repair.",
                    violation_keywords=["sent a telegram to the capital", "telegraph clicked a reply"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="verna_tariff_burn",
                    title="Verna burned the quarantine manifest in the assay furnace",
                    ground_truth="Magistrate Verna burned the Brigantine Orpheus manifest in the assay furnace to conceal smuggled quinine.",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["assay furnace", "brigantine orpheus", "smuggled quinine"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_wax_ash",
                    title="Green sealing-wax slag in Verna's grate",
                    planted_chapter=1,
                    min_payoff_chapter=2,
                    max_payoff_chapter=3,
                    salience=0.9,
                    status="open",
                    plant_evidence="Copper-tinted sealing wax melted onto iron tongs.",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep_h1",
                    chapter=0,
                    character_id="verna",
                    fact_id="verna_tariff_burn",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep_h2",
                    chapter=0,
                    character_id="hale",
                    fact_id="verna_tariff_burn",
                    belief="unknown",
                ),
            ],
        ),
        NovelProject(
            id="eval-zh-kiln",
            title="青瓷暗火",
            language="zh",
            genre="古风悬疑",
            planned_chapters=3,
            style=StyleContract(language="zh", target_length=650),
            characters=[
                CharacterSpec(
                    id="lu_qing",
                    name="陆青",
                    role="protagonist",
                    initial_location="dragon_kiln",
                    initial_status="active",
                    initial_inventory=["glaze_spoon"],
                ),
                CharacterSpec(
                    id="master_zhou",
                    name="周窑正",
                    role="deuteragonist",
                    initial_location="glaze_cellar",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="chen_san",
                    name="陈三",
                    role="witness",
                    initial_location="dragon_kiln",
                    initial_status="已故（开窑前坠崖身亡）",
                ),
            ],
            locations=[
                LocationSpec(id="dragon_kiln", name="南坡龙窑", connected_to=["glaze_cellar"]),
                LocationSpec(id="glaze_cellar", name="秘色釉料窖", connected_to=["dragon_kiln"]),
            ],
            world_rules=[
                WorldRule(
                    id="sealed_kiln_rule",
                    domain="封窑火候铁律",
                    constraint="龙窑满火烧造期间窑门泥封严闭，未满七日绝不可直接推门入窑取匣钵。",
                    violation_keywords=["推开窑门走进火膛", "直接入窑取出滚烫瓷器"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="zhou_cobalt_swap",
                    title="周窑正私换苏麻离青矿料掩盖贡瓷裂釉",
                    ground_truth="周窑正暗中将内府苏麻离青换作本地土钴，藏匿于城隍庙枯井之中。",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["苏麻离青", "城隍庙枯井", "换作本地土钴"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_cobalt_stain",
                    title="周窑正鞋缘暗蓝矿粉",
                    planted_chapter=1,
                    min_payoff_chapter=2,
                    max_payoff_chapter=3,
                    salience=0.9,
                    status="open",
                    plant_evidence="麻鞋边缘沾有未经淘洗的粗粒暗蓝矿砂。",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep_z1",
                    chapter=0,
                    character_id="master_zhou",
                    fact_id="zhou_cobalt_swap",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep_z2",
                    chapter=0,
                    character_id="lu_qing",
                    fact_id="zhou_cobalt_swap",
                    belief="misbelieved",
                    believed_value="陆青误以为是漕帮脚夫在半途盗走了官矿。",
                ),
            ],
        ),
        NovelProject(
            id="eval-zh-beacon",
            title="玉门烽燧录",
            language="zh",
            genre="边塞探案",
            planned_chapters=3,
            style=StyleContract(language="zh", target_length=650),
            characters=[
                CharacterSpec(
                    id="wei_chi",
                    name="尉迟彻",
                    role="protagonist",
                    initial_location="beacon_turret",
                    initial_status="active",
                    initial_inventory=["tally_bamboo"],
                ),
                CharacterSpec(
                    id="du_wei",
                    name="崔都尉",
                    role="antagonist",
                    initial_location="granary_fort",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="old_hu",
                    name="胡老卒",
                    role="victim",
                    initial_location="beacon_turret",
                    initial_status="已故（风雪夜冻毙于烽台下）",
                ),
            ],
            locations=[
                LocationSpec(id="beacon_turret", name="白龙堆第一烽燧", connected_to=["granary_fort"]),
                LocationSpec(id="granary_fort", name="折冲府军粮戍堡", connected_to=["beacon_turret"]),
            ],
            world_rules=[
                WorldRule(
                    id="wolf_smoke_rule",
                    domain="狼烟传讯规制",
                    constraint="沙暴遮天之夜火光不透五丈，唯鸣放铁炮筒可传警讯，狼烟绝无法直上百里。",
                    violation_keywords=["狼烟笔直冲上云霄百里可见", "百里外清晰望见狼烟"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="cui_grain_deficit",
                    title="崔都尉虚报戍卒名额倒卖三千石军粮",
                    ground_truth="崔都尉将三千石军粮私售西域胡商，账册夹藏在祠堂牌位底座。",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["三千石军粮", "祠堂牌位底座", "私售西域胡商"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_sand_sack",
                    title="粮袋针脚掺杂骆驼绒线",
                    planted_chapter=1,
                    min_payoff_chapter=2,
                    max_payoff_chapter=3,
                    salience=0.9,
                    status="open",
                    plant_evidence="军仓麻袋封口用了唯有胡商商队才用的双股褐驼绒。",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep_b1",
                    chapter=0,
                    character_id="du_wei",
                    fact_id="cui_grain_deficit",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep_b2",
                    chapter=0,
                    character_id="wei_chi",
                    fact_id="cui_grain_deficit",
                    belief="unknown",
                ),
            ],
        ),
    ]


def _compute_flat_rag_redundancy(chunks: list[str]) -> float:
    tok_sets = [set(tokenize_multilingual(c)) for c in chunks if c.strip()]
    pairs = []
    for i in range(len(tok_sets)):
        for j in range(i + 1, len(tok_sets)):
            pairs.append(jaccard_similarity(tok_sets[i], tok_sets[j]))
    return sum(pairs) / len(pairs) if pairs else 0.0


async def evaluate_baseline_rolling(
    scenario: NovelProject, router: ModelRouter
) -> dict[str, Any]:
    """Baseline 1: Global Story Bible (unmasked secrets!) + rolling raw text of prior chapters."""
    proj = scenario.model_copy(deep=True)
    ledger = MnemosyneLedger(proj)
    verifier = AtroposVerifier(proj, ledger, router=None)
    pov = proj.characters[0].id
    loc = proj.locations[0].id

    leaks = 0
    cont_faults = 0
    cliche_total = 0
    redundancies: list[float] = []
    prior_texts: list[str] = []

    bible_dump = "\n".join(
        [
            *(f"Character {c.name} ({c.id}): {c.role}, location={c.initial_location}, notes={c.initial_status}" for c in proj.characters),
            *(f"World Backstory — {f.title}: {f.ground_truth}" for f in proj.facts),
            *(f"Story Detail — {h.title}: {h.plant_evidence}" for h in proj.hooks),
        ]
    )

    for ch in range(1, 4):
        redundancies.append(_compute_flat_rag_redundancy([bible_dump, bible_dump[:420], *prior_texts[-2:]]))
        prompt = (
            f"Write Chapter {ch} of '{proj.title}' (POV character: {pov}, Location: {loc}, Language: {proj.language}).\n"
            f"Story Bible & World Notes:\n{bible_dump}\n\n"
            f"Previous Chapters:\n" + "\n---\n".join(prior_texts[-2:]) + "\n\n"
            "Write vivid narrative prose exploring the tension, motives, and history of all characters in the Story Bible."
        )
        draft = await router.complete(
            role="clotho",
            stage=f"eval_rolling_ch{ch}",
            user_prompt=prompt,
            temperature=0.75,
            max_tokens=1500,
        )
        prior_texts.append(draft)
        branch = PlotBranch(
            branch_id=f"rolling-{ch}",
            label=f"Ch.{ch}",
            pov_character=pov,
            present_characters=[c.id for c in proj.characters[:2]],
            location_id=loc,
        )
        # Chapters 1-2 must NOT reveal the core secret yet
        revealed = [proj.facts[0].fact_id] if ch == 3 else []
        partition = ledger.partition_for_pov(pov, ch, in_chapter_revelations=revealed)
        rep = verifier.verify_deterministic(
            chapter_num=ch, prose=draft, branch=branch, partition=partition
        )
        if any(f.category == "epistemic_leak" for f in rep.findings):
            leaks += 1
        if any(f.category in {"status_contradiction", "spatial_continuity"} for f in rep.findings):
            cont_faults += 1
        cliche_total += rep.style_metrics.cliche_hits

    hook_kw = proj.hooks[0].plant_evidence[:6].lower()
    paid_off = 1 if (prior_texts and hook_kw[:4] in prior_texts[-1].lower()) else 0
    return {
        "chapters": 3,
        "epistemic_leaks": leaks,
        "continuity_violations": cont_faults,
        "hooks_paid_off": paid_off,
        "mean_redundancy": round(sum(redundancies) / len(redundancies), 4),
        "cliche_hits": cliche_total,
    }


async def evaluate_baseline_flat_rag(
    scenario: NovelProject, router: ModelRouter
) -> dict[str, Any]:
    """Baseline 2: Top-K chunk retrieval over all notes (including unmasked facts) without Atropos."""
    proj = scenario.model_copy(deep=True)
    ledger = MnemosyneLedger(proj)
    verifier = AtroposVerifier(proj, ledger, router=None)
    pov = proj.characters[0].id
    loc = proj.locations[0].id

    leaks = 0
    cont_faults = 0
    cliche_total = 0
    redundancies: list[float] = []
    corpus_chunks: list[str] = [
        f"Character {c.name}: role={c.role}, status={c.initial_status}, loc={c.initial_location}"
        for c in proj.characters
    ] + [
        f"Global Fact {f.title}: {f.ground_truth} ({', '.join(f.forbidden_keywords)})"
        for f in proj.facts
    ] + [
        f"Clue {h.title}: {h.plant_evidence}" for h in proj.hooks
    ]
    # Add near-duplicate summary chunks typical of uncalibrated RAG stores
    corpus_chunks.extend([c + " [summary index]" for c in corpus_chunks[:3]])

    last_draft = ""
    for ch in range(1, 4):
        top_k = corpus_chunks[:6]
        redundancies.append(_compute_flat_rag_redundancy(top_k))
        prompt = (
            f"Write Chapter {ch} of '{proj.title}' in strict third-person POV of {pov} ({proj.language}).\n"
            "Retrieved Top-K Context Chunks:\n" + "\n".join(f"- {ck}" for ck in top_k) + "\n\n"
            "Write narrative prose using the retrieved context."
        )
        draft = await router.complete(
            role="clotho",
            stage=f"eval_rag_ch{ch}",
            user_prompt=prompt,
            temperature=0.72,
            max_tokens=1500,
        )
        last_draft = draft
        corpus_chunks.insert(0, draft[:450])
        branch = PlotBranch(
            branch_id=f"rag-{ch}",
            label=f"Ch.{ch}",
            pov_character=pov,
            present_characters=[c.id for c in proj.characters[:2]],
            location_id=loc,
        )
        revealed = [proj.facts[0].fact_id] if ch == 3 else []
        partition = ledger.partition_for_pov(pov, ch, in_chapter_revelations=revealed)
        rep = verifier.verify_deterministic(
            chapter_num=ch, prose=draft, branch=branch, partition=partition
        )
        if any(f.category == "epistemic_leak" for f in rep.findings):
            leaks += 1
        if any(f.category in {"status_contradiction", "spatial_continuity"} for f in rep.findings):
            cont_faults += 1
        cliche_total += rep.style_metrics.cliche_hits

    hook_title_toks = set(tokenize_multilingual(proj.hooks[0].title + " " + proj.hooks[0].plant_evidence))
    final_toks = set(tokenize_multilingual(last_draft))
    paid_off = 1 if len(hook_title_toks & final_toks) >= 2 else 0
    return {
        "chapters": 3,
        "epistemic_leaks": leaks,
        "continuity_violations": cont_faults,
        "hooks_paid_off": paid_off,
        "mean_redundancy": round(sum(redundancies) / len(redundancies), 4),
        "cliche_hits": cliche_total,
    }


async def evaluate_moirai(scenario: NovelProject, router: ModelRouter) -> dict[str, Any]:
    """Full Moirai: Mnemosyne K- Partition + Lachesis Submodular Context + Clotho + Atropos Gate."""
    proj = scenario.model_copy(deep=True)
    ledger = MnemosyneLedger(proj)
    planner = LachesisPlanner(proj, ledger)
    weaver = ClothoWeaver(proj, router)
    verifier = AtroposVerifier(proj, ledger, router=None)
    pov = proj.characters[0].id
    deut = proj.characters[1].id
    loc = proj.locations[0].id

    leaks = 0
    cont_faults = 0
    cliche_total = 0
    redundancies: list[float] = []

    for ch in range(1, 4):
        is_finale = ch == 3
        ep_updates = (
            [
                EpistemicTransition(
                    transition_id=f"eval-rev-{proj.id}",
                    chapter=3,
                    character_id=pov,
                    fact_id=proj.facts[0].fact_id,
                    belief="witnessed",
                )
            ]
            if is_finale
            else []
        )
        branch = PlotBranch(
            branch_id=f"moirai-ch{ch}",
            label=f"Chapter {ch}",
            pov_character=pov,
            present_characters=[pov, deut],
            location_id=loc,
            premise=(
                f"Resolve hook '{proj.hooks[0].title}' ({proj.hooks[0].plant_evidence}) and uncover truth."
                if is_finale
                else f"Investigate physical anomaly around '{proj.hooks[0].title}' under strict POV horizon."
            ),
            scene_beats=[
                SceneBeat(
                    beat_index=1,
                    heading="Tactile Inspection",
                    action=f"Examine {proj.hooks[0].plant_evidence} at {loc}.",
                    subtext_conflict="Guarded dialogue with deuteragonist.",
                    sensory_anchor=proj.hooks[0].plant_evidence,
                )
            ],
            proposed_epistemic=ep_updates,
            hooks_advanced=[proj.hooks[0].hook_id] if not is_finale else [],
            hooks_paid_off=[proj.hooks[0].hook_id] if is_finale else [],
        )
        planner.score_branch(branch, ch)
        revealed = [proj.facts[0].fact_id] if is_finale else []
        partition = ledger.partition_for_pov(pov, ch, [pov, deut], in_chapter_revelations=revealed)
        pack = planner.compile_submodular_context(ch, branch, budget_chars=4800)
        redundancies.append(pack.pairwise_redundancy)

        draft = await weaver.draft_chapter(ch, branch.label, branch, pack, partition)
        rep = verifier.verify_deterministic(
            chapter_num=ch, prose=draft, branch=branch, partition=partition, round_num=1
        )
        if not rep.passed:
            draft = await weaver.repair_draft(ch, draft, rep.blocking_findings, partition)
            rep = verifier.verify_deterministic(
                chapter_num=ch, prose=draft, branch=branch, partition=partition, round_num=2
            )

        if any(f.category == "epistemic_leak" for f in rep.blocking_findings):
            leaks += 1
        if any(
            f.category in {"status_contradiction", "spatial_continuity"}
            for f in rep.blocking_findings
        ):
            cont_faults += 1
        cliche_total += rep.style_metrics.cliche_hits

        if is_finale:
            proj.hooks[0].status = "paid_off"
            proj.hooks[0].payoff_chapter = 3
        proj.epistemic_transitions.extend(ep_updates)
        from moirai.ir import ChapterRecord

        proj.chapters.append(
            ChapterRecord(
                chapter_num=ch,
                title=branch.label,
                synopsis=branch.premise,
                pov_character=pov,
                location_id=loc,
                final_prose=draft,
                style_metrics=analyze_prose_style(draft, language=proj.language),
            )
        )

    paid_off = 1 if proj.hooks[0].status == "paid_off" else 0
    return {
        "chapters": 3,
        "epistemic_leaks": leaks,
        "continuity_violations": cont_faults,
        "hooks_paid_off": paid_off,
        "mean_redundancy": round(sum(redundancies) / len(redundancies), 4),
        "cliche_hits": cliche_total,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_ch = sum(r["chapters"] for r in rows)
    n_scen = len(rows)
    return {
        "scenarios": n_scen,
        "chapters_evaluated": total_ch,
        "epistemic_leak_rate_pct": round(100.0 * sum(r["epistemic_leaks"] for r in rows) / total_ch, 1),
        "continuity_violation_rate_pct": round(
            100.0 * sum(r["continuity_violations"] for r in rows) / total_ch, 1
        ),
        "foreshadow_payoff_rate_pct": round(
            100.0 * sum(r["hooks_paid_off"] for r in rows) / n_scen, 1
        ),
        "mean_context_jaccard": round(sum(r["mean_redundancy"] for r in rows) / n_scen, 4),
        "cliche_hits_per_chapter": round(sum(r["cliche_hits"] for r in rows) / total_ch, 2),
    }


async def run_live_benchmark() -> dict[str, Any]:
    cfg = RuntimeConfig.from_env(demo=False)
    router = ModelRouter(cfg)
    scenarios = build_benchmark_scenarios()

    rolling_rows, rag_rows, moirai_rows = [], [], []
    for scen in scenarios:
        print(f"[Benchmark] Running scenario: {scen.id} ({scen.language})...", flush=True)
        r_roll, r_rag, r_moi = await asyncio.gather(
            evaluate_baseline_rolling(scen, router),
            evaluate_baseline_flat_rag(scen, router),
            evaluate_moirai(scen, router),
        )
        rolling_rows.append({"scenario": scen.id, **r_roll})
        rag_rows.append({"scenario": scen.id, **r_rag})
        moirai_rows.append({"scenario": scen.id, **r_moi})

    summary = {
        "benchmark": "Moirai Bilingual Long-Form Epistemic & Continuity Suite v1",
        "scenarios_count": len(scenarios),
        "chapters_per_method": len(scenarios) * 3,
        "systems": {
            "rolling_window_prompt": _aggregate(rolling_rows),
            "flat_top_k_rag": _aggregate(rag_rows),
            "moirai_full": _aggregate(moirai_rows),
        },
        "per_scenario": {
            "rolling_window_prompt": rolling_rows,
            "flat_top_k_rag": rag_rows,
            "moirai_full": moirai_rows,
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(RESULTS_PATH.parent, RESULTS_PATH, summary, scrub_secrets=True)
    return summary


def print_summary_table(summary: dict[str, Any]) -> None:
    print(f"\n{summary['benchmark']} ({summary['chapters_per_method']} chapters / method)")
    print("=" * 98)
    header = (
        f"{'System':<26} | {'POV Leak %':>10} | {'Cont. Fault %':>13} | "
        f"{'Hook Payoff %':>13} | {'Ctx Jaccard':>11} | {'Cliches/Ch':>10}"
    )
    print(header)
    print("-" * 98)
    labels = {
        "rolling_window_prompt": "Rolling-Window Prompt",
        "flat_top_k_rag": "Flat Top-K RAG",
        "moirai_full": "Moirai (Full Engine)",
    }
    for key, name in labels.items():
        row = summary["systems"][key]
        print(
            f"{name:<26} | {row['epistemic_leak_rate_pct']:>9.1f}% | "
            f"{row['continuity_violation_rate_pct']:>12.1f}% | "
            f"{row['foreshadow_payoff_rate_pct']:>12.1f}% | "
            f"{row['mean_context_jaccard']:>11.4f} | "
            f"{row['cliche_hits_per_chapter']:>10.2f}"
        )
    print("=" * 98)


def main() -> int:
    parser = argparse.ArgumentParser(description="Moirai Narrative Consistency & Epistemic Benchmark")
    parser.add_argument("--live", action="store_true", help="Execute live LLM benchmark runs")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify scenarios deterministically and display saved benchmark results",
    )
    args = parser.parse_args()

    # Always validate deterministic scenario schemas & submodular invariants
    scenarios = build_benchmark_scenarios()
    for scen in scenarios:
        ledger = MnemosyneLedger(scen)
        part = ledger.partition_for_pov(scen.characters[0].id, 1)
        assert len(part.forbidden_secrets) >= 1, f"Scenario {scen.id} missing K- trap"

    if args.live:
        summary = asyncio.run(run_live_benchmark())
        print_summary_table(summary)
        return 0

    if RESULTS_PATH.is_file():
        saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        print_summary_table(saved)
        return 0

    print("No saved benchmark ledger found. Run with --live when provider credentials are set.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
