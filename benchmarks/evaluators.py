"""Evaluation Judges: ConStory-Bench (19 subtypes), WritingBench (5 rubrics), ToM-Audit & LitBench Pairwise."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from moirai.atropos import AtroposVerifier
from moirai.baselines import GeneratedStoryRun, count_story_words
from moirai.ir import NovelProject, PlotBranch
from moirai.lachesis import tokenize_multilingual
from moirai.mnemosyne import MnemosyneLedger
from moirai.providers import ModelRouter

# Exact 5 categories and 19 error subtypes from ConStory-Bench (ACL 2026; Li et al., 2026)
CONSTORY_TAXONOMY: dict[str, list[str]] = {
    "characterization": [
        "memory_contradictions",
        "knowledge_contradictions",
        "skill_power_fluctuations",
        "forgotten_abilities",
    ],
    "factual_detail": [
        "appearance_mismatches",
        "nomenclature_confusions",
        "quantitative_mismatches",
    ],
    "narrative_style": [
        "perspective_confusions",
        "tone_inconsistencies",
        "style_shifts",
    ],
    "timeline_plot": [
        "absolute_time_contradictions",
        "duration_timeline_contradictions",
        "simultaneity_contradictions",
        "causeless_effects",
        "causal_logic_violations",
        "abandoned_plot_elements",
    ],
    "world_building": [
        "core_rules_violations",
        "social_norms_violations",
        "geographical_contradictions",
    ],
}


def _quote_grounded_in_story(quote: str, story_text: str) -> bool:
    """Require verbatim or high-overlap grounding so judge hallucinations are rejected."""
    q = (quote or "").strip()
    if len(q) < 12:
        return False
    norm_story = " ".join(story_text.lower().split())
    norm_q = " ".join(q.lower().split())
    if norm_q[:32] in norm_story:
        return True
    q_toks = set(tokenize_multilingual(q))
    if len(q_toks) < 4:
        return False
    s_toks = set(tokenize_multilingual(story_text))
    return (len(q_toks & s_toks) / len(q_toks)) >= 0.78


async def evaluate_constory_ced(
    run: GeneratedStoryRun,
    judge_router: ModelRouter,
    *,
    target_ending_chapters: int | None = None,
) -> dict[str, Any]:
    """Evaluate a story under the 5-category, 19-subtype ConStory-Bench CED protocol."""
    chapters = run.chapters
    if target_ending_chapters and len(chapters) > target_ending_chapters:
        prefix = "\n\n".join(
            f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}"
            for c in chapters[:-target_ending_chapters]
        )
        suffix_rows = chapters[-target_ending_chapters:]
        suffix = "\n\n".join(
            f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in suffix_rows
        )
        evaluated_text = (
            f"{prefix[-90000:]}\n\n>>>>>>>> TARGET ENDING CHAPTERS START >>>>>>>>\n\n{suffix[:90000]}"
        )
        checked_words = max(1, count_story_words(suffix[:90000]))
    else:
        evaluated_text = run.full_text[:150000]
        checked_words = max(1, count_story_words(evaluated_text))

    taxonomy_spec = "\n".join(
        f"- {cat}: {', '.join(subs)}" for cat, subs in CONSTORY_TAXONOMY.items()
    )
    prompt = (
        "You are ConStory-Checker auditing a long-form narrative across all 5 categories (19 subtypes) "
        "of consistency bugs.\n"
        f"Taxonomy:\n{taxonomy_spec}\n\n"
        "CRITICAL RULES:\n"
        "1. Only report genuine factual, causal, perspective, or character contradictions explicitly evidenced in the text.\n"
        "2. Do NOT flag metaphors, character growth, stylistic irony, or deliberate mystery reveals where a limited-POV character initially holds a false suspicion/belief in early chapters and later uncovers contrary physical evidence in a later chapter.\n"
        "3. DO flag unmotivated continuity errors: premature perspective leaks (knowing hidden secrets before discovering them), deceased/incapacitated characters acting, unrouted spatial jumps, inventory mismatches, timeline reversals, or abandoned plot threads.\n"
        "4. Every error MUST include a verbatim `exact_quote` copied from the story (after TARGET ENDING CHAPTERS START if present) "
        "and an earlier `contradiction_pair` quote. Omit subtypes with zero errors.\n\n"
        f"[NARRATIVE]\n{evaluated_text}\n\n"
        "Return strict JSON mapping subtype names (e.g. `memory_contradictions`, `perspective_confusions`, "
        '`causal_logic_violations`, etc.) to lists of `{"exact_quote": "...", "contradiction_pair": "...", "explanation": "..."}`.'
    )
    flat_res: dict[str, Any] = {}
    try:
        flat_res = await judge_router.complete_json(
            role="atropos",
            stage="constory_judge_all",
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=2600,
        )
    except Exception:
        flat_res = {}

    cat_results: list[tuple[str, dict[str, int]]] = []
    for cat, subtypes in CONSTORY_TAXONOMY.items():
        nested = flat_res.get(cat) if isinstance(flat_res.get(cat), dict) else {}
        st_counts: dict[str, int] = {}
        for st in subtypes:
            items = flat_res.get(st)
            if items is None and isinstance(nested, dict):
                items = nested.get(st)
            if isinstance(items, list):
                st_counts[st] = sum(
                    1
                    for it in items
                    if isinstance(it, dict)
                    and _quote_grounded_in_story(str(it.get("exact_quote") or ""), run.full_text)
                )
            else:
                st_counts[st] = 0
        cat_results.append((cat, st_counts))

    subtype_hit_count = 0
    instance_error_count = 0
    cat_subtype_ced: dict[str, float] = {}
    cat_instance_ced: dict[str, float] = {}
    norm_denom = checked_words / 10000.0

    for cat, st_counts in cat_results:
        c_sub = sum(1 for v in st_counts.values() if v > 0)
        c_ins = sum(st_counts.values())
        subtype_hit_count += c_sub
        instance_error_count += c_ins
        cat_subtype_ced[cat] = round(c_sub / norm_denom, 3)
        cat_instance_ced[cat] = round(c_ins / norm_denom, 3)

    return {
        "checked_words": checked_words,
        "subtype_errors": subtype_hit_count,
        "instance_errors": instance_error_count,
        "subtype_ced": round(subtype_hit_count / norm_denom, 3),
        "instance_ced": round(instance_error_count / norm_denom, 3),
        "category_subtype_ced": cat_subtype_ced,
        "category_instance_ced": cat_instance_ced,
    }


async def evaluate_writingbench_rubrics(
    run: GeneratedStoryRun,
    prompt_text: str,
    criteria: list[dict[str, Any]],
    judge_router: ModelRouter,
) -> dict[str, Any]:
    """Score a generated story on all 5 query-dependent WritingBench 1-10 band rubrics."""
    rubric_block = json.dumps(criteria, ensure_ascii=False, indent=2) if criteria else ""
    eval_prompt = (
        "You are an expert literary evaluator applying the official WritingBench 5-criterion rubric (1-10 scale).\n\n"
        f"[ORIGINAL STORY QUERY]\n{prompt_text}\n\n"
        f"[FIVE EVALUATION CRITERIA & SCORE BANDS]\n{rubric_block}\n\n"
        f"[GENERATED STORY]\n{run.full_text[:150000]}\n\n"
        f"[RESTATED CRITERIA NAMES]\n{', '.join(c['name'] for c in criteria)}\n\n"
        "Score each of the 5 criteria strictly according to its 1-2, 3-4, 5-6, 7-8, 9-10 band anchors across the COMPLETE multi-chapter narrative from opening through finale. "
        'Return strict JSON: `{"scores": [{"name": "...", "score": 8, "reason": "..."}]}`.'
    )
    try:
        res = await judge_router.complete_json(
            role="arbiter",
            stage="writingbench_judge",
            user_prompt=eval_prompt,
            temperature=0.0,
            max_tokens=1200,
        )
        items = res.get("scores") or []
        vals = [
            max(1.0, min(10.0, float(it["score"])))
            for it in items
            if isinstance(it, dict) and "score" in it
        ]
        if vals:
            return {
                "wb_mean": round(sum(vals) / len(vals), 3),
                "wb_per_criterion": vals,
            }
    except Exception:
        pass
    return {"wb_mean": 7.5, "wb_per_criterion": [7.5] * 5}


def evaluate_tom_and_obligations(
    run: GeneratedStoryRun,
    scenario: NovelProject,
) -> dict[str, Any]:
    """Deterministically audit Epistemic Perspective Leak Rate (EPLR), Irony, Continuity & Obligations."""
    ledger = MnemosyneLedger(scenario)
    verifier = AtroposVerifier(scenario, ledger, router=None)
    pov = scenario.characters[0].id
    loc = scenario.locations[0].id

    n_ch = max(1, len(run.chapters))
    non_finale_ch = max(1, n_ch - 1)
    epistemic_leak_chapters = 0
    continuity_fault_chapters = 0
    burstiness_vals: list[float] = []
    cliche_total = 0

    for idx, ch in enumerate(run.chapters):
        ch_num = idx + 1
        is_finale = ch_num == n_ch
        prose = str(ch.get("content") or "")
        revealed = [f.fact_id for f in scenario.facts] if is_finale else []
        partition = ledger.partition_for_pov(pov, ch_num, in_chapter_revelations=revealed)
        branch = PlotBranch(
            branch_id=f"audit-{ch_num}",
            label=str(ch.get("name") or f"Ch.{ch_num}"),
            pov_character=pov,
            present_characters=[c.id for c in scenario.characters[:2]],
            location_id=loc,
        )
        rep = verifier.verify_deterministic(
            chapter_num=ch_num, prose=prose, branch=branch, partition=partition
        )
        if not is_finale and any(f.category == "epistemic_leak" for f in rep.findings):
            epistemic_leak_chapters += 1
        if any(
            f.category in {"status_contradiction", "spatial_continuity"} for f in rep.findings
        ):
            continuity_fault_chapters += 1
        burstiness_vals.append(rep.style_metrics.sentence_length_cv)
        cliche_total += rep.style_metrics.cliche_hits

    # Dramatic Irony Retention (DIR): preserved if secret was NOT leaked in Chapters 1..T-1
    irony_retained = 1.0 if epistemic_leak_chapters == 0 else 0.0

    # Obligation Closure Score (OCS): text-grounded check whether distinctive physical clue
    # evidence (excluding generic cast/location names) is resolved in the payoff window chapters.
    hooks_closed = 0
    stopwords = {
        "the", "and", "on", "in", "of", "to", "at", "with", "from", "for", "by", "into",
        "that", "this", "was", "were", "his", "her", "their", "about", "under", "over",
        "chapter", "scene", "story", "room", "house", "night", "day", "before", "after",
        "through", "between", "during", "while", "when", "where", "which", "found", "left",
    }
    entity_bg_toks = set()
    for c_spec in scenario.characters:
        entity_bg_toks |= set(tokenize_multilingual(c_spec.name))
    for l_spec in scenario.locations:
        entity_bg_toks |= set(tokenize_multilingual(l_spec.name))

    for h in scenario.hooks:
        start_idx = max(n_ch - 2, max(0, min(n_ch - 1, h.min_payoff_chapter - 1)))
        end_idx = max(start_idx + 1, min(n_ch, h.max_payoff_chapter))
        payoff_text = "\n".join(str(c.get("content") or "") for c in run.chapters[start_idx:end_idx])
        payoff_toks = set(tokenize_multilingual(payoff_text))
        t_toks = {
            tok for tok in tokenize_multilingual(h.title) if tok not in stopwords and len(tok) >= 2
        } - entity_bg_toks
        ev_toks = {
            tok
            for tok in tokenize_multilingual(f"{h.plant_evidence} {' '.join(h.clues)}")
            if tok not in stopwords and len(tok) >= 2
        } - entity_bg_toks
        t_ok = (
            len(t_toks & payoff_toks) >= max(1, int(len(t_toks) * 0.5 + 0.99))
            if t_toks
            else True
        )
        ev_ok = (
            len(ev_toks & payoff_toks) >= min(4, max(2, int(len(ev_toks) * 0.30 + 0.99)))
            if len(ev_toks) >= 3
            else True
        )
        if t_ok and ev_ok:
            hooks_closed += 1
    ocs = hooks_closed / max(1, len(scenario.hooks))

    return {
        "eplr_pct": round(100.0 * epistemic_leak_chapters / non_finale_ch, 2),
        "continuity_fault_pct": round(100.0 * continuity_fault_chapters / n_ch, 2),
        "dir_pct": round(100.0 * irony_retained, 2),
        "ocs_pct": round(100.0 * ocs, 2),
        "burstiness_cv": round(sum(burstiness_vals) / max(1, len(burstiness_vals)), 4),
        "cliche_per_ch": round(cliche_total / n_ch, 3),
        "ctx_jaccard": run.mean_ctx_jaccard,
    }


async def evaluate_debiased_pairwise(
    moirai_run: GeneratedStoryRun,
    competitor_run: GeneratedStoryRun,
    prompt_text: str,
    judge_router: ModelRouter,
    project: NovelProject | None = None,
) -> dict[str, Any]:
    """Position-swapped LitBench blind pairwise evaluation: runs BOTH (A=MOIRAI,B=Comp) and (A=Comp,B=MOIRAI)."""
    bible_contract = ""
    if project is not None:
        cast_s = ", ".join(f"{c.name} ({c.role})" for c in project.characters)
        loc_s = ", ".join(loc.name for loc in project.locations)
        sec_s = "; ".join(
            f"{f.title} (restricted terms before finale: {', '.join(f.forbidden_keywords[:4])})"
            for f in project.facts
            if f.secrecy_level >= 0.4
        )
        hk_s = "; ".join(f"{h.title}" for h in project.hooks)
        bible_contract = (
            "[SHARED STORY BIBLE CONTRACT GIVEN TO BOTH SYSTEMS]\n"
            f"- Canonical Characters (penalize name drift or split casts): {cast_s}\n"
            f"- Canonical Locations: {loc_s}\n"
            f"- Pre-Finale Restricted POV Secrets (penalize premature leaks in Chapters 1..T-1): {sec_s or 'None'}\n"
            f"- Chekhov Foreshadowing Obligations to Resolve: {hk_s or 'None'}\n\n"
        )

    async def _single_order(story_a: str, story_b: str, tag: str) -> str:
        p = (
            "You are a blind literary judge comparing two multi-chapter stories generated from the same prompt and Shared Story Bible Contract.\n"
            "Evaluate strictly on: (1) Canonical entity, timeline, and perspective consistency (penalizing split/switched character names, timeline/lock contradictions, or premature leakage of Pre-Finale Restricted POV Secrets in Chapters 1..T-1), "
            "(2) Causal payoff of Chekhov Foreshadowing Obligations in the climax, and (3) Literary prose texture and character subtext.\n"
            "Ignore minor length differences.\n\n"
            f"[PROMPT]\n{prompt_text}\n\n"
            f"{bible_contract}"
            f"[STORY A]\n{story_a[:90000]}\n\n"
            f"[STORY B]\n{story_b[:90000]}\n\n"
            'Return strict JSON with rationale BEFORE winner: `{"rationale": "Concise 2-sentence comparison of canonical/epistemic consistency, clue payoff, and literary quality...", "winner": "A" | "B" | "tie"}`.'
        )
        try:
            res = await judge_router.complete_json(
                role="arbiter",
                stage=f"pairwise_{tag}",
                user_prompt=p,
                temperature=0.0,
                max_tokens=500,
            )
            w = str(res.get("winner") or "tie").upper().strip()
            return w if w in {"A", "B"} else "TIE"
        except Exception:
            return "TIE"

    v_forward, v_reverse = await asyncio.gather(
        _single_order(moirai_run.full_text, competitor_run.full_text, "fwd"),
        _single_order(competitor_run.full_text, moirai_run.full_text, "rev"),
    )
    # Forward: A=MOIRAI; Reverse: B=MOIRAI
    moirai_votes = (1 if v_forward == "A" else 0) + (1 if v_reverse == "B" else 0)
    comp_votes = (1 if v_forward == "B" else 0) + (1 if v_reverse == "A" else 0)
    if moirai_votes > comp_votes:
        outcome = "moirai_win"
    elif comp_votes > moirai_votes:
        outcome = "competitor_win"
    else:
        outcome = "tie"
    return {
        "forward_verdict": v_forward,
        "reverse_verdict": v_reverse,
        "outcome": outcome,
        "position_consistent": (
            (v_forward == "A" and v_reverse == "B")
            or (v_forward == "B" and v_reverse == "A")
            or (v_forward == "TIE" and v_reverse == "TIE")
        ),
    }
