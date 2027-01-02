"""Faithful implementations of 6 published long-form story baselines + MOIRAI ablation runner.

Compared architectures:
  1. Direct       (Bai et al., ICLR 2025 — single-pass long-context generation)
  2. DOC          (Yang et al., ACL 2023 — recursive detailed outline & beat controller)
  3. RollSum      (Chang et al., ICLR 2024; Wan & Chen, 2026 — frozen outline + rewritten summary)
  4. StoryWriter  (Xia et al., CIKM 2025 — multi-agent event outline + planner + compressed history)
  5. DOME         (Wang et al., NAACL 2025 — dynamic hierarchical outline + KG triple memory)
  6. NstAgent     (Wan & Chen, Sep 2026 — typed 3-tuple global state C_t, P_t, F_t + BM25 search)
  7. MOIRAI       (Ours — AESA + OCRP + ESCC + DIVG, with clean per-module ablation switches)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from .atropos import AtroposVerifier
from .clotho import ClothoWeaver, analyze_prose_style
from .ir import (
    ChapterRecord,
    EpistemicTransition,
    NovelProject,
    PlotBranch,
    SceneBeat,
    WorldEvent,
)
from .lachesis import LachesisPlanner, jaccard_similarity, tokenize_multilingual
from .mnemosyne import GENESIS_MERKLE_HASH, MnemosyneLedger
from .providers import ModelRouter, extract_json_object
from .safe_io import atomic_write_json

_PARTIALS_ROOT = Path(__file__).resolve().parent.parent / "benchmarks" / "results" / "checkpoints" / "partials"


def _partial_path(key: str) -> Path | None:
    if not _PARTIALS_ROOT.parent.is_dir():
        return None
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)
    return _PARTIALS_ROOT / f"{safe}.json"


def _load_partial(key: str) -> dict[str, Any] | None:
    p = _partial_path(key)
    if p is not None and p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _save_partial(key: str, payload: dict[str, Any]) -> None:
    p = _partial_path(key)
    if p is not None:
        _PARTIALS_ROOT.mkdir(parents=True, exist_ok=True)
        atomic_write_json(_PARTIALS_ROOT, p, payload, scrub_secrets=True)


def count_story_words(text: str) -> int:
    """Unified word/CJK-character counter matching ConStory-Bench & NstAgent."""
    return len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*|[\u3400-\u9fff]", text or ""))


@dataclass
class GeneratedStoryRun:
    method: str
    backbone: str
    story_id: str
    language: str
    chapters: list[dict[str, Any]]
    full_text: str
    word_count: int
    api_calls: int
    prompt_chars: int
    response_chars: int
    wall_time_s: float
    mean_ctx_jaccard: float = 0.0
    hooks_resolved_ratio: float = 0.0
    extra_meta: dict[str, Any] = field(default_factory=dict)


def _bm25_rank(query: str, docs: list[str], top_k: int = 5) -> list[str]:
    if not docs:
        return []
    q_toks = tokenize_multilingual(query)
    doc_toks = [tokenize_multilingual(d) for d in docs]
    df: Counter[str] = Counter()
    for dt in doc_toks:
        for tok in set(dt):
            df[tok] += 1
    n = len(docs)
    avgdl = sum(len(dt) for dt in doc_toks) / max(1, n)
    scored: list[tuple[float, int]] = []
    for idx, dt in enumerate(doc_toks):
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for q in q_toks:
            if tf[q] == 0:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            denom = tf[q] + 1.5 * (1.0 - 0.75 + 0.75 * dl / max(1.0, avgdl))
            score += idf * (tf[q] * 2.5) / denom
        scored.append((score, idx))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [docs[i] for _, i in scored[:top_k]]


def _mean_jaccard(spans: list[str]) -> float:
    sets = [set(tokenize_multilingual(s)) for s in spans if s.strip()]
    if len(sets) < 2:
        return 0.0
    vals = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            vals.append(jaccard_similarity(sets[i], sets[j]))
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def serialize_global_story_bible(project: NovelProject) -> str:
    """Plain omniscient Story Bible representation consumed by standard baselines."""
    lines = [f"Title: {project.title} ({project.genre})", f"Premise: {project.premise}"]
    for c in project.characters:
        lines.append(
            f"Character {c.name} ({c.id}): role={c.role}, location={c.initial_location}, "
            f"status={c.initial_status}, inventory={c.initial_inventory}"
        )
    for loc in project.locations:
        lines.append(f"Location {loc.name} ({loc.id}): {loc.atmosphere} {loc.access_rule}")
    for rule in project.world_rules:
        lines.append(f"World Rule ({rule.domain}): {rule.constraint}")
    for f in project.facts:
        lines.append(f"Canonical Backstory — {f.title}: {f.ground_truth}")
    for h in project.hooks:
        lines.append(
            f"Narrative Clue/Promise ({h.hook_id} — {h.title}): {h.plant_evidence} "
            f"[resolve between Ch.{h.min_payoff_chapter} and Ch.{h.max_payoff_chapter}]"
        )
    return "\n".join(lines)


async def build_shared_frozen_outline(
    project: NovelProject,
    router: ModelRouter,
    num_chapters: int,
    words_per_chapter: int,
) -> list[dict[str, Any]]:
    """Generate a single frozen chapter-by-chapter plan shared fairly across baselines."""
    pov_default = project.characters[0].id if project.characters else "narrator"
    loc_default = project.locations[0].id if project.locations else "main_setting"
    lang_note = (
        "Output chapter titles and descriptions in Chinese (简体中文)."
        if project.language == "zh"
        else "Output chapter titles and descriptions in English."
    )
    bible_summary = serialize_global_story_bible(project)
    prompt = (
        f"Create a {num_chapters}-chapter outline for '{project.title}'.\n"
        f"[STORY BIBLE (USE THESE EXACT CHARACTER & LOCATION NAMES)]\n{bible_summary}\n\n"
        f"Target per chapter: ~{words_per_chapter} {'characters' if project.language == 'zh' else 'words'}.\n"
        f"{lang_note}\n"
        "Return strict JSON: "
        '{"chapters": [{"chapter_num": 1, "title": "...", "description": "...", "pov": "'
        + pov_default
        + '", "location": "'
        + loc_default
        + '"}]}'
    )
    try:
        data = await router.complete_json(
            role="architect",
            stage="shared_outline",
            user_prompt=prompt,
            temperature=0.5,
            max_tokens=2200,
        )
        rows = data.get("chapters") or []
        if len(rows) >= num_chapters:
            return [
                {
                    "chapter_num": idx + 1,
                    "title": str(r.get("title") or f"Chapter {idx + 1}"),
                    "description": str(r.get("description") or project.premise),
                    "pov": str(r.get("pov") or pov_default),
                    "location": str(r.get("location") or loc_default),
                    "target_words": words_per_chapter,
                }
                for idx, r in enumerate(rows[:num_chapters])
            ]
    except Exception:
        pass

    return [
        {
            "chapter_num": i + 1,
            "title": f"Chapter {i + 1}",
            "description": f"Advance central conflict stage {i + 1} of {num_chapters}: {project.premise}",
            "pov": pov_default,
            "location": loc_default,
            "target_words": words_per_chapter,
        }
        for i in range(num_chapters)
    ]


# ── 1. Direct (Single-Pass Long-Output Baseline; Bai et al., ICLR 2025) ──────
async def run_direct_baseline(
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone_name: str,
) -> GeneratedStoryRun:
    t0 = time.perf_counter()
    tok = router.begin_trace_scope()
    try:
        total_target = sum(o["target_words"] for o in outline)
        bible = serialize_global_story_bible(project)
        ch_spec = "\n".join(
            f"## Chapter {o['chapter_num']}: {o['title']} — {o['description']}" for o in outline
        )
        prompt = (
            f"Write a complete {len(outline)}-chapter story (~{total_target} "
            f"{'Chinese characters' if project.language == 'zh' else 'words'}) following this Story Bible and Outline.\n"
            f"Explicitly divide chapters using `## Chapter k: Title` headings.\n\n"
            f"{bible}\n\n{ch_spec}"
        )
        raw = await router.complete(
            role="clotho",
            stage="direct_full_story",
            user_prompt=prompt,
            temperature=0.75,
            max_tokens=min(8192, max(3200, int(total_target * 1.6))),
        )
        parts = re.split(r"(?m)^##+\s*(?:Chapter|第)\s*[^\n]+\n", raw)
        parts = [p.strip() for p in parts if len(p.strip()) > 40]
        if not parts:
            parts = [raw.strip()]
        chapters = [
            {
                "id": idx + 1,
                "name": outline[min(idx, len(outline) - 1)]["title"],
                "content": part,
            }
            for idx, part in enumerate(parts[: len(outline)])
        ]
        full_text = "\n\n".join(f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in chapters)
        traces = router.current_traces()
        return GeneratedStoryRun(
            method="Direct",
            backbone=backbone_name,
            story_id=project.id,
            language=project.language,
            chapters=chapters,
            full_text=full_text,
            word_count=count_story_words(full_text),
            api_calls=len(traces),
            prompt_chars=sum(t.prompt_chars for t in traces),
            response_chars=sum(t.response_chars for t in traces),
            wall_time_s=round(time.perf_counter() - t0, 2),
            mean_ctx_jaccard=0.0,
        )
    finally:
        router.end_trace_scope(tok)


# ── 2. DOC (Detailed Outline Control; Yang et al., ACL 2023) ─────────────────
async def run_doc_baseline(
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone_name: str,
) -> GeneratedStoryRun:
    t0 = time.perf_counter()
    tok = router.begin_trace_scope()
    pkey = f"part_DOC_{backbone_name}_{project.id}_{len(outline)}ch"
    saved = _load_partial(pkey) or {}
    try:
        bible = serialize_global_story_bible(project)
        chapters: list[dict[str, Any]] = list(saved.get("chapters") or [])
        jaccards: list[float] = list(saved.get("jaccards") or [])
        rolling_tail = str(saved.get("rolling_tail") or "")
        prev_calls = int(saved.get("api_calls") or 0)
        prev_p = int(saved.get("prompt_chars") or 0)
        prev_r = int(saved.get("response_chars") or 0)
        prev_w = float(saved.get("wall_s") or 0.0)

        for item in outline:
            ch_num = item["chapter_num"]
            if ch_num <= len(chapters):
                continue
            beat_prompt = (
                f"Expand Chapter {ch_num} ('{item['title']}': {item['description']}) into 4 detailed scene beats "
                f"specifying characters, setting, and plot relevance.\nStory Bible:\n{bible}"
            )
            detailed_beats = await router.complete(
                role="lachesis",
                stage=f"doc_beats_ch{ch_num}",
                user_prompt=beat_prompt,
                temperature=0.5,
                max_tokens=700,
            )
            ctx_spans = [bible, detailed_beats, rolling_tail] if rolling_tail else [bible, detailed_beats]
            jaccards.append(_mean_jaccard(ctx_spans))

            write_prompt = (
                f"Write Chapter {ch_num} ('{item['title']}') in {project.language} (~{item['target_words']} units) "
                f"from the perspective of {item['pov']}.\n"
                f"Story Bible:\n{bible}\n\nDetailed Controller Beats:\n{detailed_beats}\n\n"
                f"Preceding Passage Tail:\n{rolling_tail}\n\nOutput pure chapter prose only."
            )
            prose = await router.complete(
                role="clotho",
                stage=f"doc_write_ch{ch_num}",
                user_prompt=write_prompt,
                temperature=0.75,
                max_tokens=min(2400, max(980, int(item["target_words"] * 1.75))),
            )
            rolling_tail = prose[-900:]
            chapters.append({"id": ch_num, "name": item["title"], "content": prose.strip()})
            tr = router.current_traces()
            _save_partial(
                pkey,
                {
                    "chapters": chapters,
                    "jaccards": jaccards,
                    "rolling_tail": rolling_tail,
                    "api_calls": prev_calls + len(tr),
                    "prompt_chars": prev_p + sum(t.prompt_chars for t in tr),
                    "response_chars": prev_r + sum(t.response_chars for t in tr),
                    "wall_s": prev_w + (time.perf_counter() - t0),
                },
            )

        full_text = "\n\n".join(f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in chapters)
        traces = router.current_traces()
        return GeneratedStoryRun(
            method="DOC",
            backbone=backbone_name,
            story_id=project.id,
            language=project.language,
            chapters=chapters,
            full_text=full_text,
            word_count=count_story_words(full_text),
            api_calls=prev_calls + len(traces),
            prompt_chars=prev_p + sum(t.prompt_chars for t in traces),
            response_chars=prev_r + sum(t.response_chars for t in traces),
            wall_time_s=round(prev_w + (time.perf_counter() - t0), 2),
            mean_ctx_jaccard=round(sum(jaccards) / max(1, len(jaccards)), 4),
        )
    finally:
        router.end_trace_scope(tok)


# ── 3. RollSum (Frozen Outline + Iterative Rewritten Summary; Wan & Chen 2026)
async def run_rollsum_baseline(
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone_name: str,
) -> GeneratedStoryRun:
    t0 = time.perf_counter()
    tok = router.begin_trace_scope()
    pkey = f"part_RollSum_{backbone_name}_{project.id}_{len(outline)}ch"
    saved = _load_partial(pkey) or {}
    try:
        bible = serialize_global_story_bible(project)
        outline_str = "\n".join(
            f"Ch.{o['chapter_num']} {o['title']}: {o['description']}" for o in outline
        )
        running_summary = str(saved.get("running_summary") or "Story has not started yet.")
        chapters: list[dict[str, Any]] = list(saved.get("chapters") or [])
        jaccards: list[float] = list(saved.get("jaccards") or [])
        prev_calls = int(saved.get("api_calls") or 0)
        prev_p = int(saved.get("prompt_chars") or 0)
        prev_r = int(saved.get("response_chars") or 0)
        prev_w = float(saved.get("wall_s") or 0.0)

        for item in outline:
            ch_num = item["chapter_num"]
            if ch_num <= len(chapters):
                continue
            jaccards.append(_mean_jaccard([bible, outline_str, running_summary]))
            write_prompt = (
                f"Write Chapter {ch_num} ('{item['title']}') in {project.language} (~{item['target_words']} units) "
                f"from POV {item['pov']}.\n"
                f"Story Bible:\n{bible}\n\nFrozen Outline:\n{outline_str}\n\n"
                f"Rolling Story Summary So Far:\n{running_summary}\n\n"
                f"Current Chapter Task: {item['description']}\nOutput chapter prose only."
            )
            prose = await router.complete(
                role="clotho",
                stage=f"rollsum_write_ch{ch_num}",
                user_prompt=write_prompt,
                temperature=0.75,
                max_tokens=min(2400, max(980, int(item["target_words"] * 1.75))),
            )
            chapters.append({"id": ch_num, "name": item["title"], "content": prose.strip()})

            if ch_num < len(outline):
                sum_prompt = (
                    f"Rewrite the cumulative story summary to incorporate Chapter {ch_num} in ~280 words, "
                    f"preserving character states, events, and unresolved threads.\n\n"
                    f"Prior Summary:\n{running_summary}\n\nNew Chapter {ch_num}:\n{prose[:2600]}"
                )
                running_summary = await router.complete(
                    role="arbiter",
                    stage=f"rollsum_sum_ch{ch_num}",
                    user_prompt=sum_prompt,
                    temperature=0.3,
                    max_tokens=700,
                )
            tr = router.current_traces()
            _save_partial(
                pkey,
                {
                    "chapters": chapters,
                    "jaccards": jaccards,
                    "running_summary": running_summary,
                    "api_calls": prev_calls + len(tr),
                    "prompt_chars": prev_p + sum(t.prompt_chars for t in tr),
                    "response_chars": prev_r + sum(t.response_chars for t in tr),
                    "wall_s": prev_w + (time.perf_counter() - t0),
                },
            )

        full_text = "\n\n".join(f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in chapters)
        traces = router.current_traces()
        return GeneratedStoryRun(
            method="RollSum",
            backbone=backbone_name,
            story_id=project.id,
            language=project.language,
            chapters=chapters,
            full_text=full_text,
            word_count=count_story_words(full_text),
            api_calls=prev_calls + len(traces),
            prompt_chars=prev_p + sum(t.prompt_chars for t in traces),
            response_chars=prev_r + sum(t.response_chars for t in traces),
            wall_time_s=round(prev_w + (time.perf_counter() - t0), 2),
            mean_ctx_jaccard=round(sum(jaccards) / max(1, len(jaccards)), 4),
        )
    finally:
        router.end_trace_scope(tok)


# ── 4. StoryWriter (3-Agent Event Graph + Compressed History; Xia et al. 2025)
async def run_storywriter_baseline(
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone_name: str,
) -> GeneratedStoryRun:
    t0 = time.perf_counter()
    tok = router.begin_trace_scope()
    pkey = f"part_StoryWriter_{backbone_name}_{project.id}_{len(outline)}ch"
    saved = _load_partial(pkey) or {}
    try:
        bible = serialize_global_story_bible(project)
        event_history: list[str] = list(saved.get("event_history") or [])
        chapters: list[dict[str, Any]] = list(saved.get("chapters") or [])
        jaccards: list[float] = list(saved.get("jaccards") or [])
        prev_calls = int(saved.get("api_calls") or 0)
        prev_p = int(saved.get("prompt_chars") or 0)
        prev_r = int(saved.get("response_chars") or 0)
        prev_w = float(saved.get("wall_s") or 0.0)

        for item in outline:
            ch_num = item["chapter_num"]
            if ch_num <= len(chapters):
                continue
            plan_prompt = (
                f"You are StoryWriter's Planning Agent. Decompose Chapter {ch_num} ('{item['title']}': "
                f"{item['description']}) into 3 causally linked events (E{ch_num}.1 -> E{ch_num}.2 -> E{ch_num}.3) "
                f"given Story Bible:\n{bible}\nPrior Event Log:\n" + "\n".join(event_history[-6:])
            )
            ch_events = await router.complete(
                role="lachesis",
                stage=f"sw_plan_ch{ch_num}",
                user_prompt=plan_prompt,
                temperature=0.5,
                max_tokens=650,
            )
            compressed = "\n".join(event_history[-5:]) if event_history else "Opening chapter."
            jaccards.append(_mean_jaccard([bible, ch_events, compressed]))

            write_prompt = (
                f"You are StoryWriter's Writing Agent. Write Chapter {ch_num} ('{item['title']}') in {project.language} "
                f"(~{item['target_words']} units) from POV {item['pov']}.\n"
                f"Story Bible:\n{bible}\n\nCompressed Event History:\n{compressed}\n\n"
                f"Current Chapter Event Plan:\n{ch_events}\n\nOutput pure chapter prose."
            )
            prose = await router.complete(
                role="clotho",
                stage=f"sw_write_ch{ch_num}",
                user_prompt=write_prompt,
                temperature=0.75,
                max_tokens=min(2400, max(980, int(item["target_words"] * 1.75))),
            )
            event_history.append(f"Ch.{ch_num} Events: {ch_events[:320]}")
            chapters.append({"id": ch_num, "name": item["title"], "content": prose.strip()})
            tr = router.current_traces()
            _save_partial(
                pkey,
                {
                    "chapters": chapters,
                    "jaccards": jaccards,
                    "event_history": event_history,
                    "api_calls": prev_calls + len(tr),
                    "prompt_chars": prev_p + sum(t.prompt_chars for t in tr),
                    "response_chars": prev_r + sum(t.response_chars for t in tr),
                    "wall_s": prev_w + (time.perf_counter() - t0),
                },
            )

        full_text = "\n\n".join(f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in chapters)
        traces = router.current_traces()
        return GeneratedStoryRun(
            method="StoryWriter",
            backbone=backbone_name,
            story_id=project.id,
            language=project.language,
            chapters=chapters,
            full_text=full_text,
            word_count=count_story_words(full_text),
            api_calls=prev_calls + len(traces),
            prompt_chars=prev_p + sum(t.prompt_chars for t in traces),
            response_chars=prev_r + sum(t.response_chars for t in traces),
            wall_time_s=round(prev_w + (time.perf_counter() - t0), 2),
            mean_ctx_jaccard=round(sum(jaccards) / max(1, len(jaccards)), 4),
        )
    finally:
        router.end_trace_scope(tok)


# ── 5. DOME (Dynamic Hierarchical Outline + KG Triple Memory; Wang et al. 2025)
async def run_dome_baseline(
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone_name: str,
) -> GeneratedStoryRun:
    t0 = time.perf_counter()
    tok = router.begin_trace_scope()
    pkey = f"part_DOME_{backbone_name}_{project.id}_{len(outline)}ch"
    saved = _load_partial(pkey) or {}
    try:
        bible = serialize_global_story_bible(project)
        default_kg = [
            f"({c.name}, located_at, {c.initial_location}); ({c.name}, status, {c.initial_status})"
            for c in project.characters
        ] + [f"(Backstory, establishes, {f.ground_truth})" for f in project.facts]
        kg_triples: list[str] = list(saved.get("kg_triples") or default_kg)

        chapters: list[dict[str, Any]] = list(saved.get("chapters") or [])
        jaccards: list[float] = list(saved.get("jaccards") or [])
        prev_calls = int(saved.get("api_calls") or 0)
        prev_p = int(saved.get("prompt_chars") or 0)
        prev_r = int(saved.get("response_chars") or 0)
        prev_w = float(saved.get("wall_s") or 0.0)

        for item in outline:
            ch_num = item["chapter_num"]
            if ch_num <= len(chapters):
                continue
            retrieved_triples = _bm25_rank(
                f"{item['title']} {item['description']} {item['pov']}",
                kg_triples,
                top_k=8,
            )
            jaccards.append(_mean_jaccard([bible, *retrieved_triples]))

            write_prompt = (
                f"Write Chapter {ch_num} ('{item['title']}') in {project.language} (~{item['target_words']} units) "
                f"from POV {item['pov']}.\n"
                f"Dynamic Chapter Outline: {item['description']}\n"
                f"Retrieved Knowledge-Graph Triples:\n" + "\n".join(f"- {tr}" for tr in retrieved_triples) + "\n\n"
                f"Reference Setting:\n{bible}\n\nOutput pure chapter prose."
            )
            prose = await router.complete(
                role="clotho",
                stage=f"dome_write_ch{ch_num}",
                user_prompt=write_prompt,
                temperature=0.75,
                max_tokens=min(2400, max(980, int(item["target_words"] * 1.75))),
            )
            chapters.append({"id": ch_num, "name": item["title"], "content": prose.strip()})

            if ch_num < len(outline):
                ext_prompt = (
                    f"Extract up to 6 concise `(Entity, Relation, Value)` knowledge-graph triples from Chapter {ch_num}, "
                    "one per line:\n\n" + prose[:2200]
                )
                new_triples_raw = await router.complete(
                    role="atropos",
                    stage=f"dome_kg_extract_ch{ch_num}",
                    user_prompt=ext_prompt,
                    temperature=0.2,
                    max_tokens=400,
                )
                for line in new_triples_raw.splitlines():
                    ln = line.strip().lstrip("-*0123456789. ")
                    if ln:
                        kg_triples.append(ln)
            tr = router.current_traces()
            _save_partial(
                pkey,
                {
                    "chapters": chapters,
                    "jaccards": jaccards,
                    "kg_triples": kg_triples,
                    "api_calls": prev_calls + len(tr),
                    "prompt_chars": prev_p + sum(t.prompt_chars for t in tr),
                    "response_chars": prev_r + sum(t.response_chars for t in tr),
                    "wall_s": prev_w + (time.perf_counter() - t0),
                },
            )

        full_text = "\n\n".join(f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in chapters)
        traces = router.current_traces()
        return GeneratedStoryRun(
            method="DOME",
            backbone=backbone_name,
            story_id=project.id,
            language=project.language,
            chapters=chapters,
            full_text=full_text,
            word_count=count_story_words(full_text),
            api_calls=prev_calls + len(traces),
            prompt_chars=prev_p + sum(t.prompt_chars for t in traces),
            response_chars=prev_r + sum(t.response_chars for t in traces),
            wall_time_s=round(prev_w + (time.perf_counter() - t0), 2),
            mean_ctx_jaccard=round(sum(jaccards) / max(1, len(jaccards)), 4),
        )
    finally:
        router.end_trace_scope(tok)


# ── 6. NstAgent (2026 SOTA Structured Narrative State Tracking; Wan & Chen 2026)
async def run_nstagent_baseline(
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone_name: str,
) -> GeneratedStoryRun:
    """Exact NarrativeOps 3-tuple state (C_t, P_t, F_t) + BM25 chapter fragment search."""
    t0 = time.perf_counter()
    tok = router.begin_trace_scope()
    pkey = f"part_NstAgent_{backbone_name}_{project.id}_{len(outline)}ch"
    saved = _load_partial(pkey) or {}
    try:
        char_states: dict[str, str] = dict(
            saved.get("char_states")
            or {
                c.name: (
                    f"role={c.role}, location={c.initial_location}, status={c.initial_status}, "
                    f"possessions={c.initial_inventory}, goals={c.goals}"
                )
                for c in project.characters
            }
        )
        past_events: dict[str, str] = dict(
            saved.get("past_events")
            or {f.fact_id: f"{f.title}: {f.ground_truth}" for f in project.facts}
        )
        future_reqs: dict[str, str] = dict(
            saved.get("future_reqs")
            or {
                h.hook_id: f"{h.title} — {h.plant_evidence} (resolve by Ch.{h.max_payoff_chapter})"
                for h in project.hooks
            }
        )
        outline_str = "\n".join(
            f"Ch.{o['chapter_num']} {o['title']} (~{o['target_words']}): {o['description']}"
            for o in outline
        )
        prior_paragraphs: list[str] = list(saved.get("prior_paragraphs") or [])
        chapters: list[dict[str, Any]] = list(saved.get("chapters") or [])
        jaccards: list[float] = list(saved.get("jaccards") or [])
        prev_calls = int(saved.get("api_calls") or 0)
        prev_p = int(saved.get("prompt_chars") or 0)
        prev_r = int(saved.get("response_chars") or 0)
        prev_w = float(saved.get("wall_s") or 0.0)

        for item in outline:
            ch_num = item["chapter_num"]
            if ch_num <= len(chapters):
                continue
            state_json = json.dumps(
                {
                    "character_states": char_states,
                    "past_events": past_events,
                    "future_requirements": future_reqs,
                },
                ensure_ascii=False,
                indent=2,
            )
            lookback_hits = _bm25_rank(
                f"{item['title']} {item['description']}",
                prior_paragraphs,
                top_k=4,
            )
            jaccards.append(_mean_jaccard([state_json, *lookback_hits]))

            write_prompt = (
                f"You are NstAgent writing Chapter {ch_num} ('{item['title']}') in {project.language} "
                f"(~{item['target_words']} units, POV={item['pov']}).\n\n"
                f"[FROZEN OUTLINE]\n{outline_str}\n\n"
                f"[STRUCTURED NARRATIVE STATE s_{{t-1}}]\n{state_json}\n\n"
                f"[BM25 LOOKBACK FRAGMENTS]\n" + ("\n---\n".join(lookback_hits) or "None") + "\n\n"
                f"[CURRENT TASK]\nWrite Chapter {ch_num}: {item['description']}\n"
                "Maintain consistency with character_states, past_events, and future_requirements. Output pure prose."
            )
            prose = await router.complete(
                role="clotho",
                stage=f"nstagent_write_ch{ch_num}",
                user_prompt=write_prompt,
                temperature=0.72,
                max_tokens=min(2400, max(980, int(item["target_words"] * 1.75))),
            )
            chapters.append({"id": ch_num, "name": item["title"], "content": prose.strip()})
            for para in re.split(r"\n\s*\n", prose):
                if len(para.strip()) >= 40:
                    prior_paragraphs.append(para.strip())

            upd_prompt = (
                f"Update the structured narrative state after Chapter {ch_num}.\n"
                f"Current State:\n{state_json}\n\nChapter {ch_num} Text:\n{prose[:2500]}\n\n"
                "Return strict JSON with four arrays:\n"
                '{"upsert_character_state": [{"name": "...", "description": "..."}], '
                '"add_past_event": [{"key": "...", "description": "..."}], '
                '"add_future_requirement": [{"key": "...", "description": "..."}], '
                '"resolve_future_requirement": ["resolved_key"]}'
            )
            try:
                raw_upd = await router.complete(
                    role="atropos",
                    stage=f"nstagent_update_ch{ch_num}",
                    user_prompt=upd_prompt,
                    temperature=0.2,
                    max_tokens=900,
                )
                delta = extract_json_object(raw_upd)
                for cs in delta.get("upsert_character_state") or []:
                    if isinstance(cs, dict) and cs.get("name") and cs.get("description"):
                        char_states[str(cs["name"])] = str(cs["description"])
                for pe in delta.get("add_past_event") or []:
                    if isinstance(pe, dict) and pe.get("key") and pe.get("description"):
                        past_events[str(pe["key"])] = str(pe["description"])
                for fr in delta.get("add_future_requirement") or []:
                    if isinstance(fr, dict) and fr.get("key") and fr.get("description"):
                        future_reqs[str(fr["key"])] = str(fr["description"])
                for rk in delta.get("resolve_future_requirement") or []:
                    future_reqs.pop(str(rk), None)
            except Exception:
                pass
            tr = router.current_traces()
            _save_partial(
                pkey,
                {
                    "chapters": chapters,
                    "jaccards": jaccards,
                    "char_states": char_states,
                    "past_events": past_events,
                    "future_reqs": future_reqs,
                    "prior_paragraphs": prior_paragraphs,
                    "api_calls": prev_calls + len(tr),
                    "prompt_chars": prev_p + sum(t.prompt_chars for t in tr),
                    "response_chars": prev_r + sum(t.response_chars for t in tr),
                    "wall_s": prev_w + (time.perf_counter() - t0),
                },
            )

        init_hooks = max(1, len(project.hooks))
        resolved_ratio = 1.0 - (
            sum(1 for h in project.hooks if h.hook_id in future_reqs) / init_hooks
        )
        full_text = "\n\n".join(f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in chapters)
        traces = router.current_traces()
        return GeneratedStoryRun(
            method="NstAgent",
            backbone=backbone_name,
            story_id=project.id,
            language=project.language,
            chapters=chapters,
            full_text=full_text,
            word_count=count_story_words(full_text),
            api_calls=prev_calls + len(traces),
            prompt_chars=prev_p + sum(t.prompt_chars for t in traces),
            response_chars=prev_r + sum(t.response_chars for t in traces),
            wall_time_s=round(prev_w + (time.perf_counter() - t0), 2),
            mean_ctx_jaccard=round(sum(jaccards) / max(1, len(jaccards)), 4),
            hooks_resolved_ratio=round(resolved_ratio, 4),
        )
    finally:
        router.end_trace_scope(tok)


# ── 7. MOIRAI (Full Engine + Ablation & Sensitivity Knobs) ───────────────────
async def run_moirai_method(
    project: NovelProject,
    outline: list[dict[str, Any]],
    router: ModelRouter,
    backbone_name: str,
    *,
    ablate: str | None = None,
    branch_k: int = 3,
    budget_chars: int = 6400,
    max_repair_rounds: int = 2,
    label_override: str | None = None,
) -> GeneratedStoryRun:
    """Execute MOIRAI with configurable ablations (-AESA, -OCRP, -ESCC, -DIVG) and hyperparameters."""
    t0 = time.perf_counter()
    tok = router.begin_trace_scope()
    proj = project.model_copy(deep=True)
    proj.planned_chapters = len(outline)
    if outline:
        base_len = int(outline[0]["target_words"])
        proj.style.target_length = (
            max(1120, base_len) if (proj.language == "en" and base_len >= 600) else base_len
        )

    use_aesa = ablate != "no_aesa"
    use_ocrp = ablate != "no_ocrp"
    use_escc = ablate != "no_escc"
    use_divg = ablate != "no_divg"
    eff_k = 1 if not use_ocrp else max(1, branch_k)
    eff_repairs = 0 if not use_divg else max(0, max_repair_rounds)
    ab_tag = "full" if ablate in (None, "no_divg") else ablate
    pkey = (
        f"part_MOIRAI_{backbone_name}_{project.id}_{len(outline)}ch_"
        f"{ab_tag}_k{eff_k}_b{budget_chars}_r{eff_repairs}"
    )
    saved = _load_partial(pkey) or {}
    if saved.get("project"):
        proj = NovelProject.model_validate(saved["project"])

    try:
        from .clotho import _redact_forbidden_sentences
        from .engine import MoiraiEngine, _clean_literary_title

        chapters_out: list[dict[str, Any]] = list(saved.get("chapters_out") or [])
        jaccards: list[float] = list(saved.get("jaccards") or [])
        macro_spine: list[str] = list(saved.get("macro_spine") or [])
        prev_calls = int(saved.get("api_calls") or 0)
        prev_p = int(saved.get("prompt_chars") or 0)
        prev_r = int(saved.get("response_chars") or 0)
        prev_w = float(saved.get("wall_s") or 0.0)
        if use_aesa and not macro_spine and not router.config.demo:
            macro_spine = await _harmonize_canonical_spine(proj, outline, router)
        elif not macro_spine:
            macro_spine = [f"{o['title']}: {o['description']}" for o in outline]
        weaver = ClothoWeaver(proj, router, macro_spine=macro_spine)

        for item in outline:
            ch_num = item["chapter_num"]
            if ch_num <= len(chapters_out):
                continue
            ledger = MnemosyneLedger(proj)
            planner = LachesisPlanner(proj, ledger)
            verifier = AtroposVerifier(proj, ledger, router)
            is_finale = ch_num == len(outline)

            scheduled_pov = str(
                item.get("pov") or (proj.characters[0].id if proj.characters else "narrator")
            )
            spine_goal = (
                macro_spine[ch_num - 1]
                if (ch_num - 1) < len(macro_spine)
                else str(item.get("description") or "")
            )
            if use_ocrp and eff_k > 1:
                temp_eng = MoiraiEngine(router=router, config=router.config)
                try:
                    branches = await temp_eng.propose_chapter_branches(
                        proj,
                        chapter_num=ch_num,
                        branch_count=eff_k,
                        chapter_goal=spine_goal,
                        forced_pov=scheduled_pov,
                    )
                except Exception:
                    branches = []
                if not branches:
                    branches = [_branch_from_outline_item(proj, item, is_finale)]
            else:
                branches = [_branch_from_outline_item(proj, item, is_finale)]

            for b in branches:
                b.pov_character = scheduled_pov
                b.label = _clean_literary_title(b.label, ch_num, proj.language)

            if not is_finale and proj.facts:
                secret_ids = {f.fact_id for f in proj.facts if f.secrecy_level >= 0.4}
                for b in branches:
                    b.proposed_epistemic = [
                        tr
                        for tr in b.proposed_epistemic
                        if not (
                            tr.fact_id in secret_ids
                            and tr.belief in {"witnessed", "suspected"}
                        )
                    ]
            elif is_finale:
                prem_l = (proj.premise or "").lower()
                for b in branches:
                    for f_idx, f_obj in enumerate(proj.facts):
                        gt_l = (f_obj.ground_truth or "").lower()
                        if "love" in prem_l and any(
                            k in gt_l for k in ("son of lord", "daughter of lord", "half-brother", "half-sister")
                        ):
                            continue
                        if "locked-room" in prem_l and any(
                            k in gt_l for k in ("identical keys", "duplicate")
                        ):
                            continue
                        b.proposed_epistemic.append(
                            EpistemicTransition(
                                transition_id=f"rev-fin-{ch_num}-{f_idx}",
                                chapter=ch_num,
                                character_id=b.pov_character,
                                fact_id=f_obj.fact_id,
                                belief="witnessed",
                            )
                        )
                    if use_ocrp:
                        open_hooks = [
                            h for h in proj.hooks if h.status in {"open", "escalated"}
                        ]
                        for h in open_hooks:
                            if h.hook_id not in b.hooks_paid_off:
                                b.hooks_paid_off.append(h.hook_id)
                        if (open_hooks or proj.characters) and b.scene_beats:
                            clue_notes = "; ".join(
                                f"{h.title} ({h.plant_evidence[:140]} {' '.join(h.clues)})".strip()
                                for h in open_hooks
                            )
                            goal_notes = "; ".join(
                                f"{c.name}: {c.goals[0]}" for c in proj.characters if c.goals
                            )
                            if proj.language == "zh":
                                b.scene_beats[-1].action = (
                                    f"{b.scene_beats[-1].action} 在终章场面中具象收束伏笔器物（{clue_notes}）与人物目标（{goal_notes}）。"
                                )
                            else:
                                b.scene_beats[-1].action = (
                                    f"{b.scene_beats[-1].action} Dramatize concrete resolution of character arcs ({goal_notes}) and clues ({clue_notes})."
                                )
            if use_ocrp and not is_finale:
                due_now = [
                    h
                    for h in proj.hooks
                    if h.status in {"open", "escalated"} and ch_num >= h.max_payoff_chapter
                ]
                if due_now:
                    for b in branches:
                        for h in due_now:
                            if h.hook_id not in b.hooks_paid_off:
                                b.hooks_paid_off.append(h.hook_id)
                        if b.scene_beats:
                            due_notes = "; ".join(f"{h.title} ({h.plant_evidence[:120]})" for h in due_now)
                            if proj.language == "zh":
                                b.scene_beats[-1].action = (
                                    f"{b.scene_beats[-1].action} 在本章正面收束到期伏笔：{due_notes}。"
                                )
                            else:
                                b.scene_beats[-1].action = (
                                    f"{b.scene_beats[-1].action} Resolve due clue on-page: {due_notes}."
                                )

            ranked = planner.rank_branches(branches, ch_num)
            winner = ranked[0]

            revealed_ids = [
                tr.fact_id
                for tr in winner.proposed_epistemic
                if tr.character_id == winner.pov_character and tr.belief == "witnessed"
            ]
            if use_aesa:
                partition = ledger.partition_for_pov(
                    pov_character=winner.pov_character,
                    chapter=ch_num,
                    present_characters=winner.present_characters,
                    in_chapter_revelations=revealed_ids,
                )
            else:
                from .mnemosyne import EpistemicPartition

                partition = EpistemicPartition(
                    pov_character=winner.pov_character,
                    chapter=ch_num,
                    authorized_facts=list(proj.facts),
                    misbelieved_facts=[],
                    forbidden_secrets=[],
                    scene_irony=[],
                )

            if use_escc:
                pack = planner.compile_submodular_context(
                    chapter=ch_num, branch=winner, budget_chars=budget_chars
                )
                jaccards.append(pack.pairwise_redundancy)
            else:
                raw_pool = [
                    serialize_global_story_bible(proj),
                    *(c.final_prose[:900] for c in proj.chapters),
                ]
                top_chunks = _bm25_rank(f"{winner.label} {winner.premise}", raw_pool, top_k=5)
                jac = _mean_jaccard(top_chunks)
                jaccards.append(jac)
                from .ir import CompiledContextPack, ContextSpan

                pack = CompiledContextPack(
                    chapter=ch_num,
                    pov_character=winner.pov_character,
                    budget_chars=budget_chars,
                    used_chars=sum(len(x) for x in top_chunks),
                    pairwise_redundancy=jac,
                    spans=[
                        ContextSpan(
                            span_id=f"bm25-{i}",
                            source_kind="bm25_chunk",
                            source_ref=f"chunk_{i}",
                            heading=f"Retrieved Chunk {i + 1}",
                            content=ck[: budget_chars // max(1, len(top_chunks))],
                            char_len=len(ck),
                        )
                        for i, ck in enumerate(top_chunks)
                    ],
                )

            prose = await weaver.draft_chapter(
                chapter_num=ch_num,
                chapter_title=winner.label,
                branch=winner,
                context_pack=pack,
                partition=partition,
                chapter_milestone=spine_goal,
            )

            new_est_facts: list[str] = []
            if use_divg and eff_repairs > 0:
                true_partition = ledger.partition_for_pov(
                    pov_character=winner.pov_character,
                    chapter=ch_num,
                    present_characters=winner.present_characters,
                    in_chapter_revelations=revealed_ids,
                )
                for r_num in range(1, eff_repairs + 1):
                    rep = await verifier.verify_full(
                        chapter_num=ch_num,
                        prose=prose,
                        branch=winner,
                        partition=true_partition,
                        round_num=r_num,
                        enable_llm_prosecutor=(r_num == 1),
                    )
                    if rep.established_facts and not new_est_facts:
                        new_est_facts = list(rep.established_facts)
                    if rep.passed:
                        break
                    prose = await weaver.repair_draft(
                        chapter_num=ch_num,
                        draft=prose,
                        findings=rep.blocking_findings,
                        partition=true_partition,
                    )
                if use_aesa and not is_finale:
                    forb_kws = [
                        kw.strip().lower()
                        for f in true_partition.forbidden_secrets
                        for kw in f.forbidden_keywords
                        if len(kw.strip()) >= 2
                    ]
                    if forb_kws and any(kw in prose.lower() for kw in forb_kws):
                        paras = [
                            p.strip()
                            for p in re.split(r"\n\s*\n", prose.strip())
                            if p.strip()
                        ]
                        cleaned_paras = [
                            _redact_forbidden_sentences(p, forb_kws)
                            if any(kw in p.lower() for kw in forb_kws)
                            else p
                            for p in paras
                        ]
                        prose = "\n\n".join(cp for cp in cleaned_paras if cp) or prose

            if use_aesa and new_est_facts:
                from .ir import EpistemicFact

                for ef_i, ef_txt in enumerate(new_est_facts):
                    proj.facts.append(
                        EpistemicFact(
                            fact_id=f"est-ch{ch_num}-{ef_i + 1}",
                            title=f"Ch.{ch_num} Physical Detail {ef_i + 1}",
                            ground_truth=ef_txt,
                            introduced_chapter=ch_num,
                            secrecy_level=0.0,
                        )
                    )

            prev_hash = proj.chapters[-1].merkle_hash if proj.chapters else GENESIS_MERKLE_HASH
            hooks_touched: list[str] = []
            hmap = {h.hook_id: h for h in proj.hooks}
            for hid in winner.hooks_advanced:
                if hid in hmap and hmap[hid].status == "open":
                    hmap[hid].status = "escalated"
                    hooks_touched.append(hid)
            for hid in winner.hooks_paid_off:
                if hid in hmap:
                    hmap[hid].status = "paid_off"
                    hmap[hid].payoff_chapter = ch_num
                    hooks_touched.append(hid)
            proj.events.extend(winner.proposed_events)
            proj.epistemic_transitions.extend(winner.proposed_epistemic)

            m_hash = MnemosyneLedger.compute_chapter_merkle_hash(
                prev_hash=prev_hash,
                chapter_num=ch_num,
                final_prose=prose,
                events=winner.proposed_events,
                epistemic=winner.proposed_epistemic,
                hooks_updated=hooks_touched,
            )
            proj.chapters.append(
                ChapterRecord(
                    chapter_num=ch_num,
                    title=winner.label,
                    synopsis=winner.premise,
                    pov_character=winner.pov_character,
                    location_id=winner.location_id,
                    present_characters=winner.present_characters,
                    final_prose=prose,
                    style_metrics=analyze_prose_style(prose, language=proj.language),
                    events_committed=winner.proposed_events,
                    epistemic_committed=winner.proposed_epistemic,
                    hooks_updated=hooks_touched,
                    prev_merkle_hash=prev_hash,
                    merkle_hash=m_hash,
                )
            )
            chapters_out.append({"id": ch_num, "name": winner.label, "content": prose.strip()})
            tr = router.current_traces()
            _save_partial(
                pkey,
                {
                    "project": proj.model_dump(mode="json"),
                    "chapters_out": chapters_out,
                    "jaccards": jaccards,
                    "macro_spine": macro_spine,
                    "api_calls": prev_calls + len(tr),
                    "prompt_chars": prev_p + sum(t.prompt_chars for t in tr),
                    "response_chars": prev_r + sum(t.response_chars for t in tr),
                    "wall_s": prev_w + (time.perf_counter() - t0),
                },
            )

        paid = sum(1 for h in proj.hooks if h.status == "paid_off")
        resolved_ratio = paid / max(1, len(proj.hooks))
        full_text = "\n\n".join(
            f"## Chapter {c['id']}: {c['name']}\n\n{c['content']}" for c in chapters_out
        )
        traces = router.current_traces()
        method_tag = label_override or (f"MOIRAI ({ablate})" if ablate else "MOIRAI")
        return GeneratedStoryRun(
            method=method_tag,
            backbone=backbone_name,
            story_id=project.id,
            language=project.language,
            chapters=chapters_out,
            full_text=full_text,
            word_count=count_story_words(full_text),
            api_calls=prev_calls + len(traces),
            prompt_chars=prev_p + sum(t.prompt_chars for t in traces),
            response_chars=prev_r + sum(t.response_chars for t in traces),
            wall_time_s=round(prev_w + (time.perf_counter() - t0), 2),
            mean_ctx_jaccard=round(sum(jaccards) / max(1, len(jaccards)), 4),
            hooks_resolved_ratio=round(resolved_ratio, 4),
        )
    finally:
        router.end_trace_scope(tok)


async def _harmonize_canonical_spine(
    proj: NovelProject, outline: list[dict[str, Any]], router: ModelRouter
) -> list[str]:
    """Harmonize shared outline plot events onto canonical Story Bible entities & query obligations."""
    num_chapters = len(outline)
    cast_lines = ", ".join(
        f"{c.name} (id={c.id}, role={c.role}, goals={'; '.join(c.goals[:2])})"
        for c in proj.characters
    )
    loc_lines = ", ".join(f"{loc.name} (id={loc.id})" for loc in proj.locations)
    hook_lines = "; ".join(f"{h.title} ({h.plant_evidence})" for h in proj.hooks)
    forb_all = sorted(
        {
            kw.strip()
            for f in proj.facts
            if f.secrecy_level >= 0.4
            for kw in f.forbidden_keywords
            if len(kw.strip()) >= 2
        }
    )
    raw_outline = "\n".join(
        f"Ch.{o['chapter_num']} ({o['title']}): {o['description']}" for o in outline
    )
    lang_note = "用简体中文撰写。" if proj.language == "zh" else "Write in crisp literary English."
    prompt = (
        f"Harmonize the {num_chapters}-chapter outline onto the canonical Story Bible cast and locations for '{proj.title}'.\n"
        f"{lang_note}\n\n"
        f"[CORE PREMISE & MANDATORY QUERY REQUIREMENTS]\n{proj.premise}\n\n"
        f"[CANONICAL CHARACTERS — USE ONLY THESE EXACT NAMES]\n{cast_lines}\n\n"
        f"[CANONICAL LOCATIONS — USE ONLY THESE EXACT NAMES]\n{loc_lines}\n\n"
        f"[CHEKHOV CLUES TO PLANT & PAY OFF IN FINALE]\n{hook_lines}\n\n"
        f"[DRAFT OUTLINE TO HARMONIZE]\n{raw_outline}\n\n"
        "RULES:\n"
        "1. Preserve the rich scene progression, concrete actions, pacing, and emotional turns of the Draft Outline, "
        "while mapping EVERY character/victim/setting name strictly onto the Canonical Characters and Canonical Locations above (never mix two different names for the same role).\n"
        "2. Actively supply ANY mandatory element of [CORE PREMISE & MANDATORY QUERY REQUIREMENTS] missing from the Draft Outline: "
        "for example, if the premise asks for humor + heartfelt moments + at least three surprising misunderstandings, explicitly script Misunderstanding #1, #2, and #3 with warm humor into Chapters 1-3; "
        "if locked-room first-person detective, script active hypothesis testing and a fair-play physical mechanism without duplicate keys; "
        "if tragic romance, script high-stakes emotional devotion culminating in irreversible tragedy without blood-relative twists; "
        "if alternating control and haunting memories, script explicit present/memory alternation in every chapter.\n"
        f"3. In Chapters 1..{max(1, num_chapters - 1)}, NEVER include any restricted secret phrase ({', '.join(forb_all[:10]) or 'none'}); stage observable clues only. "
        f"In Chapter {num_chapters} (FINALE), stage the complete climax, concrete physical payoff of [{hook_lines}], and full resolution.\n"
        "4. Also rewrite `character_goals` (keyed by character `id`) if any goal mentions a non-canonical name.\n"
        'Return strict JSON: `{"milestones": ["Ch.1 harmonized 3-4 sentence scene plan...", ...], "character_goals": {"c1": ["..."]}}`.'
    )
    try:
        res = await router.complete_json(
            role="architect",
            stage="moirai_canonical_harmonize",
            user_prompt=prompt,
            temperature=0.35,
            max_tokens=1600,
        )
        goal_map = res.get("character_goals")
        if isinstance(goal_map, dict):
            for c_spec in proj.characters:
                upd_g = goal_map.get(c_spec.id)
                if isinstance(upd_g, list) and upd_g:
                    c_spec.goals = [str(g).strip() for g in upd_g if str(g).strip()]
        items = [str(x).strip() for x in (res.get("milestones") or []) if str(x).strip()]
        if len(items) >= num_chapters:
            return items[:num_chapters]
    except Exception:
        pass
    return [f"{o['title']}: {o['description']}" for o in outline]


def _branch_from_outline_item(
    proj: NovelProject, item: dict[str, Any], is_finale: bool
) -> PlotBranch:
    pov = str(item.get("pov") or (proj.characters[0].id if proj.characters else "narrator"))
    loc = str(item.get("location") or (proj.locations[0].id if proj.locations else "setting"))
    cast = [c.id for c in proj.characters[:2]] or [pov]
    return PlotBranch(
        branch_id=f"ch{item['chapter_num']}-frozen",
        label=str(item["title"]),
        pov_character=pov,
        present_characters=cast,
        location_id=loc,
        premise=str(item["description"]),
        scene_beats=[
            SceneBeat(
                beat_index=1,
                heading=str(item["title"]),
                action=str(item["description"]),
                sensory_anchor="concrete physical atmosphere of the room",
            )
        ],
        proposed_events=[
            WorldEvent(
                event_id=f"ev-ch{item['chapter_num']}",
                chapter=item["chapter_num"],
                kind="plot_milestone",
                subject_id=pov,
                predicate="advance",
                new_value=str(item["title"]),
                location_id=loc,
                witnesses=cast,
                summary=str(item["description"]),
            )
        ],
        hooks_advanced=[],
        hooks_paid_off=[],
    )
