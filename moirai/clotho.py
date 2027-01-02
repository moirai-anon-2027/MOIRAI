"""Clotho: Beat Choreography, POV-Grounded Literary Prose Synthesis & Cadence Analyzer."""

from __future__ import annotations

import re
import statistics

from .ir import (
    AuditFinding,
    CompiledContextPack,
    NovelProject,
    PlotBranch,
    StyleMetrics,
)
from .mnemosyne import EpistemicPartition
from .providers import ModelRouter

DEFAULT_EN_BANNED_CLICHES = [
    "a shiver ran down",
    "let out a breath",
    "didn't realize",
    "palpable tension",
    "testament to",
    "symphony of",
    "tapestry of",
    "eyes widened imperceptibly",
    "flicker of unreadable emotion",
    "little did they know",
]

DEFAULT_ZH_BANNED_CLICHES = [
    "一丝不易察觉",
    "眼神中闪过一丝",
    "嘴角勾起一抹",
    "空气仿佛凝固",
    "心中五味杂陈",
    "倒吸一口凉气",
    "命运的齿轮",
    "不知为何",
    "宛如雕塑一般",
    "气氛瞬间降到冰点",
]

_CJK_COUNT_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_DIALOGUE_SPAN_RE = re.compile(r'(?:"[^"\n]{2,}"|“[^”\n]{2,}”|「[^」\n]{2,}」)')


def analyze_prose_style(
    prose: str,
    language: str = "en",
    extra_banned: list[str] | None = None,
) -> StyleMetrics:
    """Deterministically measure length, sentence burstiness (CV), dialogue ratio, and AI clichés."""
    clean = (prose or "").strip()
    if not clean:
        return StyleMetrics()

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]
    if language == "zh":
        length_units = len(_CJK_COUNT_RE.findall(clean))
        raw_sentences = [s.strip() for s in re.split(r"[。！？…]+", clean) if len(s.strip()) >= 2]
        sent_lengths = [max(1, len(_CJK_COUNT_RE.findall(s))) for s in raw_sentences]
        ban_list = list(dict.fromkeys([*DEFAULT_ZH_BANNED_CLICHES, *(extra_banned or [])]))
    else:
        length_units = len(_EN_WORD_RE.findall(clean))
        raw_sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(_EN_WORD_RE.findall(s)) >= 2
        ]
        sent_lengths = [len(_EN_WORD_RE.findall(s)) for s in raw_sentences]
        ban_list = list(dict.fromkeys([*DEFAULT_EN_BANNED_CLICHES, *(extra_banned or [])]))

    if len(sent_lengths) >= 2:
        mean_len = statistics.mean(sent_lengths)
        stdev_len = statistics.pstdev(sent_lengths)
        cv = stdev_len / max(1.0, mean_len)
    else:
        cv = 0.0

    dialogue_matches = _DIALOGUE_SPAN_RE.findall(clean)
    dialogue_chars = sum(len(m) for m in dialogue_matches)
    dialogue_ratio = dialogue_chars / max(1, len(clean))

    lower_clean = clean.lower()
    matched_cliches: list[str] = []
    total_hits = 0
    for phrase in ban_list:
        p = phrase.strip()
        if not p:
            continue
        cnt = lower_clean.count(p.lower())
        if cnt > 0:
            matched_cliches.append(p)
            total_hits += cnt

    return StyleMetrics(
        length_units=length_units,
        paragraph_count=len(paragraphs),
        sentence_count=len(sent_lengths),
        sentence_length_cv=round(cv, 4),
        dialogue_ratio=round(min(1.0, dialogue_ratio), 4),
        cliche_hits=total_hits,
        banned_matches=matched_cliches,
    )


class ClothoWeaver:
    """Synthesizes and surgically repairs chapter prose under strict epistemic and stylistic contracts."""

    def __init__(
        self,
        project: NovelProject,
        router: ModelRouter,
        macro_spine: list[str] | None = None,
    ) -> None:
        self.project = project
        self.router = router
        self.macro_spine = list(macro_spine or [])

    def build_draft_prompt(
        self,
        chapter_num: int,
        chapter_title: str,
        branch: PlotBranch,
        context_pack: CompiledContextPack,
        partition: EpistemicPartition,
        chapter_milestone: str = "",
    ) -> str:
        lang = self.project.language
        pov_spec = next(
            (c for c in self.project.characters if c.id == branch.pov_character),
            None,
        )
        pov_label = f"{pov_spec.name} ({pov_spec.id})" if pov_spec else branch.pov_character

        context_lines = [
            f"[{s.source_kind} | {s.heading}]\n{s.content}" for s in context_pack.spans
        ]
        beats_lines = [
            f"{b.beat_index}. {b.heading}: {b.action} "
            f"(Conflict: {b.subtext_conflict}; Sensory detail: {b.sensory_anchor})"
            for b in branch.scene_beats
        ]
        irony_lines = [
            f"- DRAMATIC IRONY NOTE: {ir.knower_name} holds private motives unknown to {ir.unaware_name}; "
            "drive active dialogue, concrete choices, and plot momentum without disclosing hidden facts."
            for ir in partition.scene_irony[:1]
        ]
        authorized_lines = [
            f"- AUTHORIZED FACT [{f.fact_id}] {f.title}: {f.ground_truth}"
            for f in partition.authorized_facts
        ]
        misbelief_lines = [
            f"- POV FALSE BELIEF [{f.fact_id}]: {pov_label} mistakenly believes '{false_val}'"
            for f, false_val in partition.misbelieved_facts
        ]
        ban_list = (
            DEFAULT_ZH_BANNED_CLICHES if lang == "zh" else DEFAULT_EN_BANNED_CLICHES
        ) + list(self.project.style.banned_phrases)

        prem_low = (self.project.premise or "").lower()
        is_first_person = (
            getattr(self.project.style, "pov_mode", "") == "first_person"
            or "first-person" in prem_low
            or "first person" in prem_low
            or "第一人称" in (self.project.premise or "")
        )
        is_finale = chapter_num >= max(1, self.project.planned_chapters)
        forbidden_kws = [
            kw.strip().lower()
            for f in partition.forbidden_secrets
            for kw in f.forbidden_keywords
            if len(kw.strip()) >= 2
        ]

        prior_chapters = [
            c
            for c in sorted(self.project.chapters, key=lambda x: x.chapter_num)
            if c.chapter_num < chapter_num
        ]
        prior_arc_lines = [
            f"- Ch.{c.chapter_num} '{c.title}': {_redact_forbidden_sentences(c.synopsis, forbidden_kws)}"
            for c in prior_chapters
        ]
        prior_tail = ""
        if prior_chapters:
            tail_paras = [
                p.strip()
                for p in re.split(r"\n\s*\n", prior_chapters[-1].final_prose.strip())
                if p.strip()
            ]
            raw_tail = "\n\n".join(tail_paras[-2:])[-1400:]
            prior_tail = _redact_forbidden_sentences(raw_tail, forbidden_kws)

        spine_lines = [
            f"  Ch.{idx + 1}{' (CURRENT)' if idx + 1 == chapter_num else ''}: "
            f"{ms if is_finale else _redact_forbidden_sentences(ms, forbidden_kws)}"
            for idx, ms in enumerate(self.macro_spine)
        ]
        clean_milestone = (
            chapter_milestone.strip()
            if is_finale
            else _redact_forbidden_sentences(chapter_milestone, forbidden_kws)
        )
        if lang == "zh":
            pov_line = (
                f"- 本章严格采用第一人称（「我」）限知视角，唯一视角人物（POV）：{pov_label}。"
                if is_first_person
                else f"- 本章严格采用第三人称限知视角，唯一视角人物（POV）：{pov_label}。"
            )
            arc_line = (
                f"【终章收束铁律】本章为全书终章（第 {chapter_num}/{self.project.planned_chapters} 章），必须完整呈现核心高潮、严密解答所有悬念伏笔并完成人物弧光收束，严禁留白烂尾。\n\n"
                if is_finale
                else f"【篇章进度】第 {chapter_num}/{self.project.planned_chapters} 章：承接前章余韵，扎实推进场面冲突与伏笔铺垫，切勿重复已发生场景。\n\n"
            )
            continuity_zh = ""
            if spine_lines:
                continuity_zh += "【全书分章推进总纲】\n" + "\n".join(spine_lines) + "\n\n"
            if prior_arc_lines:
                continuity_zh += "【前文剧情脉络】\n" + "\n".join(prior_arc_lines) + "\n\n"
            if prior_tail:
                continuity_zh += f"【上一章收尾片段（请自然承接时空与情绪）】\n{prior_tail}\n\n"
            ms_zh = f"【本章剧情节点要求】\n{clean_milestone}\n\n" if clean_milestone else ""
            return (
                f"你正在执笔长篇小说《{self.project.title}》第 {chapter_num} 章：《{chapter_title}》。\n\n"
                f"【核心故事母题与创作要求】\n{self.project.premise}\n\n"
                f"{arc_line}"
                f"{continuity_zh}"
                f"{ms_zh}"
                f"【叙事视角铁律】\n"
                f"{pov_line}\n"
                f"- 严禁出现全知旁白（如「他当时并不知道」「殊不知另一边」）。一切描写、推论与感官细节只能来自 {pov_label} 当场的所见所闻与既有认知。\n\n"
                f"【视角人物已知背景】\n"
                + ("\n".join(authorized_lines) if authorized_lines else "- 仅限当场感官观察")
                + "\n\n【视角人物当前误判与场面潜台词张力】\n"
                + ("\n".join(misbelief_lines + irony_lines) if (misbelief_lines or irony_lines) else "- 无特定误信")
                + "\n\n【人物状态与设定约束】\n"
                + "\n\n".join(context_lines)
                + "\n\n【本章场面编排与戏剧节拍】\n"
                f"本章核心推进：{branch.premise}\n"
                + "\n".join(beats_lines)
                + "\n\n【文学质感与去 AI 味要求】\n"
                f"- 目标篇幅：约 {self.project.style.target_length} 汉字，展开饱满的戏剧场面、真切的人物情感与具象细节，纯小说正文输出（不要包含章节标题行、Markdown 标记或总结）。\n"
                f"- 句式节奏：长短句自然呼吸，用具体器物、材质、声响与微动作承载心理暗流。\n"
                f"- 严禁出现以下套话：{', '.join(ban_list[:12])}。\n"
            )

        pov_en = (
            f"- Mode: Strict first-person ('I') limited perspective anchored exclusively in {pov_label}."
            if is_first_person
            else f"- Mode: Strict third-person limited perspective anchored exclusively in {pov_label}."
        )
        arc_en = (
            f"[FINAL CHAPTER DENOUEMENT MANDATE — Chapter {chapter_num} of {self.project.planned_chapters}]\n"
            "This is the FINAL chapter of the narrative. Deliver a complete, emotionally resonant climax and rigorous resolution "
            "that fulfills every genre, structural, and tonal demand of the Core Premise (honoring genuine tragedy with irreversible emotional weight if tragic, "
            "or proving the exact physical impossible-crime mechanism step-by-step if a locked-room mystery) while retroactively illuminating earlier clues. "
            "Harmonize any revealed background truth strictly with the concrete timeline, relationships, and physical details established in preceding chapters. "
            "Do NOT end on an unresolved cliffhanger.\n\n"
            if is_finale
            else f"[NARRATIVE ARC POSITION — Chapter {chapter_num} of {self.project.planned_chapters}]\n"
            "Advance the narrative seamlessly from the preceding chapter through fully dramatized scenes, authentic human emotion, layered dialogue, and fair-play physical clues honoring the Core Premise's genre mechanics without repeating earlier scenes.\n\n"
        )
        continuity_en = ""
        if spine_lines:
            continuity_en += "[COMPLETE MULTI-CHAPTER ARC SPINE]\n" + "\n".join(spine_lines) + "\n\n"
        if prior_arc_lines:
            continuity_en += "[STORY TRAJECTORY SO FAR]\n" + "\n".join(prior_arc_lines) + "\n\n"
        if prior_tail:
            continuity_en += (
                "[PRECEDING CHAPTER CLOSING SCENE (MAINTAIN SEAMLESS VOICE & CONTINUITY)]\n"
                f"{prior_tail}\n\n"
            )
        ms_en = f"[CURRENT CHAPTER STRUCTURAL MILESTONE]\n{clean_milestone}\n\n" if clean_milestone else ""
        return (
            f"Write Chapter {chapter_num} ('{chapter_title}') of the narrative '{self.project.title}'.\n\n"
            f"[CORE PREMISE & AUTHORIAL MANDATE]\n{self.project.premise}\n\n"
            f"{arc_en}"
            f"{continuity_en}"
            f"{ms_en}"
            f"[STRICT POV & EPISTEMIC CONTRACT]\n"
            f"{pov_en}\n"
            f"- Never use omniscient foreshadowing ('little did she know', 'meanwhile across the station'). "
            f"Every observation and inference must stay inside {pov_label}'s immediate perception and prior knowledge.\n\n"
            f"[POV KNOWN BACKGROUND]\n"
            + ("\n".join(authorized_lines) if authorized_lines else "- Immediate scene perception only")
            + "\n\n[POV CURRENT MISBELIEFS & SUBTEXT CUES]\n"
            + ("\n".join(misbelief_lines + irony_lines) if (misbelief_lines or irony_lines) else "- None")
            + "\n\n[CANONICAL CAST, SETTING & CONTINUITY CONTEXT]\n"
            + "\n\n".join(context_lines)
            + "\n\n[CHAPTER DRAMATIC PLAN & SCENE BEATS]\n"
            f"Chapter Focus: {branch.premise}\n"
            + "\n".join(beats_lines)
            + "\n\n[LITERARY PROSE, AGENCY & CONTINUITY MANDATE]\n"
            f"- Target length: ~{self.project.style.target_length} words of immersive, unhurried literary fiction with active protagonist agency, decisive plot escalation, vivid scene staging, and natural dialogue. Output pure novel prose only (no chapter heading line, no planning notes, no commentary).\n"
            "- NEVER repeat scenes, conversations, or prop inspections already staged in earlier chapters; every scene must drive irreversible causal consequences.\n"
            "- Strictly preserve every concrete physical detail (exact verbatim wording of notices/inscriptions, exact clock times, lock/bolt states, setting rules, injuries, names, and secondary character goals) established in earlier chapters.\n"
            "- Trust concrete physical action, subtext, and dialogue to carry thematic weight — NEVER end scenes by directly explaining or summarizing your own symbolism.\n"
            f"- Vary sentence cadence naturally (crisp action alternating with textured sensory and interior detail). {self.project.style.sensory_mandate}\n"
            f"- Strictly forbidden stock phrases: {', '.join(ban_list[:12])}.\n"
        )

    async def draft_chapter(
        self,
        chapter_num: int,
        chapter_title: str,
        branch: PlotBranch,
        context_pack: CompiledContextPack,
        partition: EpistemicPartition,
        chapter_milestone: str = "",
    ) -> str:
        prompt = self.build_draft_prompt(
            chapter_num=chapter_num,
            chapter_title=chapter_title,
            branch=branch,
            context_pack=context_pack,
            partition=partition,
            chapter_milestone=chapter_milestone,
        )
        tok_cap = min(1950, max(1250, int(self.project.style.target_length * 1.55)))
        prose = await self.router.complete(
            role="clotho",
            stage=f"ch{chapter_num}_draft",
            user_prompt=prompt,
            temperature=0.75,
            max_tokens=tok_cap,
        )
        return _strip_leading_title(prose)

    async def repair_draft(
        self,
        chapter_num: int,
        draft: str,
        findings: list[AuditFinding],
        partition: EpistemicPartition,
    ) -> str:
        ban_terms = [kw for f in partition.forbidden_secrets for kw in f.forbidden_keywords if kw.strip()]
        ban_clause = ", ".join(ban_terms) if ban_terms else "none"
        paras = [p.strip() for p in re.split(r"\n\s*\n", draft.strip()) if p.strip()]
        spans = _locate_offending_paragraph_spans(paras, findings, ban_terms)

        # True localized paragraph-span repair (preserves untouched literary paragraphs verbatim)
        if paras and len(paras) >= 3 and spans and sum(hi - lo + 1 for lo, hi in spans) <= max(2, len(paras) // 2):
            repaired_paras = list(paras)
            for lo, hi in spans:
                target_block = "\n\n".join(repaired_paras[lo : hi + 1])
                prev_ctx = repaired_paras[lo - 1] if lo > 0 else "[Start of chapter]"
                next_ctx = repaired_paras[hi + 1] if hi + 1 < len(repaired_paras) else "[End of chapter]"
                span_directives = "\n".join(
                    f"- [{f.category}] {f.title}: {f.surgical_directive}" for f in findings
                )
                if self.project.language == "zh":
                    span_prompt = (
                        f"你是 Clotho 局部外科精修执笔人。请仅改写第 {chapter_num} 章中的【问题段落】，保持与前后文自然衔接，严禁改动其他段落：\n"
                        f"【待消除问题】\n{span_directives}\n"
                        f"【禁用越界词项】：{ban_clause}\n\n"
                        f"【前一段落（只读参考，勿重复输出）】\n{prev_ctx}\n\n"
                        f"【问题段落（仅改写并输出此部分，保留相近篇幅与文学细节）】\n{target_block}\n\n"
                        f"【后一段落（只读参考，勿重复输出）】\n{next_ctx}\n\n"
                        "仅输出替换【问题段落】后的纯小说段落文本。"
                    )
                else:
                    span_prompt = (
                        f"You are Clotho performing a localized paragraph-level surgical edit in Chapter {chapter_num}.\n"
                        f"[FAULTS TO RESOLVE]\n{span_directives}\n"
                        f"[DISALLOWED LEAK TERMS]: {ban_clause}\n\n"
                        f"[PRECEDING PARAGRAPH (READ-ONLY ANCHOR — DO NOT OUTPUT)]\n{prev_ctx}\n\n"
                        f"[TARGET PARAGRAPH(S) TO REWRITE]\n{target_block}\n\n"
                        f"[FOLLOWING PARAGRAPH (READ-ONLY ANCHOR — DO NOT OUTPUT)]\n{next_ctx}\n\n"
                        "Rewrite ONLY the [TARGET PARAGRAPH(S) TO REWRITE] to fix the exact fault while preserving its full scene richness, "
                        "POV voice, and seamless cadence between the read-only anchors. Output ONLY the replacement paragraph(s)."
                    )
                span_words = max(120, len(target_block.split()))
                replacement = await self.router.complete(
                    role="clotho",
                    stage=f"ch{chapter_num}_surgical_repair",
                    user_prompt=span_prompt,
                    temperature=0.58,
                    max_tokens=min(1400, max(450, int(span_words * 2.4))),
                )
                clean_rep = _strip_leading_title(replacement)
                if clean_rep:
                    new_chunk = [p.strip() for p in re.split(r"\n\s*\n", clean_rep) if p.strip()]
                    repaired_paras[lo : hi + 1] = new_chunk
            return "\n\n".join(repaired_paras)

        directives = "\n".join(
            f"- [{f.category} | {f.severity}] {f.title}\n"
            f"  Excerpt: {f.evidence_excerpt}\n"
            f"  Fix: {f.surgical_directive}"
            for f in findings
        )
        draft_words = max(self.project.style.target_length, len(draft.split()))
        if self.project.language == "zh":
            prompt = (
                f"你是 Clotho 精修执笔人。以下第 {chapter_num} 章初稿被 Atropos 审稿门禁拦截，检出如下问题：\n"
                f"{directives}\n\n"
                f"【核心故事母题】\n{self.project.premise}\n\n"
                f"【必须移除的越界词项】\n{ban_clause}\n\n"
                f"【待修复初稿】\n{draft}\n\n"
                "请严格保持原有章节篇幅、完整段落细节与文学质感，仅对问题句子执行外科手术级局部改写，消除认知越界与连续性矛盾，切勿缩写或删减正常段落。仅输出完整修订后的章节正文。"
            )
        else:
            prompt = (
                f"You are Clotho performing a surgical editorial revision on Chapter {chapter_num}.\n"
                f"[CORE PREMISE]\n{self.project.premise}\n\n"
                f"Atropos intercepted the following continuity/epistemic faults:\n"
                f"{directives}\n\n"
                f"[DISALLOWED LEAK TERMS TO EXCISE]\n{ban_clause}\n\n"
                f"[ORIGINAL DRAFT (~{draft_words} words)]\n{draft}\n\n"
                f"Surgically revise ONLY the offending spans while preserving 100% of surrounding paragraphs, full ~{draft_words}-word scene richness, "
                "POV voice (first-person or third-limited), and dramatic pacing. Never condense or shorten valid scenes. Output ONLY the complete revised chapter prose."
            )
        tok_cap = min(2200, max(1400, int(draft_words * 1.6)))
        repaired = await self.router.complete(
            role="clotho",
            stage=f"ch{chapter_num}_surgical_repair",
            user_prompt=prompt,
            temperature=0.55,
            max_tokens=tok_cap,
        )
        return _strip_leading_title(repaired)


def _redact_forbidden_sentences(text: str, forbidden_kws: list[str]) -> str:
    """Ensure prior-chapter synopses/tails never leak K- forbidden secret markers into Clotho."""
    if not text or not forbidden_kws:
        return (text or "").strip()
    parts = re.split(r"(?<=[.!?。！？])\s*", text.strip())
    kept = [s for s in parts if s and not any(kw in s.lower() for kw in forbidden_kws)]
    return " ".join(kept).strip()


def _locate_offending_paragraph_spans(
    paras: list[str], findings: list[AuditFinding], ban_terms: list[str]
) -> list[tuple[int, int]]:
    """Identify minimal contiguous paragraph intervals containing flagged excerpts or banned terms."""
    if not paras:
        return []
    bad: set[int] = set()
    low_bans = [b.lower() for b in ban_terms if len(b.strip()) >= 2]
    for idx, para in enumerate(paras):
        lp = para.lower()
        if any(b in lp for b in low_bans):
            bad.add(idx)
    for f in findings:
        ex = (f.evidence_excerpt or "").replace("...", "").strip().lower()
        if len(ex) < 6:
            continue
        matched = False
        for idx, para in enumerate(paras):
            lp = para.lower()
            if ex[:28] in lp or ex[-28:] in lp:
                bad.add(idx)
                matched = True
        if not matched:
            ex_words = {w for w in _EN_WORD_RE.findall(ex) if len(w) >= 4}
            if len(ex_words) >= 3:
                best_i, best_ov = -1, 0.0
                for idx, para in enumerate(paras):
                    pw = {w.lower() for w in _EN_WORD_RE.findall(para)}
                    ov = len(ex_words & pw) / len(ex_words)
                    if ov > best_ov:
                        best_ov, best_i = ov, idx
                if best_i >= 0 and best_ov >= 0.5:
                    bad.add(best_i)
    if not bad:
        return []
    sorted_idx = sorted(bad)
    spans: list[tuple[int, int]] = []
    lo = hi = sorted_idx[0]
    for i in sorted_idx[1:]:
        if i <= hi + 1:
            hi = i
        else:
            spans.append((lo, hi))
            lo = hi = i
    spans.append((lo, hi))
    return spans


def _strip_leading_title(prose: str) -> str:
    cleaned = re.sub(
        r"(?:\(Chapter (?:opening|closing)\)|\[(?:Start|End) of chapter\])",
        "",
        prose or "",
        flags=re.IGNORECASE,
    )
    lines = cleaned.strip().splitlines()
    if lines and (lines[0].startswith("#") or re.match(r"^(?:Chapter\s+\d+|第[零一二三四五六七八九十百\d]+章)", lines[0].strip(), re.I)):
        lines = lines[1:]
    return "\n".join(lines).strip()
