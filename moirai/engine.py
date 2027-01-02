"""MoiraiEngine: End-to-End Saga Orchestrator uniting Mnemosyne, Lachesis, Clotho & Atropos."""

from __future__ import annotations

from datetime import UTC, datetime
import re
from typing import Any

from .atropos import AtroposVerifier
from .clotho import ClothoWeaver, analyze_prose_style
from .ir import (
    ArtifactSpec,
    AuditFinding,
    ChapterRecord,
    CharacterSpec,
    EpistemicFact,
    EpistemicTransition,
    ForeshadowHook,
    LanguageCode,
    LocationSpec,
    NovelProject,
    PlotBranch,
    SceneBeat,
    StyleContract,
    WorldEvent,
    WorldRule,
)
from .lachesis import LachesisPlanner
from .mnemosyne import GENESIS_MERKLE_HASH, MnemosyneLedger
from .providers import ModelRouter, RuntimeConfig
from .safe_io import validate_safe_slug
from .store import NovelStore


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _slugify_title(title: str, fallback: str = "novel-project") -> str:
    ascii_part = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if len(ascii_part) >= 3:
        return ascii_part[:48]
    return fallback


class MoiraiEngine:
    """Coordinates world bootstrapping, counterfactual planning, prose weaving, and audited commit."""

    def __init__(
        self,
        *,
        store: NovelStore | None = None,
        router: ModelRouter | None = None,
        config: RuntimeConfig | None = None,
    ) -> None:
        self.config = config or RuntimeConfig.from_env()
        self.router = router or ModelRouter(self.config)
        self.store = store or NovelStore()

    async def bootstrap_novel(
        self,
        *,
        premise: str,
        language: LanguageCode = "en",
        genre: str = "Speculative Mystery",
        planned_chapters: int = 4,
        novel_id: str | None = None,
        arc_curve: str = "mystery_escalation",
    ) -> NovelProject:
        """Compile a seed premise into a structured NovelProject with epistemic facts and hooks."""
        trace_tok = self.router.begin_trace_scope()
        try:
            schema_prompt = self._build_bootstrap_prompt(
                premise=premise,
                language=language,
                genre=genre,
                planned_chapters=planned_chapters,
            )
            data = await self.router.complete_json(
                role="architect",
                stage="bootstrap_story_bible",
                user_prompt=schema_prompt,
                temperature=0.6,
                max_tokens=4400,
            )
            now = _utc_now_iso()
            title = str(data.get("title") or ("未名长卷" if language == "zh" else "Untitled Chronicle"))
            slug = validate_safe_slug(
                novel_id or data.get("id") or _slugify_title(title, f"moirai-{language}-book")
            )

            characters = [CharacterSpec.model_validate(c) for c in (data.get("characters") or [])]
            locations = [
                LocationSpec.model_validate(loc_item) for loc_item in (data.get("locations") or [])
            ]
            artifacts = [ArtifactSpec.model_validate(a) for a in (data.get("artifacts") or [])]
            world_rules = [WorldRule.model_validate(r) for r in (data.get("world_rules") or [])]
            facts = [EpistemicFact.model_validate(f) for f in (data.get("facts") or [])]
            hooks = [ForeshadowHook.model_validate(h) for h in (data.get("hooks") or [])]
            transitions = [
                EpistemicTransition.model_validate(t)
                for t in (data.get("initial_epistemic") or [])
            ]

            project = NovelProject(
                id=slug,
                title=title,
                subtitle=str(data.get("subtitle") or ""),
                language=language,
                genre=genre,
                logline=str(data.get("logline") or premise[:200]),
                premise=premise,
                arc_curve=arc_curve,
                planned_chapters=max(2, planned_chapters),
                created_at=now,
                updated_at=now,
                style=StyleContract(
                    language=language,
                    pov_mode="third_limited",
                    prose_register="literary_suspense",
                    target_length=1600 if language == "zh" else 1150,
                ),
                characters=characters,
                locations=locations,
                artifacts=artifacts,
                world_rules=world_rules,
                facts=facts,
                hooks=hooks,
                events=[],
                epistemic_transitions=transitions,
                chapters=[],
            )
            self.store.save(project)
            return project
        finally:
            self.router.end_trace_scope(trace_tok)

    async def propose_chapter_branches(
        self,
        project: NovelProject,
        chapter_num: int | None = None,
        branch_count: int = 3,
        chapter_goal: str = "",
        forced_pov: str | None = None,
    ) -> list[PlotBranch]:
        """Generate and score K counterfactual chapter branches without mutating canon."""
        target_ch = chapter_num or (len(project.chapters) + 1)
        ledger = MnemosyneLedger(project)
        planner = LachesisPlanner(project, ledger)
        world_state = ledger.project_world_state(target_ch - 1)
        hook_ledger = ledger.ranked_foreshadow_ledger(target_ch)
        irony_pairs = ledger.detect_dramatic_irony(target_ch - 1)
        t_star = planner.target_tension(project.arc_curve, target_ch, project.planned_chapters)
        phase = planner.arc_phase_name(target_ch, project.planned_chapters, project.language)

        prompt = self._build_branch_prompt(
            project=project,
            chapter_num=target_ch,
            branch_count=branch_count,
            target_tension=t_star,
            arc_phase=phase,
            world_state=world_state,
            hook_ledger=hook_ledger,
            irony_count=len(irony_pairs),
            chapter_goal=chapter_goal,
            forced_pov=forced_pov,
        )
        raw = await self.router.complete_json(
            role="lachesis",
            stage=f"ch{target_ch}_lachesis_branches",
            user_prompt=prompt,
            temperature=0.65,
            max_tokens=min(3600, 700 * max(1, branch_count) + 400),
        )

        branches: list[PlotBranch] = []
        default_pov = project.characters[0].id if project.characters else "protagonist"
        default_loc = project.locations[0].id if project.locations else "origin"

        for idx, item in enumerate((raw.get("branches") or [])[:branch_count]):
            if not isinstance(item, dict):
                continue
            bid = str(item.get("branch_id") or f"ch{target_ch}-b{idx + 1}")
            pov_id = str(item.get("pov_character") or default_pov)
            loc_id = str(item.get("location_id") or default_loc)
            beats = [
                SceneBeat(
                    beat_index=b_idx + 1,
                    heading=str(b.get("heading") or f"Beat {b_idx + 1}"),
                    action=str(b.get("action") or ""),
                    subtext_conflict=str(b.get("subtext_conflict") or ""),
                    sensory_anchor=str(b.get("sensory_anchor") or ""),
                    epistemic_note=str(b.get("epistemic_note") or ""),
                )
                for b_idx, b in enumerate(item.get("scene_beats") or [])
                if isinstance(b, dict)
            ]
            events = [
                WorldEvent(
                    event_id=str(ev.get("event_id") or f"ev-ch{target_ch}-{idx + 1}-{e_i + 1}"),
                    chapter=target_ch,
                    scene=int(ev.get("scene") or 1),
                    kind=ev.get("kind")
                    if ev.get("kind")
                    in {
                        "location_move",
                        "status_change",
                        "item_transfer",
                        "relationship_shift",
                        "revelation",
                        "world_alteration",
                        "plot_milestone",
                    }
                    else "plot_milestone",
                    subject_id=str(ev.get("subject_id") or pov_id),
                    predicate=str(ev.get("predicate") or "action"),
                    old_value=str(ev.get("old_value") or ""),
                    new_value=str(ev.get("new_value") or ""),
                    location_id=str(ev.get("location_id") or loc_id),
                    witnesses=list(ev.get("witnesses") or [pov_id]),
                    summary=str(ev.get("summary") or ""),
                )
                for e_i, ev in enumerate(item.get("proposed_events") or [])
                if isinstance(ev, dict)
            ]
            epistemic = [
                EpistemicTransition(
                    transition_id=str(
                        tr.get("transition_id") or f"ep-ch{target_ch}-{idx + 1}-{t_i + 1}"
                    ),
                    chapter=target_ch,
                    scene=int(tr.get("scene") or 2),
                    character_id=str(tr.get("character_id") or pov_id),
                    fact_id=str(tr.get("fact_id") or ""),
                    belief=tr.get("belief")
                    if tr.get("belief") in {"unknown", "suspected", "witnessed", "misbelieved"}
                    else "suspected",
                    believed_value=str(tr.get("believed_value") or ""),
                    trigger_event_id=str(tr.get("trigger_event_id") or ""),
                    rationale=str(tr.get("rationale") or ""),
                )
                for t_i, tr in enumerate(item.get("proposed_epistemic") or [])
                if isinstance(tr, dict) and tr.get("fact_id")
            ]

            arb_q = float(item.get("arbiter_quality") or 0.80)
            clean_label = _clean_literary_title(
                str(item.get("label") or f"Chapter {target_ch}"), target_ch, project.language
            )
            branch = PlotBranch(
                branch_id=bid,
                label=clean_label,
                strategy=str(item.get("strategy") or "convergent_escalation"),
                pov_character=pov_id,
                present_characters=[str(c) for c in (item.get("present_characters") or [pov_id])],
                location_id=loc_id,
                target_tension=t_star,
                predicted_tension=float(item.get("predicted_tension") or t_star),
                premise=str(item.get("premise") or ""),
                scene_beats=beats,
                proposed_events=events,
                proposed_epistemic=epistemic,
                hooks_advanced=[str(h) for h in (item.get("hooks_advanced") or [])],
                hooks_paid_off=[str(h) for h in (item.get("hooks_paid_off") or [])],
                arbiter_rationale=str(item.get("arbiter_rationale") or ""),
            )
            planner.score_branch(branch, target_ch, arbiter_quality=arb_q)
            branches.append(branch)

        return planner.rank_branches(branches, target_ch)

    async def write_next_chapter(
        self,
        project: NovelProject,
        *,
        candidate_branches: list[PlotBranch] | None = None,
        selected_branch_id: str | None = None,
        chapter_title: str | None = None,
        max_repair_rounds: int = 2,
        context_budget_chars: int = 6400,
    ) -> ChapterRecord:
        """Execute full Lachesis -> Clotho -> Atropos -> Mnemosyne atomic chapter Saga."""
        trace_tok = self.router.begin_trace_scope()
        try:
            chapter_num = len(project.chapters) + 1
            ledger = MnemosyneLedger(project)
            planner = LachesisPlanner(project, ledger)
            weaver = ClothoWeaver(project, self.router)
            verifier = AtroposVerifier(project, ledger, self.router)

            branches = candidate_branches or await self.propose_chapter_branches(
                project, chapter_num=chapter_num
            )
            ranked = planner.rank_branches(branches, chapter_num, selected_branch_id)
            winner = next((b for b in ranked if b.selected), ranked[0])

            revealed_in_chapter = [
                tr.fact_id
                for tr in winner.proposed_epistemic
                if tr.character_id == winner.pov_character and tr.belief == "witnessed"
            ]
            partition = ledger.partition_for_pov(
                pov_character=winner.pov_character,
                chapter=chapter_num,
                present_characters=winner.present_characters,
                in_chapter_revelations=revealed_in_chapter,
            )
            context_pack = planner.compile_submodular_context(
                chapter=chapter_num,
                branch=winner,
                budget_chars=context_budget_chars,
            )

            title = chapter_title or winner.label
            initial_draft = await weaver.draft_chapter(
                chapter_num=chapter_num,
                chapter_title=title,
                branch=winner,
                context_pack=context_pack,
                partition=partition,
            )
            current_prose = initial_draft
            all_findings: list[AuditFinding] = []
            audit_rounds = 1

            report = await verifier.verify_full(
                chapter_num=chapter_num,
                prose=current_prose,
                branch=winner,
                partition=partition,
                round_num=1,
            )
            all_findings.extend(report.findings)

            for r_idx in range(2, max_repair_rounds + 2):
                blocking = [f for f in report.findings if f.severity == "blocking" and not f.resolved]
                if not blocking:
                    break
                audit_rounds = r_idx
                current_prose = await weaver.repair_draft(
                    chapter_num=chapter_num,
                    draft=current_prose,
                    findings=blocking,
                    partition=partition,
                )
                next_report = await verifier.verify_full(
                    chapter_num=chapter_num,
                    prose=current_prose,
                    branch=winner,
                    partition=partition,
                    round_num=r_idx,
                )
                still_failing_cats = {
                    (f.category, f.violated_ref)
                    for f in next_report.findings
                    if f.severity == "blocking"
                }
                for prior_f in all_findings:
                    if (prior_f.category, prior_f.violated_ref) not in still_failing_cats:
                        prior_f.resolved = True
                all_findings.extend(next_report.findings)
                report = next_report

            final_metrics = analyze_prose_style(
                current_prose,
                language=project.language,
                extra_banned=project.style.banned_phrases,
            )

            # Commit state deltas into Mnemosyne
            prev_hash = (
                project.chapters[-1].merkle_hash if project.chapters else GENESIS_MERKLE_HASH
            )
            hooks_touched: list[str] = []
            hook_map = {h.hook_id: h for h in project.hooks}
            for hid in winner.hooks_advanced:
                if hid in hook_map and hook_map[hid].status == "open":
                    hook_map[hid].status = "escalated"
                    hooks_touched.append(hid)
            for hid in winner.hooks_paid_off:
                if hid in hook_map:
                    hook_map[hid].status = "paid_off"
                    hook_map[hid].payoff_chapter = chapter_num
                    hook_map[hid].payoff_summary = winner.premise
                    hooks_touched.append(hid)
            for new_hook in winner.hooks_planted:
                if new_hook.hook_id not in hook_map:
                    project.hooks.append(new_hook)
                    hooks_touched.append(new_hook.hook_id)

            project.events.extend(winner.proposed_events)
            project.epistemic_transitions.extend(winner.proposed_epistemic)

            merkle_hash = MnemosyneLedger.compute_chapter_merkle_hash(
                prev_hash=prev_hash,
                chapter_num=chapter_num,
                final_prose=current_prose,
                events=winner.proposed_events,
                epistemic=winner.proposed_epistemic,
                hooks_updated=hooks_touched,
            )
            traces = self.router.current_traces()
            now = _utc_now_iso()

            record = ChapterRecord(
                chapter_num=chapter_num,
                title=title,
                synopsis=winner.premise,
                pov_character=winner.pov_character,
                location_id=winner.location_id,
                present_characters=winner.present_characters,
                arc_phase=planner.arc_phase_name(
                    chapter_num, project.planned_chapters, project.language
                ),
                target_tension=winner.target_tension,
                achieved_tension=winner.predicted_tension,
                selected_branch_id=winner.branch_id,
                candidate_branches=ranked,
                context_pack=context_pack,
                initial_draft=initial_draft,
                final_prose=current_prose,
                audit_passed=report.passed,
                audit_rounds=audit_rounds,
                audit_findings=all_findings,
                style_metrics=final_metrics,
                events_committed=winner.proposed_events,
                epistemic_committed=winner.proposed_epistemic,
                hooks_updated=hooks_touched,
                prev_merkle_hash=prev_hash,
                merkle_hash=merkle_hash,
                committed_at=now,
                call_traces=traces,
            )
            project.chapters.append(record)
            project.updated_at = now
            self.store.save(project)
            return record
        finally:
            self.router.end_trace_scope(trace_tok)

    def audit_existing_project(self, project: NovelProject) -> dict[str, Any]:
        """Run full deterministic Merkle + Atropos verification across all committed chapters."""
        ledger = MnemosyneLedger(project)
        chain_ok, chain_errors = ledger.verify_merkle_chain()
        verifier = AtroposVerifier(project, ledger, router=None)

        chapter_audits: list[dict[str, Any]] = []
        for ch in sorted(project.chapters, key=lambda c: c.chapter_num):
            winner = next(
                (b for b in ch.candidate_branches if b.branch_id == ch.selected_branch_id),
                PlotBranch(
                    branch_id=ch.selected_branch_id or f"ch{ch.chapter_num}",
                    label=ch.title,
                    pov_character=ch.pov_character,
                    present_characters=ch.present_characters,
                    location_id=ch.location_id,
                ),
            )
            revealed_ids = [
                tr.fact_id
                for tr in ch.epistemic_committed
                if tr.character_id == ch.pov_character and tr.belief == "witnessed"
            ]
            partition = ledger.partition_for_pov(
                pov_character=ch.pov_character,
                chapter=ch.chapter_num,
                present_characters=ch.present_characters,
                in_chapter_revelations=revealed_ids,
            )
            rep = verifier.verify_deterministic(
                chapter_num=ch.chapter_num,
                prose=ch.final_prose,
                branch=winner,
                partition=partition,
                round_num=ch.audit_rounds,
            )
            chapter_audits.append(
                {
                    "chapter_num": ch.chapter_num,
                    "title": ch.title,
                    "pov_character": ch.pov_character,
                    "merkle_hash": ch.merkle_hash[:16],
                    "audit_rounds": ch.audit_rounds,
                    "historical_intercepts": len(ch.audit_findings),
                    "resolved_intercepts": sum(1 for f in ch.audit_findings if f.resolved),
                    "final_clean": rep.passed,
                    "active_blocking_findings": [f.model_dump() for f in rep.blocking_findings],
                    "style_metrics": rep.style_metrics.model_dump(),
                }
            )

        return {
            "novel_id": project.id,
            "title": project.title,
            "merkle_chain_intact": chain_ok,
            "merkle_errors": chain_errors,
            "chapters_verified": len(chapter_audits),
            "all_chapters_clean": chain_ok and all(c["final_clean"] for c in chapter_audits),
            "chapter_audits": chapter_audits,
        }

    @staticmethod
    def export_markdown(project: NovelProject) -> str:
        """Render complete manuscript with Story Bible and Merkle Provenance Ledger."""
        ledger = MnemosyneLedger(project)
        chain_ok, _ = ledger.verify_merkle_chain()
        lines = [
            f"# {project.title}",
            f"*{project.subtitle}*" if project.subtitle else "",
            "",
            f"- **Genre**: {project.genre}",
            f"- **Language**: {project.language}",
            f"- **Merkle Chain Integrity**: {'Verified' if chain_ok else 'Drift Detected'}",
            "",
            f"> {project.logline}",
            "",
            "---",
            "",
        ]
        for ch in sorted(project.chapters, key=lambda c: c.chapter_num):
            heading = (
                f"## 第 {ch.chapter_num} 章 · {ch.title}"
                if project.language == "zh"
                else f"## Chapter {ch.chapter_num}: {ch.title}"
            )
            lines.extend(
                [
                    heading,
                    "",
                    f"*POV: `{ch.pov_character}` | Location: `{ch.location_id}` | "
                    f"Merkle: `{ch.merkle_hash[:16]}`*",
                    "",
                    ch.final_prose.strip(),
                    "",
                    "---",
                    "",
                ]
            )
        return "\n".join(line for line in lines if line is not None).strip() + "\n"

    @staticmethod
    def _build_bootstrap_prompt(
        *,
        premise: str,
        language: LanguageCode,
        genre: str,
        planned_chapters: int,
    ) -> str:
        lang_note = (
            "All names, descriptions, facts, and hooks MUST be in idiomatic literary Chinese (简体中文), while `id`/`fact_id`/`hook_id` slugs remain lowercase ASCII."
            if language == "zh"
            else "All names, descriptions, facts, and hooks MUST be in crisp literary English, with lowercase ASCII `id` slugs."
        )
        return (
            f"Design a complete long-form story bible for a {planned_chapters}-chapter {genre} novel.\n"
            f"Seed Premise: {premise}\n"
            f"Language Rule: {lang_note}\n\n"
            "Return strict JSON matching this exact structure:\n"
            "{\n"
            '  "id": "ascii-slug",\n'
            '  "title": "...",\n'
            '  "subtitle": "...",\n'
            '  "logline": "...",\n'
            '  "characters": [{"id": "char_a", "name": "...", "role": "protagonist", "archetype": "...", "voice_profile": "...", "initial_location": "loc_1", "initial_status": "active", "initial_inventory": ["art_1"], "goals": ["..."], "traits": ["..."], "relationships": {"char_b": "..."}}],\n'
            '  "locations": [{"id": "loc_1", "name": "...", "region": "...", "atmosphere": "...", "connected_to": ["loc_2"], "access_rule": "..."}],\n'
            '  "artifacts": [{"id": "art_1", "name": "...", "holder_id": "char_a", "location_id": "loc_1", "properties": "...", "significance": "..."}],\n'
            '  "world_rules": [{"id": "rule_1", "domain": "...", "constraint": "...", "violation_keywords": ["..."]}],\n'
            '  "facts": [{"fact_id": "fact_1", "title": "...", "ground_truth": "...", "introduced_chapter": 0, "secrecy_level": 0.9, "forbidden_keywords": ["distinct_secret_phrase_1", "distinct_secret_phrase_2"]}],\n'
            '  "hooks": [{"hook_id": "hook_1", "title": "...", "planted_chapter": 1, "min_payoff_chapter": 2, "max_payoff_chapter": '
            f"{planned_chapters}"
            ', "salience": 0.9, "status": "open", "plant_evidence": "...", "clues": ["..."]}],\n'
            '  "initial_epistemic": [{"transition_id": "ep_init_1", "chapter": 0, "scene": 0, "character_id": "char_b", "fact_id": "fact_1", "belief": "witnessed", "believed_value": "...", "rationale": "..."}, {"transition_id": "ep_init_2", "chapter": 0, "scene": 0, "character_id": "char_a", "fact_id": "fact_1", "belief": "misbelieved", "believed_value": "...", "rationale": "..."}]\n'
            "}\n"
            "Include 3-4 rich characters, 3-4 connected locations, 2-3 artifacts, 2 world rules, 3-4 high-stakes epistemic secrets (with ultra-specific `forbidden_keywords` that an unaware POV character would NEVER use unless leaking the secret), and 3 Chekhov foreshadowing hooks."
        )

    @staticmethod
    def _build_branch_prompt(
        *,
        project: NovelProject,
        chapter_num: int,
        branch_count: int,
        target_tension: float,
        arc_phase: str,
        world_state: dict[str, Any],
        hook_ledger: list[dict[str, Any]],
        irony_count: int,
        chapter_goal: str = "",
        forced_pov: str | None = None,
    ) -> str:
        prior_summaries = "\n".join(
            f"- Ch.{c.chapter_num} ({c.title}, POV={c.pov_character}): {c.synopsis}"
            for c in project.chapters
        ) or "None yet (this is Chapter 1)."
        chars_txt = "\n".join(
            f"- {cid} ({info['name']}): loc={info['location']}, status={info['status']}, inv={info['inventory']}"
            for cid, info in world_state["characters"].items()
        )
        is_finale = chapter_num >= project.planned_chapters
        facts_lines: list[str] = []
        for f in project.facts:
            if not is_finale and f.secrecy_level >= 0.4:
                facts_lines.append(
                    f"- {f.fact_id}: [RESTRICTED SECRET until finale — stage external subtext only; do NOT reveal ground truth]"
                )
            else:
                facts_lines.append(f"- {f.fact_id} ({f.title}): {f.ground_truth}")
        facts_txt = "\n".join(facts_lines)
        hooks_txt = "\n".join(
            f"- {h['hook_id']} ({h['title']}, status={h['status']}, urgency={h['urgency']}): "
            f"window=[{h['min_payoff_chapter']}, {h['max_payoff_chapter']}]"
            for h in hook_ledger
        )
        locs_txt = ", ".join(
            f"{loc_item.id} ({loc_item.name})" for loc_item in project.locations
        )
        lang_rule = (
            "Write `label`, `premise`, `scene_beats`, `summary`, and `arbiter_rationale` in Chinese (简体中文)."
            if project.language == "zh"
            else "Write `label`, `premise`, `scene_beats`, `summary`, and `arbiter_rationale` in English."
        )
        goal_block = f"[REFERENCE CHAPTER MILESTONE]\n{chapter_goal}\n\n" if chapter_goal else ""
        pov_mandate = (
            f"[MANDATORY POV ANCHOR]\nAll {branch_count} branches MUST set `pov_character` to '{forced_pov}' and stage EVERY beat strictly inside '{forced_pov}'s physical presence and direct perception (never stage off-screen scenes without '{forced_pov}').\n\n"
            if forced_pov
            else ""
        )
        finale_mandate = (
            f"[FINAL CHAPTER DENOUEMENT MANDATE]\nChapter {chapter_num} is the FINAL chapter ({chapter_num}/{project.planned_chapters}). "
            "Every branch MUST stage the full climax, logical mystery/conflict solution (retroactively illuminating planted clues), "
            "and complete thematic resolution satisfying the Core Premise — never end on an open cliffhanger.\n\n"
            if is_finale
            else ""
        )
        pov_example = forced_pov or "valid_char_id"
        return (
            f"Propose {branch_count} distinct counterfactual plot branches for Chapter {chapter_num} of '{project.title}' "
            f"(Chapter {chapter_num} of {project.planned_chapters}, Arc Phase: {arc_phase}, Target Tension T*={target_tension}, Active Irony Pairs={irony_count}).\n"
            f"{lang_rule}\n\n"
            f"[CORE PREMISE & AUTHORIAL BRIEF]\n{project.premise}\n\n"
            f"{goal_block}"
            f"{pov_mandate}"
            f"{finale_mandate}"
            f"[PRIOR CHAPTERS]\n{prior_summaries}\n\n"
            f"[LIVE WORLD STATE (USE ONLY THESE CANONICAL CHARACTER & LOCATION NAMES)]\n{chars_txt}\nLocations: {locs_txt}\n\n"
            f"[EPISTEMIC & ESTABLISHED PHYSICAL FACTS]\n{facts_txt}\n\n"
            f"[CHEKHOV FORESHADOWING LEDGER]\n{hooks_txt}\n\n"
            "Return strict JSON:\n"
            "{\n"
            '  "branches": [\n'
            "    {\n"
            f'      "branch_id": "ch{chapter_num}-b1",\n'
            '      "label": "Evocative Literary Chapter Title",\n'
            '      "strategy": "convergent_escalation | subtext_misdirection | high_stakes_revelation",\n'
            f'      "pov_character": "{pov_example}",\n'
            f'      "present_characters": ["{pov_example}", "valid_char_id_2"],\n'
            '      "location_id": "valid_loc_id",\n'
            f'      "predicted_tension": {target_tension},\n'
            '      "premise": "2-3 sentence chapter synopsis advancing the Core Premise without repeating prior chapters",\n'
            '      "scene_beats": [{"heading": "...", "action": "...", "subtext_conflict": "...", "sensory_anchor": "...", "epistemic_note": "..."}],\n'
            '      "proposed_events": [{"kind": "location_move|item_transfer|status_change|revelation|plot_milestone", "subject_id": "char_id", "predicate": "...", "old_value": "...", "new_value": "...", "location_id": "loc_id", "witnesses": ["char_id"], "summary": "..."}],\n'
            '      "proposed_epistemic": [{"character_id": "char_id", "fact_id": "fact_id", "belief": "suspected|witnessed|misbelieved", "believed_value": "...", "rationale": "..."}],\n'
            '      "hooks_advanced": ["hook_id"],\n'
            '      "hooks_paid_off": [],\n'
            '      "arbiter_quality": 0.88,\n'
            '      "arbiter_rationale": "Why this branch works or what trade-off it makes"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "CRITICAL PLANNING RULES:\n"
            "1. `label` MUST be a pure literary chapter title (e.g. 'The Weight of Ash', '静音之手') — NEVER include slashes, parentheses, 'Branch', 'Variant', or 'Pivot'.\n"
            "2. Use ONLY the canonical characters, victim/object names, timestamps, and locations from [LIVE WORLD STATE] and [EPISTEMIC & ESTABLISHED PHYSICAL FACTS]; never rename entities or contradict prior physical details.\n"
            "3. Ensure the chapter advances every specific structural or thematic requirement in [CORE PREMISE & AUTHORIAL BRIEF] at the right stage of the multi-chapter arc, with 3-4 rich dramatized `scene_beats` per branch."
        )


def _clean_literary_title(raw: str, chapter_num: int, language: str = "en") -> str:
    """Strip any planner meta-tags ('/ Secondary Pivot', '(Subtext Variant)', 'Chapter 3:') from chapter titles."""
    import re

    t = (raw or "").strip().strip('"').strip("'")
    t = re.sub(r"^(?:Chapter\s+\d+\s*[:\-—·]\s*|第[零一二三四五六七八九十百\d]+章\s*[：:\-—·]?\s*)", "", t, flags=re.I)
    if " / " in t:
        t = t.split(" / ", 1)[0].strip()
    t = re.sub(
        r"\s*[\(（][^\)）]*(?:variant|branch|pivot|path|subtext|escalation|canonical|option|分支|变体|路径)[^\)）]*[\)）]\s*$",
        "",
        t,
        flags=re.I,
    ).strip()
    if not t or re.fullmatch(r"branch\s*\d+", t, flags=re.I):
        return f"第 {chapter_num} 章" if language == "zh" else f"Chapter {chapter_num}"
    return t
