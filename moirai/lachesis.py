"""Lachesis: Counterfactual Plot Sandbox, Pacing Curve & Submodular Context Compiler."""

from __future__ import annotations

import math
import re
from collections import Counter

from .ir import (
    BranchScores,
    CompiledContextPack,
    ContextSpan,
    NovelProject,
    PlotBranch,
)
from .mnemosyne import MnemosyneLedger

_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize English words and overlapping CJK bigrams/unigrams for BM25F and Jaccard."""
    lowered = text.lower()
    tokens = _LATIN_WORD_RE.findall(lowered)
    cjk_chars = _CJK_CHAR_RE.findall(lowered)
    if len(cjk_chars) == 1:
        tokens.extend(cjk_chars)
    elif len(cjk_chars) >= 2:
        tokens.extend(cjk_chars)
        tokens.extend(cjk_chars[i] + cjk_chars[i + 1] for i in range(len(cjk_chars) - 1))
    return tokens


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return inter / union if union else 0.0


class LachesisPlanner:
    """Measures narrative pacing, scores counterfactual plot branches, and packs POV-safe context."""

    def __init__(self, project: NovelProject, ledger: MnemosyneLedger | None = None) -> None:
        self.project = project
        self.ledger = ledger or MnemosyneLedger(project)

    @staticmethod
    def target_tension(arc_curve: str, chapter: int, total_chapters: int) -> float:
        """Compute target narrative tension T*(c) in [0.25, 0.96] along the chosen arc geometry."""
        total = max(1, total_chapters)
        progress = (max(1, chapter) - 1) / max(1, total - 1) if total > 1 else 0.75

        if arc_curve == "three_act_wave":
            # Inciting hook -> rising -> midpoint spike -> pre-climax trough -> climax
            base = 0.42 + 0.44 * progress + 0.10 * math.sin(2.4 * math.pi * progress)
        elif arc_curve == "noir_ratchet":
            base = 0.50 + 0.42 * (progress**0.85) - 0.06 * ((chapter + 1) % 2)
        elif arc_curve == "wuxia_spiral":
            base = 0.45 + 0.38 * progress + 0.12 * abs(math.sin(1.8 * math.pi * progress))
        else:
            # mystery_escalation (default): steady ratcheting suspense peaking at penultimate/final
            base = 0.46 + 0.46 * (1.0 - math.exp(-2.4 * progress))

        return round(max(0.25, min(0.96, base)), 3)

    @staticmethod
    def arc_phase_name(chapter: int, total_chapters: int, language: str = "en") -> str:
        progress = chapter / max(1, total_chapters)
        if language == "zh":
            if progress <= 0.28:
                return "起势·异象植钩"
            if progress <= 0.55:
                return "承转·认知错位"
            if progress <= 0.82:
                return "逼仄·暗线收束"
            return "终局·伏笔合龙"
        if progress <= 0.28:
            return "Inciting Anomaly & Hook Planting"
        if progress <= 0.55:
            return "Complication & Epistemic Divergence"
        if progress <= 0.82:
            return "Convergence & Escalating Stakes"
        return "Climax & Chekhov Resolution"

    def precheck_branch_against_canon(self, branch: PlotBranch, chapter: int) -> list[str]:
        """Run deterministic precheck against Mnemosyne state at chapter - 1."""
        warnings: list[str] = []
        prior = self.ledger.project_world_state(max(0, chapter - 1))
        char_states = prior["characters"]
        loc_map = {loc.id: loc for loc in self.project.locations}

        for cid in [branch.pov_character, *branch.present_characters]:
            if not cid:
                continue
            st = char_states.get(cid)
            if st is None:
                warnings.append(f"Unknown character id referenced in cast: {cid}")
                continue
            status_lower = st["status"].lower()
            if any(dead_tok in status_lower for dead_tok in ("deceased", "dead", "已故", "身亡")):
                warnings.append(
                    f"Status violation: {st['name']} ({cid}) is {st['status']} prior to chapter {chapter}."
                )
            # Check spatial reachability if location is declared and connected graph is non-empty
            if branch.location_id and st["location"] and st["location"] != branch.location_id:
                origin_loc = loc_map.get(st["location"])
                moves_char = any(
                    ev.kind == "location_move" and ev.subject_id == cid
                    for ev in branch.proposed_events
                )
                if (
                    origin_loc
                    and origin_loc.connected_to
                    and branch.location_id not in origin_loc.connected_to
                    and not moves_char
                ):
                    warnings.append(
                        f"Unexplained transit: {st['name']} moves from {st['location']} to "
                        f"{branch.location_id} without a declared transit event or connected route."
                    )
        return warnings

    def score_branch(
        self,
        branch: PlotBranch,
        chapter: int,
        arbiter_quality: float | None = None,
    ) -> PlotBranch:
        """Evaluate S(B_k) across pacing alignment, foreshadow relief, dramatic irony, and canon safety."""
        t_star = self.target_tension(self.project.arc_curve, chapter, self.project.planned_chapters)
        branch.target_tension = t_star

        pacing_alignment = max(0.0, 1.0 - abs(branch.predicted_tension - t_star) * 1.6)

        hook_map = {h.hook_id: h for h in self.project.hooks}
        debt_relief = 0.0
        for hid in set(branch.hooks_advanced) | set(branch.hooks_paid_off):
            hook = hook_map.get(hid)
            if hook is not None:
                weight = 1.25 if hid in branch.hooks_paid_off else 0.75
                debt_relief += weight * self.ledger.hook_urgency(hook, chapter)
        if branch.hooks_planted and chapter < self.project.planned_chapters:
            debt_relief += 0.22 * len(branch.hooks_planted)
        foreshadow_score = min(1.0, debt_relief)

        cast = list({branch.pov_character, *branch.present_characters})
        active_irony = self.ledger.detect_dramatic_irony(max(0, chapter - 1), cast_filter=cast)
        new_misbeliefs = sum(1 for tr in branch.proposed_epistemic if tr.belief == "misbelieved")
        new_revelations = sum(1 for tr in branch.proposed_epistemic if tr.belief == "witnessed")
        irony_score = min(
            1.0,
            0.28 * len(active_irony) + 0.30 * new_misbeliefs + 0.22 * new_revelations,
        )

        canon_warnings = self.precheck_branch_against_canon(branch, chapter)
        branch.canon_warnings = canon_warnings
        canon_penalty = min(1.0, 0.35 * len(canon_warnings))

        q_arb = (
            arbiter_quality
            if arbiter_quality is not None
            else (branch.scores.arbiter_quality if branch.scores.arbiter_quality > 0 else 0.78)
        )
        q_arb = max(0.0, min(1.0, q_arb))

        composite = (
            0.28 * pacing_alignment
            + 0.26 * foreshadow_score
            + 0.18 * irony_score
            + 0.28 * q_arb
            - 0.45 * canon_penalty
        )
        branch.scores = BranchScores(
            pacing_alignment=round(pacing_alignment, 4),
            foreshadow_relief=round(foreshadow_score, 4),
            dramatic_irony=round(irony_score, 4),
            arbiter_quality=round(q_arb, 4),
            canon_penalty=round(canon_penalty, 4),
            composite=round(max(0.0, min(1.0, composite)), 4),
        )
        return branch

    def rank_branches(
        self,
        branches: list[PlotBranch],
        chapter: int,
        selected_branch_id: str | None = None,
    ) -> list[PlotBranch]:
        """Score, sort, and mark the winning counterfactual branch."""
        scored = [self.score_branch(b, chapter) for b in branches]
        scored.sort(key=lambda b: (-b.scores.composite, b.branch_id))
        winner_id = selected_branch_id or (scored[0].branch_id if scored else "")
        for b in scored:
            b.selected = b.branch_id == winner_id
        return scored

    def compile_submodular_context(
        self,
        chapter: int,
        branch: PlotBranch,
        budget_chars: int = 6400,
    ) -> CompiledContextPack:
        """Select POV-safe narrative spans maximizing coverage minus Jaccard redundancy under budget."""
        revealed_in_branch = [
            tr.fact_id
            for tr in branch.proposed_epistemic
            if tr.character_id == branch.pov_character and tr.belief == "witnessed"
        ]
        partition = self.ledger.partition_for_pov(
            pov_character=branch.pov_character,
            chapter=chapter,
            present_characters=branch.present_characters,
            in_chapter_revelations=revealed_in_branch,
        )
        world_snapshot = self.ledger.project_world_state(max(0, chapter - 1))
        forbidden_ids = {f.fact_id for f in partition.forbidden_secrets}
        forbidden_Phrases = [
            kw.lower()
            for f in partition.forbidden_secrets
            for kw in f.forbidden_keywords
            if len(kw.strip()) >= 2
        ]

        candidates: list[tuple[ContextSpan, set[str], set[str]]] = []

        def _add_candidate(
            span_id: str,
            kind: str,
            ref: str,
            heading: str,
            body: str,
            entities: list[str],
            priority_boost: float = 0.0,
        ) -> None:
            clean_body = body.strip()
            if not clean_body:
                return
            # Mask spans from prior omniscient notes if they leak forbidden POV secrets
            if kind in {"fact", "chapter_memory"}:
                lower_body = clean_body.lower()
                if ref in forbidden_ids:
                    return
                if kind == "chapter_memory" and any(fp in lower_body for fp in forbidden_Phrases):
                    # Redact offending sentence rather than leaking unrevealed secret into POV memory
                    sentences = re.split(r"(?<=[.!?。！？])\s*", clean_body)
                    kept = [
                        s for s in sentences if s and not any(fp in s.lower() for fp in forbidden_Phrases)
                    ]
                    clean_body = " ".join(kept).strip()
                    if not clean_body:
                        return

            toks = set(tokenize_multilingual(f"{heading} {clean_body}"))
            span = ContextSpan(
                span_id=span_id,
                source_kind=kind,
                source_ref=ref,
                heading=heading,
                content=clean_body,
                char_len=len(clean_body),
                relevance=priority_boost,
                entities_covered=entities,
            )
            candidates.append((span, toks, set(entities)))

        # 1. Cast character profiles + live runtime states
        cast_ids = list(dict.fromkeys([branch.pov_character, *branch.present_characters]))
        for cid in cast_ids:
            spec = next((c for c in self.project.characters if c.id == cid), None)
            rt = world_snapshot["characters"].get(cid, {})
            if spec:
                is_pov = cid == branch.pov_character
                profile_text = (
                    f"Role: {spec.role} ({spec.archetype}). Voice: {spec.voice_profile} "
                    f"Current Location: {rt.get('location', spec.initial_location)} | "
                    f"Status: {rt.get('status', spec.initial_status)} | "
                    f"Inventory: {', '.join(rt.get('inventory', [])) or 'none'}. "
                    f"Goals: {'; '.join(spec.goals)}"
                )
                _add_candidate(
                    f"char:{cid}",
                    "character_state",
                    cid,
                    f"{'POV ' if is_pov else ''}Character — {spec.name}",
                    profile_text,
                    [cid, rt.get("location", "")],
                    priority_boost=0.55 if is_pov else 0.35,
                )

        # 2. Active scene location & world rules
        loc = next(
            (loc_spec for loc_spec in self.project.locations if loc_spec.id == branch.location_id),
            None,
        )
        if loc:
            _add_candidate(
                f"loc:{loc.id}",
                "location",
                loc.id,
                f"Location — {loc.name}",
                f"{loc.atmosphere} Access constraint: {loc.access_rule}",
                [loc.id],
                priority_boost=0.40,
            )
        for rule in self.project.world_rules:
            _add_candidate(
                f"rule:{rule.id}",
                "world_rule",
                rule.id,
                f"World Invariant — {rule.domain}",
                rule.constraint,
                [rule.id],
                priority_boost=0.25,
            )

        # 3. Authorized POV facts & Misbelieved perceptions
        for fact in partition.authorized_facts:
            _add_candidate(
                f"fact:{fact.fact_id}",
                "fact",
                fact.fact_id,
                f"Known Fact — {fact.title}",
                fact.ground_truth,
                [fact.fact_id, branch.pov_character],
                priority_boost=0.38,
            )
        for fact, false_val in partition.misbelieved_facts:
            _add_candidate(
                f"misbelief:{fact.fact_id}",
                "pov_misbelief",
                fact.fact_id,
                f"POV False Belief — {fact.title}",
                f"POV currently believes: {false_val}",
                [fact.fact_id, branch.pov_character],
                priority_boost=0.48,
            )

        # 4. Open / targeted Foreshadowing Hooks
        target_hooks = set(branch.hooks_advanced) | set(branch.hooks_paid_off)
        for hook_row in self.ledger.ranked_foreshadow_ledger(chapter):
            if hook_row["status"] in {"paid_off", "retired"}:
                continue
            hid = hook_row["hook_id"]
            boost = 0.50 if hid in target_hooks else 0.22 * float(hook_row["urgency"])
            _add_candidate(
                f"hook:{hid}",
                "foreshadow_hook",
                hid,
                f"Chekhov Hook ({hook_row['status']}, urgency={hook_row['urgency']:.2f}) — {hook_row['title']}",
                f"Planted Ch.{hook_row['planted_chapter']}: {hook_row['plant_evidence']} "
                f"Clues: {'; '.join(hook_row.get('clues', []))}",
                [hid],
                priority_boost=boost,
            )

        # 5. Prior Chapter Memories (synopsis + verbatim paragraph candidates, filtered for POV safety)
        for ch in sorted(self.project.chapters, key=lambda c: c.chapter_num):
            if ch.chapter_num >= chapter:
                continue
            recency = 0.32 if ch.chapter_num == chapter - 1 else 0.18
            fp = (ch.final_prose or "").strip()
            prose_anchor = (
                f"{fp[:260]} ... {fp[-260:]}" if len(fp) > 560 else fp
            )
            excerpt = f"Synopsis: {ch.synopsis}\nScene Anchors: {prose_anchor}".strip()
            _add_candidate(
                f"ch:{ch.chapter_num}",
                "chapter_memory",
                f"chapter_{ch.chapter_num}",
                f"Chapter {ch.chapter_num} Summary — {ch.title}",
                excerpt,
                [ch.pov_character, *ch.present_characters, ch.location_id],
                priority_boost=recency,
            )
            raw_paras = [p.strip() for p in re.split(r"\n\s*\n", fp) if len(p.strip()) >= 80]
            for p_idx, para in enumerate(raw_paras[:16]):
                _add_candidate(
                    f"ch:{ch.chapter_num}:p{p_idx + 1}",
                    "chapter_memory",
                    f"chapter_{ch.chapter_num}_p{p_idx + 1}",
                    f"Ch.{ch.chapter_num} Verbatim Scene Span {p_idx + 1}",
                    para[:750],
                    [ch.pov_character, *ch.present_characters, ch.location_id],
                    priority_boost=0.14 if ch.chapter_num == chapter - 1 else 0.10,
                )

        # Build query representation from winning branch beats & premise
        query_text = " ".join(
            [
                branch.label,
                branch.premise,
                *(f"{b.heading} {b.action} {b.subtext_conflict}" for b in branch.scene_beats),
            ]
        )
        query_tokens = set(tokenize_multilingual(query_text))
        target_entities = {
            e
            for e in [
                branch.pov_character,
                *branch.present_characters,
                branch.location_id,
                *branch.hooks_advanced,
                *branch.hooks_paid_off,
            ]
            if e
        }

        # IDF weights across candidate pool
        doc_freq: Counter[str] = Counter()
        for _, toks, _ in candidates:
            for tok in toks:
                doc_freq[tok] += 1
        n_docs = max(1, len(candidates))
        idf = {
            tok: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for tok, df in doc_freq.items()
        }

        # Greedy cost-normalized submodular selection
        selected: list[tuple[ContextSpan, set[str], set[str]]] = []
        covered_tokens: set[str] = set()
        covered_entities: set[str] = set()
        used_chars = 0
        remaining = list(candidates)

        while remaining:
            best_idx = -1
            best_utility = -1e9
            best_gain = 0.0

            for idx, (span, toks, ents) in enumerate(remaining):
                if used_chars + span.char_len > budget_chars:
                    continue
                lexical_overlap = sum(idf.get(t, 0.5) for t in (query_tokens & toks) - covered_tokens)
                norm_lexical = lexical_overlap / max(1.0, sum(idf.get(t, 0.5) for t in query_tokens) or 1.0)
                new_entities = len((target_entities & ents) - covered_entities) / max(
                    1, len(target_entities)
                )
                max_red = max(
                    (jaccard_similarity(toks, sel_toks) for _, sel_toks, _ in selected),
                    default=0.0,
                )
                marginal_gain = span.relevance + 0.55 * norm_lexical + 0.45 * new_entities - 0.38 * max_red
                utility = marginal_gain / (max(80, span.char_len) ** 0.32)
                if utility > best_utility:
                    best_utility = utility
                    best_gain = marginal_gain
                    best_idx = idx

            if best_idx < 0 or best_gain <= 0.02:
                break
            chosen_span, chosen_toks, chosen_ents = remaining.pop(best_idx)
            chosen_span.relevance = round(chosen_span.relevance, 4)
            chosen_span.marginal_gain = round(best_gain, 4)
            selected.append((chosen_span, chosen_toks, chosen_ents))
            covered_tokens |= chosen_toks
            covered_entities |= chosen_ents
            used_chars += chosen_span.char_len

        # Compute achieved coverage & mean pairwise Jaccard redundancy
        entity_cov = (
            len(target_entities & covered_entities) / len(target_entities)
            if target_entities
            else 1.0
        )
        pair_scores: list[float] = []
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                pair_scores.append(jaccard_similarity(selected[i][1], selected[j][1]))
        mean_redundancy = sum(pair_scores) / len(pair_scores) if pair_scores else 0.0

        return CompiledContextPack(
            chapter=chapter,
            pov_character=branch.pov_character,
            budget_chars=budget_chars,
            used_chars=used_chars,
            aspect_coverage=round(entity_cov, 4),
            pairwise_redundancy=round(mean_redundancy, 4),
            authorized_fact_ids=[f.fact_id for f in partition.authorized_facts],
            misbelieved_fact_ids=[f.fact_id for f, _ in partition.misbelieved_facts],
            masked_secret_ids=[f.fact_id for f in partition.forbidden_secrets],
            spans=[s for s, _, _ in selected],
        )
