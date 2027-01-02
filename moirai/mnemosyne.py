"""Mnemosyne: Event-Sourced World Ledger, Bipartite Epistemic Matrix & Chekhov Debt Engine."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

from .ir import (
    BeliefKind,
    CharacterSpec,
    EpistemicFact,
    EpistemicTransition,
    ForeshadowHook,
    NovelProject,
    WorldEvent,
)

GENESIS_MERKLE_HASH = "0" * 64


@dataclass
class CharacterRuntimeState:
    id: str
    name: str
    role: str
    location: str
    status: str
    inventory: list[str] = field(default_factory=list)
    relationships: dict[str, str] = field(default_factory=dict)
    last_updated_chapter: int = 0


@dataclass
class BeliefCell:
    character_id: str
    fact_id: str
    belief: BeliefKind = "unknown"
    believed_value: str = ""
    updated_chapter: int = 0
    trigger_event_id: str = ""
    rationale: str = ""


@dataclass
class DramaticIronyPair:
    fact_id: str
    fact_title: str
    knower_id: str
    knower_name: str
    unaware_id: str
    unaware_name: str
    unaware_state: BeliefKind
    false_belief: str = ""


@dataclass
class EpistemicPartition:
    pov_character: str
    chapter: int
    authorized_facts: list[EpistemicFact] = field(default_factory=list)
    misbelieved_facts: list[tuple[EpistemicFact, str]] = field(default_factory=list)
    forbidden_secrets: list[EpistemicFact] = field(default_factory=list)
    scene_irony: list[DramaticIronyPair] = field(default_factory=list)


class MnemosyneLedger:
    """Deterministic replay engine over append-only WorldEvents and EpistemicTransitions."""

    def __init__(self, project: NovelProject) -> None:
        self.project = project
        self._char_map: dict[str, CharacterSpec] = {c.id: c for c in project.characters}
        self._fact_map: dict[str, EpistemicFact] = {f.id if hasattr(f, "id") else f.fact_id: f for f in project.facts}

    def project_world_state(self, up_to_chapter: int | None = None) -> dict[str, Any]:
        """Materialize entity locations, statuses, and inventory at chapter t via event replay."""
        limit = up_to_chapter if up_to_chapter is not None else self._max_chapter()
        characters: dict[str, CharacterRuntimeState] = {}
        for spec in self.project.characters:
            characters[spec.id] = CharacterRuntimeState(
                id=spec.id,
                name=spec.name,
                role=spec.role,
                location=spec.initial_location,
                status=spec.initial_status or "active",
                inventory=list(spec.initial_inventory),
                relationships=dict(spec.relationships),
                last_updated_chapter=0,
            )

        artifact_holders: dict[str, str | None] = {
            art.id: art.holder_id for art in self.project.artifacts
        }
        artifact_locations: dict[str, str | None] = {
            art.id: art.location_id for art in self.project.artifacts
        }
        world_flags: dict[str, str] = {}

        ordered_events = sorted(
            (ev for ev in self.project.events if ev.chapter <= limit),
            key=lambda e: (e.chapter, e.scene, e.event_id),
        )
        for ev in ordered_events:
            subj = characters.get(ev.subject_id)
            if ev.kind == "location_move" and subj is not None:
                subj.location = ev.new_value or ev.location_id or subj.location
                subj.last_updated_chapter = ev.chapter
            elif ev.kind == "status_change" and subj is not None:
                subj.status = ev.new_value or subj.status
                subj.last_updated_chapter = ev.chapter
            elif ev.kind == "item_transfer":
                # predicate encodes item_id, new_value encodes new holder or location
                item_id = ev.predicate or ev.subject_id
                old_holder = ev.old_value
                new_holder = ev.new_value
                if old_holder in characters and item_id in characters[old_holder].inventory:
                    characters[old_holder].inventory.remove(item_id)
                if new_holder in characters:
                    if item_id not in characters[new_holder].inventory:
                        characters[new_holder].inventory.append(item_id)
                    characters[new_holder].last_updated_chapter = ev.chapter
                    artifact_holders[item_id] = new_holder
                else:
                    artifact_holders[item_id] = None
                    if ev.location_id:
                        artifact_locations[item_id] = ev.location_id
            elif ev.kind == "relationship_shift" and subj is not None:
                target_char = ev.predicate
                if target_char:
                    subj.relationships[target_char] = ev.new_value
                    subj.last_updated_chapter = ev.chapter
            elif ev.kind == "world_alteration":
                world_flags[f"{ev.subject_id}:{ev.predicate}"] = ev.new_value

        return {
            "chapter": limit,
            "characters": {
                cid: {
                    "id": st.id,
                    "name": st.name,
                    "role": st.role,
                    "location": st.location,
                    "status": st.status,
                    "inventory": list(st.inventory),
                    "relationships": dict(st.relationships),
                    "last_updated_chapter": st.last_updated_chapter,
                }
                for cid, st in characters.items()
            },
            "artifact_holders": artifact_holders,
            "artifact_locations": artifact_locations,
            "world_flags": world_flags,
            "applied_event_count": len(ordered_events),
        }

    def project_epistemic_matrix(self, up_to_chapter: int | None = None) -> dict[str, dict[str, BeliefCell]]:
        """Compute K_t(a, f) belief cells for every character a and story fact f at chapter t."""
        limit = up_to_chapter if up_to_chapter is not None else self._max_chapter()
        matrix: dict[str, dict[str, BeliefCell]] = {
            c.id: {
                f.fact_id: BeliefCell(character_id=c.id, fact_id=f.fact_id)
                for f in self.project.facts
                if f.introduced_chapter <= limit
            }
            for c in self.project.characters
        }

        ordered = sorted(
            (tr for tr in self.project.epistemic_transitions if tr.chapter <= limit),
            key=lambda t: (t.chapter, t.scene, t.transition_id),
        )
        for tr in ordered:
            char_row = matrix.get(tr.character_id)
            if char_row is None:
                continue
            fact = self._fact_map.get(tr.fact_id)
            if fact is None or fact.introduced_chapter > limit:
                continue
            char_row[tr.fact_id] = BeliefCell(
                character_id=tr.character_id,
                fact_id=tr.fact_id,
                belief=tr.belief,
                believed_value=tr.believed_value or (
                    fact.ground_truth if tr.belief in {"witnessed", "suspected"} else ""
                ),
                updated_chapter=tr.chapter,
                trigger_event_id=tr.trigger_event_id,
                rationale=tr.rationale,
            )
        return matrix

    def detect_dramatic_irony(
        self,
        up_to_chapter: int | None = None,
        cast_filter: list[str] | None = None,
    ) -> list[DramaticIronyPair]:
        """Identify active dramatic irony pairs where one character knows truth and another does not."""
        limit = up_to_chapter if up_to_chapter is not None else self._max_chapter()
        matrix = self.project_epistemic_matrix(limit)
        allowed = set(cast_filter) if cast_filter else set(matrix.keys())
        pairs: list[DramaticIronyPair] = []

        for fact in self.project.facts:
            if fact.introduced_chapter > limit or fact.secrecy_level < 0.35:
                continue
            knowers = [
                cid
                for cid in allowed
                if cid in matrix and matrix[cid].get(fact.fact_id, BeliefCell(cid, fact.fact_id)).belief == "witnessed"
            ]
            unaware = [
                cid
                for cid in allowed
                if cid in matrix
                and matrix[cid].get(fact.fact_id, BeliefCell(cid, fact.fact_id)).belief in {"unknown", "misbelieved"}
            ]
            for k_id in knowers:
                for u_id in unaware:
                    if k_id == u_id:
                        continue
                    cell = matrix[u_id][fact.fact_id]
                    pairs.append(
                        DramaticIronyPair(
                            fact_id=fact.fact_id,
                            fact_title=fact.title,
                            knower_id=k_id,
                            knower_name=self._char_name(k_id),
                            unaware_id=u_id,
                            unaware_name=self._char_name(u_id),
                            unaware_state=cell.belief,
                            false_belief=cell.believed_value if cell.belief == "misbelieved" else "",
                        )
                    )
        # Prioritize misbelief irony over simple unknown irony
        pairs.sort(key=lambda p: (0 if p.unaware_state == "misbelieved" else 1, p.fact_id))
        return pairs

    def partition_for_pov(
        self,
        pov_character: str,
        chapter: int,
        present_characters: list[str] | None = None,
        in_chapter_revelations: list[str] | None = None,
    ) -> EpistemicPartition:
        """Partition facts at start of `chapter` into K+ (authorized), misbeliefs, and K- (forbidden secrets)."""
        prior_chapter = max(0, chapter - 1)
        matrix = self.project_epistemic_matrix(prior_chapter)
        pov_row = matrix.get(pov_character, {})
        revealed_now = set(in_chapter_revelations or [])

        authorized: list[EpistemicFact] = []
        misbelieved: list[tuple[EpistemicFact, str]] = []
        forbidden: list[EpistemicFact] = []

        for fact in self.project.facts:
            if fact.introduced_chapter > chapter:
                continue
            cell = pov_row.get(fact.fact_id)
            belief = cell.belief if cell is not None else "unknown"
            if belief in {"witnessed", "suspected"} or fact.fact_id in revealed_now or fact.secrecy_level == 0.0:
                authorized.append(fact)
            elif belief == "misbelieved":
                misbelieved.append((fact, cell.believed_value if cell else ""))
                # Ground truth remains forbidden unless explicitly revealed in this chapter!
                if fact.fact_id not in revealed_now and fact.secrecy_level >= 0.4:
                    forbidden.append(fact)
            else:
                if fact.secrecy_level >= 0.4:
                    forbidden.append(fact)

        cast = list({pov_character, *(present_characters or [])})
        irony = self.detect_dramatic_irony(prior_chapter, cast_filter=cast)
        return EpistemicPartition(
            pov_character=pov_character,
            chapter=chapter,
            authorized_facts=authorized,
            misbelieved_facts=misbelieved,
            forbidden_secrets=forbidden,
            scene_irony=irony,
        )

    @staticmethod
    def hook_urgency(hook: ForeshadowHook, current_chapter: int, kappa: float = 3.2) -> float:
        """Logistic Chekhov debt pressure U(h, c) for open/escalated foreshadowing hooks."""
        if hook.status in {"paid_off", "retired"} or current_chapter < hook.planted_chapter:
            return 0.0
        span = max(1, hook.max_payoff_chapter - hook.planted_chapter)
        normalized_progress = (current_chapter - hook.planted_chapter) / span
        # Shift center to 0.72 of payoff window so urgency ramps sharply near deadline
        logistic = 1.0 / (1.0 + math.exp(-kappa * (normalized_progress - 0.72)))
        overdue_boost = 1.25 if current_chapter >= hook.max_payoff_chapter else 1.0
        return round(min(1.0, hook.salience * logistic * overdue_boost), 4)

    def ranked_foreshadow_ledger(self, current_chapter: int | None = None) -> list[dict[str, Any]]:
        """Return all foreshadowing hooks annotated with live urgency debt at `current_chapter`."""
        ch = current_chapter if current_chapter is not None else (self._max_chapter() + 1)
        entries: list[dict[str, Any]] = []
        for hook in self.project.hooks:
            urgency = self.hook_urgency(hook, ch)
            entries.append(
                {
                    **hook.model_dump(),
                    "urgency": urgency,
                    "eligible_for_payoff": (
                        hook.status in {"open", "escalated"} and ch >= hook.min_payoff_chapter
                    ),
                    "overdue": (
                        hook.status in {"open", "escalated"} and ch > hook.max_payoff_chapter
                    ),
                }
            )
        entries.sort(
            key=lambda item: (
                0 if item["status"] in {"open", "escalated"} else 1,
                -item["urgency"],
                item["planted_chapter"],
            )
        )
        return entries

    @staticmethod
    def compute_chapter_merkle_hash(
        prev_hash: str,
        chapter_num: int,
        final_prose: str,
        events: list[WorldEvent],
        epistemic: list[EpistemicTransition],
        hooks_updated: list[str],
    ) -> str:
        """Compute deterministic SHA-256 hash chaining prose and canonical narrative deltas."""
        canonical = json.dumps(
            {
                "prev": prev_hash,
                "chapter": chapter_num,
                "prose_sha256": hashlib.sha256(final_prose.encode("utf-8")).hexdigest(),
                "events": [e.model_dump() for e in sorted(events, key=lambda x: x.event_id)],
                "epistemic": [
                    t.model_dump() for t in sorted(epistemic, key=lambda x: x.transition_id)
                ],
                "hooks_updated": sorted(hooks_updated),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def verify_merkle_chain(self) -> tuple[bool, list[str]]:
        """Audit cryptographic hash continuity across all committed chapters."""
        errors: list[str] = []
        expected_prev = GENESIS_MERKLE_HASH
        for ch in sorted(self.project.chapters, key=lambda c: c.chapter_num):
            if ch.prev_merkle_hash != expected_prev:
                errors.append(
                    f"Chapter {ch.chapter_num} prev_merkle_hash mismatch: "
                    f"expected {expected_prev[:12]}, found {ch.prev_merkle_hash[:12]}"
                )
            recomputed = self.compute_chapter_merkle_hash(
                prev_hash=ch.prev_merkle_hash,
                chapter_num=ch.chapter_num,
                final_prose=ch.final_prose,
                events=ch.events_committed,
                epistemic=ch.epistemic_committed,
                hooks_updated=ch.hooks_updated,
            )
            if ch.merkle_hash != recomputed:
                errors.append(
                    f"Chapter {ch.chapter_num} merkle_hash tamper/drift detected: "
                    f"expected {recomputed[:12]}, stored {ch.merkle_hash[:12]}"
                )
            expected_prev = ch.merkle_hash
        return (len(errors) == 0, errors)

    def serialize_epistemic_snapshot(self, chapter: int) -> dict[str, Any]:
        """Produce JSON-ready epistemic table & irony summary for Studio UI and CLI."""
        matrix = self.project_epistemic_matrix(chapter)
        irony = self.detect_dramatic_irony(chapter)
        visible_facts = [f for f in self.project.facts if f.introduced_chapter <= chapter]
        rows = []
        for char in self.project.characters:
            cells = {}
            for fact in visible_facts:
                cell = matrix.get(char.id, {}).get(fact.fact_id, BeliefCell(char.id, fact.fact_id))
                cells[fact.fact_id] = {
                    "belief": cell.belief,
                    "believed_value": cell.believed_value,
                    "updated_chapter": cell.updated_chapter,
                    "rationale": cell.rationale,
                }
            rows.append(
                {
                    "character_id": char.id,
                    "character_name": char.name,
                    "role": char.role,
                    "cells": cells,
                }
            )
        return {
            "chapter": chapter,
            "max_chapter": self._max_chapter(),
            "facts": [f.model_dump() for f in visible_facts],
            "rows": rows,
            "dramatic_irony": [
                {
                    "fact_id": p.fact_id,
                    "fact_title": p.fact_title,
                    "knower_id": p.knower_id,
                    "knower_name": p.knower_name,
                    "unaware_id": p.unaware_id,
                    "unaware_name": p.unaware_name,
                    "unaware_state": p.unaware_state,
                    "false_belief": p.false_belief,
                }
                for p in irony
            ],
        }

    def _max_chapter(self) -> int:
        if not self.project.chapters:
            return 0
        return max(c.chapter_num for c in self.project.chapters)

    def _char_name(self, char_id: str) -> str:
        spec = self._char_map.get(char_id)
        return spec.name if spec else char_id
