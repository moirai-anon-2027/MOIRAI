"""Typed Narrative Intermediate Representation (IR) for Moirai."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

BeliefKind = Literal["unknown", "suspected", "witnessed", "misbelieved"]
HookStatus = Literal["open", "escalated", "paid_off", "retired"]
EventKind = Literal[
    "location_move",
    "status_change",
    "item_transfer",
    "relationship_shift",
    "revelation",
    "world_alteration",
    "plot_milestone",
]
AuditSeverity = Literal["blocking", "advisory"]
AuditCategory = Literal[
    "epistemic_leak",
    "spatial_continuity",
    "status_contradiction",
    "inventory_mismatch",
    "cliche_density",
    "pacing_drift",
]
LanguageCode = Literal["en", "zh"]


class CharacterSpec(BaseModel):
    id: str
    name: str
    role: str = "protagonist"
    archetype: str = ""
    voice_profile: str = ""
    initial_location: str = ""
    initial_status: str = "active"
    initial_inventory: list[str] = Field(default_factory=list)
    goals: list[str] = Field(default_factory=list)
    traits: list[str] = Field(default_factory=list)
    relationships: dict[str, str] = Field(default_factory=dict)


class LocationSpec(BaseModel):
    id: str
    name: str
    region: str = ""
    atmosphere: str = ""
    connected_to: list[str] = Field(default_factory=list)
    access_rule: str = ""


class ArtifactSpec(BaseModel):
    id: str
    name: str
    holder_id: str | None = None
    location_id: str | None = None
    properties: str = ""
    significance: str = ""


class WorldRule(BaseModel):
    id: str
    domain: str
    constraint: str
    violation_keywords: list[str] = Field(default_factory=list)


class StyleContract(BaseModel):
    language: LanguageCode = "en"
    pov_mode: str = "third_limited"
    prose_register: str = "literary_speculative"
    rhythm_profile: str = "high_contrast_burstiness"
    target_length: int = 1600
    sensory_mandate: str = "Ground abstract tension in tactile, acoustic, and spatial detail."
    banned_phrases: list[str] = Field(default_factory=list)


class WorldEvent(BaseModel):
    event_id: str
    chapter: int
    scene: int = 1
    kind: EventKind = "plot_milestone"
    subject_id: str
    predicate: str
    old_value: str = ""
    new_value: str = ""
    location_id: str = ""
    witnesses: list[str] = Field(default_factory=list)
    summary: str = ""


class EpistemicFact(BaseModel):
    fact_id: str
    title: str
    ground_truth: str
    introduced_chapter: int = 0
    secrecy_level: float = Field(default=0.8, ge=0.0, le=1.0)
    forbidden_keywords: list[str] = Field(default_factory=list)
    notes: str = ""


class EpistemicTransition(BaseModel):
    transition_id: str
    chapter: int
    scene: int = 1
    character_id: str
    fact_id: str
    belief: BeliefKind
    believed_value: str = ""
    trigger_event_id: str = ""
    rationale: str = ""


class ForeshadowHook(BaseModel):
    hook_id: str
    title: str
    planted_chapter: int
    min_payoff_chapter: int
    max_payoff_chapter: int
    salience: float = Field(default=0.75, ge=0.0, le=1.0)
    status: HookStatus = "open"
    plant_evidence: str = ""
    clues: list[str] = Field(default_factory=list)
    payoff_chapter: int | None = None
    payoff_summary: str = ""


class SceneBeat(BaseModel):
    beat_index: int
    heading: str
    action: str
    subtext_conflict: str = ""
    sensory_anchor: str = ""
    epistemic_note: str = ""


class BranchScores(BaseModel):
    pacing_alignment: float = 0.0
    foreshadow_relief: float = 0.0
    dramatic_irony: float = 0.0
    arbiter_quality: float = 0.0
    canon_penalty: float = 0.0
    composite: float = 0.0


class PlotBranch(BaseModel):
    branch_id: str
    label: str
    strategy: str = "convergent_escalation"
    pov_character: str
    present_characters: list[str] = Field(default_factory=list)
    location_id: str = ""
    target_tension: float = 0.6
    predicted_tension: float = 0.6
    premise: str = ""
    scene_beats: list[SceneBeat] = Field(default_factory=list)
    proposed_events: list[WorldEvent] = Field(default_factory=list)
    proposed_epistemic: list[EpistemicTransition] = Field(default_factory=list)
    hooks_advanced: list[str] = Field(default_factory=list)
    hooks_paid_off: list[str] = Field(default_factory=list)
    hooks_planted: list[ForeshadowHook] = Field(default_factory=list)
    canon_warnings: list[str] = Field(default_factory=list)
    arbiter_rationale: str = ""
    scores: BranchScores = Field(default_factory=BranchScores)
    selected: bool = False


class ContextSpan(BaseModel):
    span_id: str
    source_kind: str
    source_ref: str
    heading: str
    content: str
    char_len: int
    relevance: float = 0.0
    marginal_gain: float = 0.0
    entities_covered: list[str] = Field(default_factory=list)


class CompiledContextPack(BaseModel):
    chapter: int
    pov_character: str
    budget_chars: int = 6400
    used_chars: int = 0
    aspect_coverage: float = 0.0
    pairwise_redundancy: float = 0.0
    authorized_fact_ids: list[str] = Field(default_factory=list)
    misbelieved_fact_ids: list[str] = Field(default_factory=list)
    masked_secret_ids: list[str] = Field(default_factory=list)
    spans: list[ContextSpan] = Field(default_factory=list)


class AuditFinding(BaseModel):
    finding_id: str
    round_found: int = 1
    severity: AuditSeverity = "blocking"
    category: AuditCategory = "epistemic_leak"
    title: str
    evidence_excerpt: str = ""
    violated_ref: str = ""
    explanation: str = ""
    surgical_directive: str = ""
    resolved: bool = False


class StyleMetrics(BaseModel):
    length_units: int = 0
    paragraph_count: int = 0
    sentence_count: int = 0
    sentence_length_cv: float = 0.0
    dialogue_ratio: float = 0.0
    cliche_hits: int = 0
    banned_matches: list[str] = Field(default_factory=list)


class ModelCallTrace(BaseModel):
    call_id: str
    stage: str
    agent_role: str
    public_model: str
    attempts: int = 1
    latency_ms: float = 0.0
    prompt_chars: int = 0
    response_chars: int = 0
    status_code: int | None = None
    error_kind: str | None = None


class ChapterRecord(BaseModel):
    chapter_num: int
    title: str
    synopsis: str = ""
    pov_character: str
    location_id: str = ""
    present_characters: list[str] = Field(default_factory=list)
    arc_phase: str = ""
    target_tension: float = 0.6
    achieved_tension: float = 0.6
    selected_branch_id: str = ""
    candidate_branches: list[PlotBranch] = Field(default_factory=list)
    context_pack: CompiledContextPack | None = None
    initial_draft: str = ""
    final_prose: str = ""
    audit_passed: bool = True
    audit_rounds: int = 1
    audit_findings: list[AuditFinding] = Field(default_factory=list)
    style_metrics: StyleMetrics = Field(default_factory=StyleMetrics)
    events_committed: list[WorldEvent] = Field(default_factory=list)
    epistemic_committed: list[EpistemicTransition] = Field(default_factory=list)
    hooks_updated: list[str] = Field(default_factory=list)
    prev_merkle_hash: str = "0" * 64
    merkle_hash: str = "0" * 64
    committed_at: str = ""
    call_traces: list[ModelCallTrace] = Field(default_factory=list)


class NovelProject(BaseModel):
    id: str
    title: str
    subtitle: str = ""
    language: LanguageCode = "en"
    genre: str = "Speculative Mystery"
    logline: str = ""
    premise: str = ""
    arc_curve: str = "mystery_escalation"
    planned_chapters: int = 4
    created_at: str = ""
    updated_at: str = ""
    is_showcase: bool = False
    style: StyleContract = Field(default_factory=StyleContract)
    characters: list[CharacterSpec] = Field(default_factory=list)
    locations: list[LocationSpec] = Field(default_factory=list)
    artifacts: list[ArtifactSpec] = Field(default_factory=list)
    world_rules: list[WorldRule] = Field(default_factory=list)
    facts: list[EpistemicFact] = Field(default_factory=list)
    hooks: list[ForeshadowHook] = Field(default_factory=list)
    events: list[WorldEvent] = Field(default_factory=list)
    epistemic_transitions: list[EpistemicTransition] = Field(default_factory=list)
    chapters: list[ChapterRecord] = Field(default_factory=list)
