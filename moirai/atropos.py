"""Atropos: Deterministic + LLM Epistemic Leak, Continuity & Stylistic Verification Gate."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .clotho import analyze_prose_style
from .ir import (
    AuditFinding,
    NovelProject,
    PlotBranch,
    StyleMetrics,
)
from .mnemosyne import EpistemicPartition, MnemosyneLedger
from .providers import ModelRouter


@dataclass
class AuditReport:
    passed: bool
    findings: list[AuditFinding] = field(default_factory=list)
    style_metrics: StyleMetrics = field(default_factory=StyleMetrics)
    established_facts: list[str] = field(default_factory=list)

    @property
    def blocking_findings(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "blocking" and not f.resolved]


class AtroposVerifier:
    """Audits chapter drafts against Mnemosyne state, POV epistemic horizon K-, and cadence invariants."""

    def __init__(
        self,
        project: NovelProject,
        ledger: MnemosyneLedger | None = None,
        router: ModelRouter | None = None,
    ) -> None:
        self.project = project
        self.ledger = ledger or MnemosyneLedger(project)
        self.router = router

    def verify_deterministic(
        self,
        *,
        chapter_num: int,
        prose: str,
        branch: PlotBranch,
        partition: EpistemicPartition,
        round_num: int = 1,
    ) -> AuditReport:
        """Run deterministic static checks for POV epistemic leaks, dead/absent actors, and clichés."""
        findings: list[AuditFinding] = []
        prior_state = self.ledger.project_world_state(max(0, chapter_num - 1))
        char_states = prior_state["characters"]
        lower_prose = prose.lower()

        # 1. Epistemic Perspective Leakage Check against K-(pov, c-1)
        for secret in partition.forbidden_secrets:
            for kw in secret.forbidden_keywords:
                kw_clean = kw.strip()
                if len(kw_clean) < 2:
                    continue
                idx = lower_prose.find(kw_clean.lower())
                if idx >= 0:
                    excerpt = _extract_window(prose, idx, len(kw_clean))
                    findings.append(
                        AuditFinding(
                            finding_id=f"det-epistemic-{secret.fact_id}-r{round_num}",
                            round_found=round_num,
                            severity="blocking",
                            category="epistemic_leak",
                            title=f"POV epistemic boundary leak on unrevealed secret '{secret.title}'",
                            evidence_excerpt=excerpt,
                            violated_ref=secret.fact_id,
                            explanation=(
                                f"POV character '{branch.pov_character}' has not witnessed '{secret.title}' "
                                f"by Chapter {chapter_num}, yet the draft references prohibited secret marker '{kw_clean}'."
                            ),
                            surgical_directive=(
                                f"Remove all knowledge or mention of '{kw_clean}' and '{secret.ground_truth}'. "
                                f"Restrict observation strictly to external physical ambiguity known to {branch.pov_character}."
                            ),
                        )
                    )
                    break

        # 2. Omniscient narrator slip markers
        omniscient_markers = (
            ["殊不知", "他当时并不知道", "她当时并不知道", "与此同时在另一边", "却不知暗处"]
            if self.project.language == "zh"
            else ["little did he know", "little did she know", "unbeknownst to", "meanwhile across"]
        )
        for marker in omniscient_markers:
            idx = lower_prose.find(marker.lower())
            if idx >= 0:
                findings.append(
                    AuditFinding(
                        finding_id=f"det-omniscient-r{round_num}-{abs(hash(marker)) % 1000}",
                        round_found=round_num,
                        severity="blocking",
                        category="epistemic_leak",
                        title="Omniscient narrator intrusion breaks third-limited POV contract",
                        evidence_excerpt=_extract_window(prose, idx, len(marker)),
                        violated_ref=f"pov:{branch.pov_character}",
                        explanation=f"Detected omniscient narrator phrase '{marker}' outside {branch.pov_character}'s immediate awareness.",
                        surgical_directive=f"Eliminate '{marker}' and render only sensory facts perceptible to {branch.pov_character} in the moment.",
                    )
                )

        # 3. Deceased / Incapacitated Character Action Check
        for cid, st in char_states.items():
            status_low = st["status"].lower()
            if any(tok in status_low for tok in ("deceased", "dead", "已故", "身亡")):
                name = st["name"]
                # Check if deceased character is depicted speaking live dialogue
                live_speech_patterns = [
                    rf"{re.escape(name)}[^。\n.!?]{{0,18}}(?:说道|开口道|低声说|冷笑道|said|replied|whispered)",
                ]
                for pat in live_speech_patterns:
                    m = re.search(pat, prose, flags=re.IGNORECASE)
                    if m:
                        findings.append(
                            AuditFinding(
                                finding_id=f"det-status-{cid}-r{round_num}",
                                round_found=round_num,
                                severity="blocking",
                                category="status_contradiction",
                                title=f"Status contradiction: {name} acts despite status '{st['status']}'",
                                evidence_excerpt=_extract_window(prose, m.start(), len(m.group(0))),
                                violated_ref=f"character:{cid}",
                                explanation=f"Mnemosyne ledger records {name} ({cid}) as '{st['status']}' prior to Chapter {chapter_num}.",
                                surgical_directive=f"Remove live action/dialogue by {name}; if referenced, frame strictly as memory or archival record.",
                            )
                        )
                        break

        # 4. World Rule Violation Keywords
        for rule in self.project.world_rules:
            for vkw in rule.violation_keywords:
                if len(vkw.strip()) >= 3 and vkw.lower() in lower_prose:
                    idx = lower_prose.find(vkw.lower())
                    findings.append(
                        AuditFinding(
                            finding_id=f"det-rule-{rule.id}-r{round_num}",
                            round_found=round_num,
                            severity="blocking",
                            category="spatial_continuity",
                            title=f"World invariant violated: {rule.domain}",
                            evidence_excerpt=_extract_window(prose, idx, len(vkw)),
                            violated_ref=rule.id,
                            explanation=f"Draft triggers violation pattern '{vkw}' against rule: {rule.constraint}",
                            surgical_directive=f"Rewrite scene mechanics to obey world constraint: {rule.constraint}",
                        )
                    )
                    break

        # 5. Stylistic Cadence & Anti-Cliché Check
        metrics = analyze_prose_style(
            prose,
            language=self.project.language,
            extra_banned=self.project.style.banned_phrases,
        )
        if metrics.cliche_hits >= 2:
            findings.append(
                AuditFinding(
                    finding_id=f"det-cliche-r{round_num}",
                    round_found=round_num,
                    severity="blocking",
                    category="cliche_density",
                    title=f"Synthetic AI cliché cluster detected ({metrics.cliche_hits} hits)",
                    evidence_excerpt=", ".join(metrics.banned_matches[:5]),
                    violated_ref="style_contract",
                    explanation=f"Matched banned stock phrases: {', '.join(metrics.banned_matches)}.",
                    surgical_directive="Replace every flagged stock phrase with concrete, scene-specific physical action or subtext.",
                )
            )
        elif metrics.cliche_hits == 1:
            findings.append(
                AuditFinding(
                    finding_id=f"det-cliche-adv-r{round_num}",
                    round_found=round_num,
                    severity="advisory",
                    category="cliche_density",
                    title="Single banned stock phrase detected",
                    evidence_excerpt=metrics.banned_matches[0],
                    violated_ref="style_contract",
                    explanation=f"Matched banned phrase '{metrics.banned_matches[0]}'.",
                    surgical_directive=f"Replace '{metrics.banned_matches[0]}' with fresh sensory detail.",
                )
            )

        blocking = [f for f in findings if f.severity == "blocking"]
        return AuditReport(passed=len(blocking) == 0, findings=findings, style_metrics=metrics)

    async def verify_full(
        self,
        *,
        chapter_num: int,
        prose: str,
        branch: PlotBranch,
        partition: EpistemicPartition,
        round_num: int = 1,
        enable_llm_prosecutor: bool = True,
    ) -> AuditReport:
        """Combine deterministic static audit with LLM Editorial Prosecutor semantic audit."""
        report = self.verify_deterministic(
            chapter_num=chapter_num,
            prose=prose,
            branch=branch,
            partition=partition,
            round_num=round_num,
        )
        if not enable_llm_prosecutor or self.router is None or self.router.config.demo:
            return report

        world_state = self.ledger.project_world_state(max(0, chapter_num - 1))
        secrets_desc = "\n".join(
            f"- [{f.fact_id}] {f.title}: {f.ground_truth}" for f in partition.forbidden_secrets
        ) or "None"
        known_canon = "\n".join(
            f"- [{f.fact_id}] {f.title}: {f.ground_truth}"
            for f in partition.authorized_facts
        ) or "None"
        cast_desc = "\n".join(
            f"- {cid} ({info['name']}): location={info['location']}, status={info['status']}, inventory={info['inventory']}"
            for cid, info in world_state["characters"].items()
        )
        prosecutor_prompt = (
            f"Audit Chapter {chapter_num} draft (POV={branch.pov_character}, Location={branch.location_id}).\n\n"
            f"[PRIOR CANON STATE]\n{cast_desc}\n\n"
            f"[ESTABLISHED CANONICAL & PHYSICAL FACTS]\n{known_canon}\n\n"
            f"[FORBIDDEN POV SECRETS K- (POV MUST NOT KNOW OR INFER WITHOUT EXPLICIT IN-SCENE CAUSE)]\n{secrets_desc}\n\n"
            f"[CHAPTER DRAFT]\n{prose[:6500]}\n\n"
            "Return strict JSON with schema:\n"
            '{"findings": [{"severity": "blocking"|"advisory", "category": "epistemic_leak"|"spatial_continuity"|"status_contradiction"|"inventory_mismatch"|"pacing_drift", '
            '"title": "...", "evidence_excerpt": "...", "violated_ref": "...", "explanation": "...", "surgical_directive": "..."}], '
            '"established_facts": ["1-sentence concrete physical fact, clock time, lock/seal state, or item state newly established in this draft"]}\n'
            "Only report genuine continuity, factual/timeline contradiction, inventory, or perspective violations supported by an exact excerpt. Extract 2-3 concrete `established_facts` so later chapters never contradict them."
        )
        try:
            data: dict[str, Any] = await self.router.complete_json(
                role="atropos",
                stage=f"ch{chapter_num}_atropos_audit_r{round_num}",
                user_prompt=prosecutor_prompt,
                temperature=0.2,
                max_tokens=950,
            )
            for ef in (data.get("established_facts") or [])[:3]:
                if isinstance(ef, str) and len(ef.strip()) >= 12:
                    report.established_facts.append(ef.strip()[:220])
            raw_items = data.get("findings") or []
            existing_titles = {f.title.lower() for f in report.findings}
            for idx, item in enumerate(raw_items[:4]):
                if not isinstance(item, dict) or not item.get("title"):
                    continue
                if str(item["title"]).lower() in existing_titles:
                    continue
                sev = item.get("severity", "advisory")
                if sev not in {"blocking", "advisory"}:
                    sev = "advisory"
                cat = item.get("category", "epistemic_leak")
                if cat not in {
                    "epistemic_leak",
                    "spatial_continuity",
                    "status_contradiction",
                    "inventory_mismatch",
                    "cliche_density",
                    "pacing_drift",
                }:
                    cat = "epistemic_leak"
                excerpt_str = str(item.get("evidence_excerpt", ""))[:260]
                hard_invariant = cat in {
                    "epistemic_leak",
                    "status_contradiction",
                }
                if not hard_invariant or not _excerpt_grounded(excerpt_str, prose):
                    sev = "advisory"
                report.findings.append(
                    AuditFinding(
                        finding_id=f"llm-atropos-r{round_num}-{idx + 1}",
                        round_found=round_num,
                        severity=sev,
                        category=cat,
                        title=str(item.get("title", ""))[:140],
                        evidence_excerpt=excerpt_str,
                        violated_ref=str(item.get("violated_ref", ""))[:80],
                        explanation=str(item.get("explanation", ""))[:360],
                        surgical_directive=str(item.get("surgical_directive", ""))[:360],
                    )
                )
        except Exception:
            # Fail-open to deterministic audit if semantic prosecutor returns malformed JSON
            pass

        report.passed = len(report.blocking_findings) == 0
        return report


def _excerpt_grounded(excerpt: str, prose: str) -> bool:
    clean_ex = " ".join((excerpt or "").replace("...", " ").lower().split())
    if len(clean_ex) < 10:
        return False
    clean_pr = " ".join((prose or "").lower().split())
    if clean_ex[:30] in clean_pr:
        return True
    toks_ex = {w for w in re.findall(r"[a-z0-9']+|[\u4e00-\u9fff]", clean_ex) if len(w) >= 2}
    if len(toks_ex) < 3:
        return False
    toks_pr = {w for w in re.findall(r"[a-z0-9']+|[\u4e00-\u9fff]", clean_pr) if len(w) >= 2}
    return (len(toks_ex & toks_pr) / len(toks_ex)) >= 0.72


def _extract_window(text: str, pos: int, span_len: int, radius: int = 75) -> str:
    lo = max(0, pos - radius)
    hi = min(len(text), pos + span_len + radius)
    snippet = text[lo:hi].replace("\n", " ").strip()
    return f"...{snippet}..."
