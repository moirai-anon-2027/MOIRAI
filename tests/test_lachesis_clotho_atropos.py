"""Tests for Lachesis branch scoring/submodular packing, Clotho cadence metrics, and Atropos gates."""

from __future__ import annotations

from moirai.atropos import AtroposVerifier
from moirai.clotho import analyze_prose_style
from moirai.ir import (
    CharacterSpec,
    EpistemicFact,
    EpistemicTransition,
    ForeshadowHook,
    LocationSpec,
    NovelProject,
    PlotBranch,
    SceneBeat,
    WorldRule,
)
from moirai.lachesis import LachesisPlanner
from moirai.mnemosyne import MnemosyneLedger


def _build_fixture() -> NovelProject:
    return NovelProject(
        id="test-lachesis",
        title="The Brass Horizon",
        language="en",
        planned_chapters=4,
        characters=[
            CharacterSpec(
                id="vera",
                name="Vera",
                role="protagonist",
                initial_location="tower",
                initial_status="active",
            ),
            CharacterSpec(
                id="gideon",
                name="Gideon",
                role="witness",
                initial_location="crypt",
                initial_status="deceased",
            ),
        ],
        locations=[
            LocationSpec(id="tower", name="Bell Tower", connected_to=["courtyard"]),
            LocationSpec(id="courtyard", name="Courtyard", connected_to=["tower", "crypt"]),
            LocationSpec(id="crypt", name="Sealed Crypt", connected_to=["courtyard"]),
        ],
        world_rules=[
            WorldRule(
                id="no_radio",
                domain="Faraday Cage",
                constraint="No cellular radio works inside the copper crypt.",
                violation_keywords=["checked cell signal"],
            )
        ],
        facts=[
            EpistemicFact(
                fact_id="crypt_poison",
                title="Arsenic in the sacramental oil",
                ground_truth="The prior poisoned the oil lamp with white arsenic.",
                introduced_chapter=0,
                secrecy_level=0.95,
                forbidden_keywords=["white arsenic", "poisoned the oil"],
            )
        ],
        hooks=[
            ForeshadowHook(
                hook_id="hook_garlic_odor",
                title="Faint garlic scent on the snuffer",
                planted_chapter=1,
                min_payoff_chapter=2,
                max_payoff_chapter=3,
                salience=0.9,
                status="open",
                plant_evidence="Metallic garlic odor when the brass snuffer warms.",
            )
        ],
        epistemic_transitions=[
            EpistemicTransition(
                transition_id="ep_vera_unk",
                chapter=0,
                character_id="vera",
                fact_id="crypt_poison",
                belief="unknown",
            )
        ],
    )


def test_lachesis_canon_precheck_penalizes_dead_cast_and_unreachable_jump() -> None:
    proj = _build_fixture()
    planner = LachesisPlanner(proj)

    clean_branch = PlotBranch(
        branch_id="b-clean",
        label="Courtyard Inspection",
        pov_character="vera",
        present_characters=["vera"],
        location_id="courtyard",
        predicted_tension=planner.target_tension(proj.arc_curve, 2, 4),
        hooks_advanced=["hook_garlic_odor"],
        scene_beats=[SceneBeat(beat_index=1, heading="Inspect", action="Check brass snuffer")],
    )
    bad_branch = PlotBranch(
        branch_id="b-bad",
        label="Impossible Crypt Chat",
        pov_character="vera",
        present_characters=["vera", "gideon"],
        location_id="crypt",
        predicted_tension=0.95,
    )

    ranked = planner.rank_branches([bad_branch, clean_branch], chapter=2)
    assert ranked[0].branch_id == "b-clean"
    assert ranked[0].selected is True
    assert len(bad_branch.canon_warnings) >= 2
    assert bad_branch.scores.canon_penalty > 0.0


def test_submodular_context_compiler_masks_forbidden_secrets() -> None:
    proj = _build_fixture()
    planner = LachesisPlanner(proj)
    branch = PlotBranch(
        branch_id="b1",
        label="Tower Watch",
        pov_character="vera",
        present_characters=["vera"],
        location_id="tower",
        hooks_advanced=["hook_garlic_odor"],
    )
    pack = planner.compile_submodular_context(chapter=2, branch=branch, budget_chars=3000)

    assert "crypt_poison" in pack.masked_secret_ids
    assert pack.used_chars <= 3000
    combined_text = " ".join(s.content.lower() for s in pack.spans)
    assert "white arsenic" not in combined_text


def test_atropos_catches_epistemic_leak_deceased_speaker_and_cliches() -> None:
    proj = _build_fixture()
    ledger = MnemosyneLedger(proj)
    verifier = AtroposVerifier(proj, ledger)
    branch = PlotBranch(
        branch_id="b1",
        label="Tower Watch",
        pov_character="vera",
        present_characters=["vera"],
        location_id="tower",
    )
    partition = ledger.partition_for_pov("vera", chapter=2)

    faulty_draft = (
        "Vera climbed the stair. Little did she know that white arsenic tainted the lamp. "
        'Beside the bell, Gideon whispered, "Turn back while you can." '
        "A shiver ran down her spine in the palpable tension as she checked cell signal."
    )
    report = verifier.verify_deterministic(
        chapter_num=2,
        prose=faulty_draft,
        branch=branch,
        partition=partition,
    )
    assert report.passed is False
    categories = {f.category for f in report.findings}
    assert "epistemic_leak" in categories
    assert "status_contradiction" in categories
    assert "spatial_continuity" in categories
    assert "cliche_density" in categories

    clean_draft = (
        "Vera climbed the narrow stone stair, brass snuffer cold against her palm. "
        'She held the cone near the tallow flame. "Still damp from the cistern," she murmured, '
        "noting the faint metallic tang rising off the tarnished rim before locking the shutter."
    )
    clean_report = verifier.verify_deterministic(
        chapter_num=2,
        prose=clean_draft,
        branch=branch,
        partition=partition,
    )
    assert clean_report.passed is True


def test_chinese_style_analyzer_and_cliche_detection() -> None:
    zh_text = (
        "沈砚拈起铜尺，借着青灯端详齿槽边缘的银白霜痕。短促的水滴敲在石渠上，三息一响。"
        "「这枚铜筹分量不对。」他搁下尺子，指腹摩挲着冰冷的内壁。"
    )
    metrics = analyze_prose_style(zh_text, language="zh")
    assert metrics.length_units > 40
    assert metrics.cliche_hits == 0
    assert metrics.dialogue_ratio > 0.0


def test_proposition_1_epistemic_non_interference_prompt_invariance() -> None:
    """Directly verify Proposition 1: mutating g(f) for f in K- leaves weaver prompt bit-identical."""
    from moirai.clotho import ClothoWeaver
    from moirai.providers import ModelRouter, RuntimeConfig

    proj_a = _build_fixture()
    proj_b = _build_fixture()
    proj_b.facts[0].ground_truth = "Completely different counterfactual secret payload XYZ-999."

    router = ModelRouter(RuntimeConfig.from_env(demo=True))
    branch = PlotBranch(
        branch_id="b1",
        label="Tower Watch",
        pov_character="vera",
        present_characters=["vera", "corbin"],
        location_id="tower",
    )

    ledger_a = MnemosyneLedger(proj_a)
    pack_a = LachesisPlanner(proj_a, ledger_a).compile_submodular_context(2, branch, 3000)
    part_a = ledger_a.partition_for_pov("vera", 2, present_characters=["vera", "corbin"])
    prompt_a = ClothoWeaver(proj_a, router).build_draft_prompt(2, "Tower Watch", branch, pack_a, part_a)

    ledger_b = MnemosyneLedger(proj_b)
    pack_b = LachesisPlanner(proj_b, ledger_b).compile_submodular_context(2, branch, 3000)
    part_b = ledger_b.partition_for_pov("vera", 2, present_characters=["vera", "corbin"])
    prompt_b = ClothoWeaver(proj_b, router).build_draft_prompt(2, "Tower Watch", branch, pack_b, part_b)

    assert prompt_a == prompt_b
    assert "white arsenic" not in prompt_a.lower()
    assert "xyz-999" not in prompt_b.lower()
