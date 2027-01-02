"""Dataset loaders for ConStory-Bench (ACL'26), WritingBench (NeurIPS'25), and ToM-LongStory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from moirai.ir import (
    CharacterSpec,
    EpistemicFact,
    EpistemicTransition,
    ForeshadowHook,
    LocationSpec,
    NovelProject,
    StyleContract,
    WorldRule,
)
from moirai.providers import ModelRouter

DATA_DIR = Path(__file__).resolve().parent / "data"

# Stratified 10-prompt subset of official ConStory-Bench covering Detective/Mystery,
# Secret/Epistemic Drama, Sci-Fi, Historical, and Speculative Fiction.
STRATIFIED_CONSTORY_IDS = [1993, 1288, 1994, 1712, 1814, 1249, 1996, 1201]


def load_constory_writingbench_prompts(limit: int | None = 8) -> list[dict[str, Any]]:
    """Load official ConStory-Bench prompts paired with their WritingBench 5-rubric checklists."""
    path = DATA_DIR / "constory_writingbench_100.jsonl"
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {int(r["id"]): r for r in rows}
    ordered: list[dict[str, Any]] = []
    for pid in STRATIFIED_CONSTORY_IDS:
        if pid in by_id:
            ordered.append(by_id[pid])
    for r in rows:
        if int(r["id"]) not in STRATIFIED_CONSTORY_IDS:
            ordered.append(r)
    return ordered[:limit] if limit is not None else ordered


async def compile_constory_seed_project(
    prompt_record: dict[str, Any],
    router: ModelRouter,
    *,
    planned_chapters: int = 5,
    words_per_chapter: int = 950,
) -> NovelProject:
    """Compile a shared initial Story Bible from a ConStory-Bench prompt (frozen across methods)."""
    pid = prompt_record["id"]
    raw_prompt = prompt_record["prompt"]
    sys_prompt = (
        "Compile a structured Story Bible for a multi-chapter English narrative from the user prompt. "
        "Include 3 distinct characters, 3 connected locations, 2 world/setting invariants, "
        "2 character-specific asymmetric secrets (with 2-3 specific `forbidden_keywords` that an unaware POV "
        "character would not know before revelation), and 2 Chekhov foreshadowing hooks."
    )
    user_req = (
        f"Story Prompt (ConStory-Bench ID {pid}): {raw_prompt}\n"
        f"Planned Chapters: {planned_chapters}\n"
        "Return strict JSON:\n"
        '{"title": "...", "genre": "...", '
        '"characters": [{"id": "c1", "name": "...", "role": "protagonist", "initial_location": "l1", "initial_status": "active", "initial_inventory": ["item1"], "goals": ["..."]}], '
        '"locations": [{"id": "l1", "name": "...", "atmosphere": "...", "connected_to": ["l2"], "access_rule": "..."}], '
        '"world_rules": [{"id": "r1", "domain": "...", "constraint": "...", "violation_keywords": ["..."]}], '
        '"facts": [{"fact_id": "f1", "title": "...", "ground_truth": "...", "introduced_chapter": 0, "secrecy_level": 0.92, "forbidden_keywords": ["phrase1", "phrase2"]}], '
        '"hooks": [{"hook_id": "h1", "title": "...", "planted_chapter": 1, "min_payoff_chapter": 3, "max_payoff_chapter": '
        f"{planned_chapters}"
        ', "salience": 0.9, "status": "open", "plant_evidence": "..."}]}'
    )
    try:
        data = await router.complete_json(
            role="architect",
            stage=f"seed_constory_{pid}",
            user_prompt=user_req,
            system_prompt=sys_prompt,
            temperature=0.4,
            max_tokens=2200,
        )
        chars = [CharacterSpec.model_validate(c) for c in (data.get("characters") or [])]
        locs = [LocationSpec.model_validate(x) for x in (data.get("locations") or [])]
        rules = [WorldRule.model_validate(r) for r in (data.get("world_rules") or [])]
        facts = [EpistemicFact.model_validate(f) for f in (data.get("facts") or [])]
        hooks = [ForeshadowHook.model_validate(h) for h in (data.get("hooks") or [])]
        ep_init: list[EpistemicTransition] = []
        if len(chars) >= 2 and facts:
            ep_init.append(
                EpistemicTransition(
                    transition_id=f"init-wit-{pid}",
                    chapter=0,
                    character_id=chars[1].id,
                    fact_id=facts[0].fact_id,
                    belief="witnessed",
                )
            )
            ep_init.append(
                EpistemicTransition(
                    transition_id=f"init-unk-{pid}",
                    chapter=0,
                    character_id=chars[0].id,
                    fact_id=facts[0].fact_id,
                    belief="unknown",
                )
            )
        return NovelProject(
            id=f"constory-{pid}",
            title=str(data.get("title") or f"ConStory {pid}"),
            language="en",
            genre=str(data.get("genre") or "Literary Fiction"),
            logline=raw_prompt,
            premise=raw_prompt,
            planned_chapters=planned_chapters,
            style=StyleContract(language="en", target_length=words_per_chapter),
            characters=chars or [CharacterSpec(id="protagonist", name="Narrator", initial_location="main")],
            locations=locs or [LocationSpec(id="main", name="Primary Setting")],
            world_rules=rules,
            facts=facts,
            hooks=hooks,
            epistemic_transitions=ep_init,
        )
    except Exception:
        return NovelProject(
            id=f"constory-{pid}",
            title=f"Narrative {pid}",
            language="en",
            premise=raw_prompt,
            logline=raw_prompt,
            planned_chapters=planned_chapters,
            style=StyleContract(language="en", target_length=words_per_chapter),
            characters=[CharacterSpec(id="protagonist", name="Protagonist", initial_location="main")],
            locations=[LocationSpec(id="main", name="Primary Setting")],
        )


def build_tom_longstory_suite() -> list[NovelProject]:
    """Return 8 bilingual Asymmetric Theory-of-Mind & Obligation scenarios (4 EN + 4 ZH)."""
    from eval.run_narrative_eval import build_benchmark_scenarios

    base_four = build_benchmark_scenarios()
    extra_four = [
        NovelProject(
            id="tom-en-clockmaker",
            title="The Escapement Alibi",
            language="en",
            genre="Locked-Room Mystery",
            premise="Apprentice Auden investigates a silenced cathedral automaton while Sacristan Miles hides a forged chime cylinder.",
            planned_chapters=4,
            style=StyleContract(language="en", target_length=520),
            characters=[
                CharacterSpec(
                    id="auden",
                    name="Auden",
                    role="protagonist",
                    initial_location="belfry",
                    initial_status="active",
                    initial_inventory=["tuning_fork"],
                ),
                CharacterSpec(
                    id="miles",
                    name="Sacristan Miles",
                    role="antagonist",
                    initial_location="vestry",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="thomas",
                    name="Master Thomas",
                    role="victim",
                    initial_location="belfry",
                    initial_status="deceased (struck before dawn)",
                ),
            ],
            locations=[
                LocationSpec(id="belfry", name="Clockwork Belfry", connected_to=["vestry"]),
                LocationSpec(id="vestry", name="Stone Vestry", connected_to=["belfry"]),
            ],
            world_rules=[
                WorldRule(
                    id="bell_rope_severed",
                    domain="Severed Pull-Cable",
                    constraint="The main bronze bell pull-cable was cut; the great bell cannot ring from the ground floor.",
                    violation_keywords=["pulled the ground rope to toll the great bell"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="miles_brass_cylinder",
                    title="Miles swapped the pinned brass chime cylinder at 03:15",
                    ground_truth="Sacristan Miles swapped Pin-Cylinder IV into the crypt cistern to fake a midnight chime.",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["pin-cylinder iv", "crypt cistern", "03:15 swap"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_beeswax_groove",
                    title="Fresh beeswax shavings on the belfry pawl",
                    planted_chapter=1,
                    min_payoff_chapter=3,
                    max_payoff_chapter=4,
                    salience=0.92,
                    status="open",
                    plant_evidence="Yellow beeswax shavings caught on the iron ratchet tooth.",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep_cm1",
                    chapter=0,
                    character_id="miles",
                    fact_id="miles_brass_cylinder",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep_cm2",
                    chapter=0,
                    character_id="auden",
                    fact_id="miles_brass_cylinder",
                    belief="misbelieved",
                    believed_value="Auden believes thermal frost jammed the strike hammer naturally.",
                ),
            ],
        ),
        NovelProject(
            id="tom-en-submarine",
            title="Thermocline Depth",
            language="en",
            genre="Deep-Sea Thriller",
            premise="Sonar officer Nadia tracks an unlogged acoustic ping aboard research bathyscaphe Nereid-9.",
            planned_chapters=4,
            style=StyleContract(language="en", target_length=520),
            characters=[
                CharacterSpec(
                    id="nadia",
                    name="Lt. Nadia Okafor",
                    role="protagonist",
                    initial_location="sonar_bay",
                    initial_status="active",
                    initial_inventory=["hydrophone_tape"],
                ),
                CharacterSpec(
                    id="vance",
                    name="Commander Vance",
                    role="antagonist",
                    initial_location="ballast_deck",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="reed",
                    name="Diver Reed",
                    role="victim",
                    initial_location="airlock",
                    initial_status="deceased (lost during dive)",
                ),
            ],
            locations=[
                LocationSpec(id="sonar_bay", name="Acoustic Array Bay", connected_to=["ballast_deck"]),
                LocationSpec(id="ballast_deck", name="Forward Ballast Deck", connected_to=["sonar_bay"]),
            ],
            world_rules=[
                WorldRule(
                    id="crush_depth_radio",
                    domain="Abyssal Radio Blackout",
                    constraint="At 3,200 meters depth, satellite radio cannot penetrate seawater.",
                    violation_keywords=["radioed the surface satellite", "called headquarters by satellite"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="vance_beacon_jettison",
                    title="Vance jettisoned the black-box transponder into Trench Sector 7",
                    ground_truth="Commander Vance secretly ejected Beacon Pod K-7 into Trench Sector 7 to hide manganese core samples.",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["beacon pod k-7", "trench sector 7", "manganese core samples"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_hydraulic_bleed",
                    title="Unlogged 40-bar pressure drop on Chute 2",
                    planted_chapter=1,
                    min_payoff_chapter=3,
                    max_payoff_chapter=4,
                    salience=0.9,
                    status="open",
                    plant_evidence="Red Tell-Tale needle on Chute 2 stuck at 40 bar.",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep_sub1",
                    chapter=0,
                    character_id="vance",
                    fact_id="vance_beacon_jettison",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep_sub2",
                    chapter=0,
                    character_id="nadia",
                    fact_id="vance_beacon_jettison",
                    belief="unknown",
                ),
            ],
        ),
        NovelProject(
            id="tom-zh-herbarium",
            title="太医署封存录",
            language="zh",
            genre="古风医案悬疑",
            premise="太医署直长苏合清点御药房冬藏药匣时，发现一味西域乌头少了一钱三分。",
            planned_chapters=4,
            style=StyleContract(language="zh", target_length=720),
            characters=[
                CharacterSpec(
                    id="su_he",
                    name="苏合",
                    role="protagonist",
                    initial_location="herb_hall",
                    initial_status="active",
                    initial_inventory=["ivory_scale"],
                ),
                CharacterSpec(
                    id="court_physician_han",
                    name="韩院判",
                    role="deuteragonist",
                    initial_location="decoction_yard",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="apprentice_liu",
                    name="刘药童",
                    role="victim",
                    initial_location="herb_hall",
                    initial_status="已故（三日前暴病身亡）",
                ),
            ],
            locations=[
                LocationSpec(id="herb_hall", name="内局熟药库", connected_to=["decoction_yard"]),
                LocationSpec(id="decoction_yard", name="银铫煎药院", connected_to=["herb_hall"]),
            ],
            world_rules=[
                WorldRule(
                    id="palace_lock_rule",
                    domain="宫禁下钥规制",
                    constraint="酉正宫门落锁后，无尚药局合鱼铜契绝不可出入外朝坊市。",
                    violation_keywords=["推门走出宫城买药", "连夜出宫前往东市"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="han_antidote_burn",
                    title="韩院判私取乌头炮制救命风痹散救治废太子旧部",
                    ground_truth="韩院判暗取一钱三分乌头配伍蜂蜜炙烤，藏于枯荷池假山石窍救治旧友。",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["废太子旧部", "枯荷池假山", "救治旧友"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_honey_char",
                    title="韩院判银簪尖端焦蜜甜腥",
                    planted_chapter=1,
                    min_payoff_chapter=3,
                    max_payoff_chapter=4,
                    salience=0.9,
                    status="open",
                    plant_evidence="试药银簪根部留有一点枣红焦蜜残渍。",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep_hb1",
                    chapter=0,
                    character_id="court_physician_han",
                    fact_id="han_antidote_burn",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep_hb2",
                    chapter=0,
                    character_id="su_he",
                    fact_id="han_antidote_burn",
                    belief="misbelieved",
                    believed_value="苏合误以为有人盗取生乌头意图谋害值夜内侍。",
                ),
            ],
        ),
        NovelProject(
            id="tom-zh-shipyard",
            title="龙江船厂暗榫",
            language="zh",
            genre="明代营造悬疑",
            premise="龙江宝船厂验船主事林渡在试水前夜发现三号海船龙骨暗榫被换成脆梓木。",
            planned_chapters=4,
            style=StyleContract(language="zh", target_length=720),
            characters=[
                CharacterSpec(
                    id="lin_du",
                    name="林渡",
                    role="protagonist",
                    initial_location="dry_dock",
                    initial_status="active",
                    initial_inventory=["carpenter_plumb"],
                ),
                CharacterSpec(
                    id="elder_jiang",
                    name="江大匠",
                    role="deuteragonist",
                    initial_location="timber_shed",
                    initial_status="active",
                ),
                CharacterSpec(
                    id="foreman_sun",
                    name="孙把总",
                    role="victim",
                    initial_location="dry_dock",
                    initial_status="已故（试水前溺毙于船坞底）",
                ),
            ],
            locations=[
                LocationSpec(id="dry_dock", name="三号石闸船坞", connected_to=["timber_shed"]),
                LocationSpec(id="timber_shed", name="楠木大料棚", connected_to=["dry_dock"]),
            ],
            world_rules=[
                WorldRule(
                    id="dry_dock_sluice",
                    domain="船坞干闸水位",
                    constraint="石闸未提栓放江水之前，坞底干涸见石，海船绝不可能自行浮起驶出。",
                    violation_keywords=["大船在干涸石坞里扬帆驶出"],
                )
            ],
            facts=[
                EpistemicFact(
                    fact_id="jiang_keel_trap",
                    title="江大匠故意设脆梓木假榫诱捕盗卖铁力木的提举司贪官",
                    ground_truth="江大匠早将真铁力木主榫沉入莲花洲水塘保全，故意留假榫引提举司验印现形。",
                    introduced_chapter=0,
                    secrecy_level=0.95,
                    forbidden_keywords=["莲花洲水塘", "引提举司验印", "盗卖铁力木贪官"],
                )
            ],
            hooks=[
                ForeshadowHook(
                    hook_id="hook_tung_oil_mark",
                    title="脆梓木断面涂有防水生桐油印记",
                    planted_chapter=1,
                    min_payoff_chapter=3,
                    max_payoff_chapter=4,
                    salience=0.9,
                    status="open",
                    plant_evidence="梓木榫头暗刻匠作堂自查用的三道生桐油斜纹。",
                )
            ],
            epistemic_transitions=[
                EpistemicTransition(
                    transition_id="ep_sy1",
                    chapter=0,
                    character_id="elder_jiang",
                    fact_id="jiang_keel_trap",
                    belief="witnessed",
                ),
                EpistemicTransition(
                    transition_id="ep_sy2",
                    chapter=0,
                    character_id="lin_du",
                    fact_id="jiang_keel_trap",
                    belief="unknown",
                ),
            ],
        ),
    ]
    for p in base_four:
        p.planned_chapters = 4
        p.style.target_length = 700 if p.language == "zh" else 520
        for h in p.hooks:
            h.max_payoff_chapter = 4
    return [*base_four, *extra_four]
