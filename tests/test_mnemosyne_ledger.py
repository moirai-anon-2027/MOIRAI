"""Unit tests for Mnemosyne event replay, epistemic belief matrix, Chekhov urgency, and Merkle chain."""

from __future__ import annotations

from moirai.ir import (
    ArtifactSpec,
    ChapterRecord,
    CharacterSpec,
    EpistemicFact,
    EpistemicTransition,
    ForeshadowHook,
    LocationSpec,
    NovelProject,
    WorldEvent,
)
from moirai.mnemosyne import GENESIS_MERKLE_HASH, MnemosyneLedger


def _make_sample_project() -> NovelProject:
    return NovelProject(
        id="test-chronicle",
        title="Test Chronicle",
        language="en",
        planned_chapters=4,
        characters=[
            CharacterSpec(
                id="alice",
                name="Alice",
                role="protagonist",
                initial_location="archive",
                initial_status="active",
                initial_inventory=["brass_loupe"],
            ),
            CharacterSpec(
                id="boris",
                name="Boris",
                role="antagonist",
                initial_location="vault",
                initial_status="active",
                initial_inventory=["cipher_key"],
            ),
        ],
        locations=[
            LocationSpec(id="archive", name="Archive", connected_to=["vault"]),
            LocationSpec(id="vault", name="Vault", connected_to=["archive"]),
        ],
        artifacts=[
            ArtifactSpec(id="cipher_key", name="Cipher Key", holder_id="boris", location_id="vault")
        ],
        facts=[
            EpistemicFact(
                fact_id="vault_breach",
                title="Boris swapped the ledger plate",
                ground_truth="Boris forged Plate 7 at midnight.",
                introduced_chapter=0,
                secrecy_level=0.9,
                forbidden_keywords=["plate 7 forgery", "midnight forge"],
            )
        ],
        hooks=[
            ForeshadowHook(
                hook_id="hook_ink",
                title="Iron-gall stain on Boris's sleeve",
                planted_chapter=1,
                min_payoff_chapter=2,
                max_payoff_chapter=3,
                salience=0.9,
                status="open",
                plant_evidence="Fresh iron-gall smudge.",
            )
        ],
        events=[
            WorldEvent(
                event_id="ev1",
                chapter=1,
                scene=1,
                kind="location_move",
                subject_id="alice",
                predicate="move",
                old_value="archive",
                new_value="vault",
                location_id="vault",
            ),
            WorldEvent(
                event_id="ev2",
                chapter=2,
                scene=1,
                kind="item_transfer",
                subject_id="alice",
                predicate="cipher_key",
                old_value="boris",
                new_value="alice",
                location_id="vault",
            ),
        ],
        epistemic_transitions=[
            EpistemicTransition(
                transition_id="tr0",
                chapter=0,
                character_id="boris",
                fact_id="vault_breach",
                belief="witnessed",
            ),
            EpistemicTransition(
                transition_id="tr1",
                chapter=0,
                character_id="alice",
                fact_id="vault_breach",
                belief="misbelieved",
                believed_value="Alice blames an external courier.",
            ),
            EpistemicTransition(
                transition_id="tr2",
                chapter=3,
                character_id="alice",
                fact_id="vault_breach",
                belief="witnessed",
            ),
        ],
    )


def test_world_event_time_travel_replay() -> None:
    proj = _make_sample_project()
    ledger = MnemosyneLedger(proj)

    st0 = ledger.project_world_state(0)
    assert st0["characters"]["alice"]["location"] == "archive"
    assert "cipher_key" in st0["characters"]["boris"]["inventory"]

    st1 = ledger.project_world_state(1)
    assert st1["characters"]["alice"]["location"] == "vault"
    assert "cipher_key" not in st1["characters"]["alice"]["inventory"]

    st2 = ledger.project_world_state(2)
    assert "cipher_key" in st2["characters"]["alice"]["inventory"]
    assert "cipher_key" not in st2["characters"]["boris"]["inventory"]
    assert st2["artifact_holders"]["cipher_key"] == "alice"


def test_epistemic_partition_and_dramatic_irony() -> None:
    proj = _make_sample_project()
    ledger = MnemosyneLedger(proj)

    # At Chapter 1, Alice still holds false belief while Boris knows ground truth
    irony_ch1 = ledger.detect_dramatic_irony(1)
    assert len(irony_ch1) == 1
    assert irony_ch1[0].knower_id == "boris"
    assert irony_ch1[0].unaware_id == "alice"
    assert irony_ch1[0].unaware_state == "misbelieved"

    part_ch2 = ledger.partition_for_pov("alice", chapter=2, present_characters=["boris"])
    assert len(part_ch2.misbelieved_facts) == 1
    assert any(f.fact_id == "vault_breach" for f in part_ch2.forbidden_secrets)

    # By Chapter 4 (after tr2 at Ch.3), Alice witnessed truth so secret is authorized in K+
    part_ch4 = ledger.partition_for_pov("alice", chapter=4, present_characters=["boris"])
    assert any(f.fact_id == "vault_breach" for f in part_ch4.authorized_facts)
    assert not any(f.fact_id == "vault_breach" for f in part_ch4.forbidden_secrets)


def test_chekhov_hook_urgency_monotonicity() -> None:
    proj = _make_sample_project()
    ledger = MnemosyneLedger(proj)
    hook = proj.hooks[0]

    u1 = ledger.hook_urgency(hook, 1)
    u2 = ledger.hook_urgency(hook, 2)
    u3 = ledger.hook_urgency(hook, 3)
    assert 0.0 < u1 < u2 <= u3 <= 1.0

    hook.status = "paid_off"
    assert ledger.hook_urgency(hook, 3) == 0.0


def test_merkle_chain_integrity_and_tamper_detection() -> None:
    proj = _make_sample_project()
    h1 = MnemosyneLedger.compute_chapter_merkle_hash(
        prev_hash=GENESIS_MERKLE_HASH,
        chapter_num=1,
        final_prose="Chapter one canonical text.",
        events=[proj.events[0]],
        epistemic=[],
        hooks_updated=[],
    )
    h2 = MnemosyneLedger.compute_chapter_merkle_hash(
        prev_hash=h1,
        chapter_num=2,
        final_prose="Chapter two canonical text.",
        events=[proj.events[1]],
        epistemic=[],
        hooks_updated=["hook_ink"],
    )
    proj.chapters = [
        ChapterRecord(
            chapter_num=1,
            title="One",
            pov_character="alice",
            final_prose="Chapter one canonical text.",
            events_committed=[proj.events[0]],
            prev_merkle_hash=GENESIS_MERKLE_HASH,
            merkle_hash=h1,
        ),
        ChapterRecord(
            chapter_num=2,
            title="Two",
            pov_character="alice",
            final_prose="Chapter two canonical text.",
            events_committed=[proj.events[1]],
            hooks_updated=["hook_ink"],
            prev_merkle_hash=h1,
            merkle_hash=h2,
        ),
    ]
    ledger = MnemosyneLedger(proj)
    ok, errs = ledger.verify_merkle_chain()
    assert ok is True
    assert errs == []

    # Mutate prose without recomputing Merkle hash -> tamper must be caught
    proj.chapters[0].final_prose = "Silently altered prose."
    ok_after, errs_after = ledger.verify_merkle_chain()
    assert ok_after is False
    assert len(errs_after) >= 1
