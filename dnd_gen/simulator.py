"""
Combat simulator.

Re-implements the simulation environment from Shyne & Cooper (2024) at the
"pragmatic core" fidelity level: positioning is abstracted to melee/ranged
range bands rather than a full 2D grid, but the turn structure, the four
personas, multi-encounter "days", and BOTH simulation modes (probabilistic
and expected/deterministic) are implemented.

Combat ends when one side is fully dead, or a turn cap is reached.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .creatures import (
    Action,
    ActionKind,
    Creature,
    CreatureTemplate,
    Persona,
    Reach,
)

TURN_CAP = 50  # safety bound so a stalemate cannot loop forever


@dataclass
class EncounterResult:
    party_end_health: float   # normalized: sum(hp) / sum(max_hp) for survivors+fallen
    party_wiped: bool
    rounds: int
    damage_by_uid: dict[int, float] = field(default_factory=dict)   # dmg dealt to enemies
    healing_by_uid: dict[int, float] = field(default_factory=dict)  # hp restored to allies


def _normalized_party_health(party: list[Creature]) -> float:
    total_max = sum(c.max_hp for c in party)
    if total_max == 0:
        return 0.0
    return sum(c.hp for c in party) / total_max


def _pick_target(actor: Creature, enemies: list[Creature]) -> Creature | None:
    """Lowest-HP living enemy (focus fire)."""
    living = [e for e in enemies if e.alive]
    if not living:
        return None
    return min(living, key=lambda e: e.hp)


def _most_injured_ally(actor: Creature, allies: list[Creature]) -> Creature | None:
    candidates = [a for a in allies if a.alive and a.hp < a.max_hp and a is not actor]
    if not candidates:
        return None
    return max(candidates, key=lambda a: a.max_hp - a.hp)


def _best_attack(actor: Creature, expected: bool, target_ac: int) -> Action | None:
    attacks = [a for a in actor.template.actions if a.kind == ActionKind.ATTACK]
    if not attacks:
        return None
    if expected:
        return max(attacks, key=lambda a: a.expected_damage_vs(target_ac))
    # probabilistic: pick by expected too (largest attack) — matches paper's
    # "largest attack" persona behaviour
    return max(attacks, key=lambda a: a.expected_damage_vs(target_ac))


def _best_heal(actor: Creature) -> Action | None:
    heals = [a for a in actor.template.actions if a.kind == ActionKind.HEAL]
    if not heals:
        return None
    return max(heals, key=lambda a: a.damage.expected)


def _has_adjacent_ally(actor: Creature, allies: list[Creature]) -> bool:
    """In the abstracted model, a Lonely/melee creature is 'adjacent' to an
    ally whenever at least one other ally is alive (they cluster)."""
    return any(a.alive and a is not actor for a in allies)


def _take_turn(
    actor: Creature,
    allies: list[Creature],
    enemies: list[Creature],
    expected: bool,
    rng: random.Random,
    result: EncounterResult,
) -> None:
    """Resolve one creature's action according to its persona."""
    persona = actor.persona

    # --- Healer: heal most injured ally, else act like an attacker ---
    if persona == Persona.HEALER:
        heal = _best_heal(actor)
        target_ally = _most_injured_ally(actor, allies)
        if heal and target_ally:
            amount = heal.damage.expected if expected else heal.damage.roll(rng)
            target_ally.heal(amount)
            result.healing_by_uid[actor.uid] = (
                result.healing_by_uid.get(actor.uid, 0.0) + amount
            )
            return
        # else fall through to attacking

    # --- Choose a target enemy ---
    target = _pick_target(actor, enemies)
    if target is None:
        return

    attack = _best_attack(actor, expected, target.ac)
    if attack is None:
        return

    # --- Lonely sneak bonus: applies when adjacent to an ally ---
    bonus_dmg = 0.0
    if (
        actor.template.sneak_bonus is not None
        and _has_adjacent_ally(actor, allies)
    ):
        bonus_dmg = (
            actor.template.sneak_bonus.expected
            if expected
            else actor.template.sneak_bonus.roll(rng)
        )

    # --- Resolve the attack ---
    if expected:
        dmg = attack.expected_damage_vs(target.ac)
        # sneak bonus is conditional damage; scale by the same hit chance
        if bonus_dmg:
            needed = target.ac - attack.to_hit
            faces = max(1, min(19, 20 - (needed - 1)))
            dmg += (faces / 20.0) * bonus_dmg
    else:
        # roll to hit
        roll = rng.randint(1, 20)
        if roll == 20 or (roll != 1 and roll + attack.to_hit >= target.ac):
            dmg = attack.damage.roll(rng) + bonus_dmg
        else:
            dmg = 0.0

    if dmg > 0:
        target.take_damage(dmg)
        result.damage_by_uid[actor.uid] = (
            result.damage_by_uid.get(actor.uid, 0.0) + dmg
        )


def simulate_encounter(
    party_templates: list[CreatureTemplate],
    monster_templates: list[CreatureTemplate],
    expected: bool,
    rng: random.Random,
    party_state: list[Creature] | None = None,
) -> tuple[EncounterResult, list[Creature]]:
    """
    Simulate a single encounter.

    If `party_state` is provided, those Creature objects (with carried-over HP)
    are used instead of fresh instances — this supports multi-encounter days
    where health is NOT restored between fights.

    Returns (result, surviving_party_state).
    """
    if party_state is None:
        party = [t.instantiate("party", i) for i, t in enumerate(party_templates)]
    else:
        party = party_state

    monsters = [
        t.instantiate("monsters", 1000 + i) for i, t in enumerate(monster_templates)
    ]

    # Initiative
    for c in party + monsters:
        base = c.template.initiative_bonus
        c.initiative = base if expected else base + rng.randint(1, 20)
    order = sorted(party + monsters, key=lambda c: c.initiative, reverse=True)

    result = EncounterResult(party_end_health=0.0, party_wiped=False, rounds=0)

    rounds = 0
    while rounds < TURN_CAP:
        party_alive = any(c.alive for c in party)
        monsters_alive = any(c.alive for c in monsters)
        if not party_alive or not monsters_alive:
            break
        for actor in order:
            if not actor.alive:
                continue
            if actor.side == "party":
                _take_turn(actor, party, monsters, expected, rng, result)
            else:
                _take_turn(actor, monsters, party, expected, rng, result)
            if not any(c.alive for c in party) or not any(c.alive for c in monsters):
                break
        rounds += 1

    result.rounds = rounds
    result.party_end_health = _normalized_party_health(party)
    result.party_wiped = not any(c.alive for c in party)
    return result, party


def simulate_day(
    party_templates: list[CreatureTemplate],
    day: list[list[CreatureTemplate]],
    expected: bool,
    rng: random.Random,
) -> list[EncounterResult]:
    """
    Simulate a full combat 'day': a sequence of encounters where party HP
    carries over (no rest between fights), as in the paper.

    Returns one EncounterResult per encounter.
    """
    party = [t.instantiate("party", i) for i, t in enumerate(party_templates)]
    results: list[EncounterResult] = []
    for encounter in day:
        res, party = simulate_encounter(
            party_templates, encounter, expected, rng, party_state=party
        )
        results.append(res)
        if res.party_wiped:
            # remaining encounters are auto-losses; record health 0
            for _ in range(len(day) - len(results)):
                results.append(
                    EncounterResult(party_end_health=0.0, party_wiped=True, rounds=0)
                )
            break
    return results
