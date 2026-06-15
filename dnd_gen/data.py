"""
Homebrew stat blocks (original content).

A four-member party (one creature per persona) plus a small bestiary of
low-challenge monsters. All names, numbers, and flavour are invented for
this project; none are reproduced from any published rulebook.

Stats are tuned to roughly level-1 power so that early encounters are
swingy (matching the paper's motivation for the expected-value method).
"""

from __future__ import annotations

from .creatures import (
    Action,
    ActionKind,
    CreatureTemplate,
    Dice,
    Persona,
    Reach,
)


def _atk(name, to_hit, dmg, reach=Reach.MELEE):
    return Action(name, ActionKind.ATTACK, reach, to_hit, Dice.parse(dmg))


def _heal(name, amount):
    return Action(name, ActionKind.HEAL, Reach.MELEE, 0, Dice.parse(amount))


# --------------------------------------------------------------------------
# Party (4 PCs, one per persona)
# --------------------------------------------------------------------------

PARTY: list[CreatureTemplate] = [
    CreatureTemplate(
        name="Bru the Vanguard",        # AGGRESSIVE (fighter-like)
        max_hp=13, ac=16, initiative_bonus=1,
        actions=[_atk("Greataxe", 5, "1d12+3")],
        persona=Persona.AGGRESSIVE, challenge="PC",
    ),
    CreatureTemplate(
        name="Sael the Far-Caster",     # RANGER (wizard-like)
        max_hp=8, ac=12, initiative_bonus=3,
        actions=[_atk("Arc Bolt", 4, "2d6", reach=Reach.RANGED)],
        persona=Persona.RANGER, challenge="PC",
    ),
    CreatureTemplate(
        name="Mira the Lightbearer",    # HEALER (cleric-like)
        max_hp=11, ac=15, initiative_bonus=1,
        actions=[
            _atk("Mace", 3, "1d6+1"),
            _heal("Mending Word", "1d8+3"),
        ],
        persona=Persona.HEALER, challenge="PC",
    ),
    CreatureTemplate(
        name="Kip the Shadow",          # LONELY (rogue-like, sneak attack)
        max_hp=9, ac=14, initiative_bonus=4,
        actions=[_atk("Shortsword", 5, "1d6+3")],
        persona=Persona.LONELY, challenge="PC",
        sneak_bonus=Dice.parse("2d6"),
    ),
]


# --------------------------------------------------------------------------
# Bestiary (low-challenge homebrew monsters)
# --------------------------------------------------------------------------

BESTIARY: list[CreatureTemplate] = [
    CreatureTemplate(
        "Cave Rat", max_hp=4, ac=11, initiative_bonus=2,
        actions=[_atk("Bite", 3, "1d4")], challenge="1/8",
    ),
    CreatureTemplate(
        "Bog Lurker", max_hp=7, ac=12, initiative_bonus=0,
        actions=[_atk("Tendril", 3, "1d6")], challenge="1/4",
    ),
    CreatureTemplate(
        "Scrap Goblin", max_hp=6, ac=13, initiative_bonus=2,
        actions=[_atk("Rusty Blade", 4, "1d6+1")], challenge="1/4",
    ),
    CreatureTemplate(
        "Thornback Boar", max_hp=11, ac=11, initiative_bonus=0,
        actions=[_atk("Gore", 3, "1d8+1")], challenge="1/4",
    ),
    CreatureTemplate(
        "Ash Hound", max_hp=9, ac=12, initiative_bonus=2,
        actions=[_atk("Searing Bite", 4, "1d8")], challenge="1/2",
    ),
    CreatureTemplate(
        "Marsh Archer", max_hp=8, ac=13, initiative_bonus=1,
        actions=[_atk("Bow", 4, "1d8+1", reach=Reach.RANGED)], challenge="1/2",
    ),
    CreatureTemplate(
        "Stone Brute", max_hp=18, ac=13, initiative_bonus=-1,
        actions=[_atk("Slam", 4, "2d6+2")], challenge="1",
    ),
    CreatureTemplate(
        "Venom Adder", max_hp=5, ac=12, initiative_bonus=3,
        actions=[_atk("Venom Fang", 5, "1d4+2")], challenge="1/4",
    ),
]

BESTIARY_BY_NAME = {c.name: c for c in BESTIARY}
