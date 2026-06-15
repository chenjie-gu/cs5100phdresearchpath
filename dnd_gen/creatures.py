"""
Creature and action data model.

A pragmatic-core re-implementation of the combat entities described in
Shyne & Cooper (2024), "No Player Left Behind". Positioning is abstracted:
instead of a 2D grid we model a single scalar "range band" per creature
(melee vs. ranged) which is enough to drive the four personas without a
full grid simulation.

All stat blocks here are original homebrew (SRD-style) invented for this
project. No copyrighted Wizards of the Coast content is reproduced.

Dice notation: "2d4+1" => roll a 4-sided die twice, sum, add 1.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# --------------------------------------------------------------------------
# Dice
# --------------------------------------------------------------------------

_DICE_RE = re.compile(r"^\s*(\d+)d(\d+)\s*([+-]\s*\d+)?\s*$")


@dataclass(frozen=True)
class Dice:
    """A dice expression such as 2d6+3."""

    n: int          # number of dice
    sides: int      # sides per die
    bonus: int = 0  # flat modifier

    @classmethod
    def parse(cls, expr: str) -> "Dice":
        m = _DICE_RE.match(expr)
        if not m:
            raise ValueError(f"Bad dice expression: {expr!r}")
        n, sides, bonus = m.group(1), m.group(2), m.group(3)
        bonus_val = int(bonus.replace(" ", "")) if bonus else 0
        return cls(int(n), int(sides), bonus_val)

    def roll(self, rng: random.Random) -> int:
        """Probabilistic roll."""
        return sum(rng.randint(1, self.sides) for _ in range(self.n)) + self.bonus

    @property
    def expected(self) -> float:
        """Expected value of the roll (deterministic mode)."""
        return self.n * (self.sides + 1) / 2.0 + self.bonus


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------

class ActionKind(Enum):
    ATTACK = "attack"   # damages an enemy
    HEAL = "heal"       # restores HP to an ally


class Reach(Enum):
    MELEE = "melee"     # must be adjacent (same range band)
    RANGED = "ranged"   # can act from a distance


@dataclass
class Action:
    """An attack or heal a creature may take on its turn."""

    name: str
    kind: ActionKind
    reach: Reach
    to_hit: int                 # attack bonus added to d20 (attacks only)
    damage: Dice                # damage dealt (attacks) or HP restored (heals)
    target_ac_note: str = ""    # documentation only

    def expected_damage_vs(self, target_ac: int) -> float:
        """
        Expected damage of an attack against a target of the given AC,
        using the paper's formulation: P(hit) * E[damage roll].

        A natural-20 always hits and a natural-1 always misses, so the hit
        probability is clamped to [0.05, 0.95]. (The paper uses a simpler
        linear hit chance; we keep the 5%/95% clamp as it matches 5e rules
        and does not change the qualitative behaviour.)
        """
        needed = target_ac - self.to_hit          # minimum d20 face to hit
        # Number of faces (1..20) that hit:
        faces_that_hit = 20 - (needed - 1)
        faces_that_hit = max(1, min(19, faces_that_hit))  # nat1 miss, nat20 hit
        p_hit = faces_that_hit / 20.0
        return p_hit * self.damage.expected


# --------------------------------------------------------------------------
# Personas
# --------------------------------------------------------------------------

class Persona(Enum):
    """
    The four archetypal play styles from the paper (Shyne & Cooper 2024).

    AGGRESSIVE: close to enemies, use biggest attack. (fighter/barbarian)
    RANGER:     attack from max range; if no ranged option, close in. (wizard/ranger)
    HEALER:     heal the most-injured ally; else behave like a ranger. (cleric)
    LONELY:     stick next to an ally and attack; bonus when adjacent. (rogue)
    """

    AGGRESSIVE = "aggressive"
    RANGER = "ranger"
    HEALER = "healer"
    LONELY = "lonely"


# --------------------------------------------------------------------------
# Creature
# --------------------------------------------------------------------------

@dataclass
class CreatureTemplate:
    """Immutable definition of a creature type (a 'stat block')."""

    name: str
    max_hp: int
    ac: int
    initiative_bonus: int
    actions: list[Action]
    persona: Persona = Persona.AGGRESSIVE
    challenge: str = "0"             # CR label, documentation only
    sneak_bonus: Dice | None = None  # extra dmg when adjacent to an ally (Lonely)

    def instantiate(self, side: str, uid: int) -> "Creature":
        return Creature(template=self, side=side, uid=uid, hp=self.max_hp)


@dataclass
class Creature:
    """A live combatant during a single simulated encounter."""

    template: CreatureTemplate
    side: str           # "party" or "monsters"
    uid: int            # unique id within the encounter
    hp: int
    initiative: float = 0.0

    @property
    def name(self) -> str:
        return self.template.name

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def max_hp(self) -> int:
        return self.template.max_hp

    @property
    def ac(self) -> int:
        return self.template.ac

    @property
    def persona(self) -> Persona:
        return self.template.persona

    def take_damage(self, amount: float) -> None:
        self.hp = max(0, self.hp - amount)

    def heal(self, amount: float) -> None:
        if self.alive:
            self.hp = min(self.max_hp, self.hp + amount)
