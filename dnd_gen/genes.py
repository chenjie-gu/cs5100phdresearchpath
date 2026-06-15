"""
EXTENSION MODULE (not in the original paper).

Shyne & Cooper (2024) keep the party FIXED and only evolve the encounters;
their mutation operator randomly adds/removes a monster from one encounter.

This module implements a different, user-requested design:

  * An individual is encoded as a fixed-length VECTOR:
        [ m1, m2, ..., m_E , p1[stats], p2[stats], ..., pP[stats] ]
    where each m_i is one encounter (a group of monsters for one day-slot)
    and each p_j[stats] is a player character's stat block.

  * The variation operator (named `mutate` per the user's request) takes TWO
    individuals, compares them position-by-position, keeps positions that are
    identical, and at positions that DIFFER randomly inherits one parent's
    value.

HONEST NAMING NOTE (read before the viva):
  By the standard GA definitions this two-parent "keep-shared / pick-differing"
  operator is UNIFORM CROSSOVER, not mutation — mutation acts on a single
  individual. It is named `mutate` here only because the presentation described
  it that way. A separate `perturb` operator provides true (single-parent)
  mutation, which is required so that genuinely new stat values can enter the
  population (crossover alone can only shuffle existing genes).

DEVIATION NOTE:
  Making player stats evolvable changes the problem from the paper's
  "given a fixed party, design encounters" to "co-design encounters AND the
  party". The balance fitness assumes a fixed party in its leave-one-out step,
  so results are not directly comparable to the paper.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .creatures import CreatureTemplate, Dice


# --------------------------------------------------------------------------
# Player-stat perturbation (true single-parent mutation)
# --------------------------------------------------------------------------

# bounds so evolved player stats stay sane
_HP_RANGE = (4, 24)
_AC_RANGE = (10, 18)
_INIT_RANGE = (-1, 5)


def perturb_player(pc: CreatureTemplate, rng: random.Random) -> CreatureTemplate:
    """Return a copy of a player stat block with one numeric stat nudged.

    This is genuine (single-parent) mutation: it can introduce stat values
    that are not present in either parent, which the two-parent operator
    cannot do on its own.
    """
    choice = rng.choice(("hp", "ac", "init"))
    if choice == "hp":
        new = max(_HP_RANGE[0], min(_HP_RANGE[1], pc.max_hp + rng.choice((-2, -1, 1, 2))))
        return replace(pc, max_hp=new)
    if choice == "ac":
        new = max(_AC_RANGE[0], min(_AC_RANGE[1], pc.ac + rng.choice((-1, 1))))
        return replace(pc, ac=new)
    new = max(_INIT_RANGE[0], min(_INIT_RANGE[1], pc.initiative_bonus + rng.choice((-1, 1))))
    return replace(pc, initiative_bonus=new)


def clone_party(party: list[CreatureTemplate]) -> list[CreatureTemplate]:
    """Shallow per-creature copy (CreatureTemplate is a dataclass)."""
    return [replace(pc) for pc in party]


# --------------------------------------------------------------------------
# Vector view of an individual
# --------------------------------------------------------------------------

def _same_encounter(e1, e2) -> bool:
    """Two encounters are 'the same gene' if they hold the same monster names
    in the same multiset (order-insensitive)."""
    return sorted(c.name for c in e1) == sorted(c.name for c in e2)


def _same_player(p1: CreatureTemplate, p2: CreatureTemplate) -> bool:
    return (p1.max_hp, p1.ac, p1.initiative_bonus) == (
        p2.max_hp, p2.ac, p2.initiative_bonus
    )
