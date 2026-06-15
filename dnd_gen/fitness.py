"""
Fitness functions.

Implements the two fitness functions from Shyne & Cooper (2024), both as
MINIMIZATION objectives.

Difficulty fitness (Eq. 1 in the paper):
    sqrt( ( sum_e [ sum_n (d_e - s_{e,n})^2 / N ] ) / E )
  where d_e is the desired ending party health for encounter e, and
  s_{e,n} is the simulated ending health for encounter e in playthrough n.

Balance fitness:
    0.7 * (1 - D_avg) + 0.3 * (D_sd)
  where D = [d_1..d_P], d_i = average reduction in final-encounter ending
  health caused by removing player i from the party.
"""

from __future__ import annotations

import math
import random
import statistics

from .creatures import CreatureTemplate
from .simulator import simulate_day


def difficulty_fitness(
    party: list[CreatureTemplate],
    day: list[list[CreatureTemplate]],
    desired: list[float],
    playthroughs: int,
    expected: bool,
    rng: random.Random,
) -> float:
    """Root-mean-square error between simulated and desired ending health,
    averaged across encounters. Lower is better."""
    assert len(desired) == len(day), "desired difficulty must match #encounters"
    E = len(day)
    N = 1 if expected else playthroughs

    # per-encounter accumulated squared error
    sq_err_sum = [0.0] * E
    for _ in range(N):
        results = simulate_day(party, day, expected, rng)
        for e in range(E):
            s = results[e].party_end_health
            sq_err_sum[e] += (desired[e] - s) ** 2

    per_encounter_mse = [sq_err_sum[e] / N for e in range(E)]
    return math.sqrt(sum(per_encounter_mse) / E)


def _final_health_samples(
    party: list[CreatureTemplate],
    day: list[list[CreatureTemplate]],
    playthroughs: int,
    expected: bool,
    rng: random.Random,
) -> list[float]:
    """Ending health of the party after the LAST encounter, one value per
    playthrough (or a single value in expected mode)."""
    N = 1 if expected else playthroughs
    out = []
    for _ in range(N):
        results = simulate_day(party, day, expected, rng)
        out.append(results[-1].party_end_health)
    return out


def balance_fitness(
    party: list[CreatureTemplate],
    day: list[list[CreatureTemplate]],
    playthroughs: int,
    expected: bool,
    rng: random.Random,
) -> float:
    """
    Measures how much each player matters. For each player i, compute the
    average drop in final-encounter ending health when i is removed. We want
    every player to matter (high average drop) and no single player to
    dominate (low standard deviation). Lower fitness is better.
    """
    P = len(party)
    full_samples = _final_health_samples(party, day, playthroughs, expected, rng)

    per_player_diff: list[float] = []
    for i in range(P):
        reduced = party[:i] + party[i + 1 :]
        reduced_samples = _final_health_samples(
            reduced, day, playthroughs, expected, rng
        )
        if expected:
            diff = full_samples[0] - reduced_samples[0]
        else:
            # average over all pairs (N^2), per the paper
            pair_diffs = [
                f - r for f in full_samples for r in reduced_samples
            ]
            diff = sum(pair_diffs) / len(pair_diffs)
        # a player "matters" if removing them lowers ending health
        per_player_diff.append(max(0.0, diff))

    d_avg = sum(per_player_diff) / P
    d_sd = statistics.pstdev(per_player_diff) if P > 1 else 0.0
    return 0.7 * (1 - d_avg) + 0.3 * d_sd
