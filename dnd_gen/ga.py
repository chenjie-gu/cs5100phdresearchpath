"""
Genetic algorithm for evolving combat days.

Implements the GA from Shyne & Cooper (2024):
  - Representation: a "day" is a list of E encounters; each encounter is a
    list of 1..10 monster templates drawn from a GM-supplied set.
  - Initialization: each encounter gets 1..10 random monsters.
  - Mutation: see `genes.py`. The default `mutate` here is a TWO-parent vector
    operator (compare two individuals, keep shared genes, randomly pick at
    differing genes) named per the project presentation; by the textbook
    definition this is uniform crossover. `perturb` provides true single-parent
    mutation (add/remove a monster; optionally nudge a player stat).
  - Cross-over: swap one encounter (by time index) between two individuals.
  - EXTENSION: with GAConfig.evolve_party=True, player stat blocks are part of
    the genome and are recombined/mutated (deviates from the paper, which keeps
    the party fixed).
  - Selection:
      * single-objective: elitism + tournament on a scalar fitness
      * multi-objective: NSGA-II non-dominated sorting + crowding distance
        (Deb et al. 2000)

Objectives are minimized.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from .creatures import CreatureTemplate
from .fitness import balance_fitness, difficulty_fitness
from .genes import (
    _same_encounter,
    _same_player,
    clone_party,
    perturb_player,
)

MIN_MONSTERS = 1
MAX_MONSTERS = 10


Day = list[list[CreatureTemplate]]


@dataclass
class Individual:
    day: Day
    # EXTENSION: each individual carries its own (evolvable) party stat blocks.
    # In the paper the party is fixed; here it is part of the genome so that
    # player stats can be recombined/mutated. May be None for paper-faithful runs.
    party: list[CreatureTemplate] | None = None
    fitness: tuple[float, ...] = ()         # one or two objectives
    rank: int = 0                           # NSGA-II front index
    crowding: float = 0.0

    def clone(self) -> "Individual":
        return Individual(
            day=[list(enc) for enc in self.day],
            party=clone_party(self.party) if self.party is not None else None,
        )


# --------------------------------------------------------------------------
# Genetic operators
# --------------------------------------------------------------------------

def random_encounter(monster_set: list[CreatureTemplate], rng: random.Random):
    k = rng.randint(MIN_MONSTERS, MAX_MONSTERS)
    return [rng.choice(monster_set) for _ in range(k)]


def random_day(
    monster_set: list[CreatureTemplate], n_encounters: int, rng: random.Random
) -> Day:
    return [random_encounter(monster_set, rng) for _ in range(n_encounters)]


def mutate(a: Individual, b: Individual,
           monster_set: list[CreatureTemplate], rng: random.Random):
    """Two-parent VECTOR operator, per the presentation's description.

    The individual is viewed as the vector
        [ m1, ..., m_E , p1, ..., pP ]
    (encounters followed by player stat blocks). We compare `a` and `b`
    position-by-position: positions that are identical are kept as-is; at
    positions that DIFFER, each parent independently and randomly inherits
    one of the two parents' values for that gene.

    NOTE (see genes.py): by the textbook definition this two-parent
    "keep-shared / randomly-pick-differing" rule is *uniform crossover*, not
    mutation. It is named `mutate` to match the oral presentation. True
    single-parent mutation is provided separately by `perturb` (below), and is
    still applied so new stat values can enter the population.
    """
    # --- encounter genes ---
    for t in range(len(a.day)):
        if not _same_encounter(a.day[t], b.day[t]):
            options = (list(a.day[t]), list(b.day[t]))
            a.day[t] = list(rng.choice(options))
            b.day[t] = list(rng.choice(options))

    # --- player-stat genes ---
    if a.party is not None and b.party is not None:
        for j in range(len(a.party)):
            if not _same_player(a.party[j], b.party[j]):
                options = (a.party[j], b.party[j])
                a.party[j] = replace(rng.choice(options))
                b.party[j] = replace(rng.choice(options))


def perturb(ind: Individual, monster_set: list[CreatureTemplate], rng: random.Random):
    """True single-parent mutation. Randomly add/remove a monster from one
    encounter (as in the paper) AND, with some chance, nudge one player stat.
    Required because the two-parent `mutate` can only shuffle existing genes."""
    for _ in range(5):
        enc = rng.choice(ind.day)
        add = rng.random() < 0.5
        if len(enc) >= MAX_MONSTERS:
            add = False
        if len(enc) <= MIN_MONSTERS:
            add = True
        if add:
            enc.append(rng.choice(monster_set))
        else:
            enc.pop(rng.randrange(len(enc)))
    # occasionally introduce a brand-new player stat value
    if ind.party is not None and rng.random() < 0.5:
        j = rng.randrange(len(ind.party))
        ind.party[j] = perturb_player(ind.party[j], rng)


def crossover(a: Individual, b: Individual, rng: random.Random):
    """Single-point swap of one encounter (kept from the paper as an
    additional recombination operator)."""
    t = rng.randrange(len(a.day))
    a.day[t], b.day[t] = b.day[t], a.day[t]


# --------------------------------------------------------------------------
# NSGA-II machinery
# --------------------------------------------------------------------------

def _dominates(f1: tuple[float, ...], f2: tuple[float, ...]) -> bool:
    """f1 dominates f2 iff f1 <= f2 in all objectives and < in at least one."""
    no_worse = all(a <= b for a, b in zip(f1, f2))
    strictly_better = any(a < b for a, b in zip(f1, f2))
    return no_worse and strictly_better


def fast_non_dominated_sort(pop: list[Individual]) -> list[list[Individual]]:
    fronts: list[list[Individual]] = [[]]
    S = {id(p): [] for p in pop}
    n = {id(p): 0 for p in pop}
    for p in pop:
        for q in pop:
            if p is q:
                continue
            if _dominates(p.fitness, q.fitness):
                S[id(p)].append(q)
            elif _dominates(q.fitness, p.fitness):
                n[id(p)] += 1
        if n[id(p)] == 0:
            p.rank = 0
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[id(p)]:
                n[id(q)] -= 1
                if n[id(q)] == 0:
                    q.rank = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts


def crowding_distance(front: list[Individual]) -> None:
    if not front:
        return
    m = len(front[0].fitness)
    for p in front:
        p.crowding = 0.0
    for obj in range(m):
        front.sort(key=lambda p: p.fitness[obj])
        front[0].crowding = front[-1].crowding = float("inf")
        lo = front[0].fitness[obj]
        hi = front[-1].fitness[obj]
        span = hi - lo or 1e-9
        for k in range(1, len(front) - 1):
            front[k].crowding += (
                front[k + 1].fitness[obj] - front[k - 1].fitness[obj]
            ) / span


# --------------------------------------------------------------------------
# Fitness evaluation
# --------------------------------------------------------------------------

@dataclass
class GAConfig:
    objective: str = "multi"      # "difficulty" | "balance" | "multi"
    generations: int = 50
    pop_size: int = 30
    elites: int = 10
    mutation_rate: float = 0.8
    crossover_rate: float = 0.6
    playthroughs: int = 10
    expected: bool = False
    # EXTENSION: when True, each individual carries an evolvable party and the
    # two-parent vector `mutate` recombines player stats too. When False the
    # behaviour is paper-faithful (fixed party).
    evolve_party: bool = False


def _evaluate(
    ind: Individual,
    party: list[CreatureTemplate],
    desired: list[float],
    cfg: GAConfig,
    rng: random.Random,
) -> None:
    # use the individual's own evolved party if it has one (extension mode)
    eval_party = ind.party if ind.party is not None else party
    diff = bal = None
    if cfg.objective in ("difficulty", "multi"):
        diff = difficulty_fitness(
            eval_party, ind.day, desired, cfg.playthroughs, cfg.expected, rng
        )
    if cfg.objective in ("balance", "multi"):
        bal = balance_fitness(
            eval_party, ind.day, cfg.playthroughs, cfg.expected, rng
        )
    if cfg.objective == "difficulty":
        ind.fitness = (diff,)
    elif cfg.objective == "balance":
        ind.fitness = (bal,)
    else:
        ind.fitness = (diff, bal)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def _tournament(pop: list[Individual], rng: random.Random) -> Individual:
    a, b = rng.sample(pop, 2)
    # lower rank wins; tie-break on crowding (higher is better), then scalar
    if a.rank != b.rank:
        return a if a.rank < b.rank else b
    if a.crowding != b.crowding:
        return a if a.crowding > b.crowding else b
    return a if sum(a.fitness) <= sum(b.fitness) else b


def run_ga(
    party: list[CreatureTemplate],
    monster_set: list[CreatureTemplate],
    desired: list[float],
    cfg: GAConfig,
    seed: int = 0,
    log: bool = True,
):
    """Run the GA. Returns (final_population, history) where history is a list
    of per-generation best scalar fitness (sum of objectives)."""
    rng = random.Random(seed)
    n_enc = len(desired)

    pop = [
        Individual(
            day=random_day(monster_set, n_enc, rng),
            party=clone_party(party) if cfg.evolve_party else None,
        )
        for _ in range(cfg.pop_size)
    ]
    for ind in pop:
        _evaluate(ind, party, desired, cfg, rng)

    history = []

    for gen in range(cfg.generations):
        fronts = fast_non_dominated_sort(pop)
        for f in fronts:
            crowding_distance(f)

        # --- build next generation ---
        # elitism: carry the best individuals (front 0, highest crowding)
        ranked = []
        for f in fronts:
            f.sort(key=lambda p: -p.crowding)
            ranked.extend(f)
        next_pop = [ranked[i].clone() for i in range(cfg.elites)]
        for e in next_pop:           # re-evaluate clones (cheap, keeps fitness)
            _evaluate(e, party, desired, cfg, rng)

        while len(next_pop) < cfg.pop_size:
            p1 = _tournament(pop, rng)
            p2 = _tournament(pop, rng)
            c1, c2 = p1.clone(), p2.clone()
            if rng.random() < cfg.crossover_rate:
                crossover(c1, c2, rng)
            # two-parent vector operator (named `mutate` per the presentation):
            # compares the c1/c2 vectors, keeps shared genes, randomly picks at
            # differing positions. Applied after selection (Pareto sort).
            if rng.random() < cfg.mutation_rate:
                mutate(c1, c2, monster_set, rng)
            # true single-parent mutation so new values can enter the population
            if rng.random() < cfg.mutation_rate:
                perturb(c1, monster_set, rng)
            if rng.random() < cfg.mutation_rate:
                perturb(c2, monster_set, rng)
            _evaluate(c1, party, desired, cfg, rng)
            _evaluate(c2, party, desired, cfg, rng)
            next_pop.append(c1)
            if len(next_pop) < cfg.pop_size:
                next_pop.append(c2)

        pop = next_pop
        best = min(pop, key=lambda p: sum(p.fitness))
        history.append(sum(best.fitness))
        if log:
            fit_str = ", ".join(f"{x:.3f}" for x in best.fitness)
            print(f"  gen {gen:2d}  best=({fit_str})")

    fronts = fast_non_dominated_sort(pop)
    for f in fronts:
        crowding_distance(f)
    return pop, history


def pareto_front(pop: list[Individual]) -> list[Individual]:
    fronts = fast_non_dominated_sort(pop)
    return fronts[0] if fronts else []
