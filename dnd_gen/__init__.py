"""dnd_gen package: re-implementation of Shyne & Cooper (2024)."""

from .creatures import (
    Action,
    ActionKind,
    Creature,
    CreatureTemplate,
    Dice,
    Persona,
    Reach,
)
from .data import BESTIARY, BESTIARY_BY_NAME, PARTY
from .fitness import balance_fitness, difficulty_fitness
from .ga import (
    GAConfig,
    Individual,
    crossover,
    mutate,
    pareto_front,
    perturb,
    run_ga,
)
from .simulator import simulate_day, simulate_encounter

__all__ = [
    "Action", "ActionKind", "Creature", "CreatureTemplate", "Dice",
    "Persona", "Reach", "BESTIARY", "BESTIARY_BY_NAME", "PARTY",
    "balance_fitness", "difficulty_fitness", "GAConfig", "Individual",
    "pareto_front", "run_ga", "mutate", "perturb", "crossover", "simulate_day", "simulate_encounter",
]
