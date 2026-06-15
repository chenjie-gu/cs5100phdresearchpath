"""
Experiment harness — reproduces the two experiments from the paper and
produces the figures/tables the presentation is built around.

Experiment 1: Expected vs. probabilistic simulation (single-objective),
              comparing fitness quality and wall-clock cost.
Experiment 2: Multi-objective evolution — balance only vs. difficulty only
              vs. both — and whether balance alone also yields good difficulty.

Run:  python -m experiments.run_experiments  [--quick]
Outputs land in ./outputs/.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dnd_gen import (
    BESTIARY,
    PARTY,
    GAConfig,
    balance_fitness,
    difficulty_fitness,
    pareto_front,
    run_ga,
)

DESIRED = [1.0, 0.9, 0.6]
OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
GROUND_TRUTH_TRIALS = 100


def ground_truth_diff(day):
    rng = random.Random(9999)
    return difficulty_fitness(PARTY, day, DESIRED, GROUND_TRUTH_TRIALS, False, rng)


def ground_truth_bal(day):
    rng = random.Random(9999)
    return balance_fitness(PARTY, day, GROUND_TRUTH_TRIALS, False, rng)


# --------------------------------------------------------------------------
# Experiment 1
# --------------------------------------------------------------------------

def experiment_1(quick: bool):
    print("\n=== Experiment 1: expected vs probabilistic ===")
    gens = 12 if quick else 40
    pop_size = 16 if quick else 20
    trial_sizes = [4, 10] if quick else [4, 10, 50, 100]

    rows = []      # (objective, mode, evolved_fit, ground_truth_fit, sec_per_call)
    histories = {}

    for objective in ("difficulty", "balance"):
        gt_fn = ground_truth_diff if objective == "difficulty" else ground_truth_bal

        # expected mode
        cfg = GAConfig(objective=objective, generations=gens, pop_size=pop_size,
                       elites=4, expected=True, playthroughs=1)
        t0 = time.time()
        pop, hist = run_ga(PARTY, BESTIARY, DESIRED, cfg, seed=7, log=False)
        elapsed = time.time() - t0
        best = min(pop, key=lambda p: p.fitness[0])
        calls = cfg.generations * cfg.pop_size
        rows.append((objective, "expected", best.fitness[0], gt_fn(best.day),
                     elapsed / calls))
        histories[(objective, "expected")] = hist
        print(f"  {objective:10s} expected   evolved={best.fitness[0]:.3f} "
              f"gt={gt_fn(best.day):.3f}")

        # probabilistic modes
        for n in trial_sizes:
            cfg = GAConfig(objective=objective, generations=gens, pop_size=pop_size,
                           elites=4, expected=False, playthroughs=n)
            t0 = time.time()
            pop, hist = run_ga(PARTY, BESTIARY, DESIRED, cfg, seed=7, log=False)
            elapsed = time.time() - t0
            best = min(pop, key=lambda p: p.fitness[0])
            calls = cfg.generations * cfg.pop_size
            rows.append((objective, str(n), best.fitness[0], gt_fn(best.day),
                         elapsed / calls))
            histories[(objective, str(n))] = hist
            print(f"  {objective:10s} N={n:<4d}    evolved={best.fitness[0]:.3f} "
                  f"gt={gt_fn(best.day):.3f}")

    # --- plot: ground-truth fitness by mode ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, objective in zip(axes, ("difficulty", "balance")):
        sub = [r for r in rows if r[0] == objective]
        labels = [r[1] for r in sub]
        evolved = [r[2] for r in sub]
        gt = [r[3] for r in sub]
        x = range(len(labels))
        ax.bar([i - 0.2 for i in x], evolved, 0.4, label="evolved fitness",
               color="#6a4c93")
        ax.bar([i + 0.2 for i in x], gt, 0.4, label="ground truth (100)",
               color="#e8a33d")
        ax.set_xticks(list(x)); ax.set_xticklabels(labels)
        ax.set_title(f"{objective.capitalize()} fitness by simulation mode")
        ax.set_xlabel("simulation mode / playthroughs")
        ax.set_ylabel("fitness (lower is better)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp1_fitness_by_mode.png"), dpi=130)
    plt.close(fig)

    # --- plot: time per fitness call ---
    fig, ax = plt.subplots(figsize=(7, 4))
    for objective, color in (("difficulty", "#6a4c93"), ("balance", "#e8a33d")):
        sub = [r for r in rows if r[0] == objective]
        labels = [r[1] for r in sub]
        secs = [r[4] for r in sub]
        ax.plot(labels, secs, "o-", label=objective, color=color)
    ax.set_yscale("log")
    ax.set_xlabel("simulation mode / playthroughs")
    ax.set_ylabel("seconds per fitness call (log)")
    ax.set_title("Cost per fitness call: expected vs probabilistic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp1_time_per_call.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(OUT, "exp1_results.json"), "w") as f:
        json.dump([{"objective": r[0], "mode": r[1], "evolved": r[2],
                    "ground_truth": r[3], "sec_per_call": r[4]} for r in rows],
                  f, indent=2)
    return rows


# --------------------------------------------------------------------------
# Experiment 2
# --------------------------------------------------------------------------

def experiment_2(quick: bool):
    print("\n=== Experiment 2: multi-objective evolution ===")
    gens = 15 if quick else 50
    pop_size = 20 if quick else 30
    n = 10 if quick else 50

    results = {}
    histories = {}
    for objective in ("balance", "difficulty", "multi"):
        cfg = GAConfig(objective=objective, generations=gens, pop_size=pop_size,
                       elites=8, expected=False, playthroughs=n)
        pop, hist = run_ga(PARTY, BESTIARY, DESIRED, cfg, seed=3, log=False)
        # evaluate every individual's ground-truth (diff, bal) for plotting
        best = min(pop, key=lambda p: sum(p.fitness))
        gt = (ground_truth_diff(best.day), ground_truth_bal(best.day))
        results[objective] = {
            "best_day_sizes": [len(e) for e in best.day],
            "gt_difficulty": gt[0],
            "gt_balance": gt[1],
            "pareto": [(ground_truth_diff(ind.day), ground_truth_bal(ind.day))
                       for ind in pareto_front(pop)],
        }
        histories[objective] = hist
        print(f"  {objective:11s} gt_difficulty={gt[0]:.3f} gt_balance={gt[1]:.3f}")

    # --- plot: convergence ---
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"balance": "#1b1b3a", "difficulty": "#b5179e", "multi": "#e8a33d"}
    for objective, hist in histories.items():
        ax.plot(hist, label=objective, color=colors[objective])
    ax.set_xlabel("generation")
    ax.set_ylabel("best scalar fitness")
    ax.set_title("Convergence by objective")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp2_convergence.png"), dpi=130)
    plt.close(fig)

    # --- plot: Pareto fronts in (balance, difficulty) space ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for objective in ("balance", "difficulty", "multi"):
        pts = results[objective]["pareto"]
        if pts:
            xs = [p[1] for p in pts]   # balance on x
            ys = [p[0] for p in pts]   # difficulty on y
            ax.scatter(xs, ys, label=f"{objective} (front)", color=colors[objective],
                       s=40)
    ax.set_xlabel("balance fitness (ground truth)")
    ax.set_ylabel("difficulty fitness (ground truth)")
    ax.set_title("Final Pareto fronts in objective space")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp2_pareto.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(OUT, "exp2_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smaller/faster run for testing")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    r1 = experiment_1(args.quick)
    r2 = experiment_2(args.quick)
    print("\nDone. Outputs written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
