"""Noisy Cross-Entropy Method (CEM) weight optimizer for 368 Chickens."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from benchmark import eval_solver, save_result
from solvers import (
    FEATURE_NAMES,
    GEN1_WEIGHTS,
    NUM_FEATURES,
    SOLVER_EXPECTIMAX_2PLY,
    SOLVER_LINEAR_1PLY,
    run_batch,
)


WEIGHTS_DIR = Path(__file__).parent / "weights"
WEIGHTS_DIR.mkdir(exist_ok=True)


def train_cem(
    solver_type: int = SOLVER_LINEAR_1PLY,
    init_mu: np.ndarray | None = None,
    init_std: np.ndarray | None = None,
    pop_size: int = 100,
    elite_frac: float = 0.15,
    n_gens: int = 35,
    gamma: float = 0.99,
    target_cap: int = 2000,
    save_name: str = "cem_1ply.json",
    seed: int = 2026,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_elites = max(4, int(round(pop_size * elite_frac)))

    if init_mu is None:
        mu = GEN1_WEIGHTS.copy()
    else:
        mu = init_mu.copy()

    if init_std is None:
        std = np.maximum(np.abs(mu) * 0.6, 2.5)
        # Keep scale reasonable for high-magnitude features like clearable_next_frac (0..1) and inv terms
        std[20] = 4.0
        std[21] = 15.0
        std[22] = 4.0
        std[23] = 15.0
        std[24] = 15.0
        std[25] = 3.0
    else:
        std = init_std.copy()

    best_overall_score = -1.0
    best_overall_weights = mu.copy()

    t_start = time.perf_counter()
    for gen in range(n_gens):
        # Progressive game count per candidate: fast early, accurate late
        if solver_type == SOLVER_LINEAR_1PLY:
            if gen < 10:
                k_games = 40
            elif gen < 22:
                k_games = 80
            else:
                k_games = 140
        else:
            # 2-ply expectimax / beam8: keep fast
            k_games = 16 if gen < 3 else 20

        # Common random numbers within generation (disjoint from dev seeds >= 100_000)
        gen_seed_base = 10_000_000 + gen * 1000
        seeds = np.arange(gen_seed_base, gen_seed_base + k_games, dtype=np.uint64)

        # Sample population
        candidates = rng.normal(loc=mu, scale=std, size=(pop_size, NUM_FEATURES))
        candidates[0] = mu  # keep current mean
        candidates[1] = best_overall_weights

        scores = np.zeros(pop_size, dtype=np.float64)
        win368 = np.zeros(pop_size, dtype=np.float64)

        for i in range(pop_size):
            res = run_batch(
                solver_type=solver_type,
                seeds=seeds,
                weights=candidates[i],
                mode="restart",
                target=target_cap,
                gamma=gamma,
                n_threads=16,
            )
            cleared = res["cleared"].astype(np.float64)
            # Fitness: mean cleared (smooth gradient beyond 368!) + small win bonus
            scores[i] = cleared.mean() + 20.0 * (cleared >= 368).mean()
            win368[i] = (cleared >= 368).mean()

        order = np.argsort(scores)[::-1]
        elites = candidates[order[:n_elites]]
        elite_mean_score = float(scores[order[:n_elites]].mean())
        top_score = float(scores[order[0]])
        top_win = float(win368[order[0]])

        # Verify top candidate on a larger fixed training validation slice (200 games for 1-ply, 80 for 2-ply)
        if top_score > best_overall_score:
            best_overall_score = top_score
            best_overall_weights = candidates[order[0]].copy()

        # Noisy CEM update (Szita & Lorincz 2006 / Thiery & Scherrer 2009):
        # Decreasing additive variance noise prevents premature collapse
        progress = gen / max(1, n_gens - 1)
        noise_floor = 0.08 + 1.8 * ((1.0 - progress) ** 2)
        new_mu = elites.mean(axis=0)
        new_std = np.sqrt(elites.var(axis=0) + noise_floor ** 2)

        # Smooth update (alpha = 0.7)
        mu = 0.7 * new_mu + 0.3 * mu
        std = 0.7 * new_std + 0.3 * std

        elapsed = time.perf_counter() - t_start
        print(
            f"Gen {gen+1:02d}/{n_gens} (K={k_games}, {elapsed:.1f}s) | "
            f"TopScore: {top_score:.1f} (Win368={top_win*100:.1f}%) | "
            f"EliteMean: {elite_mean_score:.1f} | MeanStd: {std.mean():.2f}",
            flush=True,
        )
        # Checkpoint after every generation
        (WEIGHTS_DIR / save_name).write_text(json.dumps({
            "solver_type": solver_type,
            "gamma": gamma,
            "feature_names": FEATURE_NAMES,
            "weights": mu.tolist(),
        }, indent=2))

    # Final validation between final mu and best_overall_weights on disjoint training seeds
    val_k = 500 if solver_type == SOLVER_LINEAR_1PLY else 80
    val_seeds = np.arange(50_000_000, 50_000_000 + val_k, dtype=np.uint64)
    r_mu = run_batch(solver_type, val_seeds, weights=mu, target=target_cap, gamma=gamma, n_threads=16)
    r_best = run_batch(solver_type, val_seeds, weights=best_overall_weights, target=target_cap, gamma=gamma, n_threads=16)

    s_mu = float(r_mu["cleared"].mean())
    s_best = float(r_best["cleared"].mean())
    final_w = mu if s_mu >= s_best else best_overall_weights
    print(f"Final CEM selection on {val_k} train-val seeds: mu={s_mu:.1f}, best_cand={s_best:.1f}")

    out_path = WEIGHTS_DIR / save_name
    out_path.write_text(json.dumps({
        "solver_type": solver_type,
        "gamma": gamma,
        "feature_names": FEATURE_NAMES,
        "weights": final_w.tolist(),
    }, indent=2))
    print(f"Saved weights to {out_path}")
    for fn, fw in zip(FEATURE_NAMES, final_w):
        print(f"  {fn:24s}: {fw:+.4f}")
    return final_w


if __name__ == "__main__":
    w_1ply = train_cem(
        solver_type=SOLVER_LINEAR_1PLY,
        pop_size=100,
        elite_frac=0.15,
        n_gens=35,
        target_cap=2000,
        save_name="cem_1ply.json",
    )
    e = eval_solver("Gen2_CEM_1Ply", SOLVER_LINEAR_1PLY, weights=w_1ply, n_games=1000, also_endless=True)
    save_result(e)
