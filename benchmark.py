"""Standardized benchmark runner for 368 Chickens solvers."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from solvers import (
    GEN1_WEIGHTS,
    SOLVER_EXPECTIMAX_2PLY,
    SOLVER_GREEDY,
    SOLVER_LINEAR_1PLY,
    SOLVER_RANDOM,
    run_batch,
    wilson_ci,
)


DEV_SEED_BASE = 100_000
RESULTS_PATH = Path(__file__).parent / "results.json"


def eval_solver(
    name: str,
    solver_type: int,
    weights=None,
    n_games: int = 1000,
    seed_base: int = DEV_SEED_BASE,
    mode: str = "restart",
    target: int = 368,
    gamma: float = 0.99,
    n_threads: int = 16,
    also_endless: bool = True,
) -> dict:
    seeds = np.arange(seed_base, seed_base + n_games, dtype=np.uint64)
    t0 = time.perf_counter()
    res = run_batch(
        solver_type=solver_type,
        seeds=seeds,
        weights=weights,
        mode=mode,
        target=target,
        gamma=gamma,
        n_threads=n_threads,
    )
    dt = time.perf_counter() - t0

    wins = int(res["won"].sum())
    win_rate = wins / n_games
    ci_lo, ci_hi = wilson_ci(wins, n_games)
    cleared = res["cleared"]
    moves = res["moves"]

    win_moves = moves[res["won"] == 1]
    loss_cleared = cleared[res["won"] == 0]

    entry = {
        "name": name,
        "n_games": n_games,
        "mode": mode,
        "target": target,
        "wins": wins,
        "win_rate": win_rate,
        "ci_95_low": ci_lo,
        "ci_95_high": ci_hi,
        "mean_cleared_capped": float(cleared.mean()),
        "median_cleared_capped": float(np.median(cleared)),
        "mean_moves": float(moves.mean()),
        "mean_moves_on_win": float(win_moves.mean()) if len(win_moves) else None,
        "mean_cleared_on_loss": float(loss_cleared.mean()) if len(loss_cleared) else None,
        "elapsed_sec": dt,
        "ms_per_game": (dt * 1000.0) / n_games,
    }

    if also_endless:
        t1 = time.perf_counter()
        end_res = run_batch(
            solver_type=solver_type,
            seeds=seeds,
            weights=weights,
            mode=mode,
            target=100_000,
            gamma=gamma,
            n_threads=n_threads,
        )
        dt_end = time.perf_counter() - t1
        ec = end_res["cleared"]
        entry["endless_mean_cleared"] = float(ec.mean())
        entry["endless_median_cleared"] = float(np.median(ec))
        entry["endless_p90_cleared"] = float(np.percentile(ec, 90))
        entry["endless_max_cleared"] = int(ec.max())
        entry["endless_win_736_rate"] = float((ec >= 736).mean())
        entry["endless_win_1472_rate"] = float((ec >= 1472).mean())
        entry["endless_elapsed_sec"] = dt_end

    endless_str = (
        f"EndlessMean: {entry['endless_mean_cleared']:.1f} (med {entry['endless_median_cleared']:.0f}) | "
        if also_endless
        else ""
    )
    print(
        f"[{name}] N={n_games} ({mode}) | "
        f"Win368: {win_rate*100:.2f}% [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%] | "
        f"MeanCleared(368): {entry['mean_cleared_capped']:.1f} | "
        f"{endless_str}"
        f"{entry['ms_per_game']:.3f} ms/game",
        flush=True,
    )
    return entry


def load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"runs": []}


def save_result(entry: dict) -> None:
    data = load_results()
    data["runs"] = [r for r in data["runs"] if not (r["name"] == entry["name"] and r["n_games"] == entry["n_games"] and r["mode"] == entry["mode"])]
    data["runs"].append(entry)
    RESULTS_PATH.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    for name, st, w in [
        ("Gen0_Random", SOLVER_RANDOM, None),
        ("Gen0_Greedy", SOLVER_GREEDY, None),
        ("Gen1_Heuristic_1Ply", SOLVER_LINEAR_1PLY, GEN1_WEIGHTS),
    ]:
        e = eval_solver(name, st, weights=w, n_games=1000, also_endless=True)
        save_result(e)
