"""Step 4 (Gen 3b): Refine weights via fast Beam-8 2-Ply CEM, then evaluate Exact 2-Ply Expectimax."""

from __future__ import annotations

import json
import numpy as np

from benchmark import eval_solver, save_result
from solvers import SOLVER_EXPECTIMAX_2PLY, SOLVER_EXPECTIMAX_2PLY_BEAM8
from train_cem import WEIGHTS_DIR, train_cem


def main():
    cem1_path = WEIGHTS_DIR / "cem_1ply.json"
    w1 = np.array(json.loads(cem1_path.read_text())["weights"], dtype=np.float64)

    print("=== Gen 3b: Refining weights via Noisy CEM using fast Beam-8 2-Ply Expectimax ===")
    init_std = np.maximum(np.abs(w1) * 0.25, 0.5)
    w2 = train_cem(
        solver_type=SOLVER_EXPECTIMAX_2PLY_BEAM8,
        init_mu=w1,
        init_std=init_std,
        pop_size=24,
        elite_frac=0.20,
        n_gens=6,
        gamma=0.99,
        target_cap=800,
        save_name="cem_2ply.json",
        seed=3033,
    )

    print("\n=== Evaluating Gen 3b weights with FULL EXACT 2-Ply Expectimax (no beam pruning) ===")
    e3b = eval_solver(
        "Gen3b_Expectimax2_CEM2",
        SOLVER_EXPECTIMAX_2PLY,
        weights=w2,
        n_games=1000,
        gamma=0.99,
        also_endless=False,
    )
    e3b_end = eval_solver(
        "Gen3b_Expectimax2_CEM2_end200",
        SOLVER_EXPECTIMAX_2PLY,
        weights=w2,
        n_games=200,
        gamma=0.99,
        also_endless=True,
    )
    for k in (
        "endless_mean_cleared",
        "endless_median_cleared",
        "endless_p90_cleared",
        "endless_max_cleared",
        "endless_win_736_rate",
        "endless_win_1472_rate",
    ):
        e3b[k] = e3b_end[k]
    save_result(e3b)


if __name__ == "__main__":
    main()
