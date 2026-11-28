"""Step 6.2-6.3: Fast Cached Hybrid Check + Gen 5 Adaptive 3-Ply & Crisis Rollout Solvers."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import time
import numpy as np

from benchmark import DEV_SEED_BASE, save_result
from solvers import NUM_FEATURES, wilson_ci


LIB_G5_PATH = Path(__file__).parent / "libgen5.so"
WEIGHTS_DIR = Path(__file__).parent / "weights"

G5_HYBRID_1PLY = 0
G5_HYBRID_2PLY = 1
G5_ADAPTIVE_3PLY = 2
G5_CRISIS_ROLLOUT = 3
G5_COMBINED = 4


def load_gen5_lib():
    lib = ctypes.CDLL(str(LIB_G5_PATH))
    lib.gen5_eval_batch.argtypes = [
        ctypes.c_int,                     # solver_mode
        ctypes.c_int,                     # mode
        ctypes.c_int,                     # target
        ctypes.c_double,                  # gamma
        ctypes.c_double,                  # nt_scale
        ctypes.c_double,                  # cem_scale
        ctypes.POINTER(ctypes.c_double),  # nt_weights
        ctypes.POINTER(ctypes.c_double),  # cem_weights
        ctypes.c_int,                     # trig_slots
        ctypes.c_int,                     # trig_empty
        ctypes.c_int,                     # trig_rem
        ctypes.c_int,                     # top_k
        ctypes.c_int,                     # n_rollouts
        ctypes.c_int,                     # horizon
        ctypes.c_int,                     # use_hybrid_base
        ctypes.c_int,                     # use_3ply_too
        ctypes.POINTER(ctypes.c_uint64),  # seeds
        ctypes.c_int,                     # n_games
        ctypes.c_int,                     # n_threads
        ctypes.POINTER(ctypes.c_int32),   # out_cleared
        ctypes.POINTER(ctypes.c_int32),   # out_moves
        ctypes.POINTER(ctypes.c_uint8),   # out_won
    ]
    lib.gen5_eval_batch.restype = None
    return lib


def eval_gen5(
    lib,
    name: str,
    solver_mode: int,
    nt_w: np.ndarray,
    cem_w: np.ndarray,
    nt_scale: float = 6.0,
    cem_scale: float = 1.0,
    trig_slots: int = 16,
    trig_empty: int = 16,
    trig_rem: int = 40,
    top_k: int = 4,
    n_rollouts: int = 64,
    horizon: int = 50,
    use_hybrid_base: int = 1,
    use_3ply_too: int = 0,
    n_games: int = 1000,
    seed_base: int = DEV_SEED_BASE,
    mode: str = "restart",
    target: int = 368,
    gamma: float = 0.99,
    also_endless: bool = False,
    endless_n: int = 200,
) -> dict:
    seeds = np.arange(seed_base, seed_base + n_games, dtype=np.uint64)
    out_cleared = np.zeros(n_games, dtype=np.int32)
    out_moves = np.zeros(n_games, dtype=np.int32)
    out_won = np.zeros(n_games, dtype=np.uint8)
    mode_int = 1 if mode == "initial" else 0

    t0 = time.perf_counter()
    lib.gen5_eval_batch(
        solver_mode, mode_int, target, float(gamma), float(nt_scale), float(cem_scale),
        nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cem_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        trig_slots, trig_empty, trig_rem, top_k, n_rollouts, horizon,
        use_hybrid_base, use_3ply_too,
        seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_games, 16,
        out_cleared.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_won.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    dt = time.perf_counter() - t0
    wins = int(out_won.sum())
    wr = wins / n_games
    ci_lo, ci_hi = wilson_ci(wins, n_games)

    entry = {
        "name": name,
        "n_games": n_games,
        "mode": mode,
        "target": target,
        "wins": wins,
        "win_rate": wr,
        "ci_95_low": ci_lo,
        "ci_95_high": ci_hi,
        "mean_cleared_capped": float(out_cleared.mean()),
        "median_cleared_capped": float(np.median(out_cleared)),
        "mean_moves": float(out_moves.mean()),
        "elapsed_sec": dt,
        "ms_per_game": (dt * 1000.0) / n_games,
    }

    if also_endless:
        es = np.arange(seed_base, seed_base + endless_n, dtype=np.uint64)
        ec = np.zeros(endless_n, dtype=np.int32)
        em = np.zeros(endless_n, dtype=np.int32)
        ew = np.zeros(endless_n, dtype=np.uint8)
        lib.gen5_eval_batch(
            solver_mode, mode_int, 100_000, float(gamma), float(nt_scale), float(cem_scale),
            nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cem_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            trig_slots, trig_empty, trig_rem, top_k, n_rollouts, horizon,
            use_hybrid_base, use_3ply_too,
            es.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            endless_n, 16,
            ec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            em.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ew.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        entry["endless_n"] = endless_n
        entry["endless_mean_cleared"] = float(ec.mean())
        entry["endless_median_cleared"] = float(np.median(ec))
        entry["endless_p90_cleared"] = float(np.percentile(ec, 90))
        entry["endless_max_cleared"] = int(ec.max())
        entry["endless_win_736_rate"] = float((ec >= 736).mean())
        entry["endless_win_1472_rate"] = float((ec >= 1472).mean())

    endless_str = (
        f"EndlessMean(N={endless_n}): {entry['endless_mean_cleared']:.1f} (med {entry['endless_median_cleared']:.0f}) | "
        if also_endless else ""
    )
    print(
        f"[{name}] N={n_games} ({mode}, target={target}) | "
        f"Win: {wr*100:.2f}% [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%] | "
        f"MeanCleared: {entry['mean_cleared_capped']:.1f} | "
        f"{endless_str}{entry['ms_per_game']:.3f} ms/game",
        flush=True,
    )
    return entry


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["part1", "part2", "all"], default="all")
    parser.add_argument("--beta", type=float, default=None)
    args = parser.parse_args()

    lib = load_gen5_lib()
    nt_w = np.load(WEIGHTS_DIR / "ntuple_tc.npy")
    cem_w = np.array(json.loads((WEIGHTS_DIR / "cem_1ply.json").read_text())["weights"], dtype=np.float64)

    # 1. Benchmark Hybrid 1-ply (takes <1s)
    e4_1ply = eval_gen5(
        lib, "Gen4c_Hybrid_1Ply", G5_HYBRID_1PLY, nt_w, cem_w,
        nt_scale=6.0, cem_scale=1.0, n_games=1000, also_endless=True, endless_n=1000,
    )
    save_result(e4_1ply)

    use_hybrid_base = 1 if e4_1ply["win_rate"] >= 0.685 else 0
    print(f"Rollout base policy: {'Hybrid_1Ply' if use_hybrid_base else 'Gen2_CEM_1Ply'}", flush=True)

    best_beta = 6.0 if args.beta is None else args.beta
    if args.stage in ("part1", "all") and args.beta is None:
        # 2. Check higher beta in [6.0, 10.0, 16.0, 24.0] on 200 train-val seeds (target=1000)
        best_val_score = -1.0
        for beta in [6.0, 10.0, 16.0, 24.0]:
            r = eval_gen5(
                lib, f"CachedHybrid_beta_{beta}", G5_HYBRID_2PLY, nt_w, cem_w,
                nt_scale=beta, cem_scale=1.0, n_games=200, seed_base=56_000_000, target=1000, also_endless=False,
            )
            if r["mean_cleared_capped"] > best_val_score:
                best_val_score = r["mean_cleared_capped"]
                best_beta = beta
        print(f"Best cached Hybrid beta = {best_beta}", flush=True)
        (WEIGHTS_DIR / "best_hybrid_beta.json").write_text(json.dumps({"best_beta": best_beta}))
        if best_beta != 6.0:
            e4_tuned = eval_gen5(
                lib, "Gen4c_Hybrid_Tuned", G5_HYBRID_2PLY, nt_w, cem_w,
                nt_scale=best_beta, cem_scale=1.0, n_games=1000, also_endless=True, endless_n=200,
            )
            save_result(e4_tuned)
    elif (WEIGHTS_DIR / "best_hybrid_beta.json").exists() and args.beta is None:
        best_beta = float(json.loads((WEIGHTS_DIR / "best_hybrid_beta.json").read_text())["best_beta"])
        print(f"Loaded best_beta = {best_beta}", flush=True)

    if args.stage in ("part1", "all"):
        # 3. Gen 5a: Adaptive 3-Ply Expectimax (trig_slots=16, K1=5, K2=2)
        e5a = eval_gen5(
            lib, "Gen5a_Adaptive3Ply", G5_ADAPTIVE_3PLY, nt_w, cem_w,
            nt_scale=best_beta, cem_scale=1.0, trig_slots=16, top_k=5,
            n_games=1000, also_endless=True, endless_n=200,
        )
        save_result(e5a)

    if args.stage in ("part2", "all"):
        # 4. Gen 5b: Crisis & Endgame Policy Rollout (K=4, M=64, H=50, trig=16/16/40)
        e5b = eval_gen5(
            lib, "Gen5b_CrisisRollout_M64", G5_CRISIS_ROLLOUT, nt_w, cem_w,
            nt_scale=best_beta, cem_scale=1.0, trig_slots=16, trig_empty=16, trig_rem=40,
            top_k=4, n_rollouts=64, horizon=50, use_hybrid_base=use_hybrid_base, use_3ply_too=0,
            n_games=1000, also_endless=True, endless_n=200,
        )
        save_result(e5b)

        # 5. Gen 5c: Scaled Rollout + wider crisis trigger
        from benchmark import load_results
        runs = {r["name"]: r for r in load_results()["runs"]}
        e5a_wr = runs.get("Gen5a_Adaptive3Ply", {}).get("win_rate", 0.0)
        base_wr = max(0.919, runs.get("Gen4c_Hybrid_Tuned", {}).get("win_rate", 0.0))
        use_3ply = 1 if e5a_wr > base_wr else 0
        e5c = eval_gen5(
            lib, "Gen5c_Rollout_M128_T20", G5_COMBINED, nt_w, cem_w,
            nt_scale=best_beta, cem_scale=1.0, trig_slots=20, trig_empty=18, trig_rem=48,
            top_k=4, n_rollouts=128, horizon=55, use_hybrid_base=use_hybrid_base, use_3ply_too=use_3ply,
            n_games=1000, also_endless=False,
        )
        save_result(e5c)


if __name__ == "__main__":
    main()
