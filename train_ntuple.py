"""Canonical-Color N-Tuple Network TD(0) / Temporal Coherence trainer & evaluator."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import time
import numpy as np

from benchmark import DEV_SEED_BASE, save_result
from solvers import NUM_FEATURES, wilson_ci


LIB_NT_PATH = Path(__file__).parent / "libntuple.so"
WEIGHTS_DIR = Path(__file__).parent / "weights"
WEIGHTS_DIR.mkdir(exist_ok=True)


def load_ntuple_lib():
    lib = ctypes.CDLL(str(LIB_NT_PATH))
    lib.ntuple_num_weights.argtypes = []
    lib.ntuple_num_weights.restype = ctypes.c_int

    lib.ntuple_train.argtypes = [
        ctypes.POINTER(ctypes.c_double),  # weights
        ctypes.POINTER(ctypes.c_double),  # tc_E
        ctypes.POINTER(ctypes.c_double),  # tc_A
        ctypes.c_int,                     # total_episodes
        ctypes.c_int,                     # n_threads
        ctypes.c_uint64,                  # seed_base
        ctypes.c_double,                  # gamma
        ctypes.c_double,                  # alpha
        ctypes.c_int,                     # use_tc
        ctypes.c_int,                     # target_cap
    ]
    lib.ntuple_train.restype = None

    lib.ntuple_eval_batch.argtypes = [
        ctypes.c_int,                     # use_2ply
        ctypes.c_int,                     # mode
        ctypes.c_int,                     # target
        ctypes.c_double,                  # gamma
        ctypes.c_double,                  # nt_scale
        ctypes.c_double,                  # cem_scale
        ctypes.POINTER(ctypes.c_double),  # nt_weights
        ctypes.POINTER(ctypes.c_double),  # cem_weights
        ctypes.POINTER(ctypes.c_uint64),  # seeds
        ctypes.c_int,                     # n_games
        ctypes.c_int,                     # n_threads
        ctypes.POINTER(ctypes.c_int32),   # out_cleared
        ctypes.POINTER(ctypes.c_int32),   # out_moves
        ctypes.POINTER(ctypes.c_uint8),   # out_won
    ]
    lib.ntuple_eval_batch.restype = None
    return lib


def eval_ntuple(
    lib,
    name: str,
    nt_w: np.ndarray,
    cem_w: np.ndarray | None = None,
    use_2ply: bool = False,
    nt_scale: float = 1.0,
    cem_scale: float = 0.0,
    n_games: int = 1000,
    seed_base: int = DEV_SEED_BASE,
    mode: str = "restart",
    target: int = 368,
    gamma: float = 0.99,
    also_endless: bool = True,
) -> dict:
    seeds = np.arange(seed_base, seed_base + n_games, dtype=np.uint64)
    if cem_w is None:
        cem_w = np.zeros(NUM_FEATURES, dtype=np.float64)
    out_cleared = np.zeros(n_games, dtype=np.int32)
    out_moves = np.zeros(n_games, dtype=np.int32)
    out_won = np.zeros(n_games, dtype=np.uint8)
    mode_int = 1 if mode == "initial" else 0

    t0 = time.perf_counter()
    lib.ntuple_eval_batch(
        int(use_2ply), mode_int, target, float(gamma), float(nt_scale), float(cem_scale),
        nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cem_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
        ec = np.zeros(n_games, dtype=np.int32)
        em = np.zeros(n_games, dtype=np.int32)
        ew = np.zeros(n_games, dtype=np.uint8)
        lib.ntuple_eval_batch(
            int(use_2ply), mode_int, 100_000, float(gamma), float(nt_scale), float(cem_scale),
            nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cem_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            n_games, 16,
            ec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            em.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ew.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        entry["endless_mean_cleared"] = float(ec.mean())
        entry["endless_median_cleared"] = float(np.median(ec))
        entry["endless_p90_cleared"] = float(np.percentile(ec, 90))
        entry["endless_max_cleared"] = int(ec.max())
        entry["endless_win_736_rate"] = float((ec >= 736).mean())
        entry["endless_win_1472_rate"] = float((ec >= 1472).mean())

    endless_str = (
        f"EndlessMean: {entry['endless_mean_cleared']:.1f} (med {entry['endless_median_cleared']:.0f}) | "
        if also_endless else ""
    )
    print(
        f"[{name}] N={n_games} ({mode}) | "
        f"Win368: {wr*100:.2f}% [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%] | "
        f"MeanCleared(368): {entry['mean_cleared_capped']:.1f} | "
        f"{endless_str}{entry['ms_per_game']:.3f} ms/game",
        flush=True,
    )
    return entry


def train_and_eval():
    lib = load_ntuple_lib()
    n_weights = lib.ntuple_num_weights()
    print(f"Canonical N-Tuple total weights: {n_weights}")

    # Zero initialization (Szubert & Jaskowski 2014): avoids optimistic attraction to unseen cluttered states
    nt_w = np.zeros(n_weights, dtype=np.float64)
    tc_E = np.zeros(n_weights, dtype=np.float64)
    tc_A = np.zeros(n_weights, dtype=np.float64)

    gamma = 0.99
    # Train in stages with TC learning on 8 threads (stable step size, fast convergence)
    stages = [
        (60_000, 0.06),
        (60_000, 0.03),
        (60_000, 0.015),
        (60_000, 0.008),
    ]
    seed_cursor = 200_000_000
    t0 = time.perf_counter()
    for i, (eps, alpha) in enumerate(stages):
        lib.ntuple_train(
            nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tc_E.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tc_A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            eps, 8, seed_cursor, gamma, alpha, 1, 2000,
        )
        seed_cursor += eps
        dt = time.perf_counter() - t0
        # Quick 300-game progress check on separate train-val seeds
        chk = eval_ntuple(
            lib, f"Stage{i+1}_chk", nt_w, use_2ply=False, n_games=300,
            seed_base=55_000_000, also_endless=False,
        )
        print(f"  Completed {seed_cursor - 200_000_000} episodes in {dt:.1f}s (alpha={alpha})")

    np.save(WEIGHTS_DIR / "ntuple_tc.npy", nt_w)

    # Full Gen 4a (1-ply N-Tuple) and Gen 4b (2-ply Expectimax N-Tuple)
    e4a = eval_ntuple(lib, "Gen4a_NTuple_1Ply", nt_w, use_2ply=False, n_games=1000, also_endless=True)
    save_result(e4a)

    e4b = eval_ntuple(lib, "Gen4b_NTuple_Expectimax2", nt_w, use_2ply=True, n_games=1000, also_endless=False)
    e4b_end = eval_ntuple(lib, "Gen4b_end200", nt_w, use_2ply=True, n_games=200, also_endless=True)
    for k in ("endless_mean_cleared", "endless_median_cleared", "endless_p90_cleared", "endless_max_cleared", "endless_win_736_rate", "endless_win_1472_rate"):
        e4b[k] = e4b_end[k]
    save_result(e4b)

    # Gen 4c Hybrid: blend N-Tuple + best CEM weights (cem_1ply.json achieved 88.7% / 2198 endless)
    cem_path = WEIGHTS_DIR / "cem_1ply.json"
    if not cem_path.exists():
        cem_path = WEIGHTS_DIR / "cem_2ply.json"
    if cem_path.exists():
        cem_w = np.array(json.loads(cem_path.read_text())["weights"], dtype=np.float64)
        best_beta = 0.0
        best_score = -1.0
        for beta in [0.0, 0.05, 0.15, 0.4, 1.0, 2.5, 6.0]:
            r = eval_ntuple(
                lib, f"Hybrid_beta_{beta}", nt_w, cem_w=cem_w, use_2ply=True,
                nt_scale=beta, cem_scale=1.0, n_games=250, seed_base=56_000_000, target=1500, also_endless=False,
            )
            if r["mean_cleared_capped"] > best_score:
                best_score = r["mean_cleared_capped"]
                best_beta = beta
        print(f"Best hybrid nt_scale={best_beta} (cem_scale=1.0)", flush=True)
        if best_beta > 0.0:
            e4c = eval_ntuple(
                lib, "Gen4c_Hybrid_Expectimax2", nt_w, cem_w=cem_w, use_2ply=True,
                nt_scale=best_beta, cem_scale=1.0, n_games=1000, also_endless=False,
            )
            e4c_end = eval_ntuple(
                lib, "Gen4c_end200", nt_w, cem_w=cem_w, use_2ply=True,
                nt_scale=best_beta, cem_scale=1.0, n_games=200, also_endless=True,
            )
            for k in ("endless_mean_cleared", "endless_median_cleared", "endless_p90_cleared", "endless_max_cleared", "endless_win_736_rate", "endless_win_1472_rate"):
                e4c[k] = e4c_end[k]
            save_result(e4c)


if __name__ == "__main__":
    train_and_eval()
