"""Step 6.4: Train and benchmark Residual 7-Tuple + 6-Tuple + 4-Tuple TD/TC Network."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import time
import numpy as np

from benchmark import DEV_SEED_BASE, save_result
from solvers import wilson_ci


LIB_PATH = Path(__file__).parent / "libntuple_res.so"
WEIGHTS_DIR = Path(__file__).parent / "weights"


def load_res_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.res_ntuple_num_weights.argtypes = []
    lib.res_ntuple_num_weights.restype = ctypes.c_int

    lib.res_ntuple_train.argtypes = [
        ctypes.POINTER(ctypes.c_double),  # nt_w
        ctypes.POINTER(ctypes.c_double),  # tc_E
        ctypes.POINTER(ctypes.c_double),  # tc_A
        ctypes.POINTER(ctypes.c_double),  # cem_w
        ctypes.c_double,                  # cem_base_scale
        ctypes.c_int,                     # total_episodes
        ctypes.c_int,                     # n_threads
        ctypes.c_uint64,                  # seed_base
        ctypes.c_double,                  # gamma
        ctypes.c_double,                  # alpha
        ctypes.c_int,                     # target_cap
    ]
    lib.res_ntuple_train.restype = None

    lib.res_ntuple_eval_batch.argtypes = [
        ctypes.c_int,                     # use_2ply
        ctypes.c_int,                     # mode
        ctypes.c_int,                     # target
        ctypes.c_double,                  # gamma
        ctypes.c_double,                  # cem_base_scale
        ctypes.POINTER(ctypes.c_double),  # nt_w
        ctypes.POINTER(ctypes.c_double),  # cem_w
        ctypes.POINTER(ctypes.c_uint64),  # seeds
        ctypes.c_int,                     # n_games
        ctypes.c_int,                     # n_threads
        ctypes.POINTER(ctypes.c_int32),   # out_cleared
        ctypes.POINTER(ctypes.c_int32),   # out_moves
        ctypes.POINTER(ctypes.c_uint8),   # out_won
    ]
    lib.res_ntuple_eval_batch.restype = None
    return lib


def eval_res(
    lib,
    name: str,
    nt_w: np.ndarray,
    cem_w: np.ndarray,
    use_2ply: bool = False,
    cem_base_scale: float = 1.0 / 6.0,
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
    lib.res_ntuple_eval_batch(
        int(use_2ply), mode_int, target, float(gamma), float(cem_base_scale),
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
        es = np.arange(seed_base, seed_base + endless_n, dtype=np.uint64)
        ec = np.zeros(endless_n, dtype=np.int32)
        em = np.zeros(endless_n, dtype=np.int32)
        ew = np.zeros(endless_n, dtype=np.uint8)
        lib.res_ntuple_eval_batch(
            int(use_2ply), mode_int, 100_000, float(gamma), float(cem_base_scale),
            nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cem_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
        f"[{name}] N={n_games} ({mode}) | "
        f"Win368: {wr*100:.2f}% [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%] | "
        f"MeanCleared(368): {entry['mean_cleared_capped']:.1f} | "
        f"{endless_str}{entry['ms_per_game']:.3f} ms/game",
        flush=True,
    )
    return entry


def main():
    lib = load_res_lib()
    nw = lib.res_ntuple_num_weights()
    print(f"Residual 7+6+4 N-Tuple weights: {nw}", flush=True)

    cem_w = np.array(json.loads((WEIGHTS_DIR / "cem_1ply.json").read_text())["weights"], dtype=np.float64)
    cem_base_scale = 1.0 / 6.0

    nt_w = np.zeros(nw, dtype=np.float64)
    tc_E = np.zeros(nw, dtype=np.float64)
    tc_A = np.zeros(nw, dtype=np.float64)

    # Sanity check episode 0 (should match ~68% Gen2_CEM_1Ply)
    eval_res(lib, "Zero_Res_Check", nt_w, cem_w, use_2ply=False, cem_base_scale=cem_base_scale, n_games=300, seed_base=55_000_000)

    gamma = 0.99
    stages = [
        (40_000, 0.05),
        (40_000, 0.025),
        (40_000, 0.012),
        (40_000, 0.006),
    ]
    seed_cursor = 300_000_000
    t0 = time.perf_counter()
    for i, (eps, alpha) in enumerate(stages):
        lib.res_ntuple_train(
            nt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tc_E.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tc_A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cem_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cem_base_scale, eps, 8, seed_cursor, gamma, alpha, 2000,
        )
        seed_cursor += eps
        dt = time.perf_counter() - t0
        chk = eval_res(lib, f"ResStage{i+1}_chk", nt_w, cem_w, use_2ply=False, cem_base_scale=cem_base_scale, n_games=300, seed_base=55_000_000)
        print(f"  Completed {seed_cursor - 300_000_000} episodes in {dt:.1f}s (min={nt_w.min():.2f}, max={nt_w.max():.2f}, nan={np.isnan(nt_w).any()})", flush=True)
        if np.isnan(nt_w).any() or chk["win_rate"] < 0.50:
            raise RuntimeError("Residual TD diverged or dropped unexpectedly; aborting.")

    np.save(WEIGHTS_DIR / "res_ntuple7.npy", nt_w)

    # Benchmark Gen 5a (1-ply) and Gen 5b (2-ply Expectimax)
    e5_1ply = eval_res(
        lib, "Gen5a_ResNTuple7_1Ply", nt_w, cem_w,
        use_2ply=False, cem_base_scale=cem_base_scale, n_games=1000, also_endless=True, endless_n=1000,
    )
    save_result(e5_1ply)

    e5_2ply = eval_res(
        lib, "Gen5b_ResNTuple7_Expectimax2", nt_w, cem_w,
        use_2ply=True, cem_base_scale=cem_base_scale, n_games=1000, also_endless=True, endless_n=200,
    )
    save_result(e5_2ply)


if __name__ == "__main__":
    main()
