"""Step 6.1: Failure diagnostics on lost games of Gen3a Exact 2-Ply Expectimax."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import numpy as np

from solvers import FEATURE_NAMES, NUM_FEATURES, SOLVER_EXPECTIMAX_2PLY, run_batch


LIB_PATH = Path(__file__).parent / "libengine.so"


class SplitMix64C(ctypes.Structure):
    _fields_ = [("state", ctypes.c_uint64)]


class GameStateC(ctypes.Structure):
    _fields_ = [
        ("board", ctypes.c_uint8 * 36),
        ("remaining", ctypes.c_int32),
        ("c1", ctypes.c_uint8),
        ("c2", ctypes.c_uint8),
        ("is_h", ctypes.c_uint8),
        ("done", ctypes.c_uint8),
        ("won", ctypes.c_uint8),
        ("moves", ctypes.c_int32),
        ("cleared_total", ctypes.c_int32),
    ]


def main():
    w1 = np.array(json.loads(Path("weights/cem_1ply.json").read_text())["weights"], dtype=np.float64)
    seeds = np.arange(100_000, 101_000, dtype=np.uint64)
    res = run_batch(SOLVER_EXPECTIMAX_2PLY, seeds, weights=w1, target=368, gamma=0.99, n_threads=16)
    lost_seeds = seeds[res["won"] == 0]
    print(f"Total lost out of 1,000: {len(lost_seeds)} (Win368 = {(1000 - len(lost_seeds)) / 10:.2f}%)")

    lib = ctypes.CDLL(str(LIB_PATH))
    lib.engine_init_game.argtypes = [ctypes.POINTER(GameStateC), ctypes.POINTER(SplitMix64C), ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    lib.engine_step.argtypes = [ctypes.POINTER(GameStateC), ctypes.POINTER(SplitMix64C), ctypes.c_int]
    lib.choose_move_expectimax2.argtypes = [ctypes.POINTER(GameStateC), ctypes.POINTER(ctypes.c_double), ctypes.c_double]
    lib.choose_move_expectimax2.restype = ctypes.c_int
    lib.extract_features.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

    w_ptr = w1.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    death_feats = []
    pre5_feats = []
    death_cleared = []
    death_moves = []

    for s in lost_seeds:
        gs = GameStateC()
        rng = SplitMix64C()
        lib.engine_init_game(ctypes.byref(gs), ctypes.byref(rng), int(s), 0, 368)
        hist = []
        while not gs.done:
            f = np.zeros(NUM_FEATURES, dtype=np.float64)
            lib.extract_features(gs.board, 0, f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            hist.append(f)
            mv = lib.choose_move_expectimax2(ctypes.byref(gs), w_ptr, 0.99)
            lib.engine_step(ctypes.byref(gs), ctypes.byref(rng), mv)

        df = np.zeros(NUM_FEATURES, dtype=np.float64)
        lib.extract_features(gs.board, 0, df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        death_feats.append(df)
        pre5_feats.append(hist[-5] if len(hist) >= 5 else hist[0])
        death_cleared.append(gs.cleared_total)
        death_moves.append(gs.moves)

    death_feats = np.array(death_feats)
    pre5_feats = np.array(pre5_feats)
    death_cleared = np.array(death_cleared)
    death_moves = np.array(death_moves)

    print(f"\nLost games cleared_total: mean={death_cleared.mean():.1f}, median={np.median(death_cleared):.0f}, "
          f"min={death_cleared.min()}, p25={np.percentile(death_cleared, 25):.0f}, p75={np.percentile(death_cleared, 75):.0f}, max={death_cleared.max()}")
    print(f"  Lost with >=300 cleared: {(death_cleared >= 300).sum()}/{len(lost_seeds)} ({(death_cleared >= 300).mean()*100:.1f}%)")
    print(f"  Lost with <100 cleared:  {(death_cleared < 100).sum()}/{len(lost_seeds)} ({(death_cleared < 100).mean()*100:.1f}%)")
    print(f"Lost games moves: mean={death_moves.mean():.1f}, median={np.median(death_moves):.0f}")

    idx_map = {n: i for i, n in enumerate(FEATURE_NAMES)}
    print("\nBoard stats at LOSS vs 5 MOVES BEFORE LOSS (mean across lost games):")
    for key in [
        "empty_count", "total_slots", "isolated_empties", "deg1_empties",
        "parity_imbalance", "comp_parity_waste", "live_twos", "dead_twos",
        "colors_with_live_twos", "clearable_next_frac", "diff_adj", "polluted_lines",
    ]:
        k = idx_map[key]
        print(f"  {key:24s}: 5-before={pre5_feats[:, k].mean():6.2f}  ->  at-loss={death_feats[:, k].mean():6.2f}")


if __name__ == "__main__":
    main()
