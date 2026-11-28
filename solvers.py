"""Python bindings and solver configurations wrapping libengine.so."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


LIB_PATH = Path(__file__).parent / "libengine.so"

NUM_FEATURES = 26
SOLVER_RANDOM = 0
SOLVER_GREEDY = 1
SOLVER_LINEAR_1PLY = 2
SOLVER_EXPECTIMAX_2PLY = 3
SOLVER_EXPECTIMAX_2PLY_BEAM8 = 4

FEATURE_NAMES = [
    "cleared",               # 0: immediate tiles cleared
    "empty_count",           # 1: free cells
    "total_slots",           # 2: valid_h + valid_v
    "min_hv_slots",          # 3: min(valid_h, valid_v)
    "isolated_empties",      # 4: empty cells with 0 empty neighbors
    "deg1_empties",          # 5: empty cells with 1 empty neighbor
    "empty_2x2",             # 6: 2x2 empty blocks
    "parity_imbalance",      # 7: |empty_white - empty_black|
    "live_twos",             # 8: reachable 2-in-a-row threats
    "dead_twos",             # 9: blocked 2-in-a-row threats (completion cell isolated)
    "intersections",         # 10: reachable cells completing H+V lines of same color
    "same_adj",              # 11: adjacent identical color pairs
    "diff_adj",              # 12: adjacent mismatched color pairs
    "clean_lines",           # 13: rows/cols with exactly 1 color present
    "polluted_lines",        # 14: rows/cols with >= 3 distinct colors
    "color_dispersion",      # 15: sum of color bounding-box half-perimeters
    "center_filled",         # 16: filled cells in inner 4x4
    "filled_sq_scaled",      # 17: (36 - empty_count)^2 / 100
    "isolated_sq",           # 18: isolated_empties^2
    "max_empty_comp",        # 19: largest connected component of empty cells
    "colors_with_live_twos", # 20: distinct colors with at least one reachable 2-in-a-row
    "clearable_next_frac",   # 21: exact fraction of 32 next pieces that can clear immediately
    "comp_parity_waste",     # 22: sum of |white - black| across all empty connected components
    "total_slots_inv",       # 23: 1 / (valid_h + valid_v + 1)
    "min_hv_inv",            # 24: 1 / (min(valid_h, valid_v) + 1)
    "color_singles",         # 25: number of colors with count == 1 on board
]

# Hand-crafted domain heuristic (Gen 1)
GEN1_WEIGHTS = np.array([
    3.5,    # 0: cleared
    1.8,    # 1: empty_count
    0.4,    # 2: total_slots
    0.8,    # 3: min_hv_slots
    -12.0,  # 4: isolated_empties
    -1.5,   # 5: deg1_empties
    0.6,    # 6: empty_2x2
    -2.0,   # 7: parity_imbalance
    2.2,    # 8: live_twos
    -2.5,   # 9: dead_twos
    3.0,    # 10: intersections
    0.6,    # 11: same_adj
    -1.4,   # 12: diff_adj
    0.5,    # 13: clean_lines
    -1.2,   # 14: polluted_lines
    -0.5,   # 15: color_dispersion
    -0.6,   # 16: center_filled
    -2.0,   # 17: filled_sq_scaled
    -4.0,   # 18: isolated_sq
    0.4,    # 19: max_empty_comp
    0.0,    # 20: colors_with_live_twos
    0.0,    # 21: clearable_next_frac
    0.0,    # 22: comp_parity_waste
    0.0,    # 23: total_slots_inv
    0.0,    # 24: min_hv_inv
    0.0,    # 25: color_singles
], dtype=np.float64)


def load_engine():
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.engine_run_batch.argtypes = [
        ctypes.c_int,                              # solver_type
        ctypes.c_int,                              # mode (0=restart, 1=initial)
        ctypes.c_int,                              # target
        ctypes.c_double,                           # gamma
        ctypes.POINTER(ctypes.c_double),           # weights
        ctypes.POINTER(ctypes.c_uint64),           # seeds
        ctypes.c_int,                              # n_games
        ctypes.c_int,                              # n_threads
        ctypes.POINTER(ctypes.c_int32),            # out_cleared
        ctypes.POINTER(ctypes.c_int32),            # out_moves
        ctypes.POINTER(ctypes.c_uint8),            # out_won
    ]
    lib.engine_run_batch.restype = None
    return lib


_ENGINE = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = load_engine()
    return _ENGINE


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval (proportions in [0, 1])."""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_batch(
    solver_type: int,
    seeds: np.ndarray,
    weights: Optional[np.ndarray] = None,
    mode: str = "restart",
    target: int = 368,
    gamma: float = 0.99,
    n_threads: int = 16,
) -> Dict[str, np.ndarray]:
    lib = get_engine()
    seeds_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
    n_games = len(seeds_arr)

    if weights is None:
        w_arr = np.zeros(NUM_FEATURES, dtype=np.float64)
    else:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        assert len(w_arr) == NUM_FEATURES

    out_cleared = np.zeros(n_games, dtype=np.int32)
    out_moves = np.zeros(n_games, dtype=np.int32)
    out_won = np.zeros(n_games, dtype=np.uint8)

    mode_int = 1 if mode == "initial" else 0
    lib.engine_run_batch(
        solver_type,
        mode_int,
        target,
        float(gamma),
        w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        seeds_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_games,
        n_threads,
        out_cleared.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_won.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return {
        "cleared": out_cleared,
        "moves": out_moves,
        "won": out_won,
    }
