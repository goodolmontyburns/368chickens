"""Unit tests and differential fuzz verification for game.py vs libengine.so."""

from __future__ import annotations

import ctypes
from pathlib import Path
import random
import sys

from game import ChickensGame, GRID_SIZE, NUM_CELLS


LIB_PATH = Path(__file__).parent / "libengine.so"


class SplitMix64C(ctypes.Structure):
    _fields_ = [("state", ctypes.c_uint64)]


class GameStateC(ctypes.Structure):
    _fields_ = [
        ("board", ctypes.c_uint8 * NUM_CELLS),
        ("remaining", ctypes.c_int32),
        ("c1", ctypes.c_uint8),
        ("c2", ctypes.c_uint8),
        ("is_h", ctypes.c_uint8),
        ("done", ctypes.c_uint8),
        ("won", ctypes.c_uint8),
        ("moves", ctypes.c_int32),
        ("cleared_total", ctypes.c_int32),
    ]


def load_c_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.engine_init_game.argtypes = [
        ctypes.POINTER(GameStateC),
        ctypes.POINTER(SplitMix64C),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.engine_init_game.restype = None

    lib.engine_step.argtypes = [
        ctypes.POINTER(GameStateC),
        ctypes.POINTER(SplitMix64C),
        ctypes.c_int,
    ]
    lib.engine_step.restype = ctypes.c_int
    return lib


def test_placement_mapping():
    g = ChickensGame(seed=1, mode="restart")
    # Horizontal: board[idx] = c1, board[idx+1] = c2
    g.state.piece.c1 = 2
    g.state.piece.c2 = 4
    g.state.piece.is_horizontal = True
    g.step(0)
    assert g.state.board[0] == 2 and g.state.board[1] == 4

    # Vertical: board[idx-6] = c2 (top), board[idx] = c1 (bottom)
    g = ChickensGame(seed=1, mode="restart")
    g.state.piece.c1 = 3
    g.state.piece.c2 = 1
    g.state.piece.is_horizontal = False
    g.step(6)
    assert g.state.board[0] == 1 and g.state.board[6] == 3


def test_line_clears_and_no_gravity():
    # Horizontal + Vertical intersection clears 5 (shared cell counted once)
    g = ChickensGame(seed=42, mode="restart")
    # Place 1s at (0,0)=0, (1,0)=1, (2,1)=8, (2,2)=14, plus unrelated tile at (0,5)=30
    b = g.state.board
    b[0] = 1
    b[1] = 1
    b[8] = 1
    b[14] = 1
    b[30] = 3
    # Drop horizontal at idx=2: fills 2=(2,0) and 3=(3,0) with c1=1, c2=2
    g.state.piece.c1 = 1
    g.state.piece.c2 = 2
    g.state.piece.is_horizontal = True
    cleared = g.step(2)
    assert cleared == 5, f"Expected 5 cleared, got {cleared}"
    # Cells 0,1,2,8,14 must be 0; cell 3 must remain 2; cell 30 must remain 3 (no gravity!)
    for idx in (0, 1, 2, 8, 14):
        assert b[idx] == 0
    assert b[3] == 2
    assert b[30] == 3

    # Diagonals and 2x2 blocks must NOT clear
    b2 = [0] * 36
    b2[0] = 1
    b2[7] = 1
    b2[14] = 1  # diagonal
    b2[20] = 2
    b2[21] = 2
    b2[26] = 2
    b2[27] = 2  # 2x2 block
    assert ChickensGame.find_clears(b2) == []

    # 6-in-a-row clears all 6
    b3 = [0] * 36
    for x in range(6):
        b3[x] = 4
    assert ChickensGame.find_clears(b3) == [0, 1, 2, 3, 4, 5]


def test_auto_flip_and_checkerboard_gameover():
    g = ChickensGame(seed=1, mode="restart")
    # Fill entire board except two adjacent horizontal cells 0 and 1
    g.state.board = [1] * NUM_CELLS
    g.state.board[0] = 0
    g.state.board[1] = 0
    # Vertical has 0 legal moves, horizontal has 1 (idx=0)
    assert g.legal_moves(True) == [0]
    assert g.legal_moves(False) == []
    # Force add_piece: regardless of random orientation, must settle on is_horizontal=True
    assert g._add_piece() is True
    assert g.state.piece.is_horizontal is True

    # Now make pure checkerboard: 18 empty cells, 0 legal H or V moves -> game over
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            g.state.board[y * 6 + x] = 1 if (x + y) % 2 == 1 else 0
    assert g._add_piece() is False
    assert g.state.done is True
    assert g.state.won is False


def test_initial_mode_and_immediate_win():
    g = ChickensGame(seed=123, mode="initial", target=3)
    assert g.state.board[14] == 1 and g.state.board[15] == 1
    assert g.state.piece.c1 == 1 and g.state.piece.c2 == 2 and not g.state.piece.is_horizontal
    # Dropping at idx=13 (fills 7=c2=2, 13=c1=1) lines up 13,14,15 -> clears 3 -> instant WIN!
    cleared = g.step(13)
    assert cleared == 3
    assert g.state.done is True
    assert g.state.won is True
    assert g.state.remaining == 0


def test_differential_fuzz_against_c():
    lib = load_c_lib()
    py_rng = random.Random(999)
    for game_idx in range(200):
        seed = game_idx + 1
        mode = "initial" if (game_idx % 5 == 0) else "restart"
        mode_int = 1 if mode == "initial" else 0
        target = 368

        g = ChickensGame(seed=seed, mode=mode, target=target)
        gs_c = GameStateC()
        rng_c = SplitMix64C()
        lib.engine_init_game(ctypes.byref(gs_c), ctypes.byref(rng_c), seed, mode_int, target)

        while not g.state.done:
            assert list(gs_c.board) == g.state.board
            assert gs_c.remaining == g.state.remaining
            assert gs_c.done == int(g.state.done)
            assert gs_c.won == int(g.state.won)
            assert gs_c.c1 == g.state.piece.c1
            assert gs_c.c2 == g.state.piece.c2
            assert gs_c.is_h == int(g.state.piece.is_horizontal)

            moves = g.legal_moves()
            action = py_rng.choice(moves)
            cl_py = g.step(action)
            cl_c = lib.engine_step(ctypes.byref(gs_c), ctypes.byref(rng_c), action)
            assert cl_py == cl_c

        assert list(gs_c.board) == g.state.board
        assert gs_c.remaining == g.state.remaining
        assert gs_c.done == int(g.state.done)
        assert gs_c.won == int(g.state.won)
        assert gs_c.moves == g.state.moves
        assert gs_c.cleared_total == g.state.cleared_total


if __name__ == "__main__":
    test_placement_mapping()
    test_line_clears_and_no_gravity()
    test_auto_flip_and_checkerboard_gameover()
    test_initial_mode_and_immediate_win()
    test_differential_fuzz_against_c()
    print("ALL TESTS PASSED (including 200-game differential fuzz vs libengine.so)")
