"""Exact pure-Python reference implementation of 368 Chickens (368chickens.com)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple


GRID_SIZE = 6
NUM_CELLS = GRID_SIZE * GRID_SIZE
NUM_TYPES = 4
DEFAULT_TARGET = 368


class SplitMix64:
    """Deterministic 64-bit PRNG matching the C engine for differential testing."""

    def __init__(self, seed: int = 1) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_piece_raw(self) -> Tuple[int, int, bool]:
        """Draw (c1, c2, is_horizontal) uniformly, using top bits cleanly."""
        r = self.next_u64()
        c1 = ((r >> 16) & 3) + 1
        c2 = ((r >> 20) & 3) + 1
        is_h = bool((r >> 24) & 1)
        return c1, c2, is_h


@dataclass
class Piece:
    c1: int
    c2: int
    is_horizontal: bool


@dataclass
class GameState:
    board: List[int] = field(default_factory=lambda: [0] * NUM_CELLS)
    remaining: int = DEFAULT_TARGET
    piece: Optional[Piece] = None
    done: bool = False
    won: bool = False
    moves: int = 0
    cleared_total: int = 0


class ChickensGame:
    """Exact replica of 368chickens.com game mechanics."""

    def __init__(
        self,
        seed: int = 1,
        mode: str = "restart",
        target: int = DEFAULT_TARGET,
    ) -> None:
        if mode not in ("restart", "initial"):
            raise ValueError(f"Unknown mode: {mode}")
        self.rng = SplitMix64(seed)
        self.mode = mode
        self.target = target
        self.state = GameState(remaining=target)
        self.reset(seed=seed, mode=mode, target=target)

    def reset(
        self,
        seed: Optional[int] = None,
        mode: Optional[str] = None,
        target: Optional[int] = None,
    ) -> GameState:
        if seed is not None:
            self.rng = SplitMix64(seed)
        if mode is not None:
            self.mode = mode
        if target is not None:
            self.target = target

        board = [0] * NUM_CELLS
        self.state = GameState(board=board, remaining=self.target)
        if self.mode == "initial":
            # Squares 14 and 15 start filled with type 1 ("0%"),
            # and initial piece is vertical (first="0%"=1, second="25%"=2).
            board[14] = 1
            board[15] = 1
            self.state.piece = Piece(c1=1, c2=2, is_horizontal=False)
        else:
            self._add_piece()
        return self.state

    def validate(self, idx: int, is_horizontal: bool) -> bool:
        b = self.state.board
        if idx < 0 or idx >= NUM_CELLS:
            return False
        if is_horizontal:
            return (idx % GRID_SIZE) != (GRID_SIZE - 1) and b[idx] == 0 and b[idx + 1] == 0
        else:
            return idx >= GRID_SIZE and b[idx] == 0 and b[idx - GRID_SIZE] == 0

    def legal_moves(self, is_horizontal: Optional[bool] = None) -> List[int]:
        if self.state.done or self.state.piece is None:
            return []
        is_h = self.state.piece.is_horizontal if is_horizontal is None else is_horizontal
        return [i for i in range(NUM_CELLS) if self.validate(i, is_h)]

    def _add_piece(self) -> bool:
        c1, c2, is_h = self.rng.next_piece_raw()
        if any(self.validate(i, is_h) for i in range(NUM_CELLS)):
            self.state.piece = Piece(c1=c1, c2=c2, is_horizontal=is_h)
            return True
        is_h = not is_h
        if any(self.validate(i, is_h) for i in range(NUM_CELLS)):
            self.state.piece = Piece(c1=c1, c2=c2, is_horizontal=is_h)
            return True
        self.state.piece = None
        self.state.done = True
        self.state.won = False
        return False

    def step(self, idx: int) -> int:
        """Place current piece at anchor idx, clear lines, advance piece. Returns cleared count."""
        if self.state.done or self.state.piece is None:
            raise RuntimeError("Game is already over")
        p = self.state.piece
        if not self.validate(idx, p.is_horizontal):
            raise ValueError(f"Illegal move idx={idx} for is_horizontal={p.is_horizontal}")

        b = self.state.board
        if p.is_horizontal:
            b[idx] = p.c1
            b[idx + 1] = p.c2
        else:
            b[idx - GRID_SIZE] = p.c2
            b[idx] = p.c1

        self.state.moves += 1
        to_clear = self.find_clears(b)
        cleared = len(to_clear)
        if cleared > 0:
            for ci in to_clear:
                b[ci] = 0
            self.state.cleared_total += cleared
            self.state.remaining -= cleared
            if self.state.remaining <= 0:
                self.state.remaining = 0
                self.state.done = True
                self.state.won = True
                self.state.piece = None
                return cleared

        self._add_piece()
        return cleared

    @staticmethod
    def find_clears(board: List[int]) -> List[int]:
        """Exact replica of the JS line scan (horizontal & vertical runs >= 3)."""
        to_clear = set()
        for i in range(NUM_CELLS):
            val = board[i]
            if val == 0:
                continue
            x = i % GRID_SIZE
            y = i // GRID_SIZE
            for dx, dy in ((1, 0), (0, 1)):
                line = [i]
                for step in range(1, GRID_SIZE):
                    nx = x + dx * step
                    ny = y + dy * step
                    if nx < 0 or nx >= GRID_SIZE or ny < 0 or ny >= GRID_SIZE:
                        break
                    ni = ny * GRID_SIZE + nx
                    if board[ni] != val:
                        break
                    line.append(ni)
                if len(line) >= 3:
                    to_clear.update(line)
        return sorted(to_clear)


def play_game(
    policy: Callable[[GameState, List[int]], int],
    seed: int = 1,
    mode: str = "restart",
    target: int = DEFAULT_TARGET,
) -> GameState:
    game = ChickensGame(seed=seed, mode=mode, target=target)
    while not game.state.done:
        moves = game.legal_moves()
        action = policy(game.state, moves)
        game.step(action)
    return game.state
