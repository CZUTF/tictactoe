"""Unbeatable 3x3 Tic-Tac-Toe Minimax AI and board utilities."""

from __future__ import annotations

import random
from functools import lru_cache

from backend.config import FLAT_CELL_LABELS

WIN_LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def idx_to_rc(idx: int) -> tuple[int, int]:
    """Convert flat board index (0..8) to (row, col)."""
    if not (0 <= idx <= 8):
        raise ValueError(f"Board index out of range: {idx}")
    return divmod(idx, 3)


def rc_to_label(row: int, col: int) -> str:
    """Return human-readable label A1..C3 for (row, col)."""
    return FLAT_CELL_LABELS[row * 3 + col]


def idx_to_label(idx: int) -> str:
    """Return human-readable label A1..C3 for flat index 0..8."""
    return FLAT_CELL_LABELS[idx]


def check_winner(board: list[str | None]) -> tuple[str | None, tuple[int, int, int] | None]:
    """Return (winner_symbol, winning_line_indices) or (None, None)."""
    for line in WIN_LINES:
        a, b, c = line
        sym = board[a]
        if sym is not None and sym == board[b] and sym == board[c]:
            return sym, line
    return None, None


def is_draw(board: list[str | None]) -> bool:
    """Return True if the board is full with no winner."""
    winner, _ = check_winner(board)
    return winner is None and all(cell is not None for cell in board)


def other_symbol(symbol: str) -> str:
    """Return the opposite symbol ('O' for 'X', 'X' for 'O')."""
    if symbol == "X":
        return "O"
    if symbol == "O":
        return "X"
    raise ValueError(f"Invalid symbol: {symbol!r}")


@lru_cache(maxsize=None)
def _minimax_score(state: tuple[str | None, ...], turn_sym: str, ai_sym: str, depth: int) -> int:
    winner, _ = check_winner(list(state))
    if winner == ai_sym:
        return 10 - depth
    if winner is not None:
        return depth - 10
    if all(cell is not None for cell in state):
        return 0

    next_sym = other_symbol(turn_sym)
    is_max = turn_sym == ai_sym
    best = -100 if is_max else 100

    for idx, val in enumerate(state):
        if val is not None:
            continue
        nxt = state[:idx] + (turn_sym,) + state[idx + 1 :]
        score = _minimax_score(nxt, next_sym, ai_sym, depth + 1)
        if is_max:
            if score > best:
                best = score
        else:
            if score < best:
                best = score
    return best


def choose_best_move(
    board: list[str | None],
    ai_symbol: str,
    randomize_ties: bool = True,
) -> int:
    """Return an optimal move index (0..8) for ai_symbol using Minimax."""
    if len(board) != 9:
        raise ValueError("Board must have 9 cells")
    empty_indices = [i for i, v in enumerate(board) if v is None]
    if not empty_indices:
        raise ValueError("No empty cells left on board")

    winner, _ = check_winner(board)
    if winner is not None:
        raise ValueError("Game already has a winner")

    state = tuple(board)
    next_sym = other_symbol(ai_symbol)

    best_score = -100
    best_moves: list[int] = []
    for idx in empty_indices:
        nxt = state[:idx] + (ai_symbol,) + state[idx + 1 :]
        score = _minimax_score(nxt, next_sym, ai_symbol, 1)
        if score > best_score:
            best_score = score
            best_moves = [idx]
        elif score == best_score:
            best_moves.append(idx)

    if randomize_ties and len(best_moves) > 1:
        return random.choice(best_moves)
    return best_moves[0]
