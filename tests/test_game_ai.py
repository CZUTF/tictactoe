"""Exhaustive tests for unbeatable Minimax Tic-Tac-Toe AI."""

from __future__ import annotations

import pytest

from backend.game_ai import WIN_LINES, check_winner, choose_best_move, is_draw


def test_check_winner_all_lines() -> None:
    for sym in ("X", "O"):
        for line in WIN_LINES:
            board: list[str | None] = [None] * 9
            for idx in line:
                board[idx] = sym
            w, wl = check_winner(board)
            assert w == sym
            assert wl == line


def test_draw_detection() -> None:
    board = ["X", "O", "X", "X", "O", "O", "O", "X", "X"]
    w, wl = check_winner(board)
    assert w is None and wl is None
    assert is_draw(board) is True


@pytest.mark.parametrize("human_sym,ai_sym", [("X", "O"), ("O", "X")])
def test_minimax_never_loses_exhaustive(human_sym: str, ai_sym: str) -> None:
    """Explore EVERY legal human move sequence; AI must never lose a single branch."""
    outcomes = {"ai_win": 0, "draw": 0, "human_win": 0}

    def dfs(board: list[str | None]) -> None:
        w, _ = check_winner(board)
        if w == ai_sym:
            outcomes["ai_win"] += 1
            return
        if w == human_sym:
            outcomes["human_win"] += 1
            return
        if is_draw(board):
            outcomes["draw"] += 1
            return

        for cell in range(9):
            if board[cell] is not None:
                continue
            nxt = list(board)
            nxt[cell] = human_sym
            w2, _ = check_winner(nxt)
            if w2 == human_sym:
                outcomes["human_win"] += 1
                continue
            if is_draw(nxt):
                outcomes["draw"] += 1
                continue
            ai_cell = choose_best_move(nxt, ai_sym, randomize_ties=False)
            nxt[ai_cell] = ai_sym
            dfs(nxt)

    dfs([None] * 9)
    assert outcomes["human_win"] == 0
    assert outcomes["ai_win"] + outcomes["draw"] > 0
