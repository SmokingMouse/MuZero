from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

BOARD_ROWS = 7
BOARD_COLS = 7
CONNECT_N = 4


@dataclass(frozen=True)
class GameState:
    board: np.ndarray
    current_player: int
    move_count: int
    terminal: bool
    winner: Optional[int]


class Connect4Game:
    action_size = BOARD_COLS
    max_moves = BOARD_ROWS * BOARD_COLS

    def initial_state(self) -> GameState:
        board = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=np.int8)
        return GameState(board=board, current_player=1, move_count=0, terminal=False, winner=None)

    def legal_moves(self, state: GameState) -> List[int]:
        return [col for col in range(BOARD_COLS) if state.board[0, col] == 0]

    def apply_move(self, state: GameState, column: int) -> GameState:
        if column < 0 or column >= BOARD_COLS:
            raise ValueError(f"Column out of bounds: {column}")
        if state.board[0, column] != 0:
            raise ValueError(f"Column is full: {column}")

        board = state.board.copy()
        row = self._find_row(board, column)
        board[row, column] = state.current_player

        winner = self._check_winner(board)
        move_count = state.move_count + 1
        terminal = winner is not None or move_count >= BOARD_ROWS * BOARD_COLS
        if terminal and winner is None:
            winner = 0

        return GameState(
            board=board,
            current_player=-state.current_player,
            move_count=move_count,
            terminal=terminal,
            winner=winner,
        )

    def encode(self, state: GameState) -> np.ndarray:
        current = (state.board == state.current_player).astype(np.float32)
        opponent = (state.board == -state.current_player).astype(np.float32)
        return np.stack([current, opponent], axis=0)

    def outcome_value(self, winner: Optional[int], player: int) -> float:
        if winner is None:
            return 0.0
        if winner == 0:
            return 0.0
        return 1.0 if winner == player else -1.0

    def render(self, state: GameState) -> str:
        symbols = {0: ".", 1: "X", -1: "O"}
        lines = []
        for row in range(BOARD_ROWS):
            line = " ".join(symbols[int(cell)] for cell in state.board[row])
            lines.append(line)
        footer = " ".join(str(col) for col in range(BOARD_COLS))
        return "\n".join(lines + [footer])

    @staticmethod
    def _find_row(board: np.ndarray, column: int) -> int:
        for row in range(BOARD_ROWS - 1, -1, -1):
            if board[row, column] == 0:
                return row
        raise ValueError("Column is full")

    @staticmethod
    def _check_winner(board: np.ndarray) -> Optional[int]:
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                if board[row, col] == 0:
                    continue
                player = board[row, col]
                if Connect4Game._check_dir(board, row, col, 1, 0, player):
                    return int(player)
                if Connect4Game._check_dir(board, row, col, 0, 1, player):
                    return int(player)
                if Connect4Game._check_dir(board, row, col, 1, 1, player):
                    return int(player)
                if Connect4Game._check_dir(board, row, col, 1, -1, player):
                    return int(player)
        return None

    @staticmethod
    def _check_dir(board: np.ndarray, row: int, col: int, dr: int, dc: int, player: int) -> bool:
        end_row = row + dr * (CONNECT_N - 1)
        end_col = col + dc * (CONNECT_N - 1)
        if not (0 <= end_row < BOARD_ROWS and 0 <= end_col < BOARD_COLS):
            return False
        for i in range(CONNECT_N):
            if board[row + dr * i, col + dc * i] != player:
                return False
        return True
