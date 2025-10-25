import numpy as np
from features.feature_groups import FeatureGroup
import chess

from utils.board_utils import board_to_bitboards


class SolverColorFeature(FeatureGroup):
    """Returns 1 if solver color is white and -1 otherwise."""

    def __init__(self):
        self.name = "solver_color_feature"
        self.dtype = np.float32
        self.shape: tuple[int] = (1,)

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        return 1.0 if boards[1].turn == chess.WHITE else -1.0


class CastlingRightsFeatures(FeatureGroup):
    """Return array of 4 values where each has value 0 if castling right is not present and 1 otherwise."""

    def __init__(self):
        self.name = "castling_right_features"
        self.dtype = np.float32
        self.shape: tuple[int] = (4,)

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        board = boards[1]
        return np.array(
            [
                board.has_kingside_castling_rights(chess.WHITE),
                board.has_queenside_castling_rights(chess.WHITE),
                board.has_kingside_castling_rights(chess.BLACK),
                board.has_queenside_castling_rights(chess.BLACK),
            ],
            dtype=self.dtype,
        )


class BitboardFeatures(FeatureGroup):
    """
    Encode 13 board positions as 12x8x8 bitboards and 0 fills shorter sequences.

    Each position is represented as a 12-channel tensor:
    - Channels 0-5: White pieces (P, N, B, R, Q, K)
    - Channels 6-11: Black pieces (p, n, b, r, q, k)

    """

    def __init__(self):
        self.name = f"bitboard_features"
        self.dtype = np.float32
        self.shape = (13, 12, 8, 8)

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> np.ndarray:
        bitboard_array = np.zeros(self.shape, dtype=self.dtype)

        # Only encode available boards
        num_boards = min(len(boards), self.max_positions)

        for board_index in range(num_boards):
            bitboard_array[board_index] = board_to_bitboards(boards[board_index])

        return bitboard_array


class BitboardFeatures_v2(FeatureGroup):
    """
    Encode 17 board positions as 12x8x8 bitboards and 0 fills shorter sequences.

    Each position is represented as a 12-channel tensor:
    - Channels 0-5: White pieces (P, N, B, R, Q, K)
    - Channels 6-11: Black pieces (p, n, b, r, q, k)

    """

    def __init__(self):
        self.name = f"bitboard_features_v2"
        self.dtype = np.float32
        self.shape = (17, 12, 8, 8)

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> np.ndarray:
        bitboard_array = np.zeros(self.shape, dtype=self.dtype)

        # Only encode available boards
        num_boards = min(len(boards), self.max_positions)

        for board_index in range(num_boards):
            bitboard_array[board_index] = board_to_bitboards(boards[board_index])

        return bitboard_array
