import chess
import numpy as np
from features.feature import Feature
from features.feature_groups import FeatureGroup


class HasPromotionMove(Feature):
    name = "has_promotion_move"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        for move in moves[1::2]:
            if move.promotion is not None:
                return True
        return False


class HasUnderPromotionMove(Feature):
    name = "has_under_promotion_move"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        for move in moves[1::2]:
            if move.promotion is not None and move.promotion == chess.KNIGHT:
                return True
        return False


class HasCastlingMove(Feature):
    name = "has_castling_move"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        for move, board in zip(moves[1::2], boards[1::2]):
            if board.is_castling(move):
                return True
        return False


class HasEnPassantMove(Feature):
    name = "has_en_passant_move"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        for move, board in zip(moves[1::2], boards[1::2]):
            if board.is_en_passant(move):
                return True
        return False


class HasAttackOnF2F7(Feature):
    name = "has_attack_on_f2_or_f7_move"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        cpu_color = boards[0].turn
        for move, board in zip(moves[1::2], boards[1::2]):
            if board.piece_at(move.from_square) == None or move.to_square not in [
                chess.F2,
                chess.F7,
            ]:
                continue
            king = board.piece_at(chess.E8 if move.to_square == chess.F7 else chess.E1)
            if (
                king is not None
                and king.piece_type == chess.KING
                and king.color == cpu_color
            ):
                return True
        return False


class MotifFeatures(FeatureGroup):
    def __init__(self):
        self.name = "motif_features"
        self.dtype = np.float32
        self.features = [
            HasPromotionMove(),
            HasUnderPromotionMove(),
            HasCastlingMove(),
            HasEnPassantMove(),
            HasAttackOnF2F7(),
        ]
        self.shape: tuple[int] = (len(self.features),)

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        results = [float(feature.compute(boards, moves)) for feature in self.features]
        return np.array(results, dtype=self.dtype)
