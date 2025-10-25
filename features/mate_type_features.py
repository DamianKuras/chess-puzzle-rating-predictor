import chess
import numpy as np
from features.feature import Feature
from features.feature_groups import FeatureGroup
from utils.board_utils import attacker_pieces, in_corner, is_king_blocked
import polars as pl


class MateFeatureBase(Feature):
    def get_solver_color(self, boards: list[chess.Board]) -> chess.Color:
        return boards[1].turn

    def get_cpu_color(self, boards: list[chess.Board]) -> chess.Color:
        return boards[0].turn

    def is_checkmate(self, boards: list[chess.Board]) -> bool:
        last_board_state = boards[-1]
        return last_board_state.is_checkmate()

    def compute(self, boards, moves):
        if not self.is_checkmate(boards):
            return False
        else:
            return self.evaluate_mate(boards, moves)

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        """Override this method in subclasses to implement specific mate detection logic."""
        raise NotImplementedError


class IsMate(MateFeatureBase):
    name = "is_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        """At this point, checkmate is already validated by the template method."""
        return True


def get_last_moved_piece_type(
    boards: list[chess.Board], moves: list[chess.Move]
) -> chess.PieceType:
    last_board_state = boards[-1]
    last_move = moves[-1]
    return last_board_state.piece_at(last_move.to_square).piece_type


class IsSmotheredMate(MateFeatureBase):
    """
    Detect if the final position is a smothered mate.

    Smothered mate occurs when:
    - King can't move due to being blocked
    - King is mated by knight.
    """

    name = "is_smothered_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        last_board_state = boards[-1]
        cpu_color = self.get_cpu_color(boards)
        king_sq = last_board_state.king(cpu_color)

        if not is_king_blocked(last_board_state, cpu_color, king_sq):
            return False

        if not (get_last_moved_piece_type(boards, moves) == chess.KNIGHT):
            return False
        return True


class IsDovetailMate(MateFeatureBase):
    """
    Detect if the final position is a dovetail mate.

    Dovetail mate occurs when:
    - King is trapped by two of its own piece.
    - Queen delivers the checkmate one square diagonally from the mated king.
    """

    name = "is_dovetail_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        last_board_state = boards[-1]
        cpu_color = self.get_cpu_color(boards)
        king_sq = last_board_state.king(cpu_color)

        # King can't be on edge.
        if chess.square_file(king_sq) in [0, 7] or chess.square_rank(king_sq) in [
            0,
            7,
        ]:
            return False
        # Queen must be the last moved piece on a diagonal square adjacent to king.
        last_move = moves[-1]
        queen_square = last_move.to_square
        if (
            not last_board_state.piece_type_at(queen_square) == chess.QUEEN
            or chess.square_file(queen_square) == chess.square_file(king_sq)
            or chess.square_rank(queen_square) == chess.square_rank(king_sq)
            or chess.square_distance(queen_square, king_sq) > 1
        ):
            return False

        # Count empty squares adjacent to king that are attacked by queen.
        adjacent = [
            s
            for s in chess.SquareSet(chess.BB_ALL)
            if chess.square_distance(s, king_sq) == 1
        ]
        empty_attacked_count = 0
        for square in adjacent:
            if square == queen_square:
                continue
            if last_board_state.piece_at(square) is None and (
                square in last_board_state.attacks(queen_square)
            ):
                empty_attacked_count += 1
        return empty_attacked_count == 5


class IsBodenMate(MateFeatureBase):
    """
    Detect if the final position is a boden mate.

    Boden mate occurs when:
    - King is mated by two bishops on adjacent diagonals
    - Bishops control all escape squares around the king
    """

    name = "is_boden_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        last_board_state = boards[-1]
        cpu_color = self.get_cpu_color(boards)
        king_sq = last_board_state.king(cpu_color)
        solver_color = self.get_cpu_color(boards)
        bishop_squares = list(last_board_state.pieces(chess.BISHOP, solver_color))

        # Bodens mate needs two bishops.
        if len(bishop_squares) < 2:
            return False

        # All squares around king must be attacked only by bishops.
        nearby_squares = [
            s
            for s in chess.SquareSet(chess.BB_ALL)
            if chess.square_distance(s, king_sq) < 2
        ]
        for square in nearby_squares:
            attackers = attacker_pieces(last_board_state, solver_color, square)
            if not all(p.piece_type == chess.BISHOP for p in attackers):
                return False

        # Bishops must be on opposite sides of the king's file.
        king_file = chess.square_file(king_sq)
        bishop_left = chess.square_file(bishop_squares[0]) < king_file
        bishop_right = chess.square_file(bishop_squares[1]) > king_file

        if not (bishop_left and bishop_right or not bishop_left and not bishop_right):
            return False

        # At least 2 bishops must be attacking squares around the king.
        involved_bishops = set()
        for square in [
            s
            for s in chess.SquareSet(chess.BB_ALL)
            if chess.square_distance(s, king_sq) <= 1
        ]:
            for attacker_square in last_board_state.attackers(solver_color, square):
                piece = last_board_state.piece_at(attacker_square)
                if piece.piece_type == chess.BISHOP:
                    involved_bishops.add(attacker_square)

        return len(involved_bishops) >= 2


class IsArabianMate(MateFeatureBase):
    """Detect if the final position is an arabian mate."""

    name = "is_arabian_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        last_board_state = boards[-1]
        cpu_color = self.get_cpu_color(boards)
        solver_color = self.get_solver_color(boards)
        last_move = moves[-1]
        king_square = last_board_state.king(cpu_color)

        if not in_corner(king_square):
            return False
        if not get_last_moved_piece_type(boards, moves) == chess.ROOK:
            return False
        # Verify Rook giving mate Adjacent to king
        if not chess.square_distance(last_move.to_square, king_square) == 1:
            return False
        # Knight need to be 2 squares diagonally away from mated king.
        for knight_square in last_board_state.attackers(
            solver_color, last_move.to_square
        ):
            piece = last_board_state.piece_at(knight_square)
            if piece is None or piece.piece_type != chess.KNIGHT:
                continue
            rank_distance = abs(
                chess.square_rank(knight_square) - chess.square_rank(king_square)
            )
            file_distance = abs(
                chess.square_file(knight_square) - chess.square_file(king_square)
            )

            if rank_distance == 2 and file_distance == 2:
                return True

        return False


class IsHookMate(MateFeatureBase):
    """Detects hook mate pattern: Rook defended by Knight, knight defended by Pawn."""

    name = "is_hook_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        last_board_state = boards[-1]
        cpu_color = self.get_cpu_color(boards)
        solver_color = self.get_solver_color(boards)
        king_sq = last_board_state.king(cpu_color)
        last_move = moves[-1]
        # Check if a rook just moved adjacent to the enemy king
        if not (
            get_last_moved_piece_type(boards, moves) == chess.ROOK
            and chess.square_distance(last_move.to_square, king_sq) == 1
        ):
            return False
        # Verify that rook is defended by knight adjacent to king.
        for rook_defender_square in last_board_state.attackers(
            solver_color, last_move.to_square
        ):
            defender = last_board_state.piece_at(rook_defender_square)
            if (
                defender
                and defender.piece_type == chess.KNIGHT
                and chess.square_distance(rook_defender_square, king_sq) == 1
            ):
                # Verify the knight is defended by a pawn.
                for knight_defender_square in last_board_state.attackers(
                    solver_color, rook_defender_square
                ):
                    pawn = last_board_state.piece_at(knight_defender_square)
                    if pawn and pawn.piece_type == chess.PAWN:
                        return True
        return False


class IsAnastasiaMate(MateFeatureBase):
    """
    Detects Anastasia's mate pattern: Queen/Rook on king's file with knight and blocker.
    Anastasia's mate occurs when:
    - King is on the edge file (a or h) but not on the back rank
    - A queen or rook delivers checkmate on the same file as the king
    - A friendly piece blocks the king's escape to the adjacent file
    """

    name = "is_anastasia_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        last_board_state = boards[-1]
        cpu_color = self.get_cpu_color(boards)
        solver_color = self.get_solver_color(boards)
        king_sq = last_board_state.king(cpu_color)
        last_move = moves[-1]
        # Verify king is on edge file but not on back rank.
        if not (
            chess.square_file(king_sq) in [0, 7]
            and chess.square_rank(king_sq) not in [0, 7]
        ):
            return False

        # Verify queen/rook delivering mate on the same file as king.
        if not (
            chess.square_file(last_move.to_square) == chess.square_file(king_sq)
            and last_board_state.piece_type_at(last_move.to_square)
            in [chess.QUEEN, chess.ROOK]
        ):
            return False

        # Normalize board position so king is on a-file
        if chess.square_file(king_sq) != 0:
            last_board_state.apply_transform(chess.flip_horizontal)

        king_sq = last_board_state.king(cpu_color)
        blocker = last_board_state.piece_at(
            king_sq + 1
        )  # Blocker piece right to the king on a file.

        # Verify blocker piece is cpu color
        if not (blocker is not None and blocker.color == cpu_color):
            return False

        # Verify knight is 3 squares to the right of the king.
        knight = last_board_state.piece_at(king_sq + 3)
        if (
            knight is not None
            and knight.color == solver_color
            and knight.piece_type == chess.KNIGHT
        ):
            return True
        return False


class IsBackRankMate(MateFeatureBase):
    """
    Detects Back rank mate pattern: Queen/Rook delivering checkmate to the king.
    Back rank mate occurs when:
    - King is on back rank.
    - King cant leave back rank as it is blocked by its own pieces.
    - The checking piece is on the back rank.
    """

    name = "is_back_rank_mate"

    def evaluate_mate(self, boards: list[chess.Board], moves: list[chess.Move]) -> bool:
        last_board_state = boards[-1]

        cpu_color = self.get_cpu_color(boards)
        solver_color = self.get_solver_color(boards)
        king_sq = last_board_state.king(cpu_color)
        # Verify king is on back rank.
        back_rank = 7 if cpu_color == chess.BLACK else 0
        if chess.square_rank(king_sq) != back_rank:
            return False

        # Get all potential escape squares (forward and diagonal).
        squares = chess.SquareSet()
        front_offset = -8 if cpu_color == chess.BLACK else 8
        front_square = king_sq + front_offset
        if 0 <= front_square < 64:
            squares.add(front_square)

        file_ = chess.square_file(king_sq)
        if cpu_color == chess.BLACK:
            squares.add(king_sq - 7) if file_ < 7 else None
            squares.add(king_sq - 9) if file_ > 0 else None
        else:
            squares.add(king_sq + 9) if file_ < 7 else None
            squares.add(king_sq + 7) if file_ > 0 else None

        # Verify all escape squares are unavailable
        for square in squares:
            piece = last_board_state.piece_at(square)

            # Empty square check.
            if piece is None:
                if not last_board_state.is_attacked_by(solver_color, square):
                    return False  # Safe escape route exists.
                continue

            # Enemy piece check.
            if piece.color == solver_color:
                if not last_board_state.is_attacked_by(solver_color, square):
                    return False  # Can capture undefended piece.

        # Verify checking piece is on the back rank.
        return any(
            chess.square_rank(checker) == back_rank
            for checker in last_board_state.checkers()
        )


class MateFeatures(FeatureGroup):
    def __init__(self):
        self.name = "mate_features"
        self.dtype = np.float32
        self.features = [
            IsMate(),
            IsSmotheredMate(),
            IsDovetailMate(),
            IsBodenMate(),
            IsArabianMate(),
            IsHookMate(),
            IsAnastasiaMate(),
            IsBackRankMate(),
        ]
        self.shape: tuple[int] = (len(self.features),)

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        return [np.float32(feature.compute(boards, moves)) for feature in self.features]
