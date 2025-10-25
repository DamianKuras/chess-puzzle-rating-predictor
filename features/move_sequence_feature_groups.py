import chess
import numpy as np
from features.feature_groups import FeatureGroup
from utils.board_utils import (
    count_en_prise_pieces,
    count_half_open_files_black,
    count_half_open_files_white,
    count_open_files,
    get_captures_and_checks_count,
    get_material_balance,
    is_double_check,
    is_fork,
    number_of_attacked,
)
from utils.move_utils import (
    is_attacking_move,
    is_pinning_move,
    is_pushing_advanced_pawn,
    is_quiet_move,
)


class LegalMovesCount(FeatureGroup):
    """
    Extracts the count of legal moves available at each position in a chess game sequence.

    Output is truncated to max_positions.
    Output is zero-padded if fewer than max_positions boards are provided.
    """

    def __init__(self, max_positions: int = 13):
        self.name = "moves_count_features"
        self.dtype = np.float32
        self.shape: tuple[int] = (max_positions,)
        self.max_positions = max_positions

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> np.ndarray:
        move_counts = np.zeros((self.max_positions), dtype=np.float32)
        for board_index, board in enumerate(boards):
            if board_index >= self.max_positions:
                break
            move_counts[board_index] = float(board.legal_moves.count())
        return move_counts


class PerMoveFeatures(FeatureGroup):
    """
    Extracts 32 comprehensive features for each move in a game sequence.
    """

    def __init__(self, max_positions: int = 13):
        self.name = "per_move"
        self.scale = True
        self.dtype = np.float32
        self.per_move_count = 32
        self.shape: tuple[int] = (max_positions, self.per_move_count)
        self.max_positions = max_positions

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> np.ndarray:
        solver_color = boards[1].turn
        per_move_features = np.zeros(
            (self.max_positions, self.per_move_count), dtype=np.float32
        )

        num_moves = min(len(moves), self.max_positions)

        for move_index in range(num_moves):
            move = moves[move_index]
            from_square = move.from_square
            to_square = move.to_square
            from_rank, from_file = chess.square_rank(from_square), chess.square_file(
                from_square
            )
            to_rank, to_file = chess.square_rank(to_square), chess.square_file(
                to_square
            )

            pre_move_board = boards[move_index]

            (
                opponent_pieces_attacking_moved_piece_count,
                moved_piece_attacking_opponent_pieces_count,
            ) = number_of_attacked(pre_move_board, move)

            dist_horizontal = abs(to_rank - from_rank)
            dist_vertical = abs(to_file - from_file)
            moved_piece = pre_move_board.piece_at(from_square)
            moved_piece_type = moved_piece.piece_type if moved_piece else 0
            is_capture = pre_move_board.is_capture(move)
            captured_piece_type = (
                pre_move_board.piece_at(to_square).piece_type
                if boards[move_index].piece_at(to_square)
                else 0.0
            )
            is_check = pre_move_board.gives_check(move)
            is_en_passant = pre_move_board.is_en_passant(move)
            is_kingside_castling = pre_move_board.is_kingside_castling(move)
            is_queenside_castling = pre_move_board.is_queenside_castling(move)
            is_solver_move = pre_move_board.turn == solver_color

            feat_array = np.array(
                [
                    to_rank,
                    to_file,
                    from_rank,
                    from_file,
                    dist_horizontal,
                    dist_vertical,
                    moved_piece_type,
                    is_capture,
                    captured_piece_type,
                    is_check,
                    is_en_passant,
                    is_kingside_castling,
                    is_queenside_castling,
                    is_solver_move,
                    pre_move_board.fullmove_number,
                    opponent_pieces_attacking_moved_piece_count,
                    moved_piece_attacking_opponent_pieces_count,
                    pre_move_board.legal_moves.count(),
                    get_captures_and_checks_count(pre_move_board),
                    is_fork(pre_move_board, move),
                    count_en_prise_pieces(pre_move_board, chess.WHITE),
                    count_en_prise_pieces(pre_move_board, chess.BLACK),
                    get_material_balance(pre_move_board, chess.WHITE),
                    get_material_balance(pre_move_board, chess.BLACK),
                    count_open_files(pre_move_board),
                    count_half_open_files_white(pre_move_board),
                    count_half_open_files_black(pre_move_board),
                    is_double_check(pre_move_board, move),
                    is_quiet_move(pre_move_board, move),
                    is_attacking_move(pre_move_board, move),
                    is_pushing_advanced_pawn(pre_move_board, move),
                    is_pinning_move(pre_move_board, move),
                ]
            )

            per_move_features[move_index] = feat_array

        return per_move_features
