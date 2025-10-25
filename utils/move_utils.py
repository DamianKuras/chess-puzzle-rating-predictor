import chess

from utils.board_utils import get_material_balance


def is_pushing_advanced_pawn(board: chess.Board, move: chess.Move) -> bool:
    """Check if a move advances a pawn to an advanced square.

    An advanced pawn is one that is one square from promotion or promoting.
    Args:
        board (chess.Board): The chess board state before the move.
        move (chess.Move):  The move to evaluate.

    Returns:
        bool: True if the move pushes a pawn to an advanced rank, False otherwise.
    """
    from_square: chess.Square = move.from_square
    to_rank: int = chess.square_rank(move.to_square)
    if board.piece_at(from_square) is None:
        return False
    return (
        True
        if (
            board.piece_at(from_square).piece_type == chess.PAWN
            and (to_rank < 2 or to_rank > 5)
        )
        else False
    )


def is_double_check(board: chess.Board, move: chess.Move):
    """Check if a move results in a double check.

    A double check occurs when a move simultaneously attacks the opponent's king
    from two pieces.

    Args:
        board (chess.Board): The chess board state before the move.
        move (chess.Move): The move to evaluate.

    Returns:
        _type_: True if the move results in double check, False otherwise.
    """
    board_next = board.copy()
    board_next.push(move)
    checkers_count = len(board_next.checkers())
    if checkers_count == 2:
        return True
    return False


def is_pinning_move(board: chess.Board, move: chess.Move):
    """Check if a move results in pinning an opponent's piece to their king.

    Args:
        board (chess.Board): The chess board state before the move.
        move (chess.Move): The move to evaluate.

    Returns:
        _type_: True if the move pins any opponent piece to their king, False otherwise.
    """
    board_next = board.copy()
    board_next.push(move)
    color = board_next.turn
    for square in chess.SQUARES:
        if board_next.is_pinned(color, square):
            return True
    return False


def sacrifice_value(initial_board: chess.Board, board_after_move: chess.Board) -> int:
    """Calculate the material sacrificed by a move.

    Compares the material balance before and after a move. Returns 0 if material
    is maintained or gained; otherwise returns the centipawn value of material lost.

    Args:
        initial_board (chess.Board): The board state before the move.
        board_after_move (chess.Board): The board state after the move.

    Returns:
        int: The value of material sacrificed in centipawns (0 if no sacrifice or material gained).
    """
    color = initial_board.turn
    initial_material = get_material_balance(initial_board, color)
    after_move_material = get_material_balance(board_after_move, color)

    return (
        0
        if after_move_material >= initial_material
        else initial_material - after_move_material
    )


def is_discovered_attack(
    initial_board: chess.Board, move: chess.Move, board_after_move: chess.Board
) -> bool:
    """Check if a move creates a discovered attack on an opponent's piece.

    A discovered attack occurs when moving a piece uncovers an attack from another
    piece that now attacks any extra piece.


    Args:
        initial_board (chess.Board): The board state before the move.
        move (chess.Move): The move being evaluated.
        board_after_move (chess.Board): The board state after the move.

    Returns:
        bool: True if the move creates a discovered attack on a non-pawn opponent piece, False otherwise.
    """
    color = initial_board.turn
    opponent_color = not color
    sliders = (
        board_after_move.pieces(chess.QUEEN, color)
        | board_after_move.pieces(chess.ROOK, color)
        | board_after_move.pieces(chess.BISHOP, color)
    )
    for slider_square in sliders:
        if slider_square == move.from_square:
            continue  # Skip the moved piece.
        new_attacks = board_after_move.attacks(slider_square)
        original_attacks = initial_board.attacks(slider_square)
        new_attacks: chess.SquareSet = new_attacks - original_attacks
        for square in new_attacks:
            if (
                board_after_move.piece_at(square) is not None
                and board_after_move.piece_at(square).color == opponent_color
                and board_after_move.piece_at(square).piece_type != chess.PAWN
            ):
                return True
    return False


def is_attacking_move(initial_board: chess.Board, move: chess.Move) -> bool:
    """Check if a move attacks new opponent pieces without being a capture or check.

    An attacking move is a quiet move (not a capture or check) where the moving piece
    gains attack on at least one new opponent piece compared to its pre-move position.

    Args:
        initial_board (chess.Board): The board state before the move.
        move (chess.Move): The move to evaluate.

    Returns:
        bool: True if the move attacks new opponent pieces, False otherwise.
    """
    board_after_move: chess.Board = initial_board.copy()
    board_after_move.push(move)
    if board_after_move.is_capture(move) or board_after_move.gives_check(move):
        return False
    initial_square = move.from_square
    final_square = move.to_square
    color = initial_board.turn
    opponent_color = not color

    initial_attacks = initial_board.attacks(initial_square)
    initial_attacked_opponent_squares = set()
    for sq in initial_attacks:
        if initial_board.color_at(sq) == opponent_color:
            initial_attacked_opponent_squares.add(sq)

    final_attacks = board_after_move.attacks(final_square)
    final_attacked_opponent_squares = set()
    for sq in final_attacks:
        if board_after_move.color_at(sq) == opponent_color:
            final_attacked_opponent_squares.add(sq)

    return len(final_attacked_opponent_squares - initial_attacked_opponent_squares) > 0


def is_quiet_move(initial_board: chess.Board, move: chess.Move) -> bool:
    """Check if a move is quiet.

    A quiet move is one that does not capture material, deliver check, leave the king
    in check, push an advanced pawn toward promotion, or attack new opponent pieces.

    Args:
        initial_board (chess.Board): The board state before the move.
        move (chess.Move): The move to evaluate.

    Returns:
        bool: True if the move is quiet (non-forcing), False otherwise.
    """
    if initial_board.gives_check(move) or initial_board.is_check():
        return False
    if initial_board.is_capture(move) or is_attacking_move(initial_board, move):
        return False
    if is_pushing_advanced_pawn(initial_board, move):
        return False
    return True


def is_pinning_move(board, move):
    board_next = board.copy()
    board_next.push(move)
    color = board_next.turn
    for square in chess.SQUARES:
        if board_next.is_pinned(color, square):
            return True
    return False


def is_fork(board: chess.Board, move: chess.Move) -> bool:
    """Check if a move results in a fork attack.

    A fork occurs when the moving piece attacks two or more enemy pieces (excluding pawns)
    after the move is executed. Pawns are excluded as they are typically lower-value targets.

    Args:
        board (chess.Board): The chess board state before the move.
        move (chess.Move):  The move to evaluate for fork potential.

    Returns:
        bool: True if the move forks two or more enemy pieces, False otherwise.
    """
    board_copy = board.copy()
    board_copy.push(move)

    to_square = move.to_square

    # Get the piece that moved.
    piece = board_copy.piece_at(to_square)
    if piece is None:
        return False

    # Get all squares that our piece can attack.
    attacked_squares = board_copy.attacks(to_square)

    # Count attacked enemy pieces.
    enemy_color = not piece.color
    attacked_enemy_pieces = 0

    for square in attacked_squares:
        target_piece = board_copy.piece_at(square)
        if (
            target_piece is not None
            and target_piece.piece_type is not chess.PAWN
            and target_piece.color == enemy_color
        ):
            attacked_enemy_pieces += 1

    # It's a fork if two or more enemy pieces are attacked.
    return attacked_enemy_pieces >= 2
