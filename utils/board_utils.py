import chess
import numpy as np

PIECE_TYPES = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
]

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: float("inf"),
}


def get_material_balance(board: chess.Board, color: chess.Color) -> int:
    """Calculate the total material value for a given color on the board.

    Computes the combined value of all pieces for the specified color, including
    a bishop pair bonus (+50 points) when a side has two bishops.

    Args:
        board (chess.Board): The chess board state.
        color (chess.Color): The side (color) to evaluate (WHITE or BLACK).

    Returns:
        int: Total material value in centipawns for the specified color.
    """
    occupied = board.occupied_co[color]
    return (
        (PIECE_VALUES[chess.PAWN] * (chess.popcount(occupied & board.pawns)))
        + (PIECE_VALUES[chess.KNIGHT] * (chess.popcount(occupied & board.knights)))
        + (PIECE_VALUES[chess.BISHOP] * (chess.popcount(occupied & board.bishops)))
        + (PIECE_VALUES[chess.ROOK] * (chess.popcount(occupied & board.rooks)))
        + (PIECE_VALUES[chess.QUEEN] * (chess.popcount(occupied & board.queens)))
        + (50 if (chess.popcount(occupied & board.bishops) >= 2) else 0)
    )


def count_open_files(board: chess.Board) -> int:
    """Count the number of open files on the board.

    An open file is a file with no pawns of either color.

    Args:
        board (chess.Board): The chess board state.

    Returns:
        int: Total count of open files (0-8).
    """
    pawns = board.pieces(chess.PAWN, chess.WHITE) | board.pieces(
        chess.PAWN, chess.BLACK
    )
    open_files = sum((pawns & bb) == 0 for bb in chess.BB_FILES)
    return open_files


def count_half_open_files(board: chess.Board, color: chess.Color) -> int:
    """Count half-open files for a given color.

    Args:
        board (chess.Board): The chess board state.
        color (chess.Color): The side (color) to count half open files for (WHITE or BLACK).

    Returns:
        int: Count of half-open files for the specified color.
    """
    pawns_side_to_move = board.pieces(chess.PAWN, color)
    pawns_opponent = board.pieces(chess.PAWN, not color)
    half_open_files_count = sum(
        (pawns_side_to_move & file_bb) == 0 and (pawns_opponent & file_bb) != 0
        for file_bb in chess.BB_FILES
    )
    return half_open_files_count


def get_lva_square(
    square: chess.Square, board: chess.Board, color: chess.Color
) -> chess.Square | None:
    """Find the lowest-value attacking piece for a given square.

    Returns the square of the lowest-value attacker (by piece type) of the specified
    color that is attacking the target square.

    Args:
        square (chess.Square): The target square being attacked.
        board (chess.Board): The chess board state.
        color (chess.Color): The color of the attacking pieces.

    Returns:
        chess.Square | None: returns square of lowest value attacker of the provided square or None if there is no attacker on square.
    """
    min_value = float("inf")
    min_square = None
    for attacker_square in board.attackers(color, square):
        piece = board.piece_at(attacker_square)
        if piece.piece_type == chess.KING:
            continue
        move = chess.Move(attacker_square, square)
        if not board.is_legal(move):
            continue

        value = PIECE_VALUES[piece.piece_type]
        if value < min_value:
            min_value = value
            min_square = attacker_square
    return min_square


def see(square: chess.Square, board: chess.Board, color: chess.Color) -> int:
    """Calculate the Static Exchange Evaluation (SEE) for a square.

    Recursively computes the material balance resulting from a series of captures
    on the specified square, starting with a capture by the given side. Uses the
    lowest-value attacker heuristic to approximate optimal play.

    Args:
        square (chess.Square): The target square to evaluate.
        board (chess.Board): The chess board state.
        color (chess.Color): The side (color) making the first capture.

    Returns:
        int: The net material gain/loss from the exchange in centipawns.
    """
    value = 0
    lowest_value_attacker_square = get_lva_square(square, board, color)
    captured_piece_type_value = PIECE_VALUES[board.piece_at(square).piece_type]
    if lowest_value_attacker_square is not None:
        move = chess.Move(lowest_value_attacker_square, square)

        board.push(move)
        value = max(0, captured_piece_type_value - see(square, board, not color))
        board.pop()
    return value


def is_en_prise(board: chess.Board, square: chess.Square) -> bool:
    """Check if the piece on the given square is En prise.

    En price describes a piece or pawn exposed to a material winning capture by the opponent.

    Args:
        board (chess.Board): The chess board state.
        square (chess.Square): The square containing the piece to check.

    Returns:
        bool: True if the piece is en prise (can be captured with gain), False otherwise.
    """
    return True if see(square, board, board.turn) > 0 else False


def count_en_prise_pieces(board: chess.Board, color: chess.Color) -> int:
    """Count the number of en prise pieces for a given color.

    Iterates through all pieces of the specified color and counts how many are
    currently en prise (En price describes a piece or pawn exposed to a material winning capture by the opponent).

    Args:
        board (chess.Board): The chess board state.
        color (chess.Color): The side (color) to evaluate (WHITE or BLACK).

    Returns:
        int: Total count of en prise pieces for the specified color.
    """

    en_prise = 0

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece and piece.color == color and is_en_prise(board, square):
            en_prise = en_prise + 1

    return en_prise


def is_king_blocked(
    board: chess.Board, cpu_color: chess.Color, king_square: chess.Square
) -> bool:
    """Check if a king is blocked by pieces of its own color.

    Args:
        board (chess.Board): The chess board state.
        cpu_color (chess.Color): The color of the king (WHITE or BLACK).
        king_square (chess.Square): The current square of the king.

    Returns:
        bool: True if the king is completely blocked with no escape squares, False otherwise.
    """
    for escape_square in [
        s for s in chess.SQUARES if chess.square_distance(s, king_square) == 1
    ]:
        blocker = board.piece_at(escape_square)
        if not blocker or blocker.color is not cpu_color:
            return False
    return True


def bitboards_to_array(bitboards: np.ndarray) -> np.ndarray:
    """Convert n bitboards representation to an 8x8 board arrays.

    Transforms n 64-bit integers bitboard representations into a binary numpy array
    with shape (bitboards, 8, 8)

    Args:
        bb (np.ndarray): Array of bitboards (64-bit integers).

    Returns:
        np.ndarray:  Binary array with shape (n, 8, 8) representing the board state.
    """
    bitboards = np.asarray(bitboards, dtype=np.uint64)[:, np.newaxis]
    s = 8 * np.arange(7, -1, -1, dtype=np.uint64)
    b = (bitboards >> s).astype(np.uint8)
    b = np.unpackbits(b, bitorder="little")
    return b.reshape(-1, 8, 8)


def board_to_bitboards(board: chess.Board) -> np.ndarray:
    """Converts the current board state to the 12x8x8 bitboard array.

    Extracts all piece positions from the chess board and encodes them as a
    12-channel bitboard representation, where channels represent:
    Channels 0-5: White (pawns, knights, bishops, rooks, queens, kings)
    Channels 6-11: Black (pawns, knights, bishops, rooks, queens, kings)

    Args:
        board (chess.Board): The chess board state.

    Returns:
        np.ndarray: Array with shape 12x8x8 representing the chess board position.
    """
    black, white = board.occupied_co

    bitboards = np.array(
        [
            white & board.pawns,
            white & board.knights,
            white & board.bishops,
            white & board.rooks,
            white & board.queens,
            white & board.kings,
            black & board.pawns,
            black & board.knights,
            black & board.bishops,
            black & board.rooks,
            black & board.queens,
            black & board.kings,
        ],
        dtype=np.uint64,
    )

    board_array = bitboards_to_array(bitboards)
    return board_array


def get_captures_and_checks_count(board: chess.Board) -> int:
    """Count the total number of checks and captures available for the side to move.

    Iterates through all legal moves and counts those that either give check to the
    opponent's king or capture an opponent's piece.

    Args:
        board (chess.Board): The chess board state.

    Returns:
        int: Total count of the check and captures for side to move.
    """
    legal_captures_and_checks = 0
    for legal_move in board.legal_moves:
        if board.gives_check(legal_move) or board.is_capture(legal_move):
            legal_captures_and_checks = legal_captures_and_checks + 1
    return legal_captures_and_checks


def is_double_check(board: chess.Board) -> bool:
    """Check if the side to move is currently in double check.

    Args:
        board (chess.Board): The chess board state.

    Returns:
        bool: True if the side to move is in double check, False otherwise.
    """
    if len(board.checkers()) > 1:
        return True


def attacker_pieces(
    board: chess.Board, color: chess.Color, square: chess.Square
) -> list[chess.Piece]:
    """Retrieve all attacking pieces of a specified color targeting a square.

    Args:
        board (chess.Board): The chess board state.
        color (chess.Color): The color of the attacking pieces (WHITE or BLACK).
        square (chess.Square): The target square being attacked.

    Returns:
        list[chess.Piece]: A list of chess.Piece objects of the specified color that attack the target square.
    """
    return [p for p in [board.piece_at(s) for s in board.attackers(color, square)] if p]


def in_corner(square: chess.Square) -> bool:
    """Check if a square is located in a corner of the board.

    Args:
        square (chess.Square): The target square to check.

    Returns:
        bool: True if the square is in a corner, False otherwise.
    """
    file_index = chess.square_file(square)
    rank_index = chess.square_rank(square)
    return file_index in [0, 7] and rank_index in [0, 7]
