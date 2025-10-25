import chess


def get_board_and_moves(
    fen: str, moves: str
) -> tuple[list[chess.Board], list[chess.Move]]:
    """Generate a sequence of board states from a FEN position and move list.

    Args:
        fen (str): The starting position in Forsyth-Edwards Notation (FEN)
        moves (str): A space-separated string of moves in UCI notation (e.g., "e2e4 e7e5").

    Returns:
        tuple[list[chess.Board], list[chess.Move]]: A tuple containing:
            - A list of all board states arising from applying moves
            - A list of move objects corresponding to each transition between boards
    """
    board = chess.Board(fen)
    move_list = moves.split()

    board_list: list[chess.Board] = [board.copy()]

    move_object_list: list[chess.Move] = [
        chess.Move.from_uci(move_uci) for move_uci in move_list
    ]

    for move_obj in move_object_list:
        board.push(move_obj)
        board_list.append(board.copy())
    return board_list, move_object_list
