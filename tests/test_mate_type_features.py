

import unittest

import chess
from features.mate_type_features import IsAnastasiaMate, IsArabianMate, IsBackRankMate, IsBodenMate, IsDovetailMate, IsHookMate


class TestArabianMate(unittest.TestCase):
    def setUp(self):
        self.detector = IsArabianMate()

    def test_correct(self):
        board0 = chess.Board()
        board0.turn = chess.BLACK
        board1 = chess.Board("7k/R7/5N2/8/8/8/8/K7 w - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("a7h7")
        board2.push(move)
        self.assertTrue(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_mate_but_not_arabian(self):
        board0 = chess.Board()

        board1 = chess.Board("8/8/8/8/8/5kq1/8/5K2 w - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("g3f2")
        board2.push(move)

        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))


class TestBackRankMate(unittest.TestCase):
    def setUp(self):
        self.detector = IsBackRankMate()

    def test_correct(self):
        board0 = chess.Board()
        board0.turn = chess.BLACK

        board1 = chess.Board("7k/5ppp/8/8/8/R7/8/K7 w - - 0 1")

        board2 = board1.copy()
        move = chess.Move.from_uci("a3a8")
        board2.push(move)

        self.assertTrue(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_mate_but_not_back_rank(self):
        board0 = chess.Board()

        board1 = chess.Board("8/8/8/8/8/5kq1/8/5K2 w - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("g3f2")
        board2.push(move)

        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))


class TestAnastasiaMate(unittest.TestCase):
    def setUp(self):
        self.detector = IsAnastasiaMate()

    def test_correct(self):
        board0 = chess.Board()
        board0.turn = chess.BLACK
        board1 = chess.Board("8/4N1pk/8/8/8/4R3/8/6K1 w - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("e3h3")
        board2.push(move)
        self.assertTrue(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_mate_but_not_anastasia(self):
        board0 = chess.Board()
        board1 = chess.Board("8/8/8/8/8/5kq1/8/5K2 b - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("g3f2")
        board2.push(move)

        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))


class TestDovetailMate(unittest.TestCase):
    def setUp(self):
        self.detector = IsDovetailMate()

    def test_valid_dovetail_mate(self):
        board0 = chess.Board()
        board1 = chess.Board("k2r4/3q4/8/8/8/8/4KB2/4B3 b - - 0 1")
        move = chess.Move.from_uci("d7d3")
        board2 = board1.copy()

        board2.push(move)
        self.assertTrue(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_tricky_dovetail_mate_1(self):
        board0 = chess.Board("8/p2p4/1p2p1pk/3q4/R7/1PQ5/K1P2r2/8 b - - 1 36")
        moves = ["d5f5", "c3h8", "h6g5", "h8h4"]
        boards = [board0]
        move_obj_list: list[chess.Move] = [chess.Move.from_uci(
            move_uci) for move_uci in moves]
        prev_board = board0
        for move in move_obj_list:
            board = prev_board.copy()
            board.push(move)
            boards.append(board)
            prev_board = board
        self.assertTrue(self.detector.compute(boards, move_obj_list))

    def test_tricky_not_dovetail_mate(self):
        board0 = chess.Board("8/5p2/6pk/3PQp2/8/p3PP2/6PK/4q3 b - - 6 39")
        moves = ["a3a2", "e5h8", "h6g5", "f3f4", "g5g4", "h8h3"]
        boards = [board0]
        move_obj_list: list[chess.Move] = [chess.Move.from_uci(
            move_uci) for move_uci in moves]
        prev_board = board0
        for move in move_obj_list:
            board = prev_board.copy()
            board.push(move)
            boards.append(board)
            prev_board = board
        self.assertFalse(self.detector.compute(boards, move_obj_list))

    def test_king_on_edge(self):
        board0 = chess.Board()
        board1 = chess.Board("7k/8/8/8/8/8/R2q4/K7 b - - 0 1")
        move = chess.Move.from_uci("d2c1")
        board2 = board1.copy()
        board2.push(move)  # Queen to b1
        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_non_diagonal_queen(self):
        board0 = chess.Board()
        board0.turn = chess.BLACK
        board1 = chess.Board("8/8/8/6n1/6k1/8/7Q/K6R w - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("h2h3")
        board2.push(move)

        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_mate_but_not_dovetail(self):
        board0 = chess.Board()
        board1 = chess.Board("8/8/8/8/8/5kq1/8/5K2 b - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("g3f2")
        board2.push(move)

        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))


class TestBodenMate(unittest.TestCase):
    def setUp(self):
        self.detector = IsBodenMate()

    def test_correct(self):
        board0 = chess.Board()
        board0.turn = chess.BLACK
        board1 = chess.Board("2n1kb2/5p2/2p5/6B1/B7/8/8/8 w HAha - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("a4c6")
        board2.push(move)
        self.assertTrue(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_correct_2(self):
        board0 = chess.Board(
            "r6r/1pNk1ppp/2np4/b3p3/4P1b1/N1Q5/P4PPP/R3KB1R w KQ - 3 18")
        moves = ["c7a8", "a5c3"]
        boards = [board0]
        move_obj_list: list[chess.Move] = [chess.Move.from_uci(
            move_uci) for move_uci in moves]
        prev_board = board0
        for move in move_obj_list:
            board = prev_board.copy()
            board.push(move)
            boards.append(board)
            prev_board = board
        self.assertTrue(self.detector.compute(boards, move_obj_list))

    def test_mate_but_not_boden(self):
        board0 = chess.Board()
        board1 = chess.Board("8/8/8/8/8/5kq1/8/5K2 b - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("g3f2")
        board2.push(move)

        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))


class TestHookMate(unittest.TestCase):
    def setUp(self):
        self.detector = IsHookMate()

    def test_correct(self):
        board0 = chess.Board()
        board1 = chess.Board("6R1/1pk5/1N6/2P5/8/8/8/6K1 w - - 0 1")
        board2 = board1.copy()
        move = chess.Move.from_uci("g8c8")
        board2.push(move)

        self.assertFalse(self.detector.compute(
            [board0, board1, board2], [move]))

    def test_correct_2(self):
        board0 = chess.Board(
            "3rk3/5p1r/p2Np1p1/3bP3/P2n4/8/1P3RPP/5RK1 b - - 4 25")
        moves = ["e8e7", "f2f7", "h7f7", "f1f7"]
        boards = [board0]
        move_obj_list: list[chess.Move] = [chess.Move.from_uci(
            move_uci) for move_uci in moves]
        prev_board = board0
        for move in move_obj_list:
            board = prev_board.copy()
            board.push(move)
            boards.append(board)
            prev_board = board
        self.assertTrue(self.detector.compute(boards, move_obj_list))
