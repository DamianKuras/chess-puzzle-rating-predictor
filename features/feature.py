import chess
from abc import ABC


class Feature(ABC):
    """
    Base class for chess-based feature extraction.
    Subclasses must define:
      - name: unique feature name
      - compute(): extraction logic
    """

    name = ""  # unique identifier

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        raise NotImplementedError("Subclasses must implement compute()")
