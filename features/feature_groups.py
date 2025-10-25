import chess
import numpy as np

from abc import ABC


class FeatureGroup(ABC):
    name = ""
    shape: tuple[int]
    dtype = None
    scale: bool = False

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        raise NotImplementedError("Subclasses must implement compute()")


class ExternalFeatureGroup(FeatureGroup):
    """
    Base class for features that must be provided externally.

    These are features that cannot be computed from boards/moves alone,
    and must be precomputed and provided during data loading.

    Subclasses should NOT implement compute() - it should come from data source.
    """

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        raise NotImplementedError(
            f"{self.__class__.__name__} requires externally-provided data. "
            f"This should be loaded from the data source, not computed."
        )
