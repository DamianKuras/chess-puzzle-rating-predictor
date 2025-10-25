import chess
import numpy as np
from features.engine_features.engine_analysis_config import EngineAnalysisConfig
from features.config.engine_configs import MATE_SCORE, STOCKFISH_ENGINE_PATH
from features.engine_features.engine_features import (
    EntropyOfBestMoveDistribution,
    EvalAtDepth,
    EvalCoefficientOfVariation,
    FirstPositiveEvalDepth,
    FirstPositiveEvalNodeCount,
    LateEvalStability,
    MoveChangeFrequency,
    NodeCountAtDepth,
)
from features.feature_groups import FeatureGroup

stockfish_analysis_config: EngineAnalysisConfig = EngineAnalysisConfig(
    engine_name="stockfish",
    engine_path=STOCKFISH_ENGINE_PATH,
    max_depth=15,
    mate_score=MATE_SCORE,
    is_maia=False,
)


class StockfishFeatures(FeatureGroup):
    def __init__(self):
        self.name = "stockfish_flat_features"
        self.dtype = np.float32
        self.features = [
            EntropyOfBestMoveDistribution(stockfish_analysis_config),
            EvalCoefficientOfVariation(stockfish_analysis_config),
            LateEvalStability(stockfish_analysis_config),
            FirstPositiveEvalDepth(stockfish_analysis_config),
            FirstPositiveEvalNodeCount(stockfish_analysis_config),
            MoveChangeFrequency(stockfish_analysis_config),
        ]
        self.shape: tuple[int] = (6,)
        self.scale = True

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        return [feature.compute(boards, moves) for feature in self.features]


class StockfishDepthDependantFeatures(FeatureGroup):
    def __init__(self):
        self.name = "stockfish_depth_features"
        self.dtype = np.float32
        self.node_count_features = [
            NodeCountAtDepth(stockfish_analysis_config, target_depth=depth)
            for depth in range(1, 16)
        ]
        self.evals_features = [
            EvalAtDepth(target_depth=depth, config=stockfish_analysis_config)
            for depth in range(1, 16)
        ]
        self.shape: tuple[int] = (2, 15)
        self.scale = True

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        node_counts = [
            feature.compute(boards, moves) for feature in self.node_count_features
        ]
        evals = [feature.compute(boards, moves) for feature in self.evals_features]
        return np.array([node_counts, evals], dtype=self.dtype)
