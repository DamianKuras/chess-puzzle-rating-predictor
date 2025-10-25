import statistics
import chess
import numpy as np
from features.engine_features.engine_analysis_config import EngineAnalysisConfig
from features.engine_features.engine_analysis_manager import (
    EngineAnalysisRegistry,
)
from features.feature import Feature
from scipy.stats import entropy


class EngineFeature(Feature):
    """Base class for engine-derived features."""

    def __init__(self, config: EngineAnalysisConfig, position_index: int = 1):
        self.manager = EngineAnalysisRegistry.get_manager(config)
        self.config = config
        self.position_index = position_index

    def _get_board_and_analysis(
        self, boards: list[chess.Board]
    ) -> tuple[chess.Board, list[dict]]:
        board = boards[self.position_index]
        analysis = self.manager.get_analysis(board)
        return board, analysis

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> float:
        """To be implemented by subclasses."""
        raise NotImplementedError


class EvalAtDepth(EngineFeature):
    """Engine evaluation at selected depth."""

    def __init__(self, target_depth, config: EngineAnalysisConfig):
        super().__init__(config)
        self.target_depth = target_depth
        self.name = f"engine_{self.config.engine_name}_eval_position_{self.position_index}_depth_{target_depth}"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> float:
        board, analysis = self._get_board_and_analysis(boards)

        if len(analysis) < self.target_depth:
            raise ValueError(f"Requested depth {self.target_depth} not available.")

        info_dict = analysis[self.target_depth - 1]
        return (
            info_dict["score"].pov(board.turn).score(mate_score=self.config.mate_score)
        )


class EntropyOfBestMoveDistribution(EngineFeature):
    """
    Measure the diversity of top moves across engine analysis depths.

    Computes entropy of the distribution of first PV (Principal Variation)
    moves across all analysis depths. High entropy indicates the best move
    varies frequently across depths (unstable position). Low entropy indicates
    a stable, clear best move.
    """

    def __init__(self, config: EngineAnalysisConfig):
        super().__init__(config)
        self.name = (
            f"engine_{self.config.engine_name}_entropy_of_best_move_distribution"
        )

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> float:
        _, analysis = self._get_board_and_analysis(boards)

        # Count occurrences of first PV move at each depth.
        move_counts = {}
        for info_dict in analysis:
            first_pv_move = info_dict["pv"][0]
            move_counts[first_pv_move] = move_counts.get(first_pv_move, 0) + 1

        # Compute probabilities from counts.
        counts_array = np.array(list(move_counts.values()), dtype=float)
        probabilities = counts_array / counts_array.sum()

        return float(entropy(probabilities, base=2))


class EvalCoefficientOfVariation(EngineFeature):
    """Measure evaluation stability across analysis depths."""

    def __init__(self, config: EngineAnalysisConfig):
        super().__init__(config)
        self.name = f"engine_{self.config.engine_name}_evals_coefficient_of_variation"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> float:
        board, analysis = self._get_board_and_analysis(boards)
        evaluations = [
            info["score"].pov(board.turn).score(mate_score=self.config.mate_score)
            for info in analysis
        ]

        std_dev = statistics.pstdev(evaluations)
        mean_eval = statistics.mean(evaluations)
        if mean_eval == 0:
            epsilon = 1e-8
            mean_eval = mean_eval + epsilon
        return (std_dev / abs(mean_eval)) * 100


class LateEvalStability(EngineFeature):
    """Measure evaluation stability in last 5 depth of analysis."""

    def __init__(self, config: EngineAnalysisConfig):
        super().__init__(config)
        self.name = f"engine_{self.config.engine_name}_late_eval_stability"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> float:
        board, analysis = self._get_board_and_analysis(boards)
        evaluations = [
            info["score"].pov(board.turn).score(mate_score=self.config.mate_score)
            for info in analysis
        ]
        # Focus on last 5 depths.
        window = evaluations[-5:]

        std_dev = statistics.stdev(window)
        mean = statistics.mean(window)

        # Avoid division by zero.
        if mean == 0:
            return 0.0

        return (std_dev / abs(mean)) * 100


class FirstPositiveEvalDepth(EngineFeature):
    """Depth at which evaluation first becomes positive."""

    def __init__(self, config: EngineAnalysisConfig):
        super().__init__(config)
        self.name = f"engine_{self.config.engine_name}_first_positive_eval_depth"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> int:
        board, analysis = self._get_board_and_analysis(boards)
        for info_dict in analysis:
            score = (
                info_dict["score"]
                .pov(board.turn)
                .score(mate_score=self.config.mate_score)
            )
            if score > 0:
                return info_dict["depth"]
        return -1


class NodeCountAtDepth(EngineFeature):
    """Engine search node count at selected depth."""

    def __init__(self, config: EngineAnalysisConfig, target_depth: int):
        super().__init__(config)
        self.target_depth = target_depth
        self.name = f"engine_{self.config.engine_name}_node_count_depth_{target_depth}"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> int:
        _, analysis = self._get_board_and_analysis(boards)
        info_dict = analysis[self.target_depth - 1]
        return info_dict["nodes"]


class FirstPositiveEvalNodeCount(EngineFeature):
    """Engine search node count at depth where engine evaluation is greater than zero."""

    def __init__(self, config: EngineAnalysisConfig):
        super().__init__(config)
        self.name = f"engine_{self.config.engine_name}_first_positive_eval_node_count"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> int:
        board, analysis = self._get_board_and_analysis(boards)
        for info_dict in analysis:
            score = (
                info_dict["score"]
                .pov(board.turn)
                .score(mate_score=self.config.mate_score)
            )
            if score > 0:
                return info_dict["nodes"]
        return -1


class MoveChangeFrequency(EngineFeature):
    """Number of time best move recommended by engine has changed."""

    def __init__(self, config: EngineAnalysisConfig):
        super().__init__(config)
        self.name = f"engine_{self.config.engine_name}_best_move_change_frequency"

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]) -> int:
        _, analysis = self._get_board_and_analysis(boards)
        prev_move = None
        changes = 0
        for info_dict in analysis:
            current_move = info_dict["pv"][0]
            if prev_move and current_move != prev_move:
                changes += 1
            prev_move = current_move
        return changes
