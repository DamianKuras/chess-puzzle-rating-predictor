import threading

import chess
import chess.engine
from features.engine_features.engine_singleton import get_engine
from features.engine_features.engine_analysis_config import EngineAnalysisConfig

_thread_local = threading.local()


class EngineAnalysisManager:
    """Manages engine analysis with caching per board position."""

    def __init__(self, config: EngineAnalysisConfig):
        self.config = config
        self.current_key = None
        self.analysis_data = []

    def get_analysis(self, board: chess.Board) -> list[dict]:
        """Get cached or compute analysis for the given board position.

        Caches analysis results based on FEN, engine path, and analysis depth to avoid
        redundant engine computations for identical positions.

        Args:
            board (chess.Board): The chess board state to analyze.

        Returns:
            list[dict]: List of analysis dictionaries containing engine analysis.
        """

        key = (board.fen(), self.config.engine_path, self.config.max_depth)

        if key != self.current_key:
            self._compute_analysis(board)
            self.current_key = key

        return self.analysis_data

    def _compute_analysis(self, board: chess.Board):
        """Run engine analysis and populate cached analysis data.

        Args:
            board (chess.Board): The chess board state to analyze.
        """
        engine = get_engine(self.config)

        # Storage for depth-based evaluations.
        info_dicts = []
        if self.config.is_maia:
            maia_engine_limit = chess.engine.Limit(nodes=1)
            self.analysis_data = engine.analyse(board, maia_engine_limit)
        else:
            regular_engine_limit = chess.engine.Limit(depth=self.config.max_depth)
            with engine.analysis(board, regular_engine_limit) as analysis:
                for info in analysis:
                    if "pv" in info and info["pv"]:
                        info_dicts.append(info)

            self.analysis_data = info_dicts
        self.current_key = (board.fen(), self.config.engine_path, self.config.max_depth)


class EngineAnalysisRegistry:
    """Thread-safe registry of engine managers.

    Maintains separate engine analysis managers per thread using thread-local storage
    to ensure thread safety and avoid engine initialization conflicts.
    """

    @classmethod
    def get_manager(cls, config: EngineAnalysisConfig) -> "EngineAnalysisManager":
        """Get or create a thread-local engine analysis manager for the given configuration.

        Args:
            config (EngineAnalysisConfig): Configuration specifying engine path, analysis depth, and engine type.

        Returns:
            EngineAnalysisManager: Thread-local engine manager instance for the specified configuration.
        """
        if not hasattr(_thread_local, "managers"):
            _thread_local.managers = {}

        key = (config.engine_path, config.max_depth, config.is_maia, config.mate_score)
        if key not in _thread_local.managers:
            _thread_local.managers[key] = EngineAnalysisManager(config)
        return _thread_local.managers[key]
