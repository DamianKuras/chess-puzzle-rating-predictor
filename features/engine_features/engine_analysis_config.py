class EngineAnalysisConfig:
    """Engine configuration."""

    def __init__(
        self,
        engine_name: str,
        engine_path: str,
        max_depth: int,
        mate_score: int,
        is_maia: bool = False,
    ):
        self.engine_name = engine_name
        self.engine_path = engine_path
        self.max_depth = max_depth
        self.mate_score = mate_score
        self.is_maia = is_maia
