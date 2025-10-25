import chess.engine
import threading
from typing import Dict, Tuple

from features.engine_features.engine_analysis_config import EngineAnalysisConfig

_thread_local = threading.local()


def get_engine(
    config: EngineAnalysisConfig, threads: int = 1
) -> chess.engine.SimpleEngine:
    """Get or create a thread-local chess engine instance.

    Maintains a registry of engines per thread to ensure thread safety.

    Args:
        config (EngineAnalysisConfig): Configuration specifying engine path and engine type.
        threads (int, optional): Number of threads for the engine to use. Defaults to 1.

    Returns:
        chess.engine.SimpleEngine: A cached engine instance configured for the current thread.
    """
    key = (config.engine_path, threads)
    if not hasattr(_thread_local, "engine_registry"):
        _thread_local.engine_registry = {}
    registry = _thread_local.engine_registry
    if key not in registry:
        eng = chess.engine.SimpleEngine.popen_uci(config.engine_path)
        if not config.is_maia:
            eng.configure({"Threads": threads, "Hash": 64})
        registry[key] = eng
    return registry[key]


def shutdown_all_engines() -> None:
    """Gracefully shut down all engines."""
    if hasattr(_thread_local, "engine_registry"):
        for engine in _thread_local.engine_registry.values():
            try:
                engine.quit()
            except Exception:
                pass
        _thread_local.engine_registry.clear()
