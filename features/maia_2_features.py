import os
from maia2 import model, inference
import chess
import threading
import numpy as np

from typing import Callable, Dict, Tuple, TypeVar
from features.feature_groups import FeatureGroup
import scipy
import gdown

T = TypeVar("T")
_thread_local = threading.local()

Maia2_Blitz_Model_URL = (
    "https://drive.google.com/uc?id=1X-Z4J3PX3MQFJoa8gRt3aL8CIH0PWoyt"
)
Maia2_Rapid_Model_URL = (
    "https://drive.google.com/uc?id=1gbC1-c7c0EQOPPAVpGWubezeEW8grVwc"
)
Maia2_Config_URL = "https://drive.google.com/uc?id=1GQTskYMVMubNwZH2Bi6AmevI15CS6gk0"


def ensure_maia2_models(save_root="./maia2_models"):
    os.makedirs(save_root, exist_ok=True)

    blitz_model_path = os.path.join(save_root, "blitz_model.pt")
    if not os.path.exists(blitz_model_path):
        print(f"Downloading model for blitz games.")
        url = Maia2_Blitz_Model_URL
        gdown.download(url, blitz_model_path, quiet=False)

    rapid_model_path = os.path.join(save_root, "rapid_model.pt")
    if not os.path.exists(rapid_model_path):
        print(f"Downloading model for rapid games.")
        url = Maia2_Rapid_Model_URL
        gdown.download(url, rapid_model_path, quiet=False)

    cfg_path = os.path.join(save_root, "config.yaml")
    if not os.path.exists(cfg_path):
        print(f"Downloading config for models.")
        url = Maia2_Config_URL
        gdown.download(url, cfg_path, quiet=False)


def get_singleton(key: Tuple, factory: Callable[[], T]) -> T:
    """Get or create a thread-local singleton instance.

    Args:
        key (Tuple): A hashable key uniquely identifying the instance.
        factory (Callable[[], T]): A callable that creates a new instance when needed

    Returns:
        T: The cached or newly created instance for the given key.
    """
    if not hasattr(_thread_local, "registry"):
        _thread_local.registry = {}
    registry = _thread_local.registry
    if key not in registry:
        registry[key] = factory()
    return registry[key]


def get_maia2_model(model_type: str, device: str = "gpu") -> tuple:
    """Get or create a thread-local Maia2 model instance.

    Ensures Maia2 models are downloaded and loads the specified model type with
    inference preparation. Caching is performed per thread and per configuration.

    Args:
        model_type (str): Type of model to load ("rapid" or "blitz").
        device (str, optional): Device to load model on ("gpu" or "cpu"). Defaults to "gpu".

    Returns:
        tuple: _Tuple containing the loaded model and prepared inference data.
    """

    def factory() -> tuple:
        maia_model = model.from_pretrained(type=model_type, device=device)
        prepared = inference.prepare()
        return maia_model, prepared

    key = (model_type, device)
    return get_singleton(key, factory)


class Maia2Features(FeatureGroup):
    def __init__(self):
        self.name = "maia_2_features"
        self.dtype = np.float32
        self.shape: tuple[int] = (2, 8, 3)

    def compute(self, boards: list[chess.Board], moves: list[chess.Move]):
        model_types = ["rapid", "blitz"]
        ret = np.zeros((2, 8, 3), dtype=np.float32)
        for model_index, model_type in enumerate(model_types):
            model, prepared = get_maia2_model(model_type)
            fen = boards[1].fen()
            elo_ranges = [900, 1050, 1250, 1500, 1750, 2000, 2250, 2500]
            for elo_index, elo in enumerate(elo_ranges):
                elo_self = elo
                elo_opponent = elo
                probs, win_prob = inference.inference_each(
                    model, prepared, fen, elo_self, elo_opponent
                )
                entropy = scipy.stats.entropy([*probs.values()])
                ret[model_index][elo_index] = np.array(
                    [probs[moves[1].uci()], win_prob, entropy]
                )
        return ret
