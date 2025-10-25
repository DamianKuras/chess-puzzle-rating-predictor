import chess
import numpy as np
from features.feature_groups import ExternalFeatureGroup


class SuccessProbabilityRapid(ExternalFeatureGroup):
    def __init__(self):
        self.name = "success_prob_rapid"
        self.dtype = np.float32
        self.shape: tuple[int] = 11


class SuccessProbabilityBlitz(ExternalFeatureGroup):
    def __init__(self):
        self.name = "success_prob_blitz"
        self.dtype = np.float32
        self.shape: tuple[int] = 11
