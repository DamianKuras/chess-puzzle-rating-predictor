from dataclasses import dataclass
from typing import List, Type
from features.feature_groups import FeatureGroup


@dataclass
class FeatureConfig:
    """Configuration for feature groups used by a model"""
    feature_groups: List[Type[FeatureGroup]]
