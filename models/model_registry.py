from dataclasses import dataclass
from typing import Optional

import lightning as L

from features.feature_config import FeatureConfig

from models.cnn_model_v1 import CNN_MODEL_V1_CONFIG, CnnModel
from models.cnn_model_v4 import CNN_MODEL_CONFIG_v4, CnnModel_v4
from models.cnn_model_v8 import CNN_MODEL_CONFIG_v8, CnnModel_v8


@dataclass
class ModelConfig:
    name: str
    feature_config: FeatureConfig
    version: str
    model_class: L.LightningModule
    scale_rating_variable: bool = False
    description: Optional[str] = None
    seed: int = 42


cnn_v1_config = ModelConfig(
    name="cnn_model",
    feature_config=CNN_MODEL_V1_CONFIG,
    version="1.0.0",
    model_class=CnnModel,
    scale_rating_variable=True,
    description="Baseline CNN model with 156-channel bitboard input (13 positions × 12 piece types) and basic success probability features. Uses 5 residual blocks with 3×3 kernels, 128 channels, and simple MSE loss. Employs standard Adam optimizer with ReduceLROnPlateau scheduler for basic rating prediction.",
)

cnn_v4_config = ModelConfig(
    name="cnn_model",
    feature_config=CNN_MODEL_CONFIG_v4,
    version="4.0.0",
    model_class=CnnModel_v4,
    scale_rating_variable=True,
    description="Enhanced CNN with 204-channel bitboard input (17 positions × 12 piece types) and expanded feature set including mate/motif patterns, Stockfish evaluations, and solver color conditioning via FiLM layers. Features chess-specific residual blocks (rook/bishop/knight patterns), PReLU activations, GaussianNLLLoss, and inverse square root learning rate schedule with warmup.",
)

cnn_v8_config = ModelConfig(
    name="cnn_model",
    feature_config=CNN_MODEL_CONFIG_v8,
    version="8.0.0",
    model_class=CnnModel_v8,
    scale_rating_variable=True,
    description="CNN architecture with multi-scale convolutions, channel attention. Extends feature set with extra Maia2 features. Extends chess-piece-specific residual blocks now for(rook/bishop/knight/pawn/king patterns).Uses se blocks for all residual blocks. Uses dropout to prevent overfitting. Uses CosineAnnealingWarmRestarts scheduler and weight decay for improved generalization.",
    seed=42,
)

cnn_v8_config_seed_7 = ModelConfig(
    name="cnn_model",
    feature_config=CNN_MODEL_CONFIG_v8,
    version="8.0.0_s7",
    model_class=CnnModel_v8,
    scale_rating_variable=True,
    description="CnnModel v8 using seed 7",
    seed=7,
)
cnn_v8_config_seed_77 = ModelConfig(
    name="cnn_model",
    feature_config=CNN_MODEL_CONFIG_v8,
    version="8.0.0_s77",
    model_class=CnnModel_v8,
    scale_rating_variable=True,
    description="CnnModel v8 using seed 77",
    seed=77,
)

cnn_v8_config_seed_4391 = ModelConfig(
    name="cnn_model",
    feature_config=CNN_MODEL_CONFIG_v8,
    version="8.0.0_s4391",
    model_class=CnnModel_v8,
    scale_rating_variable=True,
    description="CnnModel v8 using seed 4391",
    seed=4391,
)

cnn_v8_config_seed_9104 = ModelConfig(
    name="cnn_model",
    feature_config=CNN_MODEL_CONFIG_v8,
    version="8.0.0_s9104",
    model_class=CnnModel_v8,
    scale_rating_variable=True,
    description="CnnModel v8 using seed 9104",
    seed=9104,
)

MODEL_REGISTRY = {
    "cnn_v1": cnn_v1_config,
    "cnn_v4": cnn_v4_config,
    "cnn_v8": cnn_v8_config,
    "cnn_v8_seed_7": cnn_v8_config_seed_7,
    "cnn_v8_seed_77": cnn_v8_config_seed_77,
    "cnn_v8_seed_9104": cnn_v8_config_seed_9104,
    "cnn_v8_seed_4391": cnn_v8_config_seed_4391,
}
