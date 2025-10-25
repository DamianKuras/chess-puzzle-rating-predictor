import lightning as L
from torch import nn
import torch
from features.feature_config import FeatureConfig
from features.board_representation_feature_groups import (
    BitboardFeatures_v2,
    SolverColorFeature,
)
from features.engine_features.stockfish_features_groups import (
    StockfishFeatures,
    StockfishDepthDependantFeatures,
)
from features.success_probability_feature_groups import (
    SuccessProbabilityBlitz,
    SuccessProbabilityRapid,
)
from features.mate_type_features import MateFeatures
from features.move_type_features import MotifFeatures
from features.maia_2_features import Maia2Features
from models.blocks.residual_block import ResidualBlock
from models.blocks.film import FiLMLayer
from models.blocks.chess_residual_block import ChessResidualBlock
from models.blocks.se_block import SEBlock
from models.blocks.multi_scale_conv import MultiScaleConv
from models.blocks.channel_attention import ChannelAttention
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts


CNN_MODEL_CONFIG_v8 = FeatureConfig(
    feature_groups=[
        BitboardFeatures_v2,
        SuccessProbabilityRapid,
        SuccessProbabilityBlitz,
        MateFeatures,
        MotifFeatures,
        StockfishFeatures,
        StockfishDepthDependantFeatures,
        SolverColorFeature,
        Maia2Features,
    ]
)

KERNEL_SIZES = [
    (3, 3),
    (5, 5),
    (7, 7),
]
AUX_FEATURE_SIZE = 104


class CnnModel_v8(L.LightningModule):
    """Advanced CNN model for chess puzzle difficulty prediction (v8).

    A comprehensive architecture combining multiple feature sources and chess-specific
    components to predict Glicko-2 puzzle ratings. This model integrates:
    - 204-channel bitboard input (17 positions × 12 piece types)
    - Multi-scale convolutions (3×3, 5×5, 7×7) for feature extraction
    - Channel attention mechanism for feature recalibration
    - Piece-movement masked residual blocks
    - SE blocks after each residual layer
    - FiLM layer for solver color conditioning
    - Stockfish engine analysis at multiple search depths
    - Additional Maia-2 human-like move predictions
    - Chess pattern features (mates, motifs)

    Args:
        feature_config (FeatureConfig, optional): _description_. Defaults to CNN_MODEL_CONFIG_v8.
        channels (int, optional): _description_. Defaults to 64.
        warmup_steps (int, optional): _description_. Defaults to 2000.
        learning_rate (float, optional): _description_. Defaults to 0.002.
        weight_decay (_type_, optional): _description_. Defaults to 1e-4.
    """

    def __init__(
        self,
        feature_config: FeatureConfig = CNN_MODEL_CONFIG_v8,
        channels=64,
        warmup_steps=2000,
        learning_rate=0.002,
        weight_decay=1e-4,
    ):

        super(CnnModel_v8, self).__init__()
        self.save_hyperparameters()

        self.feature_config = feature_config
        self.learning_rate = learning_rate
        self.channels = channels
        self.conv1 = MultiScaleConv(204, channels)
        ms_out = channels * 3  # After MultiScaleConv, channels_out = channels * 3.
        self.film_layer = FiLMLayer(ms_out, 1)
        self.ca1 = ChannelAttention(channels * 3)

        self.residual_blocks = nn.Sequential(
            *[
                nn.Sequential(
                    ResidualBlock(channels=ms_out, kernel_size=ks), SEBlock(ms_out)
                )
                for ks in KERNEL_SIZES
            ]
        )

        self.chess_residual_blocks = nn.Sequential(
            ChessResidualBlock(ms_out, mask_type="rook"),
            SEBlock(ms_out),
            ChessResidualBlock(ms_out, mask_type="bishop"),
            SEBlock(ms_out),
            ChessResidualBlock(ms_out, mask_type="knight"),
            SEBlock(ms_out),
            ChessResidualBlock(ms_out, mask_type="pawn"),
            SEBlock(ms_out),
            ChessResidualBlock(ms_out, mask_type="king"),
            SEBlock(ms_out),
        )

        self.stockfish_depth_net = nn.Sequential(
            nn.Linear(30, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 12),
        )
        self.maia_2_net = nn.Sequential(
            nn.Linear(48, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 51),
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.final_net = nn.Sequential(
            nn.Linear(channels * 3 + AUX_FEATURE_SIZE, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1),
        )

        self.loss_fn = nn.GaussianNLLLoss(full=False, reduction="mean", eps=1e-4)
        self.mse_loss = nn.MSELoss()

    def forward(self, features):
        bitboards_features = features["bitboard_features_v2"]
        bitboards_features = torch.flatten(
            # Reshape from [batchsize,17,12,8,8] to [batchsize,204,8,8].
            bitboards_features,
            start_dim=1,
            end_dim=2,
        )

        x = self.conv1(bitboards_features)

        x = self.ca1(x)

        x = self.film_layer(x, features["solver_color_feature"])

        x = self.residual_blocks(x)

        x = self.chess_residual_blocks(x)

        x = self.global_pool(x).flatten(1)

        stockfish_depth = features["stockfish_depth_features"]
        stockfish_depth = torch.flatten(
            # Reshape from [batchsize,2,15] to [batchsize,30]
            stockfish_depth,
            start_dim=1,
            end_dim=2,
        )
        sf_depth = self.stockfish_depth_net(stockfish_depth)
        maia_2_features = features["maia_2_features"]
        # Reshape from [batchsize,2,8,3] to [batchsize,48].
        maia_2_features = torch.flatten(maia_2_features, start_dim=1, end_dim=3)
        maia_2 = self.maia_2_net(maia_2_features)
        aux_features = torch.cat(
            [
                features["success_prob_blitz"],
                features["success_prob_rapid"],
                features["mate_features"],
                features["motif_features"],
                features["stockfish_flat_features"],
                sf_depth,
                maia_2,
            ],
            dim=1,
        )

        merged = torch.cat([x, aux_features], dim=1)

        return self.final_net(merged)

    def training_step(self, batch, batch_idx):
        features = batch["features"]
        target = batch["target"]
        deviation = batch["deviation"]

        output_scaled = self(features)

        loss = self.loss_fn(output_scaled, target, deviation)

        # Inverse transform for logging unscaled values.
        with torch.no_grad():
            scaler = self.trainer.datamodule.target_scaler
            output_unscaled = torch.tensor(
                scaler.inverse_transform(output_scaled.cpu())
            )
            target_unscaled = torch.tensor(scaler.inverse_transform(target.cpu()))

            # Compute unscaled loss for logging.
            unscaled_loss = self.mse_loss(output_unscaled, target_unscaled)

            # Log both scaled (for optimization monitoring) and unscaled (for interpretation).
            self.log("train_loss", loss)
            self.log("train_loss_unscaled", unscaled_loss)
        return loss

    def validation_step(self, batch, batch_idx):
        features = batch["features"]
        target = batch["target"]
        deviation = batch["deviation"]
        output_scaled = self(features)
        loss = self.loss_fn(output_scaled, target, deviation)

        # Inverse transform for logging unscaled values.
        with torch.no_grad():
            scaler = self.trainer.datamodule.target_scaler
            output_unscaled = torch.tensor(
                scaler.inverse_transform(output_scaled.cpu())
            )
            target_unscaled = torch.tensor(scaler.inverse_transform(target.cpu()))

            # Compute unscaled loss for logging.
            unscaled_loss = self.mse_loss(output_unscaled, target_unscaled)
            self.log("val_loss", loss)
            self.log("val_loss_unscaled", unscaled_loss)

        return loss

    def predict_step(self, batch, batch_idx):
        features = batch["features"]
        output = self(features)
        scaler = self.trainer.datamodule.target_scaler
        output_unscaled = torch.tensor(scaler.inverse_transform(output.detach().cpu()))
        return output_unscaled

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )

        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.hparams.warmup_steps * 2,  # First restart period
            T_mult=2,  # Period multiplier
            eta_min=1e-7,  # Minimum learning rate
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
