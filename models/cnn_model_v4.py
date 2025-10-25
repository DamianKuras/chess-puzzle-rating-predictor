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
from features.move_type_features import MotifFeatures
from features.mate_type_features import MateFeatures
from models.blocks.residual_block import ResidualBlock
from models.blocks.film import FiLMLayer
from models.blocks.chess_residual_block import ChessResidualBlock


def inverse_sqrt_schedule(warmup_steps: int):
    """Learning rate schedule with linear warmup followed by inverse square root decay.

    Args:
        warmup_steps (int):  Number of steps to linearly increase learning rate.
    """

    def lr_lambda(step: int):
        step = max(step, 1)
        if step < warmup_steps:
            # Linear warm-up
            return step / warmup_steps
        # Inverse square root decay
        return (warmup_steps**0.5) * (step**-0.5)

    return lr_lambda


CNN_MODEL_CONFIG_v4 = FeatureConfig(
    feature_groups=[
        BitboardFeatures_v2,
        SuccessProbabilityRapid,
        SuccessProbabilityBlitz,
        MateFeatures,
        MotifFeatures,
        StockfishFeatures,
        StockfishDepthDependantFeatures,
        SolverColorFeature,
    ]
)

kernel_sizes = [
    (3, 3),
    (5, 5),
]


class CnnModel_v4(L.LightningModule):
    """Enhanced CNN model for chess puzzle difficulty prediction(v4).

    A comprehensive architecture combining multiple feature sources and chess-specific
    components to predict Glicko-2 puzzle ratings. This model integrates:
    - 204-channel bitboard input (17 positions × 12 piece types)
    - Piece-movement masked residual blocks
    - FiLM layer for solver color conditioning
    - Stockfish engine analysis at multiple search depths
    - Additional Maia-2 human-like move predictions 
    - Chess pattern features (mates, motifs)
    - Inverse Sqrt root scheduler

    Args:
        learning_rate (float, optional): Initial learning rate for Adam optimizer. Defaults to 0.001.
        channels (int, optional): Number of channels in convolutional blocks. Defaults to 64.
        warmup_steps (int, optional): Number of warmup steps for learning rate schedule. Defaults to 4000.
    """

    def __init__(
        self,
        learning_rate=0.001,
        channels=64,
        warmup_steps: int = 4000,
    ):

        super(CnnModel_v4, self).__init__()
        self.feature_config = CNN_MODEL_CONFIG_v4
        self.learning_rate = learning_rate
        self.channels = channels
        self.film_layer = FiLMLayer(self.channels, 1)
        # Initial convolution to transform from 204 input channels to desired
        self.conv1 = nn.Conv2d(
            in_channels=204,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.PReLU = nn.PReLU()
        self.bn1 = nn.BatchNorm2d(channels)
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(channels=channels, kernel_size=ks) for ks in kernel_sizes]
        )
        self.chess_residual_blocks = nn.Sequential(
            ChessResidualBlock(channels, mask_type="rook"),
            ChessResidualBlock(channels, mask_type="bishop"),
            ChessResidualBlock(channels, mask_type="knight"),
        )

        self.stockfish_depth_net = nn.Sequential(
            nn.Linear(30, 128),
            nn.PReLU(),
            nn.Linear(128, 64),
            nn.PReLU(),
            nn.Linear(64, 12),
        )

        self.final_net = nn.Sequential(
            nn.Linear(64 * channels + 11 + 11 + 8 + 5 + 6 + 12, 128),
            nn.PReLU(),
            nn.Linear(128, 64),
            nn.PReLU(),
            nn.Linear(64, 1),
        )

        self.loss_fn = nn.GaussianNLLLoss(full=False, reduction="mean", eps=1e-8)
        self.mse_loss = nn.MSELoss()
        self.save_hyperparameters()

    def forward(self, features):
        bitboards_features = features["bitboard_features_v2"]  # (17,12,8,8) positions
        success_prob_blitz = features["success_prob_blitz"]
        success_prob_rapid = features["success_prob_rapid"]
        mate_features = features["mate_features"]
        motif_features = features["motif_features"]
        stockfish_features = features["stockfish_flat_features"]
        stockfish_depth = features["stockfish_depth_features"]
        solver_color = features["solver_color_feature"]

        stockfish_depth = torch.flatten(
            # Reshape from [batchsize,2,15] to [batchsize,30].
            stockfish_depth,
            start_dim=1,
            end_dim=2,
        )
        sd_x = self.stockfish_depth_net(stockfish_depth)
        bitboards_features = torch.flatten(
            # Reshape from [batchsize,13,12,8,8] to [batchsize,204,8,8]
            bitboards_features,
            start_dim=1,
            end_dim=2,
        )

        x = self.PReLU(self.bn1(self.conv1(bitboards_features)))

        x = self.film_layer(x, solver_color)
        x = self.residual_blocks(x)
        x = self.chess_residual_blocks(x)
        x = x.view(x.size(0), -1)
        merged = torch.cat(
            [
                x,
                success_prob_blitz,
                success_prob_rapid,
                mate_features,
                motif_features,
                stockfish_features,
                sd_x,
            ],
            dim=1,
        )
        x = self.final_net(merged)
        return x

    def training_step(self, batch, batch_idx):
        features = batch["features"]
        target = batch["target"] 
        deviation = batch["deviation"]

        output_scaled = self(features)

        # Compute loss on scaled values (for optimization).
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

            # Compute unscaled loss for logging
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
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=inverse_sqrt_schedule(self.hparams.warmup_steps)
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
