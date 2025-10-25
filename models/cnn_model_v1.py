import lightning as L
from torch import nn
import torch

from features.feature_config import FeatureConfig
from features.board_representation_feature_groups import BitboardFeatures
from features.success_probability_feature_groups import (
    SuccessProbabilityBlitz,
    SuccessProbabilityRapid,
)
from models.blocks.residual_block import ResidualBlock

CNN_MODEL_V1_CONFIG = FeatureConfig(
    feature_groups=[
        BitboardFeatures,
        SuccessProbabilityRapid,
        SuccessProbabilityBlitz,
    ]
)

kernel_sizes = [
    (3, 3),
    (3, 3),
    (3, 3),
    (3, 3),
    (3, 3),
]


class CnnModel(L.LightningModule):
    """CNN model for chess puzzle difficulty prediction(v1).

    This module implements a CNN architecture for predicting chess puzzle
    ratings. It serves as a baseline model using:
    - 156-channel bitboard input (13 positions × 12 piece types)
    - Basic success probability features (Maia-2 rapid/blitz)
    - Standard residual blocks with 3×3 kernels
    - Simple MLP fusion layers
    - ReduceLROnPlateau scheduler

    Args:
        learning_rate (float, optional): Initial learning rate for Adam optimizer. Defaults to 0.001.
        channels (int, optional): Number of channels in convolutional blocks. Defaults to 64.
        warmup_steps (int, optional): Number of warmup steps for learning rate schedule. Defaults to 4000.
    """

    def __init__(
        self,
        learning_rate=0.002,
        channels=64,
        warmup_steps=2000,
    ):
        super(CnnModel, self).__init__()
        self.save_hyperparameters()

        self.feature_config = CNN_MODEL_V1_CONFIG
        self.learning_rate = learning_rate
        self.channels = channels

        # Initial convolution to transform from 156(13x12) input channels to desired.
        self.conv1 = nn.Conv2d(
            in_channels=156,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(channels)
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(channels=channels, kernel_size=ks) for ks in kernel_sizes]
        )
        self.rapid_prob = nn.Linear(11, 128)
        self.blitz_prob = nn.Linear(11, 128)

        self.fc_combined_probability = nn.Linear(128 + 128, 512)

        self.fc_final = nn.Linear(64 * channels + 512, 1)
        self.loss_fn = nn.GaussianNLLLoss(full=False, reduction="mean", eps=1e-4)
        self.mse_loss = nn.MSELoss()

    def forward(self, features):
        bitboards_features = features[CNN_MODEL_V1_CONFIG.feature_groups]
        success_prob_blitz = features["success_prob_blitz"]
        success_prob_rapid = features["success_prob_rapid"]

        bitboards_features = torch.flatten(
            # Reshape from [batchsize,17,12,8,8] to [batchsize,204,8,8].
            bitboards_features,
            start_dim=1,
            end_dim=2,
        )
        x = self.relu(self.bn1(self.conv1(bitboards_features)))
        x = self.residual_blocks(x)
        x = x.view(x.size(0), -1)
        rapid_x = self.relu(self.rapid_prob(success_prob_rapid))
        blitz_x = self.relu(self.blitz_prob(success_prob_blitz))
        combined_prob = torch.cat((rapid_x, blitz_x), dim=1)
        combined_prob_x = self.fc_combined_probability(combined_prob)

        combined = torch.cat((x, combined_prob_x), dim=1)
        x = self.fc_final(combined)
        return x

    def training_step(self, batch, batch_idx):
        features = batch["features"]
        target = batch["target"]
        deviation = batch["deviation"]

        output_scaled = self(features)

        loss = self.loss_fn(output_scaled, target, deviation)

        # Inverse transform for logging unscaled values
        with torch.no_grad():
            scaler = self.trainer.datamodule.target_scaler
            output_unscaled = torch.tensor(
                scaler.inverse_transform(output_scaled.cpu())
            )
            target_unscaled = torch.tensor(scaler.inverse_transform(target.cpu()))

            # Compute unscaled loss for logging
            unscaled_loss = self.mse_loss(output_unscaled, target_unscaled)

            # Log both scaled (for optimization monitoring) and unscaled (for interpretation)
            self.log("train_loss", loss)
            self.log("train_loss_unscaled", unscaled_loss)
        return loss

    def validation_step(self, batch, batch_idx):
        features = batch["features"]
        target = batch["target"]
        deviation = batch["deviation"]
        output_scaled = self(features)
        loss = self.loss_fn(output_scaled, target, deviation)

        # Inverse transform for logging unscaled values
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
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=True,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val_loss_unscaled",
                "frequency": 1,
            },
        }
