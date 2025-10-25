import argparse
import warnings
from data.data_module import PuzzlePredictorDataModule
from models.model_registry import MODEL_REGISTRY, ModelConfig
import torch
from pytorch_lightning.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import LearningRateFinder
from lightning.pytorch.callbacks import LearningRateMonitor
import time
import lightning as L
import traceback
import multiprocessing as mp

warnings.filterwarnings(
    "ignore",
    message=".*vlen-utf8.*currently not part in the Zarr format 3 specification.*",
)


def train_model(trained_model_config: ModelConfig):
    L.seed_everything(trained_model_config.seed, workers=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_module = PuzzlePredictorDataModule(
        device,
        feature_config=trained_model_config.feature_config,
        scale_rating_variable=trained_model_config.scale_rating_variable,
    )
    model = trained_model_config.model_class()
    logger = TensorBoardLogger(
        "tb_logs", name=trained_model_config.name, version=trained_model_config.version
    )

    early_stop_callback = EarlyStopping(monitor="val_loss", patience=20, mode="min")

    checkpoint_callback = ModelCheckpoint(
        dirpath=logger.log_dir,
        save_last=True,
        filename="best-{epoch:02d}-{val_loss:.2f}",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
    )
    trainer = L.Trainer(
        deterministic="warn",
        max_epochs=100,
        logger=logger,
        callbacks=[
            checkpoint_callback,
            early_stop_callback,
            LearningRateMonitor("epoch"),
        ],
        gradient_clip_val=1.0,
    )
    try:
        trainer.fit(
            model=model,
            datamodule=data_module,
            ckpt_path="last",
        )
    except Exception as e:
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description="Train chosen chess puzzle prediction model."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model configuration to use.",
    )
    args = parser.parse_args()
    if args.model not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{args.model}' not found in registry. Available models: {list(MODEL_REGISTRY.keys())}"
        )

    trained_model_config = MODEL_REGISTRY[args.model]
    train_model(trained_model_config)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    start_time = time.time()
    main()
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Execution time: {execution_time} seconds")
