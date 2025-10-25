import argparse
from pathlib import Path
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

warnings.filterwarnings(
    "ignore",
    message=".*vlen-utf8.*currently not part in the Zarr format 3 specification.*",
)


def find_best_checkpoint(model_config: ModelConfig):
    checkpoint_dir = Path(f"./tb_logs/{model_config.name}/{model_config.version}")
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    checkpoint_files = list(checkpoint_dir.glob("*.ckpt"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint files found in {checkpoint_dir}")
    # Parse validation losses and find the best one.
    best_checkpoint = None
    best_loss = float("inf")

    for ckpt_file in checkpoint_files:
        # Extract validation loss from filename.
        # Pattern: best-epoch=X-val_loss=Y.ckpt
        filename = ckpt_file.name
        if "val_loss=" in filename:
            loss_str = filename.split("val_loss=")[1].split(".ckpt")[0]
            val_loss = float(loss_str)

            if val_loss < best_loss:
                best_loss = val_loss
                best_checkpoint = ckpt_file
    print(f"Selected best checkpoint: {best_checkpoint.name} with val_loss={best_loss}")
    return best_checkpoint


def predict_using_model(model_config: ModelConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_module = PuzzlePredictorDataModule(
        device,
        feature_config=model_config.feature_config,
        scale_rating_variable=model_config.scale_rating_variable,
    )
    best_checkpoint = find_best_checkpoint(model_config)
    model = model_config.model_class.load_from_checkpoint(best_checkpoint)

    trainer = L.Trainer()

    try:
        predictions = trainer.predict(model=model, datamodule=data_module)

        with open("prediction.txt", "w") as f:
            for tensor in predictions:
                values_in_tensor = tensor.flatten()
                for value in values_in_tensor:
                    f.write(f"{value}\n")

    except Exception as e:
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description="Predict using chosen chess puzzle prediction model."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model configuration to use",
    )
    args = parser.parse_args()
    if args.model not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{args.model}' not found in registry. Available models: {list(MODEL_REGISTRY.keys())}"
        )

    model_config = MODEL_REGISTRY[args.model]
    predict_using_model(model_config)


if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Execution time: {execution_time} seconds")
