import os
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import zarr
from data.data_set import PuzzlePredictionIterableDataSet
from features.feature_config import FeatureConfig
import polars as pl
import lightning as L
from sklearn.preprocessing import StandardScaler
import joblib
from data.nd_scaler import NDStandardScaler
from tqdm.contrib.concurrent import process_map
from features.maia_2_features import ensure_maia2_models
from utils.board_and_move_utils import get_board_and_moves


class FeatureGroupNotFoundError(Exception):
    """Raised when a required feature group is missing in the zarr store."""

    pass


class FeatureComputationError(Exception):
    """Raised when feature computation produces invalid (NaN) values."""

    pass


class PuzzlePredictorDataModule(L.LightningDataModule):
    def __init__(
        self,
        device,
        feature_config: FeatureConfig,
        scale_rating_variable: bool,
        batch_size: int = 1024,
        num_workers=4,
        chunk_size=1024,
    ):
        super().__init__()
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.data_dir: Path = Path("./data")
        self.data_raw_dir: Path = self.data_dir / "raw"
        self.data_processed_dir: Path = self.data_dir / "processed"
        self.splitted_indexes = self.data_processed_dir / "splitted"
        self.chunk_size = chunk_size
        self.train_raw_file_path: Path = self.data_raw_dir / "training_data_02_01.csv"
        self.prediction_raw_file_path: Path = (
            self.data_raw_dir / "testing_data_cropped.csv"
        )
        self.train_features_zarr: Path = self.data_processed_dir / "train_features_zarr"
        self.prediction_features_zarr: Path = (
            self.data_processed_dir / "prediction_features_zarr"
        )

        self.feature_config = feature_config
        self.feature_groups = {
            fg_cls().name: fg_cls() for fg_cls in feature_config.feature_groups
        }
        self.scale_rating_variable = scale_rating_variable
        self.target_scaler = StandardScaler() if scale_rating_variable else None
        self.feature_scalers = {}
        self.scalers_folder: Path = self.data_dir / "scalers"
        self.scaler_path: Path = self.scalers_folder / "target_scaler.pkl"

    def prepare_data(self):
        """One-time data preparation (creating stratified k_fold indexes for train and validation dataset and Zarr arrays creation)."""
        print("Preparing data.")
        self.data_processed_dir.mkdir(parents=True, exist_ok=True)
        self.splitted_indexes.mkdir(parents=True, exist_ok=True)

        if not os.path.exists(self.splitted_indexes / "train_idx.csv"):
            print("Preparing stratified train/validation indices.")
            self.prepare_train_test_indices()

        self._create_zarr_store(
            self.train_raw_file_path, self.train_features_zarr, is_train=True
        )

        self._create_zarr_store(
            self.prediction_raw_file_path, self.prediction_features_zarr, is_train=False
        )

        if "maia_2_features" in self.feature_groups.keys():
            print("Ensuring maia 2 models are downloaded.")
            ensure_maia2_models()

        self._ensure_features(self.train_features_zarr)
        self._ensure_features(self.prediction_features_zarr)

    def setup(self, stage: str):
        if stage == "fit":
            # Prepare train dataset.
            train_idx_file = self.splitted_indexes / f"train_idx.csv"
            train_indices = pl.read_csv(train_idx_file).to_series().to_list()
            self._ensure_rating_scaler(train_indices)
            self._ensure_features_scalers()
            self.train_dataset = PuzzlePredictionIterableDataSet(
                indices=train_indices,
                zarr_store_path=self.train_features_zarr,
                feature_config=self.feature_config,
                device=self.device,
                stage="train",
                target_scaler=self.target_scaler,
                feature_scalers=self.feature_scalers,
            )
            # Prepare validation dataset.
            validation_idx_file = self.splitted_indexes / f"val_idx.csv"
            validation_indices = pl.read_csv(validation_idx_file).to_series().to_list()
            self.val_dataset = PuzzlePredictionIterableDataSet(
                indices=validation_indices,
                zarr_store_path=self.train_features_zarr,
                feature_config=self.feature_config,
                device=self.device,
                stage="validation",
                shuffle_buffer_size=0,
                target_scaler=self.target_scaler,
                feature_scalers=self.feature_scalers,
            )
        if stage == "predict":
            # Prepare prediction dataset.
            self._ensure_rating_scaler()
            self._ensure_features_scalers()
            self.prediction_dataset = PuzzlePredictionIterableDataSet(
                zarr_store_path=self.prediction_features_zarr,
                feature_config=self.feature_config,
                device=self.device,
                stage="predict",
                shuffle_buffer_size=0,
                target_scaler=self.target_scaler,
                feature_scalers=self.feature_scalers,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=True,
            prefetch_factor=4,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=True,
            prefetch_factor=4,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.prediction_dataset, batch_size=self.batch_size, num_workers=1
        )

    def _create_zarr_store(self, csv_path: Path, zarr_path: Path, is_train: bool):
        """Create a zarr store and initialize arrays for all configured feature groups.

        Args:
            csv_path (Path): Path to the CSV file containing raw data.
            zarr_path (Path): Path where the zarr store will be created.
            is_train (bool): Whether this is for training data (includes rating columns) or prediction data.
        """

        store = zarr.storage.LocalStore(zarr_path)
        root = zarr.open_group(store=store, mode="a")

        self._ensure_base_datasets(store, root, is_train, csv_path)
        row_count = len(pl.read_csv(csv_path))
        # Ensure we have array created for each feature group in config
        for feature_group_name in self.feature_groups.keys():
            if feature_group_name not in root:
                arr = zarr.create_array(
                    store=store,
                    name=feature_group_name,
                    shape=(row_count,) + self.feature_groups[feature_group_name].shape,
                    dtype=self.feature_groups[feature_group_name].dtype,
                    chunks=(self.chunk_size,)
                    + self.feature_groups[feature_group_name].shape,
                    fill_value=np.nan,
                )
                arr.attrs["feature_calculated"] = False

    def _ensure_base_datasets(self, store, root, is_train: bool, csv_path: Path):
        """Ensure we have data from dataset provided by competition processed and stored in zarr dataset.

        Args:
            store: Zarr storage.
            root: Zarr group root.
            is_train (bool):  Whether to include training-specific arrays (rating, rating_deviation).
            csv_path (Path): Path to the CSV file to load.

        """
        missing_arrays = []
        expected_arrays = ["success_prob_rapid", "success_prob_blitz", "fen", "moves"]
        if is_train:
            expected_arrays.extend(["rating", "rating_deviation"])
        for expected_array in expected_arrays:
            if not expected_array in root:
                missing_arrays.append(expected_array)

        if len(missing_arrays) == 0:
            return root["fen"].size

        df = pl.read_csv(csv_path)
        row_count = len(df)
        for array_name in missing_arrays:
            if array_name == "success_prob_rapid":
                arr = zarr.create_array(
                    store=store,
                    name="success_prob_rapid",
                    shape=(row_count, 11),
                    chunks=(self.chunk_size, 11),
                    dtype=np.float32,
                )
                rapid_cols = [f"success_prob_rapid_{r}" for r in range(1050, 2150, 100)]
                rapid_data = df.select(rapid_cols).to_numpy()
                root["success_prob_rapid"][:] = rapid_data
                arr.attrs["feature_calculated"] = True

            elif array_name == "success_prob_blitz":
                arr = zarr.create_array(
                    store=store,
                    name="success_prob_blitz",
                    shape=(row_count, 11),
                    chunks=(self.chunk_size, 11),
                    dtype=np.float32,
                )
                blitz_cols = [f"success_prob_blitz_{r}" for r in range(1050, 2150, 100)]
                blitz_data = df.select(blitz_cols).to_numpy()
                root["success_prob_blitz"][:] = blitz_data
                arr.attrs["feature_calculated"] = True

            elif array_name == "fen":
                zarr.create_array(
                    store=store,
                    name="fen",
                    shape=(row_count,),
                    chunks=(self.chunk_size,),
                    dtype=np.dtypes.StringDType(),
                )
                fen_data = df.select("FEN").to_numpy().flatten()
                root["fen"][:] = fen_data

            elif array_name == "moves":
                zarr.create_array(
                    store=store,
                    name="moves",
                    shape=(row_count,),
                    chunks=(self.chunk_size,),
                    dtype=np.dtypes.StringDType(),
                )
                moves_data = df.select("Moves").to_numpy().flatten()
                root["moves"][:] = moves_data

            elif array_name == "rating":
                zarr.create_array(
                    store=store,
                    name="rating",
                    shape=(row_count,),
                    chunks=(self.chunk_size,),
                    dtype=np.float32,
                )
                rating_data = df.select("Rating").to_numpy().flatten()
                root["rating"][:] = rating_data

            elif array_name == "rating_deviation":
                zarr.create_array(
                    store=store,
                    name="rating_deviation",
                    shape=(row_count,),
                    chunks=(self.chunk_size,),
                    dtype=np.float32,
                )
                rating_deviation_data = (
                    df.select("RatingDeviation").to_numpy().flatten()
                )
                root["rating_deviation"][:] = rating_deviation_data

    def _ensure_features(self, zarr_path: Path):
        """Compute missing features for all chunks in the zarr store.

        Uses multiprocessing to compute features in parallel for improved performance.

        Args:
            zarr_path (Path): Path to the zarr store containing FEN and moves data.
        """
        root = zarr.open(zarr_path, mode="r+")
        total_chunks = root["fen"].nchunks
        not_fully_calculated_features = []
        for feature_group_name in self.feature_groups.keys():
            if root[feature_group_name].attrs["feature_calculated"] == False:
                print(f"Feature {feature_group_name} not fully calculated.")
                not_fully_calculated_features.append(feature_group_name)
        if len(not_fully_calculated_features) == 0:
            return

        feature_computation_tasks = [
            (
                zarr_path,
                i,
                self.feature_groups,
                self.chunk_size,
                not_fully_calculated_features,
            )
            for i in range(total_chunks)
        ]

        feature_computation_results = process_map(
            missing_feature_computation_worker,
            feature_computation_tasks,
            chunksize=1,
            max_workers=self.num_workers,
            desc="⏳ Computing features.",
        )
        for feature_group_name in self.feature_groups.keys():
            root[feature_group_name].attrs["feature_calculated"] = True

    def _fit_rating_scaler(self, train_indices: list):
        """Fit the rating scaler on training data and save it.

        Args:
            train_indices (list): Train indices to use for fitting.
        """
        print("Fitting rating scaler.")
        df = pl.read_csv(self.train_raw_file_path)
        y_train = df[train_indices]["Rating"].to_numpy().reshape(-1, 1)
        self.target_scaler.fit(y_train)
        self.scalers_folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.target_scaler, self.scaler_path)

    def _ensure_rating_scaler(self, train_indices: list = None):
        """Load or fit the rating scaler.

        Args:
            train_indices (list, optional): Indices to use for fitting. Required if scaler doesn't exist.

        Raises:
            RuntimeError:  If trying to fit scaler on prediction data instead of training data.
        """
        if not self.scale_rating_variable:
            return
        if os.path.exists(self.scaler_path):
            self.target_scaler = joblib.load(self.scaler_path)
        else:
            if train_indices is not None:
                self._fit_rating_scaler(train_indices)
            else:
                raise RuntimeError(
                    f"Trying to fit rating scaler using prediction dataset. Fitting of rating scaler should only be performed on test set."
                )

    def _ensure_features_scalers(self):
        """Load or fit scalers for each feature group that requires scaling."""
        store = zarr.storage.LocalStore(self.train_features_zarr)
        root = zarr.open_group(store=store, mode="r")
        for group_name in self.feature_groups.keys():
            if not self.feature_groups[group_name].scale:
                continue
            scaler_path = self.scalers_folder / self.feature_groups[group_name].name
            if os.path.exists(scaler_path):
                self.feature_scalers[group_name] = joblib.load(scaler_path)
            else:
                scaler = NDStandardScaler()
                chunks = root[group_name].nchunks

                # Iterate over each chunk and partial-fit on train rows.
                for block_idx in range(chunks):
                    batch = root[group_name].blocks[block_idx]
                    scaler.partial_fit(batch)

                # Save fitted scaler.
                self.feature_scalers[group_name] = scaler
                os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
                joblib.dump(scaler, scaler_path)

    def prepare_train_test_indices(self, validation_fraction=0.02, n_bins=20):
        """Create and save stratified train/validation split indices.

        Uses rating quantiles to maintain approximate distribution across splits.

        Args:
            validation_fraction (float, optional): Fraction of data to use for validation. Defaults to 0.02.
            n_bins (int, optional): Number of bins for stratification based on rating distribution. Defaults to 20.
        """
        # Read raw training data.
        df = pl.read_csv(self.train_raw_file_path)
        X = df["PuzzleId"]
        y = df["Rating"].to_numpy()

        # Bin the targets to preserve approximate distribution after split.
        bins = np.quantile(y, np.linspace(0, 1, n_bins + 1))
        y_binned = np.digitize(y, bins, right=True)

        # Perform a single stratified train/test split on indices only.
        train_idx, val_idx = train_test_split(
            np.arange(len(y)),
            test_size=validation_fraction,
            shuffle=True,
            random_state=42,
            stratify=y_binned,
        )

        # Save index files.
        pl.DataFrame({"idx": train_idx}).write_csv(
            self.splitted_indexes / "train_idx.csv"
        )
        pl.DataFrame({"idx": val_idx}).write_csv(self.splitted_indexes / "val_idx.csv")


def missing_feature_computation_worker(args: tuple):
    """ "Compute missing features for a single chunk in the zarr store.

    This function is designed to run as a worker process in parallel.

    Args:
        args (tuple):  Tuple containing (zarr_path, chunk_idx, feature_groups, chunk_size, not_fully_calculated_features).

    Raises:
        FeatureGroupNotFoundError: Raised when feature group name is not found in zarr root.
        FeatureComputationError: Raised when feature computation returns NaN.
    """
    zarr_path, chunk_idx, feature_groups, chunk_size, not_fully_calculated_features = (
        args
    )
    root = zarr.open(zarr_path, mode="r+")
    feature_data = {}
    fens = root["fen"].blocks[chunk_idx].copy()
    moves_list = root["moves"].blocks[chunk_idx].copy()
    groups_needing_update = []

    # Check which feature groups need updates.
    for feature_group_name in not_fully_calculated_features:
        if feature_group_name not in root:
            raise FeatureGroupNotFoundError(
                f"Feature group '{feature_group_name}' not found in zarr root."
            )

        feature_data[feature_group_name] = (
            root[feature_group_name].blocks[chunk_idx].copy()
        )
        if np.isnan(feature_data[feature_group_name]).any():
            groups_needing_update.append(feature_group_name)

    if len(groups_needing_update) == 0:
        return

    # Process each sample in the chunk and compute missing features.
    num_in_chunk = len(fens)
    for local_idx in range(num_in_chunk):
        missing_for_sample = []
        for missing_group_name in groups_needing_update:
            if np.isnan(feature_data[missing_group_name][local_idx]).any():
                missing_for_sample.append(missing_group_name)

        if len(missing_for_sample) == 0:
            continue

        boards, moves_seq = get_board_and_moves(fens[local_idx], moves_list[local_idx])

        for feature_group_name in missing_for_sample:
            feature_data[feature_group_name][local_idx] = feature_groups[
                feature_group_name
            ].compute(boards, moves_seq)
            if np.isnan(feature_data[feature_group_name][local_idx]).any():
                raise FeatureComputationError(
                    f"Incorrect computation in {feature_group_name} result contains NaN values."
                )

    # Write back the updated data.
    for feature_group_name in groups_needing_update:
        root[feature_group_name].blocks[chunk_idx] = feature_data[feature_group_name]
