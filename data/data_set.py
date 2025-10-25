import random
from features.feature_config import FeatureConfig
import zarr
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import IterableDataset


class PuzzlePredictionIterableDataSet(IterableDataset):
    """Zarr-based iterable dataset."""

    def __init__(
        self,
        device: torch.device,
        zarr_store_path: Path,
        feature_config: FeatureConfig,
        stage: str,
        indices: list[int] = None,
        shuffle_buffer_size: int = 5 * 1024,
        target_scaler=None,
        feature_scalers={},
    ):
        self.device = device
        self.zarr_store_path = zarr_store_path
        self.shuffle_buffer_size = shuffle_buffer_size
        self.feature_config = feature_config
        self.feature_groups = {
            fg_cls().name: fg_cls() for fg_cls in feature_config.feature_groups
        }
        self.root = None  # Zarr store will be initialized per worker.
        self.metadata_root = zarr.open(self.zarr_store_path)
        self.stage = stage
        self.indices = indices
        self.mapping = None
        self.target_scaler = target_scaler
        self.feature_scalers = feature_scalers

    def __len__(self):
        if self.indices:
            return len(self.indices)
        return self.metadata_root["fen"].size

    def _configure_worker(self):
        worker_info = torch.utils.data.get_worker_info()
        num_workers = worker_info.num_workers if worker_info else 1
        worker_id = worker_info.id if worker_info else 0
        # Open worker-specific zarr store.
        self.root = zarr.open(self.zarr_store_path, mode="r")

        # Distribute chunks evenly among workers.
        total_chunks = self.root["fen"].nchunks
        chunks_per_worker = total_chunks // num_workers
        remainder = total_chunks % num_workers

        if worker_id < remainder:
            start_chunk = worker_id * (chunks_per_worker + 1)
            end_chunk = start_chunk + (chunks_per_worker + 1)
        else:
            start_chunk = (
                remainder * (chunks_per_worker + 1)
                + (worker_id - remainder) * chunks_per_worker
            )
            end_chunk = start_chunk + chunks_per_worker

        return list(range(start_chunk, end_chunk))

    def prepare_indices_for_worker(self):
        """Prepare a mapping of chunks to indices for the current worker.

        This method converts a global index list of sample indices from list into a per-chunk local index mapping,
        so that during iteration, the dataset only processes the specific chunks and samples the worker
        needs to handle, avoiding unnecessary iteration over chunks that don't have indexes for current worker.
        """
        # Determine chunk size from the zarr array’s chunking scheme.
        chunk_size = self.root["fen"].chunks[0]
        # Build mapping: {chunk_id: [local_idx_1,local_idx_2, ...]}.
        mapping: dict[int, list[int]] = {}
        for global_idx in self.indices:
            chunk_id = global_idx // chunk_size
            local_idx = global_idx % chunk_size
            # Only include if this worker owns the chunk.
            if chunk_id in self.chunk_indices:
                mapping.setdefault(chunk_id, []).append(local_idx)
        # Cache mapping for future epochs.
        self.mapping = mapping
        # Replace chunk_indices with only those containing requested samples.
        self.chunk_indices = list(mapping.keys())

    def __iter__(self):
        self.chunk_indices = self._configure_worker()

        if self.indices and self.mapping == None:
            self.prepare_indices_for_worker()

        if self.stage == "fit":
            random.shuffle(self.chunk_indices)

        shuffle_buffer = []

        for chunk_idx in self.chunk_indices:
            # Load only required feature groups.
            feature_data = {}
            for feature_group_name in self.feature_groups.keys():
                if not feature_group_name in self.root:
                    raise RuntimeError(
                        f"Feature group: {feature_group_name} name not in zarr root."
                    )
                feature_data[feature_group_name] = (
                    self.root[feature_group_name].blocks[chunk_idx].copy()
                )
                # Scale the data if needed.
                if (
                    feature_group_name in self.feature_scalers.keys()
                    and self.feature_scalers[feature_group_name] is not None
                ):
                    feature_data[feature_group_name] = self.feature_scalers[
                        feature_group_name
                    ].transform(feature_data[feature_group_name])

            # Add train/validation only data.
            if self.stage == "train" or self.stage == "validation":
                rt_arr = self.root["rating"].blocks[chunk_idx].copy()
                if self.target_scaler is not None:
                    rt_arr = self.target_scaler.transform(rt_arr.reshape(-1, 1))
                rt_dev_arr = self.root["rating_deviation"].blocks[chunk_idx].copy()
                if self.target_scaler is not None:
                    rt_dev_arr = rt_dev_arr / self.target_scaler.scale_

            chunk_len = len(self.root["fen"].blocks[chunk_idx])
            local_positions = (
                self.mapping.get(chunk_idx, range(chunk_len))
                if self.mapping
                else range(chunk_len)
            )

            # Iterate over samples in this chunk.
            for i in local_positions:
                # Create sample.
                if self.stage == "train" or self.stage == "validation":
                    sample = {
                        "features": {},
                        "target": torch.tensor(rt_arr[i]),
                        "deviation": torch.tensor(rt_dev_arr[i]),
                    }
                else:
                    sample = {
                        "features": {},
                    }

                # Add features to sample features.
                for feature_group_name in self.feature_groups.keys():
                    sample["features"][feature_group_name] = torch.from_numpy(
                        feature_data[feature_group_name][i]
                    )

                # Shuffle buffer.
                if self.shuffle_buffer_size <= 0:
                    yield sample
                elif len(shuffle_buffer) < self.shuffle_buffer_size:
                    shuffle_buffer.append(sample)
                else:
                    idx = random.randint(0, self.shuffle_buffer_size - 1)
                    yield shuffle_buffer[idx]
                    shuffle_buffer[idx] = sample

        # Flush remaining samples from buffer.
        if self.shuffle_buffer_size > 0 and len(shuffle_buffer) > 0:
            random.shuffle(shuffle_buffer)
            yield from shuffle_buffer
