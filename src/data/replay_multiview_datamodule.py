#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from typing import Any, Dict, Optional, Tuple, List
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Sampler
from torch import Tensor
import librosa
import numpy as np
import os
import random
import math
from src.core_scripts.data_io import wav_augmentation as nii_wav_aug
from src.core_scripts.data_io import wav_tools as nii_wav_tools
from src.data.components.dataio import load_audio, pad
from src.data.components.baseloader import Dataset_base
from src.data.components.collate_fn import multi_view_collate_fn, variable_multi_view_collate_fn, ChunkingCollator
import shlex
# augwrapper
from src.data.components.augwrapper import SUPPORTED_AUGMENTATION
from src.data.components.aug_sampling import resolve_aug_weights
from src.models.components.continual_distill_strategy import SOURCE_NOVEL, SOURCE_REPLAY

# dynamic import of augmentation methods
for aug in SUPPORTED_AUGMENTATION:
    exec(f"from src.data.components.augwrapper import {aug}")


class ReplayDataset(Dataset_base):
    def __init__(self, args, novel_list_IDs, novel_labels, replay_list_IDs, replay_labels, 
                 base_dir, novel_ratio=0.7, replay_ratio=0.3, algo=5, vocoders=[],
                 augmentation_methods=[], eval_augment=None, num_additional_real=2, num_additional_spoof=2,
                 trim_length=66800, wav_samp_rate=16000, noise_path=None, rir_path=None,
                 aug_dir=None, online_aug=True, repeat_pad=True, is_train=True, random_start=False,
                 return_source=False,
                 **kwargs):
        super(ReplayDataset, self).__init__(args, novel_list_IDs, novel_labels, base_dir, algo, vocoders,
                                          augmentation_methods, eval_augment, num_additional_real, num_additional_spoof,
                                          trim_length, wav_samp_rate, noise_path, rir_path,
                                          aug_dir, online_aug, repeat_pad, is_train, random_start)
        
        self.novel_list_IDs = novel_list_IDs
        self.novel_labels = novel_labels
        self.replay_list_IDs = replay_list_IDs
        self.replay_labels = replay_labels
        self.novel_ratio = novel_ratio
        self.replay_ratio = replay_ratio
        self.return_source = return_source
        
        # Add cache support
        self.cache_dir = kwargs.get('cache_dir')
        
        # Pre-compute augmentation indices for efficiency
        self.aug_method_count = len(self.augmentation_methods)
        self.use_augmentation = self.aug_method_count > 0

        # None -> uniform draw, which is what this did before weights existed.
        self.aug_cum_weights = resolve_aug_weights(args, self.augmentation_methods)
        if self.aug_cum_weights is not None:
            print(f"[ReplayDataset] weighted augmentation: {self.augmentation_methods} "
                  f"cum_weights={self.aug_cum_weights}")

        # Validate ratios
        if novel_ratio + replay_ratio > 1.0:
            raise ValueError(f"Sum of ratios ({novel_ratio + replay_ratio}) cannot exceed 1.0")
        
        # Calculate dataset sizes based on novel set (novel set determines epoch length)
        self.novel_size = len(novel_list_IDs)
        self.replay_size = len(replay_list_IDs)

        # Index pools per class, so a sampler can balance bona fide against spoof and not only
        # novel against replay. Labels are 1 for bona fide, 0 for spoof.
        self.novel_indices_by_class = self._indices_by_class(novel_list_IDs, novel_labels)
        self.replay_indices_by_class = self._indices_by_class(replay_list_IDs, replay_labels)

        print(f"Novel set size: {self.novel_size}")
        print(f"Replay set size: {self.replay_size}")
        print(f"Novel ratio: {novel_ratio}, Replay ratio: {replay_ratio}")
        print(
            f"Novel bona/spoof: {len(self.novel_indices_by_class[1])}/{len(self.novel_indices_by_class[0])}, "
            f"replay bona/spoof: {len(self.replay_indices_by_class[1])}/{len(self.replay_indices_by_class[0])}"
        )

    @staticmethod
    def _indices_by_class(list_IDs, labels_dict):
        pools = {0: [], 1: []}
        for index, utt_id in enumerate(list_IDs):
            pools[labels_dict[utt_id]].append(index)
        return pools

    def __len__(self):
        # Return length based on novel set
        return self.novel_size

    def _get_sample(self, utt_id, labels_dict, source=None):
        """Unified method to get a sample (removes code duplication)"""
        filepath = os.path.join(self.base_dir, utt_id)
        X = load_audio(filepath, sr=self.sample_rate, cache_dir=self.cache_dir)

        # Optimized augmentation selection
        if self.use_augmentation:
            if self.aug_cum_weights is None:
                augmethod_index = random.randrange(self.aug_method_count)
            else:
                augmethod_index = random.choices(
                    range(self.aug_method_count),
                    cum_weights=self.aug_cum_weights,
                    k=1,
                )[0]
            X = globals()[self.augmentation_methods[augmethod_index]](X, self.args, self.sample_rate,
                                                                      audio_path=filepath)

        x_inp = Tensor(X)
        target = labels_dict[utt_id]
        if self.return_source:
            return x_inp, target, source
        return x_inp, target

    def __getitem__(self, idx):
        # Handle batch indices from custom sampler
        if isinstance(idx, list):
            # This is a list of (data_type, index) tuples from our custom sampler
            batch_data = []
            for data_type, sample_idx in idx:
                if data_type == 'novel':
                    sample = self.get_novel_sample(sample_idx)
                else:  # replay
                    sample = self.get_replay_sample(sample_idx)
                batch_data.append(sample)
            return batch_data
        else:
            # Single index - fallback to novel samples
            utt_id = self.novel_list_IDs[idx]
            return self._get_sample(utt_id, self.novel_labels, SOURCE_NOVEL)

    def get_novel_sample(self, idx):
        """Get a sample from the novel set"""
        utt_id = self.novel_list_IDs[idx]
        return self._get_sample(utt_id, self.novel_labels, SOURCE_NOVEL)

    def get_replay_sample(self, idx=None):
        """Get a random sample from the replay set"""
        if idx is None:
            idx = random.randint(0, self.replay_size - 1)
        else:
            idx = idx % self.replay_size  # Handle overflow
            
        utt_id = self.replay_list_IDs[idx]
        return self._get_sample(utt_id, self.replay_labels, SOURCE_REPLAY)


class ReplaySampler(Sampler):
    """Optimized sampler that handles novel and replay data mixing.

    Two modes:

    - ratio mode (``batch_quota=None``): the original behaviour. Each batch is
      ``novel_ratio``/``replay_ratio`` of the batch size and one epoch is one pass over the novel
      set. Because the novel set is small this both under-samples replay and over-repeats novel.
    - quota mode: an explicit per-(source, class) count, e.g. 2 novel + 6 replay spoof + 8 replay
      bona fide, with the epoch length fixed by ``steps_per_epoch`` instead of the novel set size.
      This balances classes inside the batch, not just sources, and decouples replay coverage from
      how small the novel set happens to be.
    """

    def __init__(self, dataset: ReplayDataset, batch_size: int, shuffle: bool = True,
                 steps_per_epoch: Optional[int] = None, batch_quota: Optional[Dict[str, int]] = None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.novel_ratio = dataset.novel_ratio
        self.replay_ratio = dataset.replay_ratio
        self.batch_quota = dict(batch_quota) if batch_quota else None
        self.steps_per_epoch = steps_per_epoch
        self.replay_size = len(dataset.replay_list_IDs)

        if self.batch_quota is not None:
            if steps_per_epoch is None:
                raise ValueError("batch_quota requires steps_per_epoch")
            unknown = set(self.batch_quota) - {"novel", "replay_spoof", "replay_bona"}
            if unknown:
                raise ValueError(f"Unknown batch_quota keys: {sorted(unknown)}")
            self.total_per_batch = sum(self.batch_quota.values())
            if self.total_per_batch != batch_size:
                raise ValueError(
                    f"batch_quota sums to {self.total_per_batch} but batch_size is {batch_size}"
                )
            for key, pool in (
                ("replay_spoof", dataset.replay_indices_by_class[0]),
                ("replay_bona", dataset.replay_indices_by_class[1]),
            ):
                if self.batch_quota.get(key, 0) and not pool:
                    raise ValueError(f"batch_quota asks for {key} but that pool is empty")
            print(
                f"Batch composition (quota): {self.batch_quota}, "
                f"{steps_per_epoch} steps/epoch = {steps_per_epoch * self.total_per_batch:,} draws/epoch"
            )
            return

        # Calculate samples per batch
        self.novel_per_batch = int(batch_size * self.novel_ratio)
        self.replay_per_batch = int(batch_size * self.replay_ratio)

        # Adjust if needed to not exceed batch_size
        total_per_batch = self.novel_per_batch + self.replay_per_batch
        if total_per_batch > batch_size:
            self.novel_per_batch = batch_size - self.replay_per_batch

        self.total_per_batch = self.novel_per_batch + self.replay_per_batch

        print(f"Batch composition: {self.novel_per_batch} novel + {self.replay_per_batch} replay = {self.total_per_batch} total")

    def _iter_quota(self):
        novel_pool = list(range(len(self.dataset.novel_list_IDs)))
        replay_spoof_pool = self.dataset.replay_indices_by_class[0]
        replay_bona_pool = self.dataset.replay_indices_by_class[1]
        draws = (
            ('novel', novel_pool, self.batch_quota.get("novel", 0)),
            ('replay', replay_spoof_pool, self.batch_quota.get("replay_spoof", 0)),
            ('replay', replay_bona_pool, self.batch_quota.get("replay_bona", 0)),
        )
        for _ in range(self.steps_per_epoch):
            batch_indices = []
            for source, pool, count in draws:
                for _ in range(count):
                    batch_indices.append((source, pool[random.randrange(len(pool))]))
            if self.shuffle:
                random.shuffle(batch_indices)
            yield batch_indices

    def __iter__(self):
        if self.batch_quota is not None:
            yield from self._iter_quota()
            return

        # Generate novel indices once
        novel_indices = list(range(len(self.dataset.novel_list_IDs)))
        if self.shuffle:
            random.shuffle(novel_indices)

        # Pre-generate enough replay indices for entire epoch
        num_batches = math.ceil(len(novel_indices) / self.novel_per_batch)
        total_replay_needed = num_batches * self.replay_per_batch
        replay_indices = [random.randrange(self.replay_size) for _ in range(total_replay_needed)]

        replay_idx = 0

        # Generate batches more efficiently
        for i in range(0, len(novel_indices), self.novel_per_batch):
            batch_indices = []

            # Add novel samples
            novel_batch = novel_indices[i:i + self.novel_per_batch]
            batch_indices.extend([('novel', idx) for idx in novel_batch])

            # Add replay samples (pre-generated)
            replay_batch = replay_indices[replay_idx:replay_idx + self.replay_per_batch]
            batch_indices.extend([('replay', idx) for idx in replay_batch])
            replay_idx += self.replay_per_batch

            # Shuffle the batch if needed
            if self.shuffle:
                random.shuffle(batch_indices)

            yield batch_indices

    def __len__(self):
        if self.batch_quota is not None:
            return self.steps_per_epoch
        return math.ceil(len(self.dataset.novel_list_IDs) / self.novel_per_batch)



class ReplayDataLoader(DataLoader):
    """Simplified DataLoader for replay dataset"""
    
    def __init__(self, dataset: ReplayDataset, batch_size: int, shuffle: bool = True,
                 num_workers: int = 0, pin_memory: bool = False, collate_fn=None,
                 persistent_workers: bool = False, steps_per_epoch: Optional[int] = None,
                 batch_quota: Optional[Dict[str, int]] = None, **kwargs):
        # Use custom sampler
        sampler = ReplaySampler(dataset, batch_size, shuffle, steps_per_epoch, batch_quota)
        
        super().__init__(
            dataset=dataset,
            batch_size=None,  # We handle batching in the sampler
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn or self._default_collate_fn,
            persistent_workers=persistent_workers,
            **kwargs
        )

    def _default_collate_fn(self, batch):
        """Simplified default collate function"""
        # batch is a list containing one item (the complete batch from __getitem__)
        if len(batch) == 1 and isinstance(batch[0], list):
            # Extract the actual batch data
            batch_data = batch[0]
        else:
            batch_data = batch
        
        # Simple default collate - separate samples and targets
        samples, targets = zip(*batch_data)
        return list(samples), list(targets)


class ReplayDataModule(LightningDataModule):
    """LightningDataModule for replay learning with novel and replay sets"""

    def __init__(
        self,
        data_dir: str = "data/",
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        args: Optional[Dict[str, Any]] = None,
        novel_ratio: float = 0.7,
        replay_ratio: float = 0.3,
        novel_protocol_path: Optional[str] = None,
        replay_protocol_path: Optional[str] = None,
        chunking_eval: bool = False,
        enable_cache: bool = False,
        return_source: bool = False,
        steps_per_epoch: Optional[int] = None,
        batch_quota: Optional[Dict[str, int]] = None,
        val_replay_subsample: Optional[int] = None,
        val_seed: int = 1234,
    ) -> None:
        """Initialize a ReplayDataModule.

        :param data_dir: The data directory. Defaults to `"data/"`.
        :param batch_size: The batch size. Defaults to `64`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        :param args: Additional arguments.
        :param novel_ratio: Ratio of novel samples in each batch. Defaults to `0.7`.
        :param replay_ratio: Ratio of replay samples in each batch. Defaults to `0.3`.
        :param novel_protocol_path: Path to novel set protocol file.
        :param replay_protocol_path: Path to replay set protocol file.
        :param chunking_eval: Whether to use chunking for evaluation. Defaults to `False`.
        :param enable_cache: Whether to enable caching. Defaults to `False`.
        :param return_source: Whether training/validation batches include novel/replay source ids.
        :param steps_per_epoch: Fixed number of training batches per epoch. Required with
            `batch_quota`; without it an epoch is one pass over the (small) novel set.
        :param batch_quota: Per-(source, class) counts per batch, e.g.
            `{novel: 2, replay_spoof: 6, replay_bona: 8}`. Balances classes, not just sources.
        :param val_replay_subsample: Cap on replay-dev samples per class used for validation.
        :param val_seed: Seed for the replay-dev validation subsample, so the set is stable.
        """
        super().__init__()

        # Validate ratios
        if novel_ratio + replay_ratio > 1.0:
            raise ValueError(f"Sum of ratios ({novel_ratio + replay_ratio}) cannot exceed 1.0")

        # Save hyperparameters
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size
        self.data_dir = data_dir
        self.args = args
        self.enable_cache = enable_cache
        self.novel_ratio = novel_ratio
        self.replay_ratio = replay_ratio
        self.return_source = return_source
        self.steps_per_epoch = steps_per_epoch
        self.batch_quota = dict(batch_quota) if batch_quota else None
        self.val_replay_subsample = val_replay_subsample
        self.val_seed = val_seed
        # Partition order must match the dataloader order returned by val_dataloader().
        self.val_partitions: List[str] = []

        # Set protocol paths
        self.novel_protocol_path = novel_protocol_path or os.path.join(self.data_dir, 'novel_protocol.txt')
        self.replay_protocol_path = replay_protocol_path or os.path.join(self.data_dir, 'replay_protocol.txt')
        
        # Setup collate function
        self.is_variable_multi_view = args.get('is_variable_multi_view', False) if args is not None else False
        if self.is_variable_multi_view:
            print('Using variable multi-view collate function')
            self.top_k = self.args.get('top_k', 4)
            self.min_duration = self.args.get('min_duration', 16000)
            self.max_duration = self.args.get('max_duration', 64000)
            self.collate_fn = lambda x: variable_multi_view_collate_fn(
                x,
                self.top_k,
                self.min_duration,
                self.max_duration,
                self.args.wav_samp_rate,
                self.args.padding_type,
                self.args.random_start
            )
        else:
            self.collate_fn = lambda x: multi_view_collate_fn(
                x,
                self.args.views,
                self.args.wav_samp_rate,
                self.args.padding_type,
                self.args.random_start,
                self.args.view_padding_configs
            )
        
        # Validation must be deterministic: a random crop start would make val/loss wander between
        # checks for reasons that have nothing to do with the model.
        val_padding_configs = {
            view: {**config, 'random_start': False}
            for view, config in (self.args.view_padding_configs or {}).items()
        } if self.args is not None else None
        self.val_collate_fn = lambda x: multi_view_collate_fn(
            x,
            self.args.views,
            self.args.wav_samp_rate,
            self.args.padding_type,
            False,
            val_padding_configs,
        )

        # Setup evaluation collator
        self.chunking_eval = chunking_eval
        if chunking_eval:
            collator_params: Dict[str, Any] = {
                "chunk_size": self.args.get('chunk_size', 16000),
                "overlap_size": self.args.get('overlap_size', 8000),
                "enable_chunking": True
            }
            self.eval_collator = ChunkingCollator(**collator_params)
        else:
            self.eval_collator = None

    @property
    def num_classes(self) -> int:
        """Get the number of classes."""
        return 2

    def prepare_data(self) -> None:
        """Download data if needed. This method is called only from a single GPU."""
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`."""
        # Divide batch size by the number of devices
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        # Load datasets only if not loaded already
        if not self.data_train and not self.data_val and not self.data_test:
            # Setup cache configuration first
            if self.args is None:
                self.args = {}
            
            cache_enabled = self.enable_cache or self.args.get('enable_cache', False)
            cache_dir = self.args.get('cache_dir')
            
            if cache_enabled and cache_dir is not None:
                print(f"Cache is ENABLED")
                print(f"Using cache directory: {cache_dir}")
                self.args['cache_dir'] = cache_dir
            else:
                print(f"Cache is DISABLED")
                self.args['cache_dir'] = None
            
            # Load novel and replay sets efficiently
            print("Loading novel dataset...")
            novel_labels_trn, novel_files_trn = self.genList(self.novel_protocol_path, is_train=True)
            novel_labels_dev, novel_files_dev = self.genList(self.novel_protocol_path, is_dev=True)
            novel_labels_eval, novel_files_eval = self.genList(self.novel_protocol_path, is_eval=True)
            
            print("Loading replay dataset...")
            replay_labels_trn, replay_files_trn = self.genList(self.replay_protocol_path, is_train=True)
            replay_labels_dev, replay_files_dev = self.genList(self.replay_protocol_path, is_dev=True)
            replay_labels_eval, replay_files_eval = self.genList(self.replay_protocol_path, is_eval=True)
            
            print(f'Novel training trials: {len(novel_files_trn)}')
            print(f'Novel validation trials: {len(novel_files_dev)}')
            print(f'Novel evaluation trials: {len(novel_files_eval)}')
            print(f'Replay training trials: {len(replay_files_trn)}')
            print(f'Replay validation trials: {len(replay_files_dev)}')
            print(f'Replay evaluation trials: {len(replay_files_eval)}')

            # Create datasets
            self.data_train = ReplayDataset(
                self.args, 
                novel_list_IDs=novel_files_trn, 
                novel_labels=novel_labels_trn,
                replay_list_IDs=replay_files_trn, 
                replay_labels=replay_labels_trn,
                base_dir=self.data_dir+'/',
                novel_ratio=self.novel_ratio,
                replay_ratio=self.replay_ratio,
                return_source=self.return_source,
                **self.args
            )

            # For validation and test, we can use the optimized datasets from normal_multiview_datamodule
            from src.data.normal_multiview_datamodule import Dataset_for_dev, Dataset_for_eval

            # Validation is split into three partitions so a bona fide regression cannot hide behind
            # a novel-spoof improvement. Dataset_for_dev is used rather than ReplayDataset because
            # the latter reports len() == novel size and augments regardless of is_train, which made
            # every validation check novel-spoof-only and non-deterministic.
            val_args = {**self.args, 'augmentation_methods': [], 'is_dev_aug': False,
                        'random_start': False}
            partitions = self._build_val_partitions(
                novel_files_dev, novel_labels_dev, replay_files_dev, replay_labels_dev
            )
            self.val_partitions = [name for name, _, _ in partitions]
            self.data_val = [
                Dataset_for_dev(
                    val_args,
                    list_IDs=files,
                    labels=labels,
                    base_dir=self.data_dir + '/',
                    is_train=False,
                    **val_args
                )
                for _, files, labels in partitions
            ]
            for name, files, labels in partitions:
                print(f"Validation partition {name}: {len(files):,} trials")

            self.data_test = Dataset_for_eval(
                self.args, 
                list_IDs=novel_files_eval, 
                labels=None,
                base_dir=self.data_dir+'/', 
                random_start=self.args.random_start, 
                trim_length=self.args.trim_length, 
                repeat_pad=True if self.args.padding_type == 'repeat' else False,
                enable_chunking=self.chunking_eval
            )

    def _build_val_partitions(self, novel_files, novel_labels, replay_files, replay_labels):
        """Split validation into novel spoof, replay spoof and replay bona fide.

        Replay-dev is large, so each replay partition is capped at `val_replay_subsample` with a
        fixed seed: the same rows every check, and every run.
        """
        rng = random.Random(self.val_seed)

        def subsample(files, labels, wanted_label, cap):
            selected = [utt for utt in files if labels[utt] == wanted_label]
            if cap is not None and len(selected) > cap:
                selected = sorted(rng.sample(selected, cap))
            return selected, {utt: labels[utt] for utt in selected}

        novel_spoof_files, novel_spoof_labels = subsample(novel_files, novel_labels, 0, None)
        novel_bona_files, novel_bona_labels = subsample(novel_files, novel_labels, 1, None)
        replay_spoof_files, replay_spoof_labels = subsample(
            replay_files, replay_labels, 0, self.val_replay_subsample
        )
        replay_bona_files, replay_bona_labels = subsample(
            replay_files, replay_labels, 1, self.val_replay_subsample
        )

        candidates = [
            ("novel_spoof", novel_spoof_files, novel_spoof_labels),
            ("novel_bona", novel_bona_files, novel_bona_labels),
            ("replay_spoof", replay_spoof_files, replay_spoof_labels),
            ("replay_bona", replay_bona_files, replay_bona_labels),
        ]
        partitions = [entry for entry in candidates if entry[1]]
        if not partitions:
            raise RuntimeError("No validation trials found in either protocol")
        return partitions

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader."""
        return ReplayDataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=self.collate_fn,
            persistent_workers=True if self.hparams.num_workers > 0 else False,
            steps_per_epoch=self.steps_per_epoch,
            batch_quota=self.batch_quota,
        )

    def val_dataloader(self) -> List[DataLoader[Any]]:
        """One dataloader per validation partition, in `self.val_partitions` order."""
        return [
            DataLoader(
                dataset=dataset,
                batch_size=self.batch_size_per_device,
                num_workers=self.hparams.num_workers,
                pin_memory=self.hparams.pin_memory,
                shuffle=False,
                collate_fn=self.val_collate_fn,
                persistent_workers=True if self.hparams.num_workers > 0 else False
            )
            for dataset in self.data_val
        ]

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader."""
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.eval_collator,
            persistent_workers=True if self.hparams.num_workers > 0 else False
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up after training/testing."""
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Called when saving a checkpoint."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Called when loading a checkpoint."""
        pass

    def genList(self, protocol_path: str, is_train=False, is_eval=False, is_dev=False):
        """Generate list of files and their corresponding labels from protocol file.
        Optimized to read protocol file only once.
        """
        d_meta = {}
        file_list = []

        if not os.path.exists(protocol_path):
            raise FileNotFoundError(f"Protocol file not found: {protocol_path}")

        # Read protocol file only once - major optimization!
        with open(protocol_path, 'r') as f:
            l_meta = f.readlines()

        # Parse all data in single pass
        for line in l_meta:
            parts = shlex.split(line.strip())
            if len(parts) < 3:
                continue
            utt, subset, label = parts[0], parts[1], parts[2]
            label_val = 1 if label == 'bonafide' else 0
            
            if (is_train and subset == 'train') or \
               (is_dev and subset == 'dev') or \
               (is_eval and subset in ['eval', 'test']):
                file_list.append(utt)
                d_meta[utt] = label_val

        return d_meta, file_list
