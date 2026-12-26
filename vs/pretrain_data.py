"""Frame pretraining and homogeneous multi-subset batches for both stages."""
import math
import random

import torch
from torch.utils.data import Dataset, Sampler

from dataset import SequenceDataset


def check_stats(reference, other):
    if set(reference) != set(other):
        raise ValueError("Normalization statistic keys differ")
    for key, value in reference.items():
        if value.shape != other[key].shape or not torch.allclose(value.cpu(), other[key].cpu()):
            raise ValueError(f"Normalization differs for {key}; use joint train-only statistics")


class FrameDataset(Dataset):
    """Unique aligned frames from one existing Vista split, never another split.

    Overlapping windows are deduplicated within each subset using time_ids.
    Without time_ids every window/frame remains a separate observation.
    """
    def __init__(self, root, split, subsets=None, csi_zscore=False):
        sequence = SequenceDataset(root, split, subsets)
        self.csi_zscore = bool(csi_zscore)
        self.stats = sequence.stats
        self.subset_names = sequence.subset_names
        self.payloads = list(sequence.iter_subset_payloads())
        self.indices = []
        self.groups = []
        for subset_id, (name, payload) in enumerate(self.payloads):
            if payload['rgb'].shape[:2] != payload['csi'].shape[:2]:
                raise ValueError(f"RGB/CSI frame alignment differs in {name}")
            group, seen = [], set()
            for window in range(len(payload['rgb'])):
                for frame in range(payload['rgb'].shape[1]):
                    time_id = (int(payload['time_ids'][window, frame])
                               if 'time_ids' in payload else (window, frame))
                    if time_id in seen:
                        continue
                    seen.add(time_id)
                    group.append(len(self.indices))
                    self.indices.append((subset_id, window, frame, time_id))
            if not group:
                raise ValueError(f"Empty {split} subset: {name}")
            self.groups.append(group)

    def __len__(self):
        return len(self.indices)

    def iter_subset_payloads(self):
        return iter(self.payloads)

    def __getitem__(self, index):
        subset_id, window, frame, _ = self.indices[index]
        payload = self.payloads[subset_id][1]
        rgb = SequenceDataset._rgb_float(payload['rgb'][window, frame])
        csi = payload['csi'][window, frame].float()
        if self.csi_zscore:
            csi = (csi - self.stats['csi_mean']) / self.stats['csi_std']
        return {'rgb': rgb, 'csi': csi, 'subset_id': subset_id}

    def csi_diagnostics(self, max_values=1_000_000):
        """Cheap deterministic summaries of the tensors actually fed to the encoder."""
        result={}
        for name,payload in self.payloads:
            values=payload['csi'].float().reshape(-1)
            if values.numel()>max_values:
                step=max(1,values.numel()//max_values);values=values[::step][:max_values]
            if self.csi_zscore:
                values=(values-self.stats['csi_mean'])/self.stats['csi_std']
            meta=payload.get('meta',{})
            result[name]={'shape':list(payload['csi'].shape[-3:]),'mean':float(values.mean()),
                          'std':float(values.std()),'min':float(values.min()),'max':float(values.max()),
                          'stored_transform':meta.get('csi_normalization',meta.get('csi_input','unknown')),
                          'extra_joint_zscore':self.csi_zscore}
        return result


class SubsetBatchSampler(Sampler):
    """Keep each batch in one subset; balance subsets or visit every sample once."""
    def __init__(self, groups, batch_size, shuffle, balanced=False, seed=42):
        if batch_size < 1 or not groups or any(not g for g in groups):
            raise ValueError("Positive batch size and nonempty subsets required")
        self.groups = groups
        self.batch_size = batch_size
        self.shuffle, self.balanced, self.seed = shuffle, balanced, seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        counts = [math.ceil(len(g) / self.batch_size) for g in self.groups]
        return max(counts) * len(counts) if self.balanced else sum(counts)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        target = max(math.ceil(len(g)/self.batch_size) for g in self.groups)
        grouped_batches = []
        for group in self.groups:
            values = list(group)
            if self.shuffle:
                rng.shuffle(values)
            current = [values[i:i+self.batch_size] for i in range(0, len(values), self.batch_size)]
            if self.balanced:
                # Repeat whole batches: duplicate frame IDs inside one batch
                # would otherwise become false negatives in InfoNCE.
                current += rng.choices(current, k=target-len(current))
            grouped_batches.append(current)
        # Explicit subset round-robin: a batch remains shape-homogeneous, while
        # every epoch traverses every subset instead of choosing one subset.
        rounds=max(len(batches) for batches in grouped_batches)
        for round_index in range(rounds):
            order=list(range(len(grouped_batches)))
            if self.shuffle:rng.shuffle(order)
            for subset_id in order:
                batches=grouped_batches[subset_id]
                if round_index<len(batches):yield batches[round_index]


def sequence_groups(dataset):
    groups, offset = [], 0
    for _, payload in dataset.iter_subset_payloads():
        size = len(payload['rgb'])
        groups.append(list(range(offset, offset+size)))
        offset += size
    return groups
