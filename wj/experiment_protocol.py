"""Canonical heterogeneous-CSI pretrain/zero-shot split used by this project."""
from __future__ import annotations

import json
from pathlib import Path


PRETRAIN_SUBSETS = (
    "car1-rsf1", "car4-rsf1", "car7-rsf1", "car10-rsf1",
    "car1-rsf2", "car4-rsf2", "car7-rsf2", "car10-rsf2",
)

ZERO_SHOT_SUBSETS = (
    "car13-rsf1", "car13-rsf2", "car13-rsf3", "car13-rsf4",
)

EXPECTED_CSI_SHAPES = {
    "car1-rsf1": (2, 32, 32), "car4-rsf1": (2, 16, 32),
    "car7-rsf1": (2, 8, 64), "car10-rsf1": (2, 16, 64),
    "car1-rsf2": (2, 16, 64), "car4-rsf2": (2, 4, 64),
    "car7-rsf2": (2, 32, 32), "car10-rsf2": (2, 16, 32),
    "car13-rsf1": (2, 32, 32), "car13-rsf2": (2, 32, 64),
    "car13-rsf3": (2, 16, 32), "car13-rsf4": (2, 32, 32),
}


def available_subsets(data_dir):
    path = Path(data_dir).expanduser() / "summary.json"
    if not path.is_file():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")).get("subsets", []))


def resolve_pretrain_subsets(data_dir, requested=None):
    """Use an explicit list, otherwise apply the 8-subset protocol when available."""
    if requested:
        return list(requested)
    available = available_subsets(data_dir)
    if set(PRETRAIN_SUBSETS).issubset(available):
        return list(PRETRAIN_SUBSETS)
    return None  # Preserve generic/legacy behavior: SequenceDataset loads all.


def resolve_zero_shot_subsets(data_dir, requested=None, train_subsets=None):
    """Use an explicit list, otherwise discover the four held-out car13 subsets."""
    if requested:
        result = list(requested)
    else:
        available = available_subsets(data_dir)
        result = list(ZERO_SHOT_SUBSETS) if set(ZERO_SHOT_SUBSETS).issubset(available) else []
    training = train_subsets if train_subsets is not None else resolve_pretrain_subsets(data_dir)
    overlap = set(result) & set(training or [])
    if overlap:
        raise ValueError(f"Zero-shot subsets overlap training subsets: {sorted(overlap)}")
    return result


def describe_protocol(data_dir, train_subsets, zero_shot_subsets):
    available = available_subsets(data_dir)
    selected = list(train_subsets or available)
    missing = [name for name in selected + list(zero_shot_subsets) if name not in available]
    if available and missing:
        raise KeyError(f"Protocol references missing subsets {missing}; available={available}")
    return {
        "train_subsets": selected,
        "zero_shot_subsets": list(zero_shot_subsets),
        "available_subsets": available,
    }
