from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


# AirSim RSF/RSU poses copied from
# MiSAC_0519_small_Loc_head/tools/prepare_rsf_query_dataset.py.
# Position is global xyz in metres; rpy is in degrees.
RSU_CONFIG: Dict[int, Dict[str, list[float]]] = {
    1: {"pos": [190.0, -69.7, -5.5], "rpy": [0.0, 0.0, -25.0]},
    2: {"pos": [175.6, -49.3, -5.5], "rpy": [0.0, 0.0, 97.0]},
    3: {"pos": [165.7, -72.4, -5.5], "rpy": [0.0, 0.0, -145.0]},
    4: {"pos": [229.3, -1.7, -5.5], "rpy": [0.0, 0.0, 130.0]},
    5: {"pos": [244.3, -18.2, -5.5], "rpy": [0.0, 0.0, -50.0]},
    6: {"pos": [77.4, -10.9, -5.5], "rpy": [0.0, 0.0, 65.0]},
    7: {"pos": [68.3, -32.6, -5.5], "rpy": [0.0, 0.0, -115.0]},
    8: {"pos": [201.0, -163.8, -5.5], "rpy": [0.0, 0.0, 4.0]},
    9: {"pos": [176.6, -165.7, -5.5], "rpy": [0.0, 0.0, -176.0]},
}

# CSI arrays from the referenced dataset use this link-axis order.
DEFAULT_CSI_RSF_ORDER = (1, 2, 3, 4, 7, 8)


def _rotation_matrix_rpy_deg(rpy: list[float]) -> np.ndarray:
    roll, pitch, yaw = np.deg2rad(np.asarray(rpy, dtype=np.float32))
    rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)],
                   [0, np.sin(roll), np.cos(roll)]], dtype=np.float32)
    ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0],
                   [-np.sin(pitch), 0, np.cos(pitch)]], dtype=np.float32)
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0],
                   [0, 0, 1]], dtype=np.float32)
    return rz @ ry @ rx


def world_to_rsf_xy(points_world: np.ndarray, rsf_id: int) -> np.ndarray:
    """Convert global AirSim xyz/xy to RSF-local xy in metres."""
    if rsf_id not in RSU_CONFIG:
        raise KeyError(f"Unknown RSF {rsf_id}; available RSFs: {sorted(RSU_CONFIG)}")
    points = np.asarray(points_world, dtype=np.float32)
    if points.shape[-1] == 2:
        points = np.concatenate(
            [points, np.zeros((*points.shape[:-1], 1), dtype=np.float32)], axis=-1
        )
    cfg = RSU_CONFIG[rsf_id]
    relative = (points[..., :3] - np.asarray(cfg["pos"], dtype=np.float32)) @ _rotation_matrix_rpy_deg(cfg["rpy"])
    return relative[..., :2].astype(np.float32)


@dataclass
class BuildOptions:
    history: int = 3
    pred_steps: int = 1
    undersample: int = 2
    num_samples: int = 100
    image_height: int = 64
    image_width: int = 128
    car_id: int = 1
    rsf_id: int = 1
    seed: int = 42
    train_samples: int = 70
    val_samples: int = 15
    test_samples: int = 15
    split_mode: str = "overlapping"
    fine_csi_history: int = 8
    fine_csi_future: int = 8
    fine_csi_step_ms: int = 5

    @property
    def span(self) -> int:
        return (self.history + self.pred_steps - 1) * self.undersample

    @property
    def sequence_length(self) -> int:
        return self.history + self.pred_steps


@lru_cache(maxsize=2)
def _load_dict_cached(path: str) -> dict:
    value = np.load(path, allow_pickle=True)
    value = value.item() if getattr(value, "shape", None) == () else value
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a numpy dictionary")
    return value


def _load_dict(path: str | Path) -> dict:
    return _load_dict_cached(str(path))


def _rgb_chw(rgb: np.ndarray, height: int, width: int) -> torch.Tensor:
    x = torch.as_tensor(np.asarray(rgb))
    if x.ndim != 4:
        raise ValueError(f"RGB must be [N,H,W,C] or [N,C,H,W], got {tuple(x.shape)}")
    if x.shape[-1] in (1, 3, 4):
        x = x[..., :3].permute(0, 3, 1, 2)
    elif x.shape[1] in (1, 3, 4):
        x = x[:, :3]
    else:
        raise ValueError(f"Cannot infer RGB channels from {tuple(x.shape)}")
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    x = x.float()
    if float(x.max()) > 2:
        x = x / 255.0
    return F.interpolate(x, (height, width), mode="bilinear", align_corners=False).clamp(0, 1)


@lru_cache(maxsize=1)
def _load_rgb_car(path: str, car_id: int, height: int, width: int) -> torch.Tensor:
    rgb_dict = _load_dict(path)
    car_key = f"car{car_id}"
    if car_key not in rgb_dict:
        raise KeyError(f"{path} has no {car_key!r}; keys={sorted(rgb_dict)}")
    return _rgb_chw(np.asarray(rgb_dict[car_key]), height, width)


def _csi_ri(csi: np.ndarray, rsf_index: int, rsf_id: int) -> torch.Tensor:
    x = np.asarray(csi)
    # Common raw layout is [time, rsf, antenna, subcarrier].
    if x.ndim == 4 and np.iscomplexobj(x):
        if not 0 <= rsf_index < x.shape[1]:
            raise IndexError(f"RSF {rsf_id} maps to CSI axis index {rsf_index}, but CSI has {x.shape[1]} links")
        x = x[:, rsf_index]
        x = np.stack((x.real, x.imag), axis=1)
    elif x.ndim == 3 and np.iscomplexobj(x):
        x = np.stack((x.real, x.imag), axis=1)
    elif x.ndim == 5 and x.shape[2] == 2:
        x = x[:, rsf_index]
    elif x.ndim == 5 and x.shape[-1] == 2:
        x = np.moveaxis(x[:, rsf_index], -1, 1)
    elif x.ndim == 4 and x.shape[1] == 2:
        pass
    elif x.ndim == 4 and x.shape[-1] == 2:
        x = np.moveaxis(x, -1, 1)
    else:
        raise ValueError(
            "CSI must be complex [N,RSF,A,K]/[N,A,K] or real-imag [N,2,A,K]; "
            f"got {x.shape}, complex={np.iscomplexobj(x)}"
        )
    return torch.from_numpy(np.ascontiguousarray(x)).float()


def robust_log_median_scale(values: torch.Tensor, max_values: int = 2_000_000) -> float:
    """Fit ``s = exp(median(log(abs(x))))`` on finite, non-zero CSI values.

    A deterministic strided sample bounds the cost for long raw recordings.  Real
    and imaginary components are fitted together so their relative scale is kept.
    """
    flat = values.detach().cpu().numpy().reshape(-1)
    if flat.size > max_values:
        flat = flat[::max(1, flat.size // max_values)][:max_values]
    magnitude = np.abs(flat[np.isfinite(flat)])
    magnitude = magnitude[magnitude > 0]
    return float(np.exp(np.median(np.log(magnitude)))) if magnitude.size else 1.0


def signed_log_csi(csi: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply the IndoorHZW CSI transform ``sign(x) * log1p(abs(x) / s)``."""
    return csi.sign() * torch.log1p(csi.abs() / max(float(scale), 1e-12))


@lru_cache(maxsize=1)
def _trace_xyz(path: str | Path) -> np.ndarray:
    try:
        x = np.loadtxt(path, dtype=np.float32)
    except ValueError:
        x = np.loadtxt(path, dtype=np.float32, delimiter=",")
    if x.ndim == 1:
        x = x[None]
    if x.shape[1] < 2:
        raise ValueError("GPS/trace file must have at least x and y columns")
    if x.shape[1] >= 3:
        return x[:, :3]
    return np.concatenate([x[:, :2], np.zeros((len(x), 1), dtype=np.float32)], axis=1)


def _best_csi_times(raw_ids: np.ndarray, rgb_times: np.ndarray, rows_per_rgb: int) -> tuple[np.ndarray, str]:
    raw = np.asarray(raw_ids, dtype=np.int64)
    candidates = {
        "direct": raw,
        "direct_minus_1": raw - 1,
        f"snapshot_x{rows_per_rgb}": raw * rows_per_rgb,
        f"snapshot_minus_1_x{rows_per_rgb}": (raw - 1) * rows_per_rgb,
    }
    rgb_set = set(map(int, rgb_times))
    name, values = max(candidates.items(), key=lambda item: sum(int(v) in rgb_set for v in np.unique(item[1])))
    return values, name


def _choose_blocks(valid_starts: list[int], opt: BuildOptions) -> Dict[str, list[int]]:
    """Select as many valid windows as possible, with num_samples as a cap."""
    if opt.split_mode not in {"overlapping", "chronological"}:
        raise ValueError("split_mode must be 'overlapping' or 'chronological'")
    valid = sorted(set(int(x) for x in valid_starts))
    if len(valid) < 3:
        raise RuntimeError(f"Only {len(valid)} valid windows remain; at least 3 are required for train/val/test.")

    limit = len(valid) if opt.num_samples <= 0 else min(opt.num_samples, len(valid))
    selected = valid[:limit]

    # Recompute split sizes from the actually available number of windows.
    requested = np.asarray(
        [opt.train_samples, opt.val_samples, opt.test_samples], dtype=np.float64
    )
    ratios = requested / requested.sum() if requested.sum() > 0 else np.asarray([.70, .15, .15])
    fractional = ratios * limit
    counts = np.floor(fractional).astype(np.int64)
    for index in np.argsort(-(fractional - counts))[:limit - int(counts.sum())]:
        counts[index] += 1
    # Tiny debug datasets still need all three splits.
    for index in np.flatnonzero(counts == 0):
        donor = int(np.argmax(counts))
        counts[donor] -= 1
        counts[index] += 1
    n_train, n_val, n_test = map(int, counts)

    if opt.split_mode == "overlapping":
        rng = np.random.default_rng(opt.seed)
        shuffled = [selected[i] for i in rng.permutation(limit)]
        return {
            "train": sorted(shuffled[:n_train]),
            "val": sorted(shuffled[n_train:n_train + n_val]),
            "test": sorted(shuffled[n_train + n_val:n_train + n_val + n_test]),
        }

    # Chronological mode keeps an opt.span embargo between splits. It can
    # consequently use fewer windows than overlapping mode.
    train = selected[:n_train]
    val_pool = [x for x in valid if x > train[-1] + opt.span]
    val = val_pool[:n_val]
    if not val:
        raise RuntimeError("No validation windows remain after the chronological embargo.")
    test_pool = [x for x in valid if x > val[-1] + opt.span]
    test = test_pool[:n_test]
    if not test:
        raise RuntimeError("No test windows remain after the chronological embargo.")
    return {"train": train, "val": val, "test": test}


def _save_dataset(
    out_dir: Path,
    rgb: torch.Tensor,
    csi: torch.Tensor,
    gps: torch.Tensor,
    aligned_times: np.ndarray,
    blocks: Dict[str, list[int]],
    opt: BuildOptions,
    extra_meta: dict,
    fine_context: Optional[torch.Tensor] = None,
    fine_future: Optional[torch.Tensor] = None,
    fine_valid: Optional[torch.Tensor] = None,
    beam: Optional[torch.Tensor] = None,
    beam_valid: Optional[torch.Tensor] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_raw = torch.cat([
        csi[i + t * opt.undersample][None]
        for i in blocks["train"]
        for t in range(opt.sequence_length)
    ])
    csi_mean, csi_std = train_raw.mean(), train_raw.std().clamp_min(1e-6)
    train_gps = torch.cat([gps[i:i + opt.span + 1] for i in blocks["train"]])
    gps_mean = train_gps.mean(0)
    gps_scale = train_gps.std(0).clamp_min(1.0)
    stats = {
        "csi_mean": csi_mean,
        "csi_std": csi_std,
        "gps_mean": gps_mean,
        "gps_scale": gps_scale,
    }
    for split, starts in blocks.items():
        indices = torch.tensor(
            [[i + t * opt.undersample for t in range(opt.sequence_length)] for i in starts],
            dtype=torch.long,
        )
        rgb_window = rgb[indices]
        if rgb_window.dtype != torch.uint8:
            rgb_window = (rgb_window.clamp(0, 1) * 255).round().to(torch.uint8)
        payload = {
            "rgb": rgb_window,
            "csi": csi[indices],
            "gps": gps[indices],
            "time_ids": torch.as_tensor(aligned_times, dtype=torch.long)[indices],
            "stats": stats,
            "meta": {**asdict(opt), **extra_meta, "split": split, "starts": starts},
        }
        target_indices = indices[:, opt.history:]
        if fine_context is not None:
            payload["fine_csi_context"] = fine_context[target_indices]
            payload["fine_csi_future"] = fine_future[target_indices]
            payload["fine_csi_valid"] = fine_valid[target_indices]
        if beam is not None:
            payload["beam"] = beam[target_indices]
            payload["beam_valid"] = beam_valid[target_indices]
        torch.save(payload, out_dir / f"{split}.pt")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "samples": {k: len(v) for k, v in blocks.items()},
                "history": opt.history,
                "pred_steps": opt.pred_steps,
                "undersample": opt.undersample,
                "effective_horizon_in_source_intervals": opt.span,
                "split_mode": opt.split_mode,
                "split_embargo_source_intervals": opt.span if opt.split_mode == "chronological" else 0,
                "cross_split_window_overlap": opt.split_mode == "overlapping",
                **extra_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def build_from_raw(
    out_dir: str | Path,
    rgb_npy: str | Path,
    csi_npy: str | Path,
    trace_file: str | Path,
    opt: BuildOptions,
    csi_rsf_order: Iterable[int] = DEFAULT_CSI_RSF_ORDER,
    beam_npy: Optional[str | Path] = None,
    beam_rsf_order: Iterable[int] = DEFAULT_CSI_RSF_ORDER,
    beam_horizon_ms: int = 0,
    window_writer=None,
) -> None:
    car_key = f"car{opt.car_id}"
    rgb = _load_rgb_car(str(rgb_npy), opt.car_id, opt.image_height, opt.image_width)

    csi_dict = _load_dict(str(csi_npy).format(car_id=opt.car_id))
    if "H" in csi_dict:
        raw_csi = csi_dict["H"]
        raw_ids = csi_dict.get("frame_indices", np.arange(len(raw_csi)))
    else:
        raw_csi = csi_dict[car_key]
        raw_ids = csi_dict.get(f"{car_key}_frame", np.arange(len(raw_csi)))
    rsf_order = tuple(int(x) for x in csi_rsf_order)
    if opt.rsf_id not in rsf_order:
        raise ValueError(f"RSF {opt.rsf_id} is not in csi_rsf_order={rsf_order}")
    csi_raw = _csi_ri(raw_csi, rsf_order.index(opt.rsf_id), opt.rsf_id)
    csi_scale = robust_log_median_scale(csi_raw)
    finite_raw = csi_raw[torch.isfinite(csi_raw)]
    nonzero_raw = finite_raw[finite_raw != 0]
    csi = signed_log_csi(csi_raw, csi_scale)
    raw_abs_median = float(nonzero_raw.abs().median()) if nonzero_raw.numel() else 0.0
    raw_abs_max = float(finite_raw.abs().max()) if finite_raw.numel() else 0.0
    print(
        f"[data car{opt.car_id}-rsf{opt.rsf_id}] raw CSI "
        f"dtype={np.asarray(raw_csi).dtype} complex={np.iscomplexobj(raw_csi)} "
        f"shape={tuple(csi_raw.shape)} abs_median={raw_abs_median:.9g} "
        f"abs_max={raw_abs_max:.9g}; signed-log s={csi_scale:.9g} "
        f"normalized_range=[{float(csi.min()):.6g}, {float(csi.max()):.6g}]"
    )
    gps_global_all = _trace_xyz(trace_file)

    moving = np.flatnonzero(np.linalg.norm(gps_global_all[:, :2], axis=1) > 1e-8)
    if len(moving) < len(rgb):
        raise ValueError("Trace moving interval is shorter than the RGB sequence")
    moving_start, moving_end = int(moving[0]), int(moving[-1])
    rows_per_rgb = max(1, int(round((moving_end - moving_start + 1) / len(rgb))))
    rgb_times = moving_start + np.arange(len(rgb), dtype=np.int64) * rows_per_rgb
    keep = rgb_times < len(gps_global_all)
    rgb, rgb_times = rgb[keep], rgb_times[keep]
    gps_global = gps_global_all[rgb_times]
    gps = torch.from_numpy(world_to_rsf_xy(gps_global, opt.rsf_id)).float()

    csi_times, alignment = _best_csi_times(np.asarray(raw_ids), rgb_times, rows_per_rgb)
    csi_map = {}
    for idx, time_id in enumerate(csi_times):
        csi_map.setdefault(int(time_id), idx)
    aligned_rgb, aligned_csi, aligned_gps, aligned_times = [], [], [], []
    for i, time_id in enumerate(rgb_times):
        if int(time_id) in csi_map:
            aligned_rgb.append(rgb[i])
            aligned_csi.append(csi[csi_map[int(time_id)]])
            aligned_gps.append(gps[i])
            aligned_times.append(int(time_id))
    if not aligned_rgb:
        raise RuntimeError("No RGB and CSI timestamps matched")
    rgb = torch.stack(aligned_rgb)
    csi_native = csi
    csi = torch.stack(aligned_csi)
    gps = torch.stack(aligned_gps)
    aligned_times = np.asarray(aligned_times)

    # The coarse world-model CSI is aligned with RGB.  Fine CSI deliberately
    # stays on the native millisecond clock and supplies 8 past -> 8 future
    # samples around each coarse target time.
    csi_shape = tuple(csi.shape[1:])
    fine_context = torch.zeros((len(rgb), opt.fine_csi_history, *csi_shape))
    fine_future = torch.zeros((len(rgb), opt.fine_csi_future, *csi_shape))
    fine_valid = torch.zeros(len(rgb), dtype=torch.bool)
    for j, time_id in enumerate(aligned_times):
        past_times = [int(time_id) - (opt.fine_csi_history - 1 - q) * opt.fine_csi_step_ms
                      for q in range(opt.fine_csi_history)]
        future_times = [int(time_id) + (q + 1) * opt.fine_csi_step_ms
                        for q in range(opt.fine_csi_future)]
        if all(t in csi_map for t in past_times + future_times):
            fine_context[j] = torch.stack([csi_native[csi_map[t]] for t in past_times])
            fine_future[j] = torch.stack([csi_native[csi_map[t]] for t in future_times])
            fine_valid[j] = True

    beam = torch.full((len(rgb),), -1, dtype=torch.long)
    beam_valid = torch.zeros(len(rgb), dtype=torch.bool)
    if beam_npy is not None:
        beam_data = _load_dict(str(beam_npy).format(car_id=opt.car_id))
        beam_values = np.asarray(beam_data["beam"])
        beam_frames = np.asarray(beam_data.get("frame_indices", np.arange(len(beam_values))), dtype=np.int64)
        beam_order = tuple(int(x) for x in beam_rsf_order)
        if beam_values.ndim > 1:
            if opt.rsf_id not in beam_order:
                raise ValueError(f"RSF {opt.rsf_id} is not in beam_rsf_order={beam_order}")
            beam_values = beam_values[:, beam_order.index(opt.rsf_id)]
        beam_map = {int(t): int(v) for t, v in zip(beam_frames, beam_values)}
        for j, time_id in enumerate(aligned_times):
            key = int(time_id) + int(beam_horizon_ms)
            if key in beam_map and beam_map[key] >= 0:
                beam[j], beam_valid[j] = beam_map[key], True

    source_meta = {
        "source": "raw", "car_id": opt.car_id, "rsf_id": opt.rsf_id,
        "gps_coordinate_system": "rsf_local_xy_metres", "rsu_pose": RSU_CONFIG[opt.rsf_id],
        "csi_rsf_order": list(rsf_order), "rows_per_rgb": rows_per_rgb,
        "csi_alignment": alignment, "csi_input": "raw_real_imag",
        "csi_normalization": "sign(x) * log1p(abs(x) / s)", "csi_scale_s": csi_scale,
        "csi_raw_abs_median": raw_abs_median, "csi_raw_abs_max": raw_abs_max,
        "aligned_frames": len(rgb), "beam_horizon_ms": beam_horizon_ms,
        "rgb_frame_time_origin": moving_start,
    }
    if window_writer is not None:
        return window_writer(Path(out_dir), rgb, csi, gps, aligned_times, opt, source_meta,
                             fine_context, fine_future, fine_valid, beam, beam_valid)

    valid = []
    rejected = {"timestamp_gap": 0, "zero_csi": 0, "static_gps": 0, "missing_fine_csi": 0}
    for i in range(len(rgb) - opt.span):
        ids = [i + t * opt.undersample for t in range(opt.sequence_length)]
        if not np.all(np.diff(aligned_times[ids]) == rows_per_rgb * opt.undersample):
            rejected["timestamp_gap"] += 1
            continue
        if torch.count_nonzero(csi[ids]).item() == 0:
            rejected["zero_csi"] += 1
            continue
        if torch.linalg.vector_norm(gps[ids[-1]] - gps[ids[0]]).item() <= 1e-6:
            rejected["static_gps"] += 1
            continue
        if not fine_valid[ids[opt.history:]].all():
            rejected["missing_fine_csi"] += 1
            continue
        valid.append(i)
    blocks = _choose_blocks(valid, opt)
    selected_windows = sum(len(x) for x in blocks.values())
    print(
        f"[data car{opt.car_id}-rsf{opt.rsf_id}] aligned={len(rgb)}, "
        f"candidate={max(len(rgb) - opt.span, 0)}, valid={len(valid)}, "
        f"selected={selected_windows}/{opt.num_samples}; rejected={rejected}"
    )
    _save_dataset(
        Path(out_dir), rgb, csi, gps, aligned_times, blocks, opt,
        {
            "source": "raw",
            "car_id": opt.car_id,
            "rsf_id": opt.rsf_id,
            "gps_coordinate_system": "rsf_local_xy_metres",
            "rsu_pose": RSU_CONFIG[opt.rsf_id],
            "csi_rsf_order": list(rsf_order),
            "rows_per_rgb": rows_per_rgb,
            "csi_alignment": alignment,
            "csi_input": "raw_real_imag",
            "csi_normalization": "sign(x) * log1p(abs(x) / s)",
            "csi_scale_s": csi_scale,
            "csi_raw_abs_median": raw_abs_median,
            "csi_raw_abs_max": raw_abs_max,
            "aligned_frames": len(rgb),
            "candidate_windows": max(len(rgb) - opt.span, 0),
            "valid_windows": len(valid),
            "selected_windows": selected_windows,
            "requested_max_samples": opt.num_samples,
            "rejected_windows": rejected,
        }, fine_context, fine_future, fine_valid, beam, beam_valid,
    )


def build_synthetic(out_dir: str | Path, opt: BuildOptions, window_writer=None) -> None:
    """Small controlled sanity check where CSI is a stable position fingerprint."""
    rng = np.random.default_rng(opt.seed + opt.car_id * 100 + opt.rsf_id)
    total = opt.num_samples + 2 * opt.span + opt.span + 8
    s = np.linspace(0, 1, total, dtype=np.float32)
    gps_global = np.stack(
        (
            145 + 80 * s + 1.5 * (opt.car_id - 1),
            -75 + 12 * np.sin(2 * np.pi * s) + 0.7 * (opt.car_id - 1),
            np.zeros_like(s),
        ),
        axis=1,
    )
    gps_np = world_to_rsf_xy(gps_global, opt.rsf_id)

    h, w = opt.image_height, opt.image_width
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = []
    for i in range(total):
        # Deliberately periodic appearance: RGB alone does not uniquely encode global position.
        phase = 2 * np.pi * (((i + opt.car_id) % 18) / 18)
        image = np.stack(
            (
                0.45 + 0.25 * np.sin(xx / 9 + phase),
                0.45 + 0.25 * np.cos(yy / 7 + phase),
                0.35 + 0.20 * np.sin((xx + yy) / 11),
            ),
            axis=0,
        )
        rgb.append(np.clip(image + rng.normal(0, 0.015, image.shape), 0, 1))
    rgb_t = torch.tensor(np.stack(rgb), dtype=torch.float32)

    antennas, subcarriers = 16, 32
    a = np.arange(antennas)[None, :, None]
    k = np.arange(subcarriers)[None, None, :]
    x = gps_np[:, 0, None, None]
    y = gps_np[:, 1, None, None]
    distance = np.sqrt(x ** 2 + y ** 2) + 1
    phase = 0.08 * x + 0.13 * y + 0.11 * a + 0.025 * k * x
    channel = np.exp(1j * phase) / np.sqrt(distance)
    channel += 0.002 * (rng.standard_normal(channel.shape) + 1j * rng.standard_normal(channel.shape))
    csi_t = torch.tensor(np.stack((channel.real, channel.imag), axis=1), dtype=torch.float32)
    fine_context = torch.empty((total, opt.fine_csi_history, 2, antennas, subcarriers))
    fine_future = torch.empty((total, opt.fine_csi_future, 2, antennas, subcarriers))
    base = csi_t[:, None]
    for q in range(opt.fine_csi_history):
        dt = (q - opt.fine_csi_history + 1) * opt.fine_csi_step_ms / 1000.0
        rot = torch.tensor([np.cos(18 * dt), np.sin(18 * dt)], dtype=torch.float32)
        fine_context[:, q, 0] = base[:, 0, 0] * rot[0] - base[:, 0, 1] * rot[1]
        fine_context[:, q, 1] = base[:, 0, 0] * rot[1] + base[:, 0, 1] * rot[0]
    for q in range(opt.fine_csi_future):
        dt = (q + 1) * opt.fine_csi_step_ms / 1000.0
        rot = torch.tensor([np.cos(18 * dt), np.sin(18 * dt)], dtype=torch.float32)
        fine_future[:, q, 0] = base[:, 0, 0] * rot[0] - base[:, 0, 1] * rot[1]
        fine_future[:, q, 1] = base[:, 0, 0] * rot[1] + base[:, 0, 1] * rot[0]
    fine_valid = torch.ones(total, dtype=torch.bool)
    beam = torch.from_numpy(((np.arctan2(gps_np[:, 1], gps_np[:, 0]) + np.pi) / (2 * np.pi) * 64).astype(np.int64) % 64)
    beam_valid = torch.ones(total, dtype=torch.bool)
    gps_t = torch.tensor(gps_np)
    if window_writer is not None:
        return window_writer(Path(out_dir), rgb_t, csi_t, gps_t, np.arange(total), opt,
            {"source": "synthetic_position_fingerprint", "car_id": opt.car_id, "rsf_id": opt.rsf_id,
             "gps_coordinate_system": "rsf_local_xy_metres", "rsu_pose": RSU_CONFIG[opt.rsf_id],
             "rows_per_rgb": 1, "aligned_frames": total},
            fine_context, fine_future, fine_valid, beam, beam_valid)
    valid = list(range(total - opt.span))
    blocks = _choose_blocks(valid, opt)
    _save_dataset(
        Path(out_dir), rgb_t, csi_t, gps_t, np.arange(total), blocks, opt,
        {
            "source": "synthetic_position_fingerprint",
            "car_id": opt.car_id,
            "rsf_id": opt.rsf_id,
            "gps_coordinate_system": "rsf_local_xy_metres",
            "rsu_pose": RSU_CONFIG[opt.rsf_id],
        }, fine_context, fine_future, fine_valid, beam, beam_valid,
    )


def _torch_load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def finalize_joint_dataset(root: str | Path, subset_names: Iterable[str]) -> dict:
    """Compute one train-only normalization for every jointly trained subset."""
    root = Path(root)
    names = [str(name) for name in subset_names]
    if not names:
        raise ValueError("At least one subset is required")

    csi_sum = csi_sq_sum = 0.0
    csi_count = 0
    gps_sum = torch.zeros(2, dtype=torch.float64)
    gps_sq_sum = torch.zeros(2, dtype=torch.float64)
    gps_count = 0
    subset_summaries = {}
    for name in names:
        payload = _torch_load(root / name / "train.pt")
        csi = payload["csi"].double()
        gps = payload["gps"].double().reshape(-1, 2)
        csi_sum += float(csi.sum())
        csi_sq_sum += float(csi.square().sum())
        csi_count += csi.numel()
        gps_sum += gps.sum(0)
        gps_sq_sum += gps.square().sum(0)
        gps_count += len(gps)
        subset_summary_path = root / name / "summary.json"
        subset_summaries[name] = json.loads(subset_summary_path.read_text(encoding="utf-8"))

    csi_mean = csi_sum / csi_count
    csi_var = max((csi_sq_sum - csi_sum * csi_sum / csi_count) / max(csi_count - 1, 1), 1e-12)
    gps_mean = gps_sum / gps_count
    gps_var = (gps_sq_sum - gps_sum.square() / gps_count) / max(gps_count - 1, 1)
    stats = {
        "csi_mean": torch.tensor(csi_mean, dtype=torch.float32),
        "csi_std": torch.tensor(np.sqrt(csi_var), dtype=torch.float32).clamp_min(1e-6),
        "gps_mean": gps_mean.float(),
        "gps_scale": gps_var.clamp_min(0).sqrt().float().clamp_min(1.0),
    }

    split_counts = {split: 0 for split in ("train", "val", "test")}
    for name in names:
        for split in split_counts:
            path = root / name / f"{split}.pt"
            payload = _torch_load(path)
            payload["stats"] = stats
            payload["meta"]["normalization"] = "joint_train_subsets"
            payload["meta"]["joint_subsets"] = names
            split_counts[split] += int(payload["rgb"].shape[0])
            torch.save(payload, path)

    summary = {
        "format": "multi_subset_v1",
        "subsets": names,
        "num_subsets": len(names),
        "split_samples_total": split_counts,
        "gps_coordinate_system": "rsf_local_xy_metres",
        "normalization": "shared statistics from all selected train subsets",
        "stats": {
            "csi_mean": float(stats["csi_mean"]),
            "csi_std": float(stats["csi_std"]),
            "gps_mean": stats["gps_mean"].tolist(),
            "gps_scale": stats["gps_scale"].tolist(),
        },
        "rsu_config": RSU_CONFIG,
        "subset_summaries": subset_summaries,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_subset_names(value: Optional[Iterable[str] | str]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.replace("*", ",").split(",") if x.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


class SequenceDataset(Dataset):
    def __init__(self, root: str | Path, split: str, subsets: Optional[Iterable[str] | str] = None):
        root = Path(root)
        legacy_path = root / f"{split}.pt"
        requested = _parse_subset_names(subsets)
        if legacy_path.exists():
            if requested:
                raise ValueError("--subsets cannot be used with the legacy flat dataset layout")
            self._payloads = [_torch_load(legacy_path)]
            self.subset_names = [root.name]
        else:
            summary_path = root / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"Neither {legacy_path} nor {summary_path} exists")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            names = requested or list(summary.get("subsets", []))
            if not names:
                raise ValueError(f"No subsets configured in {summary_path}")
            available = set(summary.get("subsets", []))
            missing = [name for name in names if name not in available]
            if missing:
                raise KeyError(f"Unknown subsets {missing}; available={sorted(available)}")
            payloads = [_torch_load(root / name / f"{split}.pt") for name in names]
            reference_stats = payloads[0]["stats"]
            for name, payload in zip(names[1:], payloads[1:]):
                for key in reference_stats:
                    if not torch.allclose(payload["stats"][key], reference_stats[key]):
                        raise ValueError(f"Subset {name} does not share joint normalization statistic {key}")
            self._payloads = payloads
            self.subset_names = names
        self._lengths = [len(payload["rgb"]) for payload in self._payloads]
        self._cumulative = np.cumsum(self._lengths).tolist()
        self._stats = self._payloads[0]["stats"]
        self._first = self._payloads[0]
        self.split = split

    def __len__(self) -> int:
        return int(sum(self._lengths))

    def _locate(self, index: int) -> tuple[dict, int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        subset_id = int(np.searchsorted(self._cumulative, index, side="right"))
        previous = 0 if subset_id == 0 else self._cumulative[subset_id - 1]
        return self._payloads[subset_id], index - previous, subset_id

    @staticmethod
    def _rgb_float(value: torch.Tensor) -> torch.Tensor:
        return value.float().div(255.0) if value.dtype == torch.uint8 else value.float()

    def __getitem__(self, index: int) -> dict:
        data, local_index, subset_id = self._locate(index)
        history = self.shapes["history"]
        return {
            "rgb_history": self._rgb_float(data["rgb"][local_index, :history]),
            "rgb_target": self._rgb_float(data["rgb"][local_index, history:]),
            "csi_history": data["csi"][local_index, :history],
            "csi_target": data["csi"][local_index, history:],
            "gps_history": data["gps"][local_index, :history],
            "gps_target": data["gps"][local_index, history:],
            "fine_csi_context": data.get("fine_csi_context", torch.empty(0))[local_index],
            "fine_csi_future": data.get("fine_csi_future", torch.empty(0))[local_index],
            "fine_csi_valid": data.get("fine_csi_valid", torch.zeros(self.shapes["pred_steps"], dtype=torch.bool))[local_index],
            "beam_target": data.get("beam", torch.full((len(data["rgb"]), self.shapes["pred_steps"]), -1))[local_index],
            "beam_valid": data.get("beam_valid", torch.zeros((len(data["rgb"]), self.shapes["pred_steps"]), dtype=torch.bool))[local_index],
            "sample_id": torch.tensor(index),
            "subset_id": torch.tensor(subset_id),
        }

    @property
    def stats(self) -> dict:
        return self._stats

    def iter_subset_payloads(self):
        return iter(zip(self.subset_names, self._payloads))

    @property
    def shapes(self) -> dict:
        return {
            "image": tuple(self._first["rgb"].shape[-3:]),
            "csi": tuple(self._first["csi"].shape[-3:]),
            "history": int(self._first.get("meta", {}).get("history", self._first["rgb"].shape[1] - 1)),
            "pred_steps": int(
                self._first["rgb"].shape[1]
                - int(self._first.get("meta", {}).get("history", self._first["rgb"].shape[1] - 1))
            ),
        }
