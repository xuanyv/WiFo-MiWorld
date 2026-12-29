"""Whole-history modality dropout with absent branches omitted from prediction."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def sample_modality_mask(batch_size, probability, device, *, training=True, force_zero=False):
    """True means absent for the entire history of that sample.

    Endpoint probabilities consume no RNG, preserving legacy runs when p=0.
    Random masking is training-only; force_zero also applies during validation.
    """
    if not 0 <= probability <= 1:
        raise ValueError("Input dropout probability must be in [0, 1]")
    if force_zero or (training and probability == 1):
        return torch.ones(batch_size, dtype=torch.bool, device=device)
    if not training or probability == 0:
        return torch.zeros(batch_size, dtype=torch.bool, device=device)
    return torch.rand(batch_size, device=device) < probability


def mask_modality(value, dropped):
    """Mask complete sample histories/features; never mutate the clean tensor."""
    if dropped.ndim != 1 or len(dropped) != len(value):
        raise ValueError("Dropout mask must contain one boolean per sample")
    if not dropped.any():
        return value
    shape = (len(dropped),) + (1,) * (value.ndim - 1)
    return value.masked_fill(dropped.reshape(shape), 0)


def _drop_mask(value, mask, reference):
    if mask is None:
        return torch.full((len(reference),), value is None, device=reference.device, dtype=torch.bool)
    if mask.dtype != torch.bool or mask.shape != (len(reference),) or mask.device != reference.device:
        raise ValueError("Modality mask must be a boolean [B] tensor on the input device")
    if value is None:
        return torch.ones_like(mask)
    return mask


def modality_groups(*masks):
    """Group samples so every omitted modality can be passed as None."""
    codes = torch.zeros_like(masks[0], dtype=torch.long)
    for bit, mask in enumerate(masks):
        codes = codes + mask.long() * (1 << bit)
    for code in codes.unique().tolist():
        indices = (codes == code).nonzero(as_tuple=True)[0]
        yield indices, tuple(bool(code & (1 << bit)) for bit in range(len(masks)))


def encode_video_modalities(encoder, world, rgb, csi=None, *, rgb_dropped=None, csi_dropped=None):
    """Encode only observed modalities, before any joint attention can mix them.

    Zero slots in the returned dense tensors are storage only. The same masks
    must accompany them to forward_tokens, which removes these slots entirely.
    Future labels use this function without dropout masks.
    """
    rgb_mask = _drop_mask(rgb, rgb_dropped, rgb)
    csi_mask = _drop_mask(csi, csi_dropped, rgb)
    b, history = rgb.shape[:2]
    patch = getattr(encoder, 'patch_size', 16)
    grid = tuple(math.ceil(size / patch) for size in world.dino_input_size)
    rgb_output = rgb.new_zeros(b, history, math.prod(grid), world.d_model)
    csi_output = None
    if csi is not None:
        ph, pw = encoder.csi_patch.kernel_size
        nc = (csi.shape[-2] // ph) * (csi.shape[-1] // pw)
        csi_output = rgb.new_zeros(b, history, nc, world.d_model)
    balance = rgb.new_zeros(())
    for indices, (no_rgb, no_csi) in modality_groups(rgb_mask, csi_mask):
        if no_rgb and no_csi:
            continue
        rgb_parts, csi_parts = [], []
        for step in range(history):
            image = None
            if not no_rgb:
                image = F.interpolate(rgb[indices, step].float(), world.dino_input_size,
                                      mode='bicubic', align_corners=False)
            if not no_rgb and not no_csi:
                r, c, actual_grid = encoder.forward_joint_token_sequences(image, csi[indices, step])
            elif not no_rgb:
                r, actual_grid = encoder.forward_rgb_token_sequence(image)
                c = None
            else:
                r = None
                c = encoder.forward_csi_token_sequence(csi[indices, step])
            if r is not None:
                grid = actual_grid
                # Native visual encoders may use a different patch layout.
                if r.shape[1] != rgb_output.shape[2]:
                    if rgb_parts or len(indices) != b:
                        raise ValueError('Inconsistent RGB patch grid across modality groups')
                    grid = actual_grid
                    rgb_output = r.new_zeros(b, history, r.shape[1], r.shape[2])
                rgb_parts.append(r)
            if c is not None:
                csi_parts.append(c)
            loss = getattr(encoder, 'last_moe_load_balance_loss', None)
            if loss is not None:
                balance = balance + loss * (len(indices) / (b * history))
        if rgb_parts:
            rgb_output = rgb_output.index_copy(0, indices, torch.stack(rgb_parts, 1))
        if csi_parts:
            csi_output = csi_output.index_copy(0, indices, torch.stack(csi_parts, 1))
    encoder.last_sequence_moe_load_balance_loss = balance
    return rgb_output, csi_output, grid


def forward_world_modalities(world, rgb, csi, gps, future_steps=None, *,
                             rgb_dropped=None, csi_dropped=None, gps_dropped=None,
                             return_memory_mask=False):
    """Run each presence pattern with genuinely absent inputs, then restore order."""
    if rgb.ndim != 4 or rgb.shape[-1] != world.d_model:
        raise ValueError('RGB token history must be [B,H,N,d_model]')
    if gps is not None and gps.shape != (*rgb.shape[:2], 2):
        raise ValueError('RGB/GPS history shape mismatch')
    if world.use_csi and csi is not None and (csi.ndim != 4 or csi.shape[:2] != rgb.shape[:2]
                                             or csi.shape[-1] != world.d_model):
        raise ValueError('RGB/CSI token history shape mismatch')
    masks = (_drop_mask(rgb, rgb_dropped, rgb),
             _drop_mask(csi if world.use_csi else None, csi_dropped, rgb),
             _drop_mask(gps, gps_dropped, rgb))
    b, history, nr, _ = rgb.shape
    nc = csi.shape[2] if world.use_csi and csi is not None else 0
    k = world.future_steps if future_steps is None else int(future_steps)
    outputs = None
    memories = []
    for indices, absent in modality_groups(*masks):
        inputs = [None if missing else value.index_select(0, indices)
                  for value, missing in zip((rgb, csi, gps), absent)]
        result = world._forward_observed_tokens(*inputs, k, batch_size=len(indices),
                                               history=history, rgb_patches=nr, csi_patches=nc)
        if len(indices) == b:
            if return_memory_mask:
                padding_mask = torch.zeros(result[3].shape[:2],device=rgb.device,dtype=torch.bool)
                return (*result,padding_mask)
            return result  # Preserve the original full-input path and its memory exactly.
        if outputs is None:
            outputs = [None if value is None else value.new_zeros(b, *value.shape[1:])
                       for value in result[:3]]
        for position, value in enumerate(result[:3]):
            if value is not None:
                outputs[position] = outputs[position].index_copy(0, indices, value)
        memories.append((indices, result[3]))
    # Pad only after world prediction. Downstream consumers must request and
    # propagate return_memory_mask to exclude these storage slots from attention.
    maximum = max(memory.shape[1] for _, memory in memories)
    memory = rgb.new_zeros(b, maximum, world.d_model)
    padding_mask = torch.ones(b,maximum,device=rgb.device,dtype=torch.bool)
    for indices, observed in memories:
        padded = F.pad(observed, (0, 0, 0, maximum - observed.shape[1]))
        memory = memory.index_copy(0, indices, padded)
        padding_mask[indices,:observed.shape[1]] = False
    if return_memory_mask:
        return (*outputs,memory,padding_mask)
    return (*outputs, memory)


def observed_history_latent(vae, rgb, mean, std, rgb_dropped):
    """Skip VAE encoding for absent RGB samples, including an entirely absent batch."""
    from common import encode_images
    from world_helpers import normalize_latent
    indices = (~rgb_dropped).nonzero(as_tuple=True)[0]
    if not len(indices):
        return None
    latent = normalize_latent(encode_images(vae, rgb.index_select(0, indices)), mean, std)
    if len(indices) == len(rgb):
        return latent
    return latent.new_zeros(len(rgb), *latent.shape[1:]).index_copy(0, indices, latent)


def diffusion_without_rgb(diffusion, future, condition, history_latent, history_condition, dropped):
    """A sample without RGB has no clean history frames/tokens in diffusion."""
    loss = future.new_zeros(())
    for indices, (absent,) in modality_groups(dropped):
        latent = None if absent else history_latent.index_select(0, indices)
        tokens = None if absent else history_condition.index_select(0, indices)
        loss = loss + diffusion.loss(future.index_select(0, indices), condition.index_select(0, indices),
                                     latent, tokens) * (len(indices) / len(future))
    return loss


def sample_without_rgb(diffusion, shape, condition, history_latent, history_condition, steps, dropped):
    output = condition.new_zeros(shape)
    for indices, (absent,) in modality_groups(dropped):
        latent = None if absent else history_latent.index_select(0, indices)
        tokens = None if absent else history_condition.index_select(0, indices)
        generated = diffusion.sample((len(indices), *shape[1:]), condition.index_select(0, indices),
                                     latent, tokens, steps)
        output = output.index_copy(0, indices, generated)
    return output


def input_dropout_overrides(argv):
    """Let explicit dropout CLI settings override saved resume settings."""
    flags = {'rgb_input_dropout': ('--rgb-input-dropout', '--rgb-dropout'),
             'csi_input_dropout': ('--csi-input-dropout', '--csi-dropout'),
             'gps_input_dropout': ('--gps-input-dropout',), 'gps_dropout': ('--gps-dropout',),
             'zero_rgb_input': ('--zero-rgb-input', '--no-zero-rgb-input'),
             'zero_csi_input': ('--zero-csi-input', '--no-zero-csi-input'),
             'zero_gps_input': ('--zero-gps-input', '--no-zero-gps-input')}
    options = {item.split('=', 1)[0] for item in argv}
    return tuple(key for key, aliases in flags.items() if options.intersection(aliases))
