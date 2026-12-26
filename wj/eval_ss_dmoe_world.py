"""Evaluate an SS-DMoE WA-JEPA world checkpoint, optionally without CSI/GPS input."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from common import (check_world_state_load, corrupt_gps, load_checkpoint,
                    validate_csi_shapes, validate_sequence_lengths)
from dataset import SequenceDataset
from inference_helpers import summarize
from metrics import FIDFeatures, LPIPSMetric, paired_psnr, paired_ssim
from modality_dropout import mask_modality, observed_history_latent
from model import WAJEPASequenceWorldModel, VideoLatentDiffusion
from pretrain_data import check_stats
from inference_helpers import _visual_batch
from inference_helpers import limit_test, csi_token_nmse
from vae import AutoencoderKL
from world_helpers import denormalize_latent


def load_models(args, checkpoint, device):
    trained_use_csi = bool(checkpoint['args'].get('use_csi', True))
    if args.use_csi and not trained_use_csi:
        raise ValueError('This checkpoint was trained without CSI; remove --use-csi')
    # Keep all trained CSI adapters/heads while loading, then switch the inference path.
    world = WAJEPASequenceWorldModel(
        args.d_model, args.depth, args.heads, max_time=max(16, args.history), future_steps=args.pred_steps,
        world_backbone='misac' if trained_use_csi else 'wajepa',
        wajepa_backbone_path=args.wajepa_backbone_path, freeze_wajepa=args.freeze_wajepa,
        wajepa_num_layers=args.wajepa_num_layers, dino_path=getattr(args, 'dino_path', None),
        csi_patch=tuple(args.csi_patch), use_csi=trained_use_csi, dino_input_size=args.dino_input_size,
        future_decoder_depth=args.future_decoder_depth, freeze_dino=True, joint_encoder='ss_dmoe',
        encoder_depth=args.encoder_depth, encoder_heads=args.encoder_heads, rgb_patch=args.rgb_patch,
        ss_dmoe_shared_experts=args.ss_dmoe_shared_experts,
        ss_dmoe_specific_experts=args.ss_dmoe_specific_experts, ss_dmoe_top_k=args.ss_dmoe_top_k,
        encoder_mlp_ratio=args.encoder_mlp_ratio, encoder_dropout=args.encoder_dropout,
        wajepa_mode=getattr(args, 'wajepa_mode', 'context'), wajepa_history=args.history,
        wajepa_flow_steps=getattr(args, 'wajepa_flow_steps', 3)).to(device)
    world.backbone.enable_ffn_lora(args.wajepa_lora_rank, args.wajepa_lora_alpha)
    check_world_state_load(world, *world.load_state_dict(checkpoint['world'], strict=False))
    world.use_csi = bool(args.use_csi)
    diffusion = VideoLatentDiffusion(args.latent_channels, args.diffusion_base, args.d_model,
                                    args.diffusion_steps, args.heads).to(device)
    diffusion.load_state_dict(checkpoint['video_diffusion'], strict=True)
    vae = AutoencoderKL(args.vae_base, args.latent_channels).to(device)
    if 'vae' not in load_checkpoint(args.vae_checkpoint, vae=vae):
        raise ValueError('VAE checkpoint lacks vae weights')
    for module in (world, diffusion, vae):
        module.eval().requires_grad_(False)
    return world, diffusion, vae


@torch.inference_mode()
def evaluate(args, models, checkpoint, dataset, device, fid, lpips):
    world, diffusion, vae = models
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    stats = dataset.stats
    mean, std = checkpoint['latent_mean'].to(device), checkpoint['latent_std'].to(device)
    values = {key: [] for key in ('psnr', 'ssim', 'lpips', 'gps_error_m',
                                 'gps_mae_m', 'gps_coordinate_mse_m2')}
    if lpips is None:
        values.pop('lpips')
    real_features, fake_features = [], []
    for index, raw in enumerate(loader):
        torch.manual_seed(args.eval_seed + index)
        # RGB-only inference does not transfer, normalize or encode any CSI tensor.
        batch = _visual_batch(raw, stats, device, args.gps_origin_normalization)
        rgb = batch['rgb_history'][:, :args.history]
        target = batch['rgb_target'][:, :args.pred_steps]
        dropped_rgb = torch.full((len(rgb),), args.zero_rgb_input, device=device, dtype=torch.bool)
        dropped_gps = torch.full((len(rgb),), args.zero_gps_input, device=device, dtype=torch.bool)
        rgb = mask_modality(rgb, dropped_rgb)
        gps = corrupt_gps(batch['gps_history'][:, :args.history], stats, args.test_gps_noise_m, 0.,
                          args.zero_gps_input, args.gps_origin_normalization)
        csi = None
        if world.use_csi:
            csi = raw['csi_history'][:, :args.history].to(device).float()
            if args.csi_zscore:
                csi = (csi-stats['csi_mean'].to(device))/stats['csi_std'].to(device)
        tokens, csi_tokens, grid = world.encode_history(rgb, csi, rgb_dropped=dropped_rgb)
        predicted, predicted_csi, predicted_gps, _ = world.forward_tokens(tokens, csi_tokens, gps, args.pred_steps,
            rgb_dropped=dropped_rgb, gps_dropped=dropped_gps)
        if world.use_csi:
            values.setdefault('csi_token_nmse', []).append(csi_token_nmse(world, predicted_csi, target, raw, stats, args, device))
        error = (predicted_gps-batch['gps_target'][:, :args.pred_steps])*stats['gps_scale'].to(device)
        values['gps_error_m'].append(error.norm(dim=-1).cpu())
        values['gps_mae_m'].append(error.abs().mean(dim=-1).cpu())
        values['gps_coordinate_mse_m2'].append(error.square().mean(dim=-1).cpu())
        history_latent = observed_history_latent(vae, rgb, mean, std, dropped_rgb)
        latent_hw = (history_latent.shape[-2:] if history_latent is not None
                     else tuple(size//4 for size in rgb.shape[-2:]))
        history_condition = world.tokens_to_map(tokens, grid)
        future_condition = world.tokens_to_map(predicted, grid)
        torch.manual_seed(args.eval_seed + index)
        generated = diffusion.sample((len(rgb), args.pred_steps, args.latent_channels, *latent_hw),
                                     future_condition, history_latent, history_condition, args.sample_steps,
                                     rgb_dropped=dropped_rgb)
        fake = (vae.decode(denormalize_latent(generated, mean, std).flatten(0, 1)).clamp(-1, 1)+1)/2
        b, k = target.shape[:2]
        real = target.flatten(0, 1)
        for key, metric in (('psnr', paired_psnr), ('ssim', paired_ssim), ('lpips', lpips)):
            if metric is not None:
                values[key].append(metric(fake, real).reshape(b, k).cpu())
        real_features.append((fid(real) if fid else real.new_zeros(b*k,2)).reshape(b, k, -1).cpu())
        fake_features.append((fid(fake) if fid else fake.new_zeros(b*k,2)).reshape(b, k, -1).cpu())
    if not real_features:
        raise ValueError('No SS-DMoE world-model test batches evaluated')
    return summarize({key: torch.cat(parts) for key, parts in values.items()},
                     torch.cat(real_features), torch.cat(fake_features))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-dir'); p.add_argument('--subsets', nargs='+')
    p.add_argument('--vae-checkpoint'); p.add_argument('--wajepa-backbone-path')
    p.add_argument('--device', default='cuda:0'); p.add_argument('--batch-size', type=int)
    p.add_argument('--num-workers', type=int)
    p.add_argument('--test-gps-noise-m', type=float); p.add_argument('--eval-seed', type=int)
    p.add_argument('--sample-steps', type=int); p.add_argument('--output-dir')
    p.add_argument('--use-csi', action=argparse.BooleanOptionalAction, default=None,
                   help='Inherit checkpoint by default; --no-use-csi omits CSI during inference.')
    p.add_argument('--zero-gps-input', action=argparse.BooleanOptionalAction, default=None,
                   help='Inherit checkpoint by default; zero GPS input for a pure RGB test with --no-use-csi.')
    p.add_argument('--zero-rgb-input', action=argparse.BooleanOptionalAction, default=None,
                   help='Inherit checkpoint by default; mask RGB history, tokens and diffusion prompts.')
    p.add_argument('--max-windows', type=int)
    p.add_argument('--basic-metrics', action='store_true')
    return p


def main(argv=None):
    cli = parser().parse_args(argv)
    checkpoint_path = Path(cli.checkpoint).expanduser()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    for key in ('args', 'world', 'video_diffusion', 'latent_mean', 'latent_std'):
        if key not in checkpoint or checkpoint[key] is None:
            raise ValueError(f'World checkpoint lacks {key}')
    saved = checkpoint['args']
    if saved.get('joint_encoder') != 'ss_dmoe' or 'wajepa_lora_rank' not in saved:
        raise ValueError('Expected an SS-DMoE WA-JEPA checkpoint produced by train_world.py')
    args = argparse.Namespace(**saved)
    defaults = {'use_csi': True, 'zero_gps_input': False, 'zero_rgb_input': False,
                'csi_zscore': True, 'gps_origin_normalization': True, 'num_workers': 0}
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    for key in ('data_dir', 'vae_checkpoint', 'wajepa_backbone_path', 'device', 'batch_size',
                'num_workers', 'test_gps_noise_m', 'eval_seed', 'sample_steps', 'use_csi',
                'zero_gps_input', 'zero_rgb_input'):
        if getattr(cli, key) is not None:
            setattr(args, key, getattr(cli, key))
    if min(args.history, args.pred_steps, args.batch_size, args.sample_steps) < 1:
        raise ValueError('H/K, batch size and sample steps must be positive')
    if args.num_workers < 0 or args.test_gps_noise_m < 0:
        raise ValueError('Worker count and GPS noise must be non-negative')
    device = torch.device(args.device)
    torch.manual_seed(args.eval_seed)
    models = load_models(args, checkpoint, device)
    if cli.max_windows is not None and cli.max_windows < 1:
        raise ValueError('--max-windows must be positive')
    fid = None if cli.basic_metrics else FIDFeatures(args.fid_backend).to(device).eval()
    lpips = None if cli.basic_metrics else LPIPSMetric(args.lpips_net).to(device).eval()
    root = Path(args.data_dir).expanduser()
    names = cli.subsets or ([None] if (root/'test.pt').exists() else
        [name for name in json.loads((root/'summary.json').read_text(encoding='utf-8'))['subsets']
         if (root/name/'test.pt').exists()])
    if not names:
        raise ValueError('No test.pt subsets found')
    suffix = ('_no_csi' if not args.use_csi else '') + ('_no_gps' if args.zero_gps_input else '')
    if args.zero_rgb_input:
        suffix += '_no_rgb'
    out = Path(cli.output_dir).expanduser() if cli.output_dir else checkpoint_path.parent/f'test_metrics{suffix}'
    out.mkdir(parents=True, exist_ok=True)
    print(f'[SS-DMoE test] CSI={args.use_csi}, zero_GPS={args.zero_gps_input}, '
          f'zero_RGB={args.zero_rgb_input}, output={out}', flush=True)
    rows = []
    for name in names:
        dataset = SequenceDataset(root, 'test', [name] if name else None)
        validate_sequence_lengths(dataset, args.history, args.pred_steps)
        if 'stats' in checkpoint:
            check_stats(checkpoint['stats'], dataset.stats)
        if args.use_csi:
            validate_csi_shapes(dataset, args.csi_patch)
        dataset = limit_test(dataset, cli.max_windows)
        result = evaluate(args, models, checkpoint, dataset, device, fid, lpips)
        if cli.basic_metrics:
            for row in result:
                row.pop('frame_fid', None)
        rows.extend({'subset': dataset.subset_names[0], 'sequences': len(dataset), **row} for row in result)
        print(dataset.subset_names[0], json.dumps(result, ensure_ascii=False), flush=True)
    report = {'checkpoint': str(checkpoint_path), 'history': args.history, 'pred_steps': args.pred_steps,
              'data_dir': str(root),
              'train_fraction': getattr(args, 'train_fraction', None),
              'gps_origin_normalization': args.gps_origin_normalization,
              'joint_encoder': 'ss_dmoe', 'checkpoint_use_csi': bool(saved.get('use_csi', True)),
              'use_csi': args.use_csi, 'zero_gps_input': args.zero_gps_input, 'zero_rgb_input': args.zero_rgb_input,
              'input_dropout_semantics': 'omit_modality',
              'csi_zscore': args.csi_zscore, 'wajepa_mode': getattr(args, 'wajepa_mode', 'context'),
              'test_gps_noise_m': args.test_gps_noise_m, 'eval_seed': args.eval_seed,
              'sample_steps': args.sample_steps, 'batch_size': args.batch_size,
              'fid_backend': args.fid_backend, 'lpips_net': args.lpips_net, 'results': rows}
    (out/'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    with (out/'metrics.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader(); writer.writerows(rows)
    return report


if __name__ == '__main__':
    main()
