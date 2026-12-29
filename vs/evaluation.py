"""Shared per-subset image and trajectory evaluation for Vista world models."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from common import check_world_state_load, corrupt_gps, encode_images, load_checkpoint, validate_sequence_lengths
from dataset import SequenceDataset
from metrics import FIDFeatures, LPIPSMetric, paired_psnr, paired_ssim
from model import DINOSequenceWorldModel, VideoLatentDiffusion
from inference_helpers import ConditionAdapter, _adapt_condition, _safe_fid, _visual_batch
from inference_helpers import limit_test, csi_token_nmse
from vae import AutoencoderKL
from inference_helpers import _history_inputs, _video_tokens
from modality_dropout import observed_history_latent
from pretrain_data import check_stats
from world_helpers import normalize_latent, denormalize_latent


def load_models(args, checkpoint, device, kind):
    options = dict(world_backbone='vivim',vivim_backbone_path=args.vivim_backbone_path,
        freeze_vivim=args.freeze_vivim,vivim_num_layers=args.vivim_num_layers,
        dino_path=args.dino_path,use_csi=False,dino_input_size=args.dino_input_size,
        future_decoder_depth=args.future_decoder_depth,freeze_dino=True,joint_encoder='dino')
    if kind=='misac':
        options.update(world_backbone='misac' if args.use_csi else 'vivim',use_csi=args.use_csi)
        for key in ('joint_encoder','csi_patch','encoder_depth','encoder_heads','rgb_patch',
                    'ss_dmoe_shared_experts','ss_dmoe_specific_experts','ss_dmoe_top_k',
                    'encoder_mlp_ratio','encoder_dropout'):
            options[key]=getattr(args,key)
    world = DINOSequenceWorldModel(args.d_model,args.depth,args.heads,
        max_time=max(16,args.history),future_steps=args.pred_steps,**options).to(device)
    world.backbone.enable_ffn_lora(args.vivim_lora_rank,args.vivim_lora_alpha)
    state = dict(checkpoint['world'])
    world.eval_legacy_gps = not any(key.startswith('gps_future.') for key in state)
    if world.eval_legacy_gps:
        # The old head pooled predicted RGB tokens. Do not evaluate a newly migrated GPS head.
        state.update({'gps_future.'+key:value for key,value in world.gps_future.state_dict().items()})
    check_world_state_load(world,*world.load_state_dict(state,strict=False))
    adapter = None
    if kind=='vision':
        adapter = ConditionAdapter(args.d_model).to(device)
        adapter.load_state_dict(checkpoint['condition_adapter'],strict=True)
        adapter.eval().requires_grad_(False)
    diffusion = VideoLatentDiffusion(args.latent_channels,args.diffusion_base,args.d_model,
                                    args.diffusion_steps,args.heads).to(device)
    diffusion.load_state_dict(checkpoint['video_diffusion'],strict=True)
    vae = AutoencoderKL(args.vae_base,args.latent_channels).to(device)
    if 'vae' not in load_checkpoint(args.vae_checkpoint,vae=vae):
        raise ValueError('VAE checkpoint lacks vae weights')
    for module in (world,diffusion,vae):module.eval().requires_grad_(False)
    return world,adapter,diffusion,vae


def summarize(values, real, fake):
    """values are [sequences, horizon]; RMSE uses Euclidean XY error."""
    rows = []
    k = values['gps_error_m'].shape[1]
    for step in [*range(k),None]:
        selected = {key:(value[:,step] if step is not None else value.flatten())
                    for key,value in values.items()}
        r = real[:,step] if step is not None else real.flatten(0,1)
        f = fake[:,step] if step is not None else fake.flatten(0,1)
        row = {'horizon':step+1 if step is not None else 'mean',
               **{key:value.mean().item() for key,value in selected.items()},
               'gps_rmse_m':selected['gps_error_m'].square().mean().sqrt().item(),
               'frame_fid':_safe_fid(r,f)}
        if step is None:
            row['ade_m'] = row['gps_error_m']
            row['fde_m'] = values['gps_error_m'][:,-1].mean().item()
        rows.append(row)
    return rows


@torch.inference_mode()
def evaluate(args, models, checkpoint, dataset, device, fid, lpips):
    world,adapter,diffusion,vae = models
    loader = DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers)
    stats = dataset.stats
    mean,std = checkpoint['latent_mean'].to(device),checkpoint['latent_std'].to(device)
    values = {key:[] for key in ('psnr','ssim','lpips','gps_error_m')}
    if lpips is None:
        values.pop('lpips')
    real_features,fake_features = [],[]
    for index,raw in enumerate(loader):
        torch.manual_seed(args.eval_seed+index)
        batch = _visual_batch(raw,stats,device,args.gps_origin_normalization)
        rgb = batch['rgb_history'][:,:args.history]
        target = batch['rgb_target'][:,:args.pred_steps]
        if adapter is None:
            rgb,gps,rgb_dropped,gps_dropped = _history_inputs(args,batch,stats,training=False)
            csi = raw['csi_history'][:,:args.history].to(device).float() if args.use_csi else None
            if csi is not None and args.csi_zscore:
                csi = (csi-stats['csi_mean'].to(device))/stats['csi_std'].to(device)
            tokens,csi_tokens,grid = _video_tokens(world.dino,world,rgb,csi,rgb_dropped=rgb_dropped)
            predicted,predicted_csi,predicted_gps,memory = world.forward_tokens(tokens,csi_tokens,gps,args.pred_steps,
                rgb_dropped=rgb_dropped,gps_dropped=gps_dropped)
        else:
            gps = corrupt_gps(batch['gps_history'][:,:args.history],stats,args.test_gps_noise_m,0.,
                              args.zero_gps_input,args.gps_origin_normalization)
            tokens,csi_tokens,grid = world.encode_history(rgb)
            memory = world.encode_memory(tokens,csi_tokens,gps)
            predicted = world.rgb_future(memory,tokens.shape[2],args.pred_steps)
            predicted_gps = world.predict_gps(memory,args.pred_steps)
        if world.eval_legacy_gps:predicted_gps = world.gps_predictor(predicted.mean(2))
        if adapter is None and args.use_csi:
            values.setdefault('csi_token_nmse', []).append(csi_token_nmse(world, predicted_csi, target, raw, stats, args, device))
        error = (predicted_gps-batch['gps_target'][:,:args.pred_steps])*stats['gps_scale'].to(device)
        values['gps_error_m'].append(error.norm(dim=-1).cpu())
        if adapter is None:
            history_latent = observed_history_latent(vae,rgb,mean,std,rgb_dropped)
            history_condition = world.tokens_to_map(tokens,grid)
            future_condition = world.tokens_to_map(predicted,grid)
        else:
            history_latent = normalize_latent(encode_images(vae,rgb),mean,std)
            history_condition = _adapt_condition(world,adapter,tokens,grid,args.shared_condition_grid)
            future_condition = _adapt_condition(world,adapter,predicted,grid,args.shared_condition_grid)
        torch.manual_seed(args.eval_seed+index)
        latent_hw=(history_latent.shape[-2:] if history_latent is not None
                   else tuple(size//4 for size in rgb.shape[-2:]))
        generated = diffusion.sample((len(rgb),args.pred_steps,args.latent_channels,*latent_hw),
                                     future_condition,history_latent,history_condition,args.sample_steps,
                                     rgb_dropped=rgb_dropped if adapter is None else None)
        fake = (vae.decode(denormalize_latent(generated,mean,std).flatten(0,1)).clamp(-1,1)+1)/2
        b,k = target.shape[:2]
        real = target.flatten(0,1)
        for key,metric in (('psnr',paired_psnr),('ssim',paired_ssim),('lpips',lpips)):
            if metric is not None:
                values[key].append(metric(fake,real).reshape(b,k).cpu())
        real_features.append((fid(real) if fid else real.new_zeros(b*k,2)).reshape(b,k,-1).cpu())
        fake_features.append((fid(fake) if fid else fake.new_zeros(b*k,2)).reshape(b,k,-1).cpu())
    return summarize({key:torch.cat(parts) for key,parts in values.items()},
                     torch.cat(real_features),torch.cat(fake_features))


def main(kind, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--data-dir');parser.add_argument('--subsets',nargs='+')
    parser.add_argument('--vae-checkpoint');parser.add_argument('--vivim-backbone-path')
    parser.add_argument('--dino-path')
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--batch-size',type=int)
    parser.add_argument('--test-gps-noise-m',type=float);parser.add_argument('--eval-seed',type=int)
    parser.add_argument('--sample-steps',type=int)
    parser.add_argument('--output-dir',default=None)
    parser.add_argument('--max-windows', type=int)
    parser.add_argument('--basic-metrics', action='store_true')
    cli = parser.parse_args(argv)
    checkpoint = torch.load(cli.checkpoint,map_location='cpu',weights_only=True)
    is_visual = checkpoint.get('format')=='vista_dino_rgb_world_v1'
    if is_visual != (kind=='vision'):
        raise ValueError('Use the evaluation entry matching this checkpoint')
    args = argparse.Namespace(**checkpoint['args'])
    for key in ('data_dir','vae_checkpoint','vivim_backbone_path','dino_path','device','batch_size',
                'test_gps_noise_m','eval_seed','sample_steps'):
        if getattr(cli,key) is not None:setattr(args,key,getattr(cli,key))
    device = torch.device(args.device)
    torch.manual_seed(args.eval_seed)
    models = load_models(args,checkpoint,device,kind)
    if cli.max_windows is not None and cli.max_windows < 1:
        raise ValueError('--max-windows must be positive')
    fid = None if cli.basic_metrics else FIDFeatures(args.fid_backend).to(device).eval()
    lpips = None if cli.basic_metrics else LPIPSMetric(args.lpips_net).to(device).eval()
    root = Path(args.data_dir)
    names = cli.subsets or ([None] if (root/'test.pt').exists() else
        [name for name in json.loads((root/'summary.json').read_text(encoding='utf-8'))['subsets']
         if (root/name/'test.pt').exists()])
    if not names:raise ValueError('No test.pt subsets found')
    out = Path(cli.output_dir or Path(cli.checkpoint).parent/'test_metrics')
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for name in names:
        dataset = SequenceDataset(root,'test',[name] if name else None)
        validate_sequence_lengths(dataset,args.history,args.pred_steps)
        if 'stats' in checkpoint:check_stats(checkpoint['stats'],dataset.stats)
        dataset = limit_test(dataset, cli.max_windows)
        result = evaluate(args,models,checkpoint,dataset,device,fid,lpips)
        if cli.basic_metrics:
            for row in result:
                row.pop('frame_fid', None)
        rows.extend({'subset':dataset.subset_names[0],'sequences':len(dataset),**row} for row in result)
        print(dataset.subset_names[0],json.dumps(result,ensure_ascii=False),flush=True)
    report = {'model':kind,'checkpoint':str(cli.checkpoint),'history':args.history,'pred_steps':args.pred_steps,
              'trajectory_architecture':'rgb_pooling' if models[0].eval_legacy_gps else 'independent_gps_tokens',
              'test_gps_noise_m':args.test_gps_noise_m,'eval_seed':args.eval_seed,
              'sample_steps':args.sample_steps,'batch_size':args.batch_size,
              'fid_backend':args.fid_backend,'lpips_net':args.lpips_net,'results':rows}
    (out/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader();writer.writerows(rows)
    return report

