import torch
from torch import nn
import torch.nn.functional as F
from common import corrupt_gps
from metrics import frechet_distance
from modality_dropout import sample_modality_mask, mask_modality, encode_video_modalities


class ConditionAdapter(nn.Module):
    """Residual map from frozen DINO token space to MiSAC diffusion conditions."""
    def __init__(self,dim):
        super().__init__();self.norm=nn.LayerNorm(dim)
        self.mlp=nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,dim))
        nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,tokens):return tokens+self.mlp(self.norm(tokens))

def _adapt_condition(world,adapter,tokens,grid,target_grid):
    condition=world.tokens_to_map(adapter(tokens),grid)
    if tuple(grid)==tuple(target_grid):return condition
    shape=condition.shape
    resized=F.interpolate(condition.reshape(-1,*shape[-3:]),tuple(target_grid),mode='bilinear',align_corners=False)
    return resized.reshape(*shape[:-2],*target_grid)

def _safe_fid(real,fake):
    return frechet_distance(real.numpy(),fake.numpy()) if len(real)>1 else float('nan')

def _visual_batch(raw,stats,device,origin_normalization=True):
    """Move only RGB/GPS to the device; CSI is deliberately absent from this baseline."""
    result={key:raw[key].to(device) for key in ('rgb_history','rgb_target','gps_history','gps_target')}
    scale=stats['gps_scale'].to(device)
    if origin_normalization:
        origin=result['gps_history'][:,:1].float()
        result['gps_history']=(result['gps_history'].float()-origin)/scale
        result['gps_target']=(result['gps_target'].float()-origin)/scale
    else:
        mean=stats['gps_mean'].to(device)
        result['gps_history']=(result['gps_history'].float()-mean)/scale
        result['gps_target']=(result['gps_target'].float()-mean)/scale
    return result

def _history_inputs(args,batch,stats,training):
    """Mask online history only; clean future/CSI tensors and GPS labels are untouched."""
    history_rgb=batch["rgb_history"][:,:args.history]
    count=len(history_rgb);device=history_rgb.device
    rgb_dropped=sample_modality_mask(count,getattr(args,"rgb_input_dropout",0.),device,
        training=training,force_zero=getattr(args,"zero_rgb_input",False))
    gps_probability=1-(1-getattr(args,"gps_input_dropout",0.))*(1-getattr(args,"gps_dropout",0.))
    gps_dropped=sample_modality_mask(count,gps_probability,device,
        training=training,force_zero=args.zero_gps_input)
    noise_m=args.train_gps_noise_m if training else args.test_gps_noise_m
    gps=corrupt_gps(batch["gps_history"][:,:args.history],stats,noise_m,0.,
                    args.zero_gps_input,args.gps_origin_normalization)
    # Apply whole-modality GPS masking AFTER noise, so corruption cannot restore it.
    return (mask_modality(history_rgb,rgb_dropped),mask_modality(gps,gps_dropped),
            rgb_dropped,gps_dropped)

def _video_tokens(encoder,world,rgb,csi=None,*,rgb_dropped=None,csi_dropped=None):
    return encode_video_modalities(encoder,world,rgb,csi,
                                  rgb_dropped=rgb_dropped,csi_dropped=csi_dropped)

def limit_test(dataset, limit):
    if limit is None:
        return dataset
    from torch.utils.data import Subset
    selected = Subset(dataset, range(min(limit, len(dataset))))
    selected.stats = dataset.stats
    selected.subset_names = dataset.subset_names
    return selected


def csi_token_nmse(world, prediction, target_rgb, raw, stats, args, device):
    csi = raw['csi_target'][:, :args.pred_steps].to(device).float()
    if args.csi_zscore:
        csi = (csi - stats['csi_mean'].to(device)) / stats['csi_std'].to(device)
    _, target, _ = world.encode_history(target_rgb, csi)
    error = (prediction.float() - target.float()).square().flatten(2).sum(-1)
    power = target.float().square().flatten(2).sum(-1).clamp_min(1e-12)
    return (error / power).cpu()
