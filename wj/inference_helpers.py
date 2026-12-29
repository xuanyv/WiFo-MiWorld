import torch
from torch import nn
import torch.nn.functional as F
from common import corrupt_gps
from metrics import frechet_distance
from modality_dropout import sample_modality_mask, mask_modality, encode_video_modalities


class ConditionAdapter(nn.Module):
    """Residual map from frozen JEPA token space to MiSAC diffusion conditions."""
    def __init__(self,dim,output_dim=None):
        super().__init__();self.norm=nn.LayerNorm(dim)
        output_dim=output_dim or dim
        self.output=nn.Linear(dim,output_dim) if dim!=output_dim else nn.Identity()
        self.mlp=nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,dim))
        nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,tokens):return self.output(tokens+self.mlp(self.norm(tokens)))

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

def summarize(values, real, fake):
    """Keep legacy distance RMSE and also report coordinate MAE/RMSE in metres."""
    rows = []
    k = values['gps_error_m'].shape[1]
    for step in [*range(k),None]:
        selected = {key:(value[:,step] if step is not None else value.flatten())
                    for key,value in values.items()}
        r = real[:,step] if step is not None else real.flatten(0,1)
        f = fake[:,step] if step is not None else fake.flatten(0,1)
        row = {'horizon':step+1 if step is not None else 'mean',
               **{key:value.mean().item() for key,value in selected.items() if key != 'gps_coordinate_mse_m2'},
               'gps_rmse_m':selected['gps_error_m'].square().mean().sqrt().item(),
               'frame_fid':_safe_fid(r,f)}
        if 'gps_coordinate_mse_m2' in selected:
            row['gps_coordinate_rmse_m'] = selected['gps_coordinate_mse_m2'].mean().sqrt().item()
        if step is None:
            row['ade_m'] = row['gps_error_m']
            row['fde_m'] = values['gps_error_m'][:,-1].mean().item()
        rows.append(row)
    return rows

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
