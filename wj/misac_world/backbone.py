from pathlib import Path
import sys
import math
import torch
from torch import nn
import torch.nn.functional as F

UPSTREAM = Path(__file__).resolve().parents[1] / 'vendor' / 'WA-JEPA'
sys.path.insert(0, str(UPSTREAM))
from models.multiview_causal_future_jepa import SceneTrajectoryFlowPredictor, SceneTokenProjector
from third_party.vjepa2.models.vision_transformer import vit_large


def read_weights(path):
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    return state.get('model', state.get('state_dict', state))


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


def add_lora(module, rank):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank))
            count += 1
        else:
            count += add_lora(child, rank)
    return count


def make_predictor(cfg, state=None):
    h, k = cfg['history'], cfg['future']
    gh, gw = cfg['grid']
    dim = cfg['scene_dim']
    predictor = SceneTrajectoryFlowPredictor(
        scene_dim=dim, num_scene_tokens=k*gh*gw, num_cameras=1,
        scene_grid_size=(gh, gw), scene_history_steps=h, scene_future_steps=k,
        ego_status_dim=0, history_steps=0, trajectory_horizon=0,
        hidden_dim=cfg['flow_dim'], num_layers=cfg['flow_depth'],
        num_heads=cfg['flow_heads'], enable_trajectory_head=False)
    report = {'loaded': 0, 'adapted': [], 'excluded_trajectory': []}
    if state is not None:
        src = {k.removeprefix('predictor.'): v for k, v in state.items() if k.startswith('predictor.')}
        wanted = predictor.state_dict()
        converted = {}
        for key, dest in wanted.items():
            if key not in src:
                raise ValueError(f'Missing pretrained predictor parameter: {key}')
            val = src[key]
            if key.endswith('camera_embed'):
                camera = cfg.get('camera_index', 0)
                if not 0 <= camera < val.shape[0]:
                    raise ValueError('camera_index outside pretrained cameras')
                val = val[camera:camera+1]
                report['adapted'].append(key)
            elif key.endswith('spatial_embed') and val.shape != dest.shape:
                val = F.interpolate(val.permute(0,3,1,2), size=(gh,gw), mode='bilinear', align_corners=False).permute(0,2,3,1)
                report['adapted'].append(key)
            elif key.endswith('time_embed') and val.shape != dest.shape:
                val = F.interpolate(val.transpose(1,2), size=h+k, mode='linear', align_corners=False).transpose(1,2)
                report['adapted'].append(key)
            if val.shape != dest.shape:
                raise ValueError(f'Pretrained shape mismatch {key}: {val.shape} vs {dest.shape}')
            converted[key] = val
        extras = sorted(set(src)-set(wanted))
        if any('traj' not in key and 'ego_status' not in key for key in extras):
            raise ValueError(f'Unexpected non-trajectory pretrained keys: {extras}')
        predictor.load_state_dict(converted, strict=True)
        report.update(loaded=len(converted), excluded_trajectory=extras)
    predictor.requires_grad_(False)
    return predictor, report


class VisualTeacher(nn.Module):
    """Frozen original encoder + projector. Training-only, never part of student."""
    def __init__(self, state, grid):
        super().__init__()
        self.hw = tuple(x*16 for x in grid)
        self.encoder = vit_large(img_size=self.hw, num_frames=2, tubelet_size=2,
            use_rope=True, use_sdpa=True, interpolate_rope=True,
            pretrained_img_size=(256,256), img_temporal_dim_size=1, modality_embedding=True)
        self.projector = SceneTokenProjector(target_dim=4096, scene_dim=512)
        self.encoder.load_state_dict({k.removeprefix('encoder.'):v for k,v in state.items() if k.startswith('encoder.')}, strict=True, assign=True)
        self.projector.load_state_dict({k.removeprefix('scene_projector.'):v for k,v in state.items() if k.startswith('scene_projector.')}, strict=True, assign=True)
        self.float()
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb):
        b,t = rgb.shape[:2]
        # Encode each timestamp independently, repeated into one temporal tubelet.
        # Thus history targets cannot contain future frames through video attention.
        x = F.interpolate(rgb.flatten(0,1), self.hw, mode='bilinear', align_corners=False)
        mean = x.new_tensor([.485,.456,.406])[None,:,None,None]
        std = x.new_tensor([.229,.224,.225])[None,:,None,None]
        x = ((x-mean)/std).unsqueeze(2).expand(-1,-1,2,-1,-1)
        z = self.encoder(x, training=True)
        z = F.layer_norm(z.reshape(*z.shape[:-1],4,1024), (1024,)).flatten(-2)
        return self.projector(z[:,None])[:,0].reshape(b,t,-1,512)
