"""Reader for Vista flat or summary.json hierarchical SynthSoM datasets."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


class SynthSoM(Dataset):
    def __init__(self, root, split, cfg, stats=None):
        root = Path(root)
        paths = [root/f'{split}.pt']
        if not paths[0].is_file():
            names = json.loads((root/'summary.json').read_text(encoding='utf-8'))['subsets']
            paths = [root/name/f'{split}.pt' for name in names]
        self.payloads = [torch.load(p,map_location='cpu',weights_only=True) for p in paths]
        if not self.payloads:
            raise ValueError('No subsets')
        self.cfg = cfg
        self.stats = {k:torch.as_tensor(v).float() for k,v in (stats or self.payloads[0]['stats']).items()}
        for key in ('csi_mean','csi_std','gps_scale'):
            if key not in self.stats or not torch.isfinite(self.stats[key]).all():
                raise ValueError(f'Invalid training statistic {key}')
        if (self.stats['csi_std']<=0).any() or (self.stats['gps_scale']<=0).any():
            raise ValueError('Normalization scales must be positive')
        self.index = []
        for pi,p in enumerate(self.payloads):
            for key in ('csi_mean','csi_std','gps_scale'):
                if not torch.allclose(torch.as_tensor(p['stats'][key]).float(),self.stats[key]):
                    raise ValueError(f'{paths[pi]} uses different training stats: {key}')
            if p.get('meta',{}).get('history') != cfg['history']:
                raise ValueError('Dataset meta.history must equal config history')
            if p['rgb'].shape[1] != cfg['history']+cfg['future']:
                raise ValueError('Dataset sequence length must equal history+future')
            if tuple(p['csi'].shape[-3:]) != tuple(cfg['csi_shape']):
                raise ValueError('Dataset CSI shape differs from config')
            if tuple(p['rgb'].shape[-2:]) != tuple(cfg['image_size']):
                raise ValueError('Dataset image size differs from config')
            self.index.extend((pi,i) for i in range(len(p['rgb'])))
        if not self.index:
            raise ValueError('Empty dataset')

    def __len__(self):
        return len(self.index)

    def __getitem__(self,index):
        pi,i = self.index[index]
        p = self.payloads[pi]
        h,k = self.cfg['history'],self.cfg['future']
        rgb = p['rgb'][i]
        rgb = rgb.float()/255 if rgb.dtype==torch.uint8 else rgb.float()
        csi = (p['csi'][i].float()-self.stats['csi_mean'])/self.stats['csi_std']
        gps = (p['gps'][i].float()-p['gps'][i,:1].float())/self.stats['gps_scale']
        beam = p['beam'][i].long() if 'beam' in p else torch.full((k,),-1,dtype=torch.long)
        valid = p['beam_valid'][i].bool() if 'beam_valid' in p else torch.zeros(k,dtype=torch.bool)
        if beam.shape!=(k,) or valid.shape!=(k,):
            raise ValueError('Expected future-only beam labels [N,K]')
        if ((beam[valid]<0)|(beam[valid]>=self.cfg['beam_classes'])).any():
            raise ValueError('Beam label outside configured codebook')
        return {'rgb_history':rgb[:h], 'rgb_target':rgb[h:],
                'csi_history':csi[:h], 'csi_target':csi[h:],
                'gps_history':gps[:h], 'gps_target':gps[h:],
                'beam_target':beam,'beam_valid':valid}


def corrupt_history(batch, rgb_dropout=0., csi_dropout=0., gps_dropout=0., shuffle_csi=False):
    out = dict(batch)
    out['rgb_history_clean'] = batch['rgb_history']
    for key,prob in [('rgb_history',rgb_dropout),('csi_history',csi_dropout),('gps_history',gps_dropout)]:
        if not 0<=prob<=1:
            raise ValueError('Dropout probability must be in [0,1]')
        x = out[key]
        keep = torch.rand((len(x),)+(1,)*(x.ndim-1),device=x.device)>=prob
        out[key] = x*keep
    if shuffle_csi:
        if len(out['csi_history'])<2:
            raise ValueError('CSI shuffle requires batch size >=2')
        out['csi_history'] = out['csi_history'].roll(1,0)
    return out
