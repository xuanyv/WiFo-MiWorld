import math
import torch
from torch import nn
import torch.nn.functional as F
from .encoder import SSDMoEJointEncoder
from .backbone import make_predictor, add_lora


class WorldModel(nn.Module):
    def __init__(self, cfg, pretrained=None):
        super().__init__()
        self.cfg = dict(cfg)
        d, s = cfg['encoder_dim'], cfg['scene_dim']
        self.encoder = SSDMoEJointEncoder(d_model=d, depth=cfg['encoder_depth'],
            heads=cfg['encoder_heads'], rgb_patch=cfg['rgb_patch'], csi_patch=tuple(cfg['csi_patch']))
        self.visual_projection = nn.Linear(d,s)
        self.radio_projection = nn.Linear(d,s)
        self.radio_gate = nn.Parameter(torch.tensor(-2.))
        self.gps_projection = nn.Sequential(nn.Linear(2,s), nn.GELU(), nn.Linear(s,s))
        self.predictor, self.load_report = make_predictor(cfg, pretrained)
        self.register_buffer('future_mask', torch.zeros(1,1,s))
        if pretrained is not None:
            self.future_mask.copy_(pretrained['future_mask_token'].reshape(1,1,s))
        if cfg.get('stage',1)==2:
            self.load_report['lora_modules'] = add_lora(self.predictor, cfg.get('lora_rank',8))
        self.rgb_head = nn.Sequential(nn.Linear(s,s),nn.GELU(),nn.Linear(s,3*16*16))
        self.csi_head = nn.Sequential(nn.Linear(s,s),nn.GELU(),nn.Linear(s,math.prod(cfg['csi_shape'])))
        self.gps_head = nn.Linear(s,2)
        self.beam_head = nn.Linear(s,cfg['beam_classes'])

    def encode(self, rgb, csi, gps):
        b,h = rgb.shape[:2]
        r,c,grid = self.encoder.forward_joint_token_sequences(rgb.flatten(0,1),csi.flatten(0,1))
        gh,gw = self.cfg['grid']
        r = r.transpose(1,2).reshape(b*h,-1,*grid)
        r = F.adaptive_avg_pool2d(r,(gh,gw)).flatten(2).transpose(1,2)
        visual = self.visual_projection(r).reshape(b,h,gh*gw,-1)
        radio = self.radio_projection(c.mean(1)).reshape(b,h,1,-1)
        context = visual + self.radio_gate.sigmoid()*radio + self.gps_projection(gps)[:,:,None]
        return context.flatten(1,2), visual

    def flow(self, context, noise, t):
        indices = torch.arange(context.shape[1],device=context.device)[None].expand(context.shape[0],-1)
        pred,_ = self.predictor(context_scene=context, context_token_indices=indices,
            noisy_future_scene=noise, future_condition_scene=self.future_mask.expand_as(noise), t_cont=t)
        return pred

    def decode(self, scene):
        b = scene.shape[0]
        k = self.cfg['future']
        gh,gw = self.cfg['grid']
        scene = scene.reshape(b,k,gh*gw,-1)
        pooled = scene.mean(2)
        rgb = self.rgb_head(scene).reshape(b*k,gh,gw,3,16,16)
        rgb = rgb.permute(0,3,1,4,2,5).reshape(b*k,3,gh*16,gw*16)
        rgb = F.interpolate(rgb, self.cfg['image_size'],mode='bilinear',align_corners=False).sigmoid()
        return {'rgb':rgb.reshape(b,k,3,*self.cfg['image_size']),
                'csi':self.csi_head(pooled).reshape(b,k,*self.cfg['csi_shape']),
                'gps':self.gps_head(pooled), 'beam':self.beam_head(pooled), 'scene':scene}

    def forward(self, rgb_history, csi_history, gps_history, *, steps=3, generator=None):
        if steps<1:
            raise ValueError('steps must be positive')
        if rgb_history.shape[1]!=self.cfg['history']:
            raise ValueError('History length differs from saved config')
        context,visual = self.encode(rgb_history,csi_history,gps_history)
        b = context.shape[0]
        n = self.cfg['future']*math.prod(self.cfg['grid'])
        x = torch.randn(b,n,self.cfg['scene_dim'],device=context.device,dtype=context.dtype,generator=generator)
        # x-pred rectified flow: dx/dt = (predicted clean - x)/(1-t).
        for i in range(steps):
            t = i/steps
            clean = self.flow(context,x,context.new_full((b,),t))
            x = x+(clean-x)/(steps-i)
        out = self.decode(x)
        out['visual'] = visual
        return out


def distillation(student, teacher):
    teacher = teacher.detach()
    s,t = F.normalize(student,dim=-1),F.normalize(teacher,dim=-1)
    token = (1-(s*t).sum(-1)).mean()
    relation = F.mse_loss(s@s.transpose(-1,-2),t@t.transpose(-1,-2))
    temporal = F.smooth_l1_loss(student[:,1:]-student[:,:-1],teacher[:,1:]-teacher[:,:-1]) if student.shape[1]>1 else token*0
    return token + .1*relation + .1*temporal


def objective(model, batch, teacher=None, kd_weight=1., steps=3):
    out = model(batch['rgb_history'],batch['csi_history'],batch['gps_history'],steps=steps)
    losses = {'rgb':F.mse_loss(out['rgb'],batch['rgb_target']),
              'csi':F.mse_loss(out['csi'],batch['csi_target']),
              'gps':F.mse_loss(out['gps'],batch['gps_target'])}
    valid = batch['beam_valid'] & (batch['beam_target']>=0)
    losses['beam'] = F.cross_entropy(out['beam'][valid],batch['beam_target'][valid]) if valid.any() else out['beam'].sum()*0
    losses['balance'] = .01*model.encoder.last_moe_load_balance_loss
    if teacher is not None:
        history = teacher(batch['rgb_history_clean'] if 'rgb_history_clean' in batch else batch['rgb_history'])
        target = teacher(batch['rgb_target']).flatten(1,2)
        losses['distill'] = kd_weight*distillation(out['visual'],history)
        # Separate teacher-forced flow objective. Task heads above always use a
        # noise-only rollout, never a target-interpolated latent (no label leak).
        context,_ = model.encode(batch['rgb_history'],batch['csi_history'],batch['gps_history'])
        t = torch.randn(len(context),device=context.device).sigmoid()
        noise = torch.randn_like(target)
        noisy = t[:,None,None]*target+(1-t[:,None,None])*noise
        losses['flow'] = F.mse_loss(model.flow(context,noisy,t),target)
    return sum(losses.values()),losses,out
