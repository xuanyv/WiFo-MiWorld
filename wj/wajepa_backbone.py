"""Native WA-JEPA scene-flow transfer, visual encoder, and legacy context ablation.

The default training path reuses future-scene prediction, while NAVSIM-specific
trajectory prediction remains excluded from this single-view SAC task.
"""
import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from misac_world.backbone import read_weights, VisualTeacher, make_predictor
from models.multiview_causal_future_jepa import (
    AdaLayerNormZero, ModalityAttentionProjection, ScalarTimeEmbedding, _flow_ffn,
)

DEFAULT_CHECKPOINT = "/home/lxy/Project/pre_trained/WA-JEPA/model_state_dict.pt"


class ContextBlock(nn.Module):
    """The pretrained context attention and FFN, attending to observed tokens."""
    def __init__(self, dim, heads):
        super().__init__()
        self.context_attn_norm = AdaLayerNormZero(dim)
        self.context_ffn_norm = AdaLayerNormZero(dim)
        self.joint_attn = nn.Module()
        self.joint_attn.context_proj = ModalityAttentionProjection(dim, heads)
        self.context_ffn = _flow_ffn(dim)

    def forward(self, x, time):
        normalized, gate = self.context_attn_norm(x, time)
        attention = self.joint_attn.context_proj
        q, k, v = attention.pre_attention(normalized)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape_as(x)
        x = x + gate[:, None] * attention.post_attention(attended)
        normalized, gate = self.context_ffn_norm(x, time)
        return x + gate[:, None] * self.context_ffn(normalized)


class WAJEPABackbone(nn.Module):
    def __init__(self, checkpoint, num_layers=0, freeze=True, d_model=768, num_heads=8):
        super().__init__()
        if not freeze:
            raise ValueError('WA-JEPA protocol requires frozen base + FFN LoRA')
        state = read_weights(checkpoint)
        source = {k[len('predictor.'):]: v for k, v in state.items() if k.startswith('predictor.')}
        if 'context_proj.weight' not in source:
            raise ValueError('Expected a WA-JEPA model checkpoint with predictor.context_proj')
        width, scene_dim = source['context_proj.weight'].shape
        indices = sorted({int(k.split('.')[1]) for k in source if k.startswith('blocks.')})
        if indices != list(range(len(indices))) or not indices:
            raise ValueError('WA-JEPA predictor block indices must be contiguous')
        self.configured_depth = len(indices)
        self.depth = int(num_layers) or self.configured_depth
        if not 1 <= self.depth <= self.configured_depth:
            raise ValueError('wajepa_num_layers outside pretrained depth')
        self.hidden_size = int(d_model)
        self.model = nn.Module()
        self.model.context_proj = nn.Linear(scene_dim, width)
        self.model.context_type_embed = nn.Parameter(torch.zeros(1, 1, width))
        self.model.time_embed = ScalarTimeEmbedding(width)
        self.model.blocks = nn.ModuleList([ContextBlock(width, num_heads) for _ in range(self.depth)])
        wanted = self.model.state_dict()
        missing = sorted(set(wanted) - set(source))
        if missing:
            raise ValueError(f'Missing pretrained context parameters: {missing}')
        self.model.load_state_dict({k: source[k] for k in wanted}, strict=True)
        self.model.requires_grad_(False).eval()
        self.input_adapter = nn.Linear(d_model, scene_dim) if d_model != scene_dim else nn.Identity()
        self.output_adapter = nn.Linear(width, d_model) if width != d_model else nn.Identity()
        self.load_report = {'mode': 'observed_context_backbone', 'loaded_keys': sorted(wanted),
                            'excluded_keys': sorted(set(source) - set(wanted)),
                            'depth': self.depth, 'width': width, 'num_heads': num_heads,
                            'flow_time': 0.0}
        self.freeze = True

    def enable_ffn_lora(self, rank=8, alpha=16.):
        from model import LoRALinear
        parameters = []
        for block in self.model.blocks:
            for index in (0, 2):
                layer = block.context_ffn[index]
                if not isinstance(layer, LoRALinear):
                    layer = LoRALinear(layer, rank, alpha)
                    block.context_ffn[index] = layer
                parameters.extend((layer.lora_a, layer.lora_b))
        return parameters

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    def forward(self, tokens):
        x = self.model.context_proj(self.input_adapter(tokens)) + self.model.context_type_embed
        time = self.model.time_embed(x.new_zeros(len(x)))
        for block in self.model.blocks:
            x = block(x, time)
        return self.output_adapter(x)


class JEPARGBEncoder(nn.Module):
    """Frozen native ViT-L + pretrained scene projector, with 512-D tokens."""
    def __init__(self, checkpoint, d_model=512, freeze=True):
        super().__init__()
        if d_model != 512:
            raise ValueError('The native WA-JEPA scene encoder outputs 512 dimensions')
        self.model = VisualTeacher(read_weights(checkpoint), (16, 16))
        self.freeze = True
        self.hidden_size = 512
        self.patch_size = 16

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward_rgb_token_sequence(self, rgb):
        grid = tuple(max(1, math.ceil(size / 16)) for size in rgb.shape[-2:])
        # RoPE supports runtime grids. Each frame is repeated into one tubelet;
        # no history representation can attend to future target images.
        self.model.hw = tuple(size * 16 for size in grid)
        return self.model(rgb[:, None])[:, 0], grid


class WAJEPASceneFlowBackbone(nn.Module):
    """Transfer the pretrained context + future-scene predictor and output head.

Future latents always start from noise. No future observation, trajectory or
teacher latent is accepted by this inference API.
"""
    def __init__(self, checkpoint, *, d_model, grid, history, future, steps=3, num_layers=0):
        super().__init__()
        state=read_weights(checkpoint or DEFAULT_CHECKPOINT)
        if 'predictor.context_proj.weight' not in state or 'future_mask_token' not in state:
            raise ValueError('Full scene-flow transfer requires predictor weights and future_mask_token')
        width,scene_dim=state['predictor.context_proj.weight'].shape
        ids=sorted({int(k.split('.')[2]) for k in state if k.startswith('predictor.blocks.')})
        if ids!=list(range(len(ids))) or not ids:
            raise ValueError('Non-contiguous WA-JEPA predictor blocks')
        self.configured_depth=len(ids);self.depth=int(num_layers) or len(ids)
        if not 1<=self.depth<=len(ids) or steps<1:
            raise ValueError('Invalid WA-JEPA layer count or flow steps')
        head_dim=state['predictor.blocks.0.joint_attn.context_proj.q_norm.weight'].numel()
        disabled=[k for k in state if k.startswith('predictor.blocks.') and int(k.split('.')[2])>=self.depth]
        selected={k:v for k,v in state.items() if k not in set(disabled)}
        cfg=dict(history=history,future=future,grid=grid,scene_dim=scene_dim,
                 flow_dim=width,flow_depth=self.depth,flow_heads=width//head_dim)
        self.model,self.load_report=make_predictor(cfg,selected)
        self.load_report.update(mode='pretrained_scene_flow',disabled_blocks=disabled,
                                depth=self.depth,width=width,scene_dim=scene_dim)
        self.register_buffer('future_mask',state['future_mask_token'].reshape(1,1,scene_dim).float().clone())
        self.input_adapter=nn.Linear(d_model,scene_dim) if d_model!=scene_dim else nn.Identity()
        self.output_adapter=nn.Linear(scene_dim,d_model) if d_model!=scene_dim else nn.Identity()
        self.history,self.future,self.grid,self.steps=history,future,tuple(grid),steps
        self.scene_dim,self.hidden_size,self.freeze=scene_dim,d_model,True

    def enable_ffn_lora(self,rank=8,alpha=16.):
        from model import LoRALinear
        parameters=[]
        for block in self.model.blocks:
            for branch in (block.context_ffn,block.scene_ffn):
                for index in (0,2):
                    if not isinstance(branch[index],LoRALinear):
                        branch[index]=LoRALinear(branch[index],rank,alpha)
                    parameters.extend((branch[index].lora_a,branch[index].lora_b))
        return parameters

    def train(self,mode=True):
        super().train(mode);self.model.eval();return self

    def forward(self, history_tokens):
        b,h,n,_=history_tokens.shape
        if h!=self.history or n!=math.prod(self.grid):
            raise ValueError('Scene-flow context must match configured history and RGB patch grid')
        context=self.input_adapter(history_tokens).flatten(1,2)
        indices=torch.arange(h*n,device=context.device)[None].expand(b,-1)
        x=torch.randn(b,self.future*n,self.scene_dim,device=context.device,dtype=context.dtype)
        for index in range(self.steps):
            clean,_=self.model(context_scene=context,context_token_indices=indices,
                noisy_future_scene=x,future_condition_scene=self.future_mask.expand_as(x),
                t_cont=context.new_full((b,),index/self.steps))
            x=x+(clean-x)/(self.steps-index)
        return self.output_adapter(x).reshape(b,self.future,n,self.hidden_size)
