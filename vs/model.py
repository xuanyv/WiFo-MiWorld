from __future__ import annotations

import math
import copy
import inspect
import warnings
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from modality_dropout import (encode_video_modalities, forward_world_modalities,
                              diffusion_without_rgb, sample_without_rgb)


def sinusoidal_time(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
    x = t.float()[:, None] * f[None]
    return torch.cat((x.sin(), x.cos()), dim=-1)


class DINORGBEncoder(nn.Module):
    """Frozen, topology-preserving DINOv2 encoder for the RGB-only baseline."""

    IMAGE_MEAN=(0.485,0.456,0.406);IMAGE_STD=(0.229,0.224,0.225)

    def __init__(self,model_path,d_model,freeze=True):
        super().__init__();path=Path(model_path).expanduser()
        if not path.exists():raise FileNotFoundError(f"DINOv2 checkpoint not found: {path}")
        try:from transformers import AutoModel
        except ImportError as exc:raise ImportError("DINOv2 RGB baseline requires `transformers`") from exc
        self.model=AutoModel.from_pretrained(str(path),local_files_only=True)
        self.hidden_size=int(self.model.config.hidden_size);self.patch_size=int(self.model.config.patch_size)
        if self.hidden_size!=int(d_model):raise ValueError(f"DINO width={self.hidden_size}, d_model={d_model}")
        self.freeze=bool(freeze)
        if self.freeze:self.model.eval().requires_grad_(False)
        self._encoder_kwargs=self._supported_encoder_kwargs(self.model.encoder)
        self.register_buffer("mean",torch.tensor(self.IMAGE_MEAN).view(1,3,1,1),persistent=False)
        self.register_buffer("std",torch.tensor(self.IMAGE_STD).view(1,3,1,1),persistent=False)

    @staticmethod
    def _supported_encoder_kwargs(encoder):
        try:parameters=inspect.signature(encoder.forward).parameters
        except (TypeError,ValueError):return {}
        candidates={"head_mask":None,"output_attentions":False,
                    "output_hidden_states":False,"return_dict":True}
        if any(value.kind==inspect.Parameter.VAR_KEYWORD for value in parameters.values()):return candidates
        return {name:value for name,value in candidates.items() if name in parameters}

    def train(self,mode=True):
        super().train(mode)
        if self.freeze:self.model.eval()
        return self

    def forward_rgb_token_sequence(self,rgb):
        patch=self.patch_size
        h=max(patch,math.ceil(rgb.shape[-2]/patch)*patch);w=max(patch,math.ceil(rgb.shape[-1]/patch)*patch)
        pixels=F.interpolate(rgb.float(),(h,w),mode="bicubic",align_corners=False)
        embeddings=self.model.embeddings(pixel_values=(pixels-self.mean)/self.std)
        dtype=next(self.model.parameters()).dtype
        output=self.model.encoder(embeddings.to(dtype),**self._encoder_kwargs)
        if hasattr(output,"last_hidden_state"):hidden=output.last_hidden_state
        elif isinstance(output,(tuple,list)):hidden=output[0]
        elif torch.is_tensor(output):hidden=output
        else:raise TypeError(f"Unsupported DINO encoder output type: {type(output).__name__}")
        hidden=self.model.layernorm(hidden).float();grid=(h//patch,w//patch)
        return hidden[:,1:1+grid[0]*grid[1]],grid


class SSDMoEExpert(nn.Module):
    def __init__(self,dim,hidden,dropout=0.):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,hidden),nn.GELU(),nn.Dropout(dropout),
                               nn.Linear(hidden,dim),nn.Dropout(dropout))

    def forward(self,x):return self.net(x)


class SSDMoESpecificBranch(nn.Module):
    """One modality-specific top-1 router over three experts."""

    def __init__(self,dim,hidden,num_experts=3,dropout=0.):
        super().__init__();self.num_experts=int(num_experts)
        self.router=nn.Linear(dim,self.num_experts)
        self.experts=nn.ModuleList([SSDMoEExpert(dim,hidden,dropout) for _ in range(self.num_experts)])

    def forward(self,x):
        if x.numel()==0:return x,x.new_zeros(())
        shape=x.shape;flat=x.reshape(-1,shape[-1]);prob=self.router(flat).softmax(-1)
        weight,index=prob.max(-1);output=torch.zeros_like(flat)
        for expert_id,expert in enumerate(self.experts):
            selected=index==expert_id
            if selected.any():output[selected]=expert(flat[selected])*weight[selected,None]
        density=F.one_hot(index,self.num_experts).float().mean(0);proxy=prob.mean(0)
        balance=(density*proxy).sum()*self.num_experts
        return output.reshape(shape),balance


class SSDMoEEncoderBlock(nn.Module):
    """Joint attention + 2 shared experts + RGB/CSI 3-way top-1 experts."""

    def __init__(self,dim,heads,expert_hidden,shared_experts=2,specific_experts=3,dropout=0.):
        super().__init__();self.shared_experts=int(shared_experts)
        self.norm1=nn.LayerNorm(dim);self.attn=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.norm2=nn.LayerNorm(dim)
        self.shared=nn.ModuleList([SSDMoEExpert(dim,expert_hidden,dropout) for _ in range(self.shared_experts)])
        self.rgb=SSDMoESpecificBranch(dim,expert_hidden,specific_experts,dropout)
        self.csi=SSDMoESpecificBranch(dim,expert_hidden,specific_experts,dropout)

    def forward(self,x,token_types):
        h=self.norm1(x);x=x+self.attn(h,h,h,need_weights=False)[0];h=self.norm2(x)
        shared=sum(expert(h) for expert in self.shared)/max(self.shared_experts,1)
        specific=torch.zeros_like(h);balance=h.new_zeros(())
        for modality,branch in ((0,self.rgb),(1,self.csi)):
            mask=token_types==modality
            if mask.any():
                routed,loss=branch(h[mask].reshape(1,-1,h.shape[-1]));specific[mask]=routed.reshape(-1,h.shape[-1]);balance=balance+loss
        return x+shared+specific,balance


class SSDMoEJointEncoder(nn.Module):
    """Random DINO-width/depth RGB+CSI encoder with WiFo-MiSAC SS-DMoE."""

    IMAGE_MEAN=(0.485,0.456,0.406);IMAGE_STD=(0.229,0.224,0.225)

    def __init__(self,d_model=768,depth=12,heads=12,rgb_patch=14,csi_patch=(4,4),
                 shared_experts=2,specific_experts=3,top_k=1,mlp_ratio=4.,dropout=0.,
                 max_rgb_patches=1024,max_csi_patches=1024):
        super().__init__()
        if int(top_k)!=1:raise ValueError("This WiFo-MiSAC comparison requires modality-specific top-k=1")
        if d_model%heads:raise ValueError("SS-DMoE width must be divisible by attention heads")
        if int(shared_experts)!=2 or int(specific_experts)!=3:
            raise ValueError("SS-DMoE requires exactly 2 shared and 3 experts per modality")
        self.hidden_size=int(d_model);self.depth=int(depth);self.patch_size=int(rgb_patch);self.freeze=False
        self.shared_experts=int(shared_experts);self.specific_experts=int(specific_experts);self.top_k=1
        self.rgb_patch=nn.Conv2d(3,d_model,self.patch_size,stride=self.patch_size)
        self.csi_patch=nn.Conv2d(2,d_model,csi_patch,stride=csi_patch)
        self.rgb_position=nn.Parameter(torch.randn(max_rgb_patches,d_model)*.02)
        self.csi_position=nn.Parameter(torch.randn(max_csi_patches,d_model)*.02)
        self.rgb_type=nn.Parameter(torch.randn(1,1,d_model)*.02);self.csi_type=nn.Parameter(torch.randn(1,1,d_model)*.02)
        total_experts=self.shared_experts+2*self.specific_experts
        expert_hidden=max(1,int(d_model*float(mlp_ratio))//total_experts);self.expert_hidden=expert_hidden
        self.blocks=nn.ModuleList([SSDMoEEncoderBlock(d_model,heads,expert_hidden,self.shared_experts,
                                  self.specific_experts,dropout) for _ in range(self.depth)])
        self.norm=nn.LayerNorm(d_model);self.last_moe_load_balance_loss=None
        self.rgb_qformer=nn.Identity();self.csi_qformer=nn.Identity();self.csi_target_qformer=nn.Identity()
        self.register_buffer("mean",torch.tensor(self.IMAGE_MEAN).view(1,3,1,1),persistent=False)
        self.register_buffer("std",torch.tensor(self.IMAGE_STD).view(1,3,1,1),persistent=False)

    def _rgb_tokens(self,rgb):
        ph=self.patch_size;h=max(ph,math.ceil(rgb.shape[-2]/ph)*ph);w=max(ph,math.ceil(rgb.shape[-1]/ph)*ph)
        pixels=F.interpolate(rgb.float(),(h,w),mode="bicubic",align_corners=False);pixels=(pixels-self.mean)/self.std
        tokens=self.rgb_patch(pixels).flatten(2).transpose(1,2)
        if tokens.shape[1]>len(self.rgb_position):raise ValueError("RGB patch count exceeds positional capacity")
        return tokens+self.rgb_position[None,:tokens.shape[1]]+self.rgb_type,(h//ph,w//ph)

    def _csi_tokens(self,csi):
        tokens=self.csi_patch(csi.float()).flatten(2).transpose(1,2)
        if tokens.shape[1]>len(self.csi_position):raise ValueError("CSI patch count exceeds positional capacity")
        return tokens+self.csi_position[None,:tokens.shape[1]]+self.csi_type

    def _encode(self,rgb_tokens,csi_tokens=None):
        if rgb_tokens is None:
            if csi_tokens is None:raise ValueError("At least one observed modality is required")
            x=csi_tokens;types=torch.ones(x.shape[:2],device=x.device,dtype=torch.long)
        elif csi_tokens is None:
            x=rgb_tokens;types=torch.zeros(x.shape[:2],device=x.device,dtype=torch.long)
        else:
            x=torch.cat((rgb_tokens,csi_tokens),1)
            types=torch.cat((torch.zeros(rgb_tokens.shape[:2],device=x.device,dtype=torch.long),
                             torch.ones(csi_tokens.shape[:2],device=x.device,dtype=torch.long)),1)
        balance=x.new_zeros(())
        for block in self.blocks:x,loss=block(x,types);balance=balance+loss
        self.last_moe_load_balance_loss=balance/max(len(self.blocks),1)
        return self.norm(x)

    def forward_rgb_token_sequence(self,rgb):
        rgb_tokens,grid=self._rgb_tokens(rgb);return self._encode(rgb_tokens),grid

    def forward_csi_token_sequence(self,csi):
        return self._encode(None,self._csi_tokens(csi))

    def forward_joint_token_sequences(self,rgb,csi):
        rgb_tokens,grid=self._rgb_tokens(rgb);csi_tokens=self._csi_tokens(csi)
        hidden=self._encode(rgb_tokens,csi_tokens);return hidden[:,:rgb_tokens.shape[1]],hidden[:,rgb_tokens.shape[1]:],grid


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank residual."""
    def __init__(self,base,rank=8,alpha=16.):
        super().__init__()
        if not isinstance(base,nn.Linear):raise TypeError("FFN LoRA requires torch.nn.Linear")
        if int(rank)<1:raise ValueError("LoRA rank must be positive")
        self.base=base;self.base.requires_grad_(False);self.rank=int(rank);self.scaling=float(alpha)/self.rank
        options={'device':base.weight.device,'dtype':base.weight.dtype}
        self.lora_a=nn.Parameter(torch.empty(self.rank,base.in_features,**options))
        self.lora_b=nn.Parameter(torch.zeros(base.out_features,self.rank,**options))
        nn.init.kaiming_uniform_(self.lora_a,a=math.sqrt(5))

    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x,self.lora_a),self.lora_b)*self.scaling


class ViVimBackbone(nn.Module):
    """Pretrained ViVim/VAM blocks loaded exactly as in Vista-0713_zhiyuan."""

    def __init__(self, checkpoint: str, num_layers: int = 0, freeze: bool = True):
        super().__init__()
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"ViVim checkpoint not found: {path}")
        try:
            from vam.video_pretraining.mup_gpt2 import load_pretrained_gpt
        except ImportError as exc:
            raise ImportError("ViVim requires the bundled vam package plus `mup` and `einops`") from exc
        # Only transformer blocks are used, not the muP vocabulary readout.
        self.model = load_pretrained_gpt(str(path), device="cpu", setup_mup=False)
        self.hidden_size = int(self.model.embedding_dim)
        self.block_size = int(self.model.block_size)
        blocks = self.model.transformer.h
        self.configured_depth = len(blocks)
        self.depth = self.configured_depth if int(num_layers) <= 0 else int(num_layers)
        if not 1 <= self.depth <= self.configured_depth:
            raise ValueError(f"vivim_num_layers must be in [1, {self.configured_depth}] or 0 for all layers")
        self.freeze = bool(freeze)
        if self.freeze:
            self.model.requires_grad_(False)
        else:
            self.model.requires_grad_(True)
        self.model.eval()
        self.lora_tuning=False

    def enable_ffn_lora(self,rank=8,alpha=16.):
        """Freeze ViVim and attach LoRA to c_fc/c_proj in each active FFN."""
        self.model.requires_grad_(False);parameters=[]
        for index,block in enumerate(self.model.transformer.h[:self.depth]):
            mlp=getattr(block,'mlp',None)
            if mlp is None:raise RuntimeError(f"ViVim block {index} has no FFN module named mlp")
            for name in ('c_fc','c_proj'):
                layer=getattr(mlp,name,None)
                if isinstance(layer,LoRALinear):
                    parameters.extend((layer.lora_a,layer.lora_b));continue
                if not isinstance(layer,nn.Linear):
                    raise RuntimeError(f"ViVim block {index} FFN has no linear {name}")
                wrapped=LoRALinear(layer,rank,alpha);setattr(mlp,name,wrapped)
                parameters.extend((wrapped.lora_a,wrapped.lora_b))
        if not parameters:raise RuntimeError("ViVim FFN LoRA found no trainable projections")
        self.freeze=True;self.lora_tuning=True;self.model.eval()
        return parameters

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze or self.lora_tuning:
            self.model.eval()
        return self

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] > self.block_size:
            raise ValueError(f"Token length {tokens.shape[1]} exceeds ViVim block_size={self.block_size}")
        dtype = next(self.model.parameters()).dtype
        x = tokens.to(dtype)
        # ViVim is intentionally mask-free and bidirectional. Autoregressive
        # causality is provided by supplying only the observed prefix.
        for block in self.model.transformer.h[:self.depth]:
            x = block(x, None)
        return self.model.transformer.ln_f(x).float()


class FutureTokenDecoder(nn.Module):
    """Jointly predict K future spatial token grids from observed world memory."""

    def __init__(self,d_model,heads,future_steps=5,max_patches=1024,depth=2):
        super().__init__();self.future_steps=int(future_steps);self.max_patches=int(max_patches)
        self.horizon=nn.Parameter(torch.randn(self.future_steps,d_model)*.02)
        self.patch=nn.Parameter(torch.randn(self.max_patches,d_model)*.02)
        layer=nn.TransformerDecoderLayer(d_model,heads,4*d_model,.1,activation="gelu",
                                         batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,int(depth));self.norm=nn.LayerNorm(d_model)
        self.output=nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Linear(d_model,d_model))

    def forward(self,memory,num_patches,future_steps=None):
        k=self.future_steps if future_steps is None else int(future_steps)
        if not 1<=k<=self.future_steps:raise ValueError(f"future_steps must be in [1,{self.future_steps}]")
        if not 1<=num_patches<=self.max_patches:raise ValueError("Patch count exceeds future decoder capacity")
        queries=(self.horizon[:k,None]+self.patch[None,:num_patches]).reshape(1,k*num_patches,-1)
        queries=queries.expand(len(memory),-1,-1)
        prediction=self.output(self.norm(self.decoder(queries,memory)))
        return prediction.reshape(len(memory),k,num_patches,-1)


class EncoderWorldAdapter(nn.Module):
    """Residual MLP aligning frozen encoder tokens with the world-model space."""
    def __init__(self,input_dim,output_dim=None,hidden_ratio=2.):
        super().__init__();output_dim=int(output_dim or input_dim);hidden=max(output_dim,int(input_dim*hidden_ratio))
        self.norm=nn.LayerNorm(input_dim)
        self.mlp=nn.Sequential(nn.Linear(input_dim,hidden),nn.GELU(),nn.Linear(hidden,output_dim))
        self.skip=nn.Identity() if int(input_dim)==output_dim else nn.Linear(input_dim,output_dim,bias=False)
        # Start as an identity adapter when dimensions already match.
        if isinstance(self.skip,nn.Identity):
            nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,tokens):return self.skip(tokens)+self.mlp(self.norm(tokens))


class DINOSequenceWorldModel(nn.Module):
    """World model over complete DINO RGB/CSI token sequences, without Q-Former input."""

    def __init__(self,d_model=768,depth=6,heads=8,max_time=16,future_steps=5,
                 world_backbone="vivim",
                 vivim_backbone_path="/home/lxy/Project/pre_trained/ViVim/width_768_pretrained_139k_total_155k.pt",
                 freeze_vivim=True,vivim_num_layers=0,
                 dino_path="/home/lxy/Project/pre_trained/facebook-dinov2-base",
                 csi_patch=(4,4),use_csi=True,dino_input_size=(112,224),future_decoder_depth=2,
                 freeze_dino=False,joint_encoder="ss_dmoe",encoder_depth=12,encoder_heads=12,
                 rgb_patch=14,ss_dmoe_shared_experts=2,ss_dmoe_specific_experts=3,
                 ss_dmoe_top_k=1,encoder_mlp_ratio=4.,encoder_dropout=0.):
        super().__init__();self.d_model=int(d_model);self.num_heads=int(heads);self.use_csi=bool(use_csi)
        self.future_steps=int(future_steps);self.world_backbone=str(world_backbone);self.dino_input_size=tuple(dino_input_size)
        self.joint_encoder=str(joint_encoder)
        if self.joint_encoder=="dino":
            if self.use_csi:raise ValueError("The DINO baseline is RGB-only; set use_csi=False")
            self.dino=DINORGBEncoder(dino_path,d_model,freeze=freeze_dino)
        elif self.joint_encoder=="ss_dmoe":
            self.dino=SSDMoEJointEncoder(d_model,encoder_depth,encoder_heads,rgb_patch,csi_patch,
                                         ss_dmoe_shared_experts,ss_dmoe_specific_experts,ss_dmoe_top_k,
                                         encoder_mlp_ratio,encoder_dropout)
        else:raise ValueError("joint_encoder must be dino or ss_dmoe")
        # Keep dense patch tokens for the latest SS-DMoE world-model variant.
        self.dino.rgb_qformer=nn.Identity();self.dino.csi_qformer=nn.Identity()
        self.dino.csi_target_qformer=nn.Identity()
        if freeze_dino:self.dino.eval().requires_grad_(False)
        if self.world_backbone=="vivim":
            self.backbone=ViVimBackbone(vivim_backbone_path,vivim_num_layers,freeze_vivim)
        elif self.world_backbone=="misac":
            # MiSAC changes how RGB and CSI are jointly tokenized, not the
            # temporal backbone.  Reuse the same pretrained ViVim as the RGB
            # baseline so the modality comparison is controlled.
            self.backbone=ViVimBackbone(vivim_backbone_path,vivim_num_layers,freeze_vivim)
        else:raise ValueError("world_backbone must be vivim or misac")
        self.depth=self.backbone.depth
        self.rgb_encoder_adapter=EncoderWorldAdapter(d_model,d_model)
        self.csi_encoder_adapter=EncoderWorldAdapter(d_model,d_model) if use_csi else None
        self.gps_encoder=nn.Sequential(nn.Linear(2,d_model),nn.SiLU(),nn.Linear(d_model,d_model))
        self.modality=nn.Parameter(torch.randn(3,d_model)*.02)
        self.time_embed=nn.Parameter(torch.randn(max_time,d_model)*.02)
        self.rgb_future=FutureTokenDecoder(d_model,heads,future_steps,1024,future_decoder_depth)
        self.csi_future=FutureTokenDecoder(d_model,heads,future_steps,1024,future_decoder_depth) if use_csi else None
        self.gps_predictor=nn.Sequential(nn.LayerNorm(d_model),nn.Linear(d_model,d_model),nn.SiLU(),nn.Linear(d_model,2))
        # One independent GPS query per future step. Copy weights, never share parameters.
        # Appending this after existing modules preserves their initialization order.
        self.gps_future=copy.deepcopy(self.rgb_future)
        self.gps_future.max_patches=1
        self.gps_future.patch=nn.Parameter(self.rgb_future.patch.detach().mean(0,keepdim=True).clone())
        self.gps_migrated_from_legacy=False
        self.backbone_dim=int(self.backbone.hidden_size)
        # Keep encoder, modality embeddings, future queries and task heads at d_model.
        # Equal widths preserve old Small checkpoints exactly (no new state keys).
        self.backbone_input_adapter=(EncoderWorldAdapter(self.d_model,self.backbone_dim)
            if self.backbone_dim!=self.d_model else nn.Identity())
        self.backbone_output_adapter=(EncoderWorldAdapter(self.backbone_dim,self.d_model)
            if self.backbone_dim!=self.d_model else nn.Identity())

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,
                              missing_keys,unexpected_keys,error_msgs):
        gps_prefix=prefix+"gps_future."
        self.gps_migrated_from_legacy=False
        if not any(key.startswith(gps_prefix) for key in state_dict):
            # Only migrate complete legacy RGB decoders. Partial new checkpoints
            # remain errors; unrelated missing/unexpected weights are NOT ignored.
            source={key:state_dict.get(prefix+"rgb_future."+key) for key in self.gps_future.state_dict()}
            if all(value is not None for value in source.values()):
                self.gps_migrated_from_legacy=True
                for key,value in source.items():
                    state_dict[gps_prefix+key]=(value.mean(0,keepdim=True) if key=="patch" else value).clone()
                warnings.warn("Legacy world checkpoint: initialized independent gps_future from rgb_future "
                              "(mean spatial query); retained gps_predictor. GPS predictions are not numerically "
                              "equivalent to the old RGB-pooling head: fine-tuning is required.",UserWarning)
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,
                                     missing_keys,unexpected_keys,error_msgs)

    def train(self,mode=True):
        super().train(mode)
        if self.dino.freeze:self.dino.eval()
        return self

    def _resize_rgb(self,rgb):
        return F.interpolate(rgb.float(),self.dino_input_size,mode="bicubic",align_corners=False)

    def encode_rgb_sequence(self,rgb):
        return self.dino.forward_rgb_token_sequence(self._resize_rgb(rgb))

    def encode_joint_sequences(self,rgb,csi):
        return self.dino.forward_joint_token_sequences(self._resize_rgb(rgb),csi)

    def encode_history(self,rgb_history,csi_history=None,*,rgb_dropped=None,csi_dropped=None):
        return encode_video_modalities(self.dino,self,rgb_history,csi_history if self.use_csi else None,
                                       rgb_dropped=rgb_dropped,csi_dropped=csi_dropped)

    def encode_targets(self,rgb_future,csi_future=None):
        return self.encode_history(rgb_future,csi_future)

    def encode_memory(self,rgb_tokens,csi_tokens,gps_history,*,batch_size=None,history=None):
        csi_tokens=csi_tokens if self.use_csi else None
        reference=next((value for value in (rgb_tokens,csi_tokens,gps_history) if value is not None),None)
        if reference is None:
            if batch_size is None:raise ValueError("Unconditional prediction requires batch_size")
            return self.modality.new_zeros(batch_size,1,self.d_model)
        b,t=reference.shape[:2]
        for value in (rgb_tokens,csi_tokens,gps_history):
            if value is not None and value.shape[:2]!=(b,t):raise ValueError("Modality history shape mismatch")
        if rgb_tokens is not None:rgb_tokens=self.rgb_encoder_adapter(rgb_tokens)
        if csi_tokens is not None:csi_tokens=self.csi_encoder_adapter(csi_tokens)
        frames=[]
        for step in range(t):
            parts=[]
            if rgb_tokens is not None:parts.append(rgb_tokens[:,step]+self.modality[0]+self.time_embed[step])
            if csi_tokens is not None:
                parts.append(csi_tokens[:,step]+self.modality[1]+self.time_embed[step])
            if gps_history is not None:
                parts.append(self.gps_encoder(gps_history[:,step])[:,None]+self.modality[2]+self.time_embed[step])
            frames.append(torch.cat(parts,1))
        memory=self.backbone(self.backbone_input_adapter(torch.cat(frames,1)))
        return self.backbone_output_adapter(memory)

    def predict_gps(self,memory,future_steps=None):
        predicted_tokens=self.gps_future(memory,1,future_steps).squeeze(2)
        return self.gps_predictor(predicted_tokens)

    def forward_tokens(self,rgb_tokens,csi_tokens,gps_history,future_steps=None,*,
                       rgb_dropped=None,csi_dropped=None,gps_dropped=None):
        return forward_world_modalities(self,rgb_tokens,csi_tokens,gps_history,future_steps,
            rgb_dropped=rgb_dropped,csi_dropped=csi_dropped,gps_dropped=gps_dropped)

    def _forward_observed_tokens(self,rgb_tokens,csi_tokens,gps_history,k,*,
                                 batch_size,history,rgb_patches,csi_patches):
        memory=self.encode_memory(rgb_tokens,csi_tokens,gps_history,batch_size=batch_size,history=history)
        predicted_rgb=self.rgb_future(memory,rgb_patches,k)
        predicted_csi=(self.csi_future(memory,csi_patches,k) if csi_patches else None)
        predicted_gps=self.predict_gps(memory,k)
        return predicted_rgb,predicted_csi,predicted_gps,memory

    def forward(self,rgb_history,csi_history,gps_history,future_steps=None,*,
                rgb_dropped=None,csi_dropped=None,gps_dropped=None):
        rgb_tokens,csi_tokens,grid=self.encode_history(rgb_history,csi_history,
            rgb_dropped=rgb_dropped,csi_dropped=csi_dropped)
        prediction=self.forward_tokens(rgb_tokens,csi_tokens,gps_history,future_steps,
            rgb_dropped=rgb_dropped,csi_dropped=csi_dropped,gps_dropped=gps_dropped)
        return (*prediction,grid)

    @staticmethod
    def tokens_to_map(tokens,grid):
        h,w=map(int,grid)
        if tokens.shape[-2]!=h*w:raise ValueError(f"Token count {tokens.shape[-2]} does not match grid {grid}")
        return tokens.transpose(-1,-2).reshape(*tokens.shape[:-2],tokens.shape[-1],h,w)


class CondResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, cin), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(min(32, cout), cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.cond = nn.Linear(cond_dim, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.cond(cond).chunk(2, -1)
        h = self.n2(h) * (1 + scale[..., None, None]) + shift[..., None, None]
        return self.skip(x) + self.c2(F.silu(h))


class TemporalAttention(nn.Module):
    """Attend over time independently at every spatial location."""

    def __init__(self,channels,heads=8):
        super().__init__()
        if channels%heads:
            raise ValueError("Temporal-attention channels must be divisible by heads")
        self.norm=nn.LayerNorm(channels)
        self.attn=nn.MultiheadAttention(channels,heads,batch_first=True)

    def forward(self,x):
        # [B,T,C,H,W] -> [B*H*W,T,C], so temporal attention is cheap for T=H+K.
        b,t,c,h,w=x.shape
        tokens=x.permute(0,3,4,1,2).reshape(b*h*w,t,c)
        normalized=self.norm(tokens)
        tokens=tokens+self.attn(normalized,normalized,normalized,need_weights=False)[0]
        return tokens.reshape(b,h,w,t,c).permute(0,3,4,1,2).contiguous()


class VideoLatentDiffusion(nn.Module):
    """Joint future-video diffusion with clean history prompts and dense DINO control."""

    def __init__(self,channels=4,base=128,cond_dim=768,diffusion_steps=1000,temporal_heads=8):
        super().__init__()
        if base%32:
            raise ValueError("video diffusion base must be divisible by 32")
        self.channels,self.steps=int(channels),int(diffusion_steps)
        self.time_mlp=nn.Sequential(nn.Linear(cond_dim,cond_dim*4),nn.SiLU(),nn.Linear(cond_dim*4,cond_dim))
        self.cond_mlp=nn.Sequential(nn.Linear(cond_dim*2,cond_dim),nn.SiLU(),nn.Linear(cond_dim,cond_dim))
        # The extra channel marks clean context (0) versus noisy future (1).
        self.inp=nn.Conv2d(channels+1,base,3,padding=1)
        self.down1a=CondResBlock(base,base,cond_dim);self.down1b=CondResBlock(base,base,cond_dim)
        self.temporal1=TemporalAttention(base,temporal_heads)
        self.downsample1=nn.Conv2d(base,base*2,4,2,1)
        self.down2a=CondResBlock(base*2,base*2,cond_dim);self.down2b=CondResBlock(base*2,base*2,cond_dim)
        self.temporal2=TemporalAttention(base*2,temporal_heads)
        self.downsample2=nn.Conv2d(base*2,base*4,4,2,1)
        self.mid1=CondResBlock(base*4,base*4,cond_dim)
        self.spatial_mid=nn.MultiheadAttention(base*4,8,batch_first=True)
        self.temporal_mid=TemporalAttention(base*4,temporal_heads)
        self.mid2=CondResBlock(base*4,base*4,cond_dim)
        self.up2=nn.ConvTranspose2d(base*4,base*2,4,2,1)
        self.dec2a=CondResBlock(base*4,base*2,cond_dim);self.dec2b=CondResBlock(base*2,base*2,cond_dim)
        self.up1=nn.ConvTranspose2d(base*2,base,4,2,1)
        self.dec1a=CondResBlock(base*2,base,cond_dim);self.dec1b=CondResBlock(base,base,cond_dim)
        self.out=nn.Sequential(nn.GroupNorm(32,base),nn.SiLU(),nn.Conv2d(base,channels,3,padding=1))
        self.dino_in1=nn.Conv2d(cond_dim,base,1)
        self.dino_in2=nn.Conv2d(cond_dim,base*2,1)
        self.dino_mid=nn.Conv2d(cond_dim,base*4,1)
        for layer in (self.dino_in1,self.dino_in2,self.dino_mid):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        betas=torch.linspace(1e-4,.02,diffusion_steps)
        self.register_buffer("alpha_bar",torch.cumprod(1-betas,0))

    @staticmethod
    def _flatten_video(x):
        return x.reshape(-1,*x.shape[2:])

    @staticmethod
    def _unflatten_video(x,b,t):
        return x.reshape(b,t,*x.shape[1:])

    def _resblock(self,block,x,cond):
        b,t=x.shape[:2]
        return self._unflatten_video(block(self._flatten_video(x),cond.reshape(b*t,-1)),b,t)

    def _resize_dino(self,dino,size):
        b,t=dino.shape[:2]
        resized=F.interpolate(self._flatten_video(dino),size,mode="bilinear",align_corners=False)
        return self._unflatten_video(resized,b,t)

    def forward(self,future_noisy,t,future_dino,history_latent,history_dino):
        if future_noisy.ndim!=5 or future_dino.ndim!=5:
            raise ValueError("Future latent and DINO conditions must be [B,K,C,H,W]")
        b,k,c,h,w=future_noisy.shape
        if history_latent is None:
            history_latent=future_noisy[:,:0];history_dino=future_dino[:,:0]
        history=history_latent.shape[1];total=history+k
        if history_dino is None or history_dino.shape[:2]!=(b,history):
            raise ValueError("History DINO must match history latent [B,H,...]")
        latents=torch.cat((history_latent,future_noisy),1)
        dino=torch.cat((history_dino,future_dino),1)
        frame_mask=torch.cat((torch.zeros(b,history,1,h,w,device=latents.device,dtype=latents.dtype),
                              torch.ones(b,k,1,h,w,device=latents.device,dtype=latents.dtype)),1)
        frame_t=torch.cat((torch.zeros(b,history,device=t.device,dtype=t.dtype),t[:,None].expand(-1,k)),1)
        global_dino=dino.mean((-2,-1))
        time=self.time_mlp(sinusoidal_time(frame_t.reshape(-1),global_dino.shape[-1])).reshape(b,total,-1)
        cond=self.cond_mlp(torch.cat((global_dino,time),-1))

        x=self._unflatten_video(self.inp(self._flatten_video(torch.cat((latents,frame_mask),2))),b,total)
        d1=self._resize_dino(dino,(h,w))
        x=self._resblock(self.down1a,x,cond)
        x=x+self._unflatten_video(self.dino_in1(self._flatten_video(d1)),b,total)
        x1=self.temporal1(self._resblock(self.down1b,x,cond))

        x=self._unflatten_video(self.downsample1(self._flatten_video(x1)),b,total)
        d2=self._resize_dino(dino,x.shape[-2:])
        x=self._resblock(self.down2a,x,cond)
        x=x+self._unflatten_video(self.dino_in2(self._flatten_video(d2)),b,total)
        x2=self.temporal2(self._resblock(self.down2b,x,cond))

        x=self._unflatten_video(self.downsample2(self._flatten_video(x2)),b,total)
        d3=self._resize_dino(dino,x.shape[-2:])
        x=self._resblock(self.mid1,x,cond)
        x=x+self._unflatten_video(self.dino_mid(self._flatten_video(d3)),b,total)
        flat=self._flatten_video(x);bt,cc,hh,ww=flat.shape
        tokens=flat.flatten(2).transpose(1,2)
        flat=flat+self.spatial_mid(tokens,tokens,tokens,need_weights=False)[0].transpose(1,2).reshape(bt,cc,hh,ww)
        x=self.temporal_mid(self._unflatten_video(flat,b,total))
        x=self._resblock(self.mid2,x,cond)

        x=self._unflatten_video(self.up2(self._flatten_video(x)),b,total)
        x=self._resblock(self.dec2a,torch.cat((x,x2),2),cond)
        x=self._resblock(self.dec2b,x,cond)
        x=self._unflatten_video(self.up1(self._flatten_video(x)),b,total)
        x=self._resblock(self.dec1a,torch.cat((x,x1),2),cond)
        x=self._resblock(self.dec1b,x,cond)
        prediction=self._unflatten_video(self.out(self._flatten_video(x)),b,total)
        return prediction[:,history:]

    def loss(self,clean_future,future_dino,history_latent,history_dino,*,rgb_dropped=None):
        if rgb_dropped is not None and rgb_dropped.any():
            return diffusion_without_rgb(self,clean_future,future_dino,history_latent,history_dino,rgb_dropped)
        t=torch.randint(0,self.steps,(len(clean_future),),device=clean_future.device)
        noise=torch.randn_like(clean_future)
        a=self.alpha_bar[t,None,None,None,None]
        noisy=a.sqrt()*clean_future+(1-a).sqrt()*noise
        prediction=self(noisy,t,future_dino,history_latent,history_dino)
        return F.mse_loss(prediction,noise)

    @torch.no_grad()
    def sample(self,shape,future_dino,history_latent,history_dino,sample_steps=50,*,rgb_dropped=None):
        if rgb_dropped is not None and rgb_dropped.any():
            return sample_without_rgb(self,shape,future_dino,history_latent,history_dino,sample_steps,rgb_dropped)
        if len(shape)!=5:
            raise ValueError("Video sample shape must be [B,K,C,H,W]")
        x=torch.randn(shape,device=future_dino.device)
        timeline=torch.linspace(self.steps-1,0,sample_steps,device=x.device).long().unique_consecutive()
        for index,t0 in enumerate(timeline):
            t=torch.full((shape[0],),int(t0),device=x.device,dtype=torch.long)
            eps=self(x,t,future_dino,history_latent,history_dino)
            a=self.alpha_bar[t0];x0=(x-(1-a).sqrt()*eps)/a.sqrt()
            if index==len(timeline)-1:x=x0
            else:
                next_alpha=self.alpha_bar[timeline[index+1]]
                x=next_alpha.sqrt()*x0+(1-next_alpha).sqrt()*eps
        return x
