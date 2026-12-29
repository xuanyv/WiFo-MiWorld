"""SS-DMoE ported from Vista-0812 model.py; see PROVENANCE.md."""
import math
import torch
from torch import nn
import torch.nn.functional as F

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
        if csi_tokens is None:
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

    def forward_joint_token_sequences(self,rgb,csi):
        rgb_tokens,grid=self._rgb_tokens(rgb);csi_tokens=self._csi_tokens(csi)
        hidden=self._encode(rgb_tokens,csi_tokens);return hidden[:,:rgb_tokens.shape[1]],hidden[:,rgb_tokens.shape[1]:],grid



