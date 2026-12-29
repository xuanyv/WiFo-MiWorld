from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import SequenceDataset
from experiment_protocol import EXPECTED_CSI_SHAPES, resolve_pretrain_subsets, resolve_zero_shot_subsets
from pretrain_data import SubsetBatchSampler, sequence_groups, check_stats
from vae import AutoencoderKL


class EpochStepLogger:
    """Rolling step metrics plus a hard all-subset coverage check per epoch."""
    def __init__(self,stage,epoch,loader,subset_names,every=500):
        self.stage,self.epoch,self.loader=stage,int(epoch),loader
        self.names=list(subset_names);self.every=int(every);self.seen=set()
        self.samples=0;self.sums={}

    def update(self,batch,values,lr=None):
        ids=torch.unique(batch['subset_id']).tolist()
        if len(ids)!=1:raise ValueError(f'{self.stage}: one batch mixes subset IDs {ids}')
        subset_id=int(ids[0]);self.seen.add(subset_id);count=len(batch['subset_id']);self.samples+=count
        for key,value in values.items():self.sums[key]=self.sums.get(key,0.)+float(value)*count
        step=getattr(self,'step',0)+1;self.step=step
        if self.every and step%self.every==0:
            metrics=' '.join(f'{key}={value/self.samples:.6f}' for key,value in self.sums.items())
            suffix=f' lr={lr:.3g}' if lr is not None else ''
            print(f'[{self.stage} epoch={self.epoch:03d} step={step}/{len(self.loader)}] '
                  f'subset={self.names[subset_id]} covered={len(self.seen)}/{len(self.names)} '
                  f'{metrics}{suffix}',flush=True)
            self.samples=0;self.sums={}

    def finish(self,require_all=True):
        missing=[name for index,name in enumerate(self.names) if index not in self.seen]
        if missing and require_all:raise RuntimeError(f'{self.stage} epoch {self.epoch} missed subsets: {missing}')
        covered=[name for index,name in enumerate(self.names) if index in self.seen]
        print(f'[{self.stage} epoch={self.epoch:03d} coverage] {len(covered)}/{len(self.names)} subsets: '
              f'{", ".join(covered)}',flush=True)
        return covered


def setup(args):
    if args.eval_every<=0:raise ValueError("--eval-every must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    dev=torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(vars(args),indent=2),encoding="utf-8")
    return dev,out


def log_jsonl(path, record):
    with Path(path).open("a",encoding="utf-8") as handle:
        handle.write(json.dumps(record,ensure_ascii=False)+"\n")


def load_data(args):
    subsets=resolve_pretrain_subsets(args.data_dir,args.subsets)
    args.subsets=subsets
    sets={s:SequenceDataset(args.data_dir,s,subsets) for s in ("train","val")}
    check_stats(sets['train'].stats,sets['val'].stats)
    check_sequence_splits(sets['train'],sets['val'],getattr(args,'allow_overlapping_splits',False))
    loaders={s:DataLoader(ds,batch_sampler=SubsetBatchSampler(sequence_groups(ds),args.batch_size,
                shuffle=s=='train',balanced=s=='train' and getattr(args,'subset_sampling','balanced')=='balanced',
                seed=args.seed),num_workers=args.num_workers,pin_memory=torch.cuda.is_available()) for s,ds in sets.items()}
    return sets,loaders


def load_zero_shot_data(args, split="test"):
    subsets=(args.subsets if getattr(args,'few_shot_checkpoint',None) else
             resolve_zero_shot_subsets(args.data_dir,getattr(args,"zero_shot_subsets",None),args.subsets))
    if not subsets:
        return None,None
    dataset=SequenceDataset(args.data_dir,split,subsets)
    loader=DataLoader(dataset,batch_sampler=SubsetBatchSampler(
        sequence_groups(dataset),args.batch_size,shuffle=False,balanced=False,seed=args.seed),
        num_workers=args.num_workers,pin_memory=torch.cuda.is_available())
    return dataset,loader


def validate_csi_shapes(dataset, patch):
    """Fail before training when a heterogeneous CSI grid cannot be patchified."""
    ph,pw=map(int,patch);shapes={}
    for name,payload in dataset.iter_subset_payloads():
        shape=tuple(map(int,payload["csi"].shape[-3:]))
        if len(shape)!=3 or shape[0]!=2:
            raise ValueError(f"{name}: CSI must be [2,N,K], got {shape}")
        if shape[-2]%ph or shape[-1]%pw:
            raise ValueError(f"{name}: CSI shape {shape} is not divisible by patch {(ph,pw)}")
        if (shape[-2]//ph)*(shape[-1]//pw)<2:
            raise ValueError(f"{name}: CSI shape {shape} provides fewer than two patches")
        shapes[name]=shape
    return shapes


def validate_sequence_lengths(dataset, history, pred_steps):
    layouts={};reference_history=None
    for name,payload in dataset.iter_subset_payloads():
        saved_history=int(payload.get('meta',{}).get('history',payload['rgb'].shape[1]-1))
        saved_future=int(payload['rgb'].shape[1]-saved_history)
        if reference_history is None:reference_history=saved_history
        if saved_history!=reference_history:
            raise ValueError(f"{name}: stored history {saved_history} differs from {reference_history}")
        if history>saved_history or pred_steps>saved_future:
            raise ValueError(f"{name}: requested H={history}, K={pred_steps}, available H={saved_history}, K={saved_future}")
        layouts[name]={'history':saved_history,'pred_steps':saved_future}
    return layouts


def check_sequence_splits(train,val,allow_overlap=False):
    if train.subset_names!=val.subset_names:
        raise ValueError('Train and val subset lists differ')
    overlaps={}
    for (name,train_payload),(_,val_payload) in zip(train.iter_subset_payloads(),val.iter_subset_payloads()):
        if 'time_ids' not in train_payload or 'time_ids' not in val_payload:continue
        shared=set(map(int,train_payload['time_ids'].reshape(-1).tolist())) & set(
            map(int,val_payload['time_ids'].reshape(-1).tolist()))
        if shared:overlaps[name]=len(shared)
    if overlaps and not allow_overlap:
        raise ValueError(f'Train/val share source frames {overlaps}; rebuild with chronological splits or pass '
                         '--allow-overlapping-splits to acknowledge leakage')
    if overlaps:
        print(f'[WARNING] train/val source-frame overlap explicitly allowed: {overlaps}',flush=True)


def load_checkpoint(path, **modules):
    path=Path(path).expanduser()
    if not path.is_file():raise FileNotFoundError(f"Checkpoint not found: {path}")
    data=torch.load(path,map_location="cpu",weights_only=True)
    for name,module in modules.items():
        if name in data:
            missing,unexpected=module.load_state_dict(data[name],strict=False)
            allowed=[]
            if getattr(getattr(module,"backbone",None),"freeze",False):allowed.append("backbone.model.")
            if getattr(getattr(module,"dino",None),"freeze",False):allowed.append("dino.model.")
            missing=[key for key in missing if not any(key.startswith(prefix) for prefix in allowed)]
            if missing or unexpected:raise RuntimeError(f"Checkpoint mismatch for {name}: missing={missing}, unexpected={unexpected}")
    return data


def checkpoint_state(module):
    """Omit external frozen bases while retaining trainable ViVim LoRA weights."""
    excluded=[]
    if getattr(getattr(module,"backbone",None),"freeze",False):excluded.append("backbone.model.")
    if getattr(getattr(module,"dino",None),"freeze",False):excluded.append("dino.model.")
    trainable={name for name,parameter in module.named_parameters() if parameter.requires_grad}
    retained=set(getattr(module,'_checkpoint_preserve_keys',()))
    return {key:value for key,value in module.state_dict().items()
            if key in trainable or key in retained or '.lora_' in key
            or not any(key.startswith(prefix) for prefix in excluded)}


def check_world_state_load(world,missing,unexpected):
    """Allow reloaded frozen bases, never silently drop a trainable adapter."""
    trainable={name for name,parameter in world.named_parameters() if parameter.requires_grad}
    allowed=[]
    if getattr(getattr(world,"backbone",None),"freeze",False):allowed.append("backbone.model.")
    if getattr(getattr(world,"dino",None),"freeze",False):allowed.append("dino.model.")
    missing=[key for key in missing if key in trainable or not any(key.startswith(prefix) for prefix in allowed)]
    if missing or unexpected:raise RuntimeError(f"World checkpoint mismatch: missing={missing}, unexpected={unexpected}")


def normalize(batch,stats,dev,gps_origin_normalization=True,csi_zscore=True):
    result={k:v.to(dev) if torch.is_tensor(v) else v for k,v in batch.items()}
    cm,cs=stats["csi_mean"].to(dev),stats["csi_std"].to(dev)
    gs=stats["gps_scale"].to(dev)
    for key in ("csi_history","csi_target","fine_csi_context","fine_csi_future"):
        result[key]=((result[key].float()-cm)/cs if csi_zscore else result[key].float())
    if gps_origin_normalization:
        origin=result["gps_history"][:,:1].float()
        result["gps_history"]=(result["gps_history"].float()-origin)/gs
        result["gps_target"]=(result["gps_target"].float()-origin)/gs
    else:
        gm=stats["gps_mean"].to(dev)
        for key in ("gps_history","gps_target"): result[key]=(result[key].float()-gm)/gs
    return result


def corrupt_gps(gps,stats,noise_m,dropout,zero=False,preserve_first_anchor=False):
    if zero:return torch.zeros_like(gps)
    noise=torch.randn_like(gps)*noise_m/stats["gps_scale"].to(gps.device)
    if preserve_first_anchor:noise[:,0]=0
    x=gps+noise
    if dropout>0:
        mask=torch.rand(x.shape[:-1],device=x.device)<dropout
        if preserve_first_anchor:mask[:,0]=False
        x=x.masked_fill(mask[...,None],0)
    return x


@torch.no_grad()
def encode_images(vae,images):
    shape=images.shape
    z=vae.encode(images.reshape(-1,*shape[-3:])*2-1,sample=False)[0]
    return z.reshape(*shape[:-3],*z.shape[-3:])


def plot_gps(args,out):
    if not hasattr(np,"Inf"):np.Inf=np.inf
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds=SequenceDataset(args.data_dir,"train",args.subsets);folder=out/"gps_diagnostics";folder.mkdir(exist_ok=True)
    for j,(name,payload) in enumerate(ds.iter_subset_payloads()):
        ids=payload["time_ids"].reshape(-1).numpy();points=payload["gps"].reshape(-1,2).numpy();unique={}
        for t,p in zip(ids,points):unique.setdefault(int(t),p)
        clean=np.stack([unique[t] for t in sorted(unique)]);rng=np.random.default_rng(args.seed+j)
        variants=(clean+rng.normal(0,args.train_gps_noise_m,clean.shape),clean+rng.normal(0,args.test_gps_noise_m,clean.shape))
        dropped=rng.random(len(clean))<args.gps_dropout;drop=variants[1].copy();drop[dropped]=ds.stats["gps_mean"].numpy()
        fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
        for ax,observed,title in zip(axes,(*variants,drop),("train noise","test noise","test noise + dropout")):
            ax.plot(clean[:,0],clean[:,1],"k-",lw=1,label="clean");ax.scatter(observed[:,0],observed[:,1],s=9,alpha=.6,label="input");ax.set_title(title);ax.axis("equal");ax.grid(alpha=.2);ax.legend()
        fig.savefig(folder/f"{name}.png",dpi=150);plt.close(fig)
