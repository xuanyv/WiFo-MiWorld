"""Latent and checkpoint helpers from the latest Vista video-world trainer."""
from pathlib import Path
import torch

def _load_oracle_metadata(path,device,args):
    checkpoint=torch.load(Path(path).expanduser(),map_location="cpu",weights_only=True);saved=checkpoint["args"]
    args.vae_checkpoint=args.vae_checkpoint or saved["vae_checkpoint"]
    args.dino_path=args.dino_path or saved.get("dino_path")
    args.vae_base=int(saved["vae_base"]);args.latent_channels=int(saved["latent_channels"])
    args.diffusion_base=int(saved["diffusion_base"]);args.diffusion_steps=int(saved["diffusion_steps"])
    args.dino_input_size=tuple(args.dino_input_size or saved.get("dino_input_size",(112,224)))
    args.sample_steps=int(args.sample_steps or saved.get("sample_steps",50))
    args.d_model=int(saved.get("d_model",args.d_model));args.heads=int(saved.get("heads",args.heads))
    return checkpoint,checkpoint["latent_mean"].to(device),checkpoint["latent_std"].to(device)


def normalize_latent(latent,mean,std):
    shape=(1,)*(latent.ndim-3)+(len(mean),1,1)
    return (latent-mean.view(shape))/std.view(shape)


def denormalize_latent(latent,mean,std):
    shape=(1,)*(latent.ndim-3)+(len(mean),1,1)
    return latent*std.view(shape)+mean.view(shape)


@torch.no_grad()
def update_ema(ema,online,decay):
    for target,source in zip(ema.parameters(),online.parameters()):
        target.mul_(decay).add_(source,alpha=1-decay)
    for target,source in zip(ema.buffers(),online.buffers()):
        target.copy_(source)


def configure_diffusion_finetuning(diffusion,enabled=True):
    """Fine-tune the complete denoiser, or freeze it for an explicit ablation."""
    diffusion.requires_grad_(bool(enabled));diffusion.train(bool(enabled))
    return [parameter for parameter in diffusion.parameters() if parameter.requires_grad]
