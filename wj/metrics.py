from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.T) * 0.5)
    return (vectors * np.sqrt(np.clip(values, 0, None))[None]) @ vectors.T


def frechet_distance(real: np.ndarray, fake: np.ndarray) -> float:
    mu1, mu2 = real.mean(0), fake.mean(0)
    c1, c2 = np.cov(real, rowvar=False), np.cov(fake, rowvar=False)
    c1_root = _sqrtm_psd(c1)
    middle = _sqrtm_psd(c1_root @ c2 @ c1_root)
    return float((mu1 - mu2) @ (mu1 - mu2) + np.trace(c1 + c2 - 2 * middle))


def per_subset_fid(
    real: torch.Tensor,
    fake: torch.Tensor,
    subset_ids: torch.Tensor,
    subset_names: list[str],
) -> dict[str, float]:
    """Compute FID independently for each dataset subset from cached features."""
    real, fake, subset_ids = real.cpu(), fake.cpu(), subset_ids.cpu().long()
    if len(real) != len(fake) or len(real) != len(subset_ids):
        raise ValueError(
            f"Feature/subset lengths differ: real={len(real)}, fake={len(fake)}, ids={len(subset_ids)}"
        )
    result = {}
    for subset_id, name in enumerate(subset_names):
        mask = subset_ids == subset_id
        result[str(name)] = (
            frechet_distance(real[mask].numpy(), fake[mask].numpy())
            if int(mask.sum()) > 1
            else float("nan")
        )
    return result


class FIDFeatures(nn.Module):
    def __init__(self, backend: str = "inception"):
        super().__init__()
        self.backend = backend
        if backend == "inception":
            try:
                from torchvision.models import Inception_V3_Weights, inception_v3
            except ImportError as exc:
                raise ImportError(
                    "Official FID mode requires torchvision. Install requirements.txt or use "
                    "--fid-backend simple only for smoke testing."
                ) from exc
            self.net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
            self.net.fc = nn.Identity()
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        elif backend == "simple":
            # Deterministic low-dimensional diagnostic, explicitly not official FID.
            generator = torch.Generator().manual_seed(1234)
            self.register_buffer("projection", torch.randn(3 * 16 * 16, 128, generator=generator) / 16)
            self.net = None
        else:
            raise ValueError("fid backend must be inception or simple")

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.backend == "inception":
            x = F.interpolate(images, (299, 299), mode="bilinear", align_corners=False)
            return self.net((x - self.mean) / self.std).float()
        x = F.adaptive_avg_pool2d(images, (16, 16)).flatten(1)
        return x @ self.projection


class LPIPSMetric(nn.Module):
    """Per-image LPIPS distance for paired RGB predictions in [0,1]."""
    def __init__(self,net="alex"):
        super().__init__()
        try:
            import lpips
        except ImportError as exc:
            raise ImportError("LPIPS evaluation requires `pip install lpips`") from exc
        self.net=lpips.LPIPS(net=net)
        self.net.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self,prediction,target):
        prediction=prediction.float().clamp(0,1)*2-1
        target=target.float().clamp(0,1)*2-1
        return self.net(prediction,target,normalize=False).flatten()


@torch.no_grad()
def paired_psnr(prediction:torch.Tensor,target:torch.Tensor)->torch.Tensor:
    """PSNR in dB for each paired image, assuming pixels are in [0,1]."""
    mse=(prediction.float().clamp(0,1)-target.float().clamp(0,1)).square().flatten(1).mean(1)
    return -10*torch.log10(mse.clamp_min(1e-10))


def _ssim_window(size,sigma,channels,device,dtype):
    coordinates=torch.arange(size,device=device,dtype=dtype)-(size-1)/2
    kernel=torch.exp(-(coordinates.square())/(2*sigma*sigma));kernel=kernel/kernel.sum()
    window=(kernel[:,None]*kernel[None,:]).expand(channels,1,size,size).contiguous()
    return window


@torch.no_grad()
def paired_ssim(prediction:torch.Tensor,target:torch.Tensor,window_size=11,sigma=1.5)->torch.Tensor:
    """Standard Gaussian-window SSIM for each paired RGB image in [0,1]."""
    x=prediction.float().clamp(0,1);y=target.float().clamp(0,1);channels=x.shape[1]
    size=min(int(window_size),x.shape[-2],x.shape[-1]);size=size if size%2 else size-1
    window=_ssim_window(size,float(sigma),channels,x.device,x.dtype);padding=0
    mu_x=F.conv2d(x,window,padding=padding,groups=channels);mu_y=F.conv2d(y,window,padding=padding,groups=channels)
    mu_x2=mu_x.square();mu_y2=mu_y.square();mu_xy=mu_x*mu_y
    sigma_x=F.conv2d(x*x,window,padding=padding,groups=channels)-mu_x2
    sigma_y=F.conv2d(y*y,window,padding=padding,groups=channels)-mu_y2
    sigma_xy=F.conv2d(x*y,window,padding=padding,groups=channels)-mu_xy
    c1,c2=.01**2,.03**2
    score=((2*mu_xy+c1)*(2*sigma_xy+c2))/((mu_x2+mu_y2+c1)*(sigma_x+sigma_y+c2)).clamp_min(1e-12)
    return score.flatten(1).mean(1)
