"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Compose and normalize benchmark cameras for demonstrations and live observations.
"""


import numpy as np
import torch
from torch.nn import functional as F


def preprocess(cameras, benchmark):
    """BCHW uint8 RGB cameras -> BCHW normalized BF16 images at 224 x 224."""
    two_cam = benchmark in ("LIBERO", "SWEEP-Bench")
    expected = 2 if two_cam else 3
    if len(cameras) != expected or any(x.ndim != 4 or x.shape[1] != 3 or x.dtype != torch.uint8 for x in cameras):
        raise ValueError(f"{benchmark} requires {expected} BCHW uint8 RGB cameras.")
    if len({x.shape[0] for x in cameras}) != 1:
        raise ValueError("Camera batch sizes differ.")
    sizes = [(224, 224)] * 2 if two_cam else [(256, 320), (128, 160), (128, 160)]
    images = [F.interpolate(x.float().div(255), size=size, mode="bilinear",
                            align_corners=False, antialias=True) for x, size in zip(cameras, sizes)]
    if two_cam:
        image = torch.cat(images, -1)
    else:
        image = torch.cat((images[0], torch.cat(images[1:], -1)), -2)
    image = (image.clamp(0, 1) - 0.5) / 0.5
    return F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False,
                         antialias=True).to(torch.bfloat16).contiguous()


def observation_images(cameras, benchmark):
    tensors = [torch.from_numpy(np.array(x, dtype=np.uint8, copy=True)).permute(2, 0, 1).unsqueeze(0) for x in cameras]
    return preprocess(tensors, benchmark)


def preprocess_views(cameras, size=(224, 224)):
    """Sequence of BCHW uint8 RGB views -> BVCHW normalized BF16 views at full resolution."""
    if not cameras or any(x.ndim != 4 or x.shape[1] != 3 or x.dtype != torch.uint8 for x in cameras):
        raise ValueError("preprocess_views requires one or more BCHW uint8 RGB camera tensors.")
    if len({x.shape[0] for x in cameras}) != 1:
        raise ValueError("Camera batch sizes differ.")
    resized = []
    for x in cameras:
        img = x.float().div(255.0)
        if img.shape[-2:] != tuple(size):
            img = F.interpolate(img, size=size, mode="bilinear", align_corners=False, antialias=True)
        img = (img.clamp(0.0, 1.0) - 0.5) / 0.5
        resized.append(img.to(torch.bfloat16))
    return torch.stack(resized, dim=1).contiguous()


def observation_views(cameras, size=(224, 224)):
    """Sequence of HWC uint8 NumPy RGB arrays -> (1, V, 3, H, W) normalized BF16 tensor."""
    tensors = [torch.from_numpy(np.array(x, dtype=np.uint8, copy=True)).permute(2, 0, 1).unsqueeze(0) for x in cameras]
    return preprocess_views(tensors, size=size)


def preprocess_views_batch_gpu(views_u8, size=(224, 224)):
    """Fast GPU batched uint8 (B, V, 3, H, W) -> normalized BF16 (B, V, 3, size[0], size[1])."""
    bsz, num_views, channels, height, width = views_u8.shape
    flat = views_u8.reshape(bsz * num_views, channels, height, width).to(torch.float32)
    if (height, width) != tuple(size):
        flat = F.interpolate(flat, size=size, mode="bilinear", align_corners=False, antialias=True)
        flat.clamp_(0.0, 255.0)
    flat.mul_(2.0 / 255.0).sub_(1.0)
    return flat.to(torch.bfloat16).reshape(bsz, num_views, channels, size[0], size[1]).contiguous()


def augment_views_gpu(views, max_shift=6, brightness=0.15, contrast=0.15, saturation=0.15):
    """Fast GPU augmentation on normalized [-1, 1] (B, V, 3, H, W) views.

    Applies identical shift & photometric jitter to ext_t (view 0) and ext_{t-dt} (view 2)
    so temporal motion residuals stay pixel-aligned, and independent jitter to wrist (view 1).
    No hue jitter is used so color-grounded prompts (red/blue/green/yellow) remain exact.
    """
    bsz, num_views, channels, height, width = views.shape
    device = views.device
    x = views.float()

    def _shift_view(v, dy, dx):
        if max_shift <= 0:
            return v
        padded = F.pad(v, (max_shift,) * 4, mode="replicate")
        rows = torch.arange(height, device=device)[None] + dy
        cols = torch.arange(width, device=device)[None] + dx
        sel = padded.gather(2, rows[:, None, :, None].expand(bsz, channels, height, width + 2 * max_shift))
        return sel.gather(3, cols[:, None, None].expand(bsz, channels, height, width))

    def _jitter_view(v, bright, contr, sat):
        # Convert [-1, 1] -> [0, 1]
        img = (v + 1.0) * 0.5
        img = img * bright
        mean = img.mean(dim=(-2, -1), keepdim=True)
        img = (img - mean) * contr + mean
        gray = (0.2989 * img[:, 0:1] + 0.5870 * img[:, 1:2] + 0.1140 * img[:, 2:3])
        img = (img - gray) * sat + gray
        return img.clamp_(0.0, 1.0).mul_(2.0).sub_(1.0)

    def _rand_factors():
        b = 1.0 + (torch.rand(bsz, 1, 1, 1, device=device) * 2.0 - 1.0) * brightness
        c = 1.0 + (torch.rand(bsz, 1, 1, 1, device=device) * 2.0 - 1.0) * contrast
        s = 1.0 + (torch.rand(bsz, 1, 1, 1, device=device) * 2.0 - 1.0) * saturation
        return b, c, s

    out = []
    # Coherent spatial & photometric params shared by exterior t (view 0) and exterior t-dt (view 2).
    ext_dy = torch.randint(2 * max_shift + 1, (bsz, 1), device=device) if max_shift > 0 else None
    ext_dx = torch.randint(2 * max_shift + 1, (bsz, 1), device=device) if max_shift > 0 else None
    ext_b, ext_c, ext_s = _rand_factors()

    wri_dy = torch.randint(2 * max_shift + 1, (bsz, 1), device=device) if max_shift > 0 else None
    wri_dx = torch.randint(2 * max_shift + 1, (bsz, 1), device=device) if max_shift > 0 else None
    wri_b, wri_c, wri_s = _rand_factors()

    for idx in range(num_views):
        if idx == 1:
            v = _shift_view(x[:, idx], wri_dy, wri_dx)
            v = _jitter_view(v, wri_b, wri_c, wri_s)
        else:
            v = _shift_view(x[:, idx], ext_dy, ext_dx)
            v = _jitter_view(v, ext_b, ext_c, ext_s)
        out.append(v)
    return torch.stack(out, dim=1).to(views.dtype).contiguous()


def shift_cameras(images, pixels=4):
    """Independent random shifts of the two LIBERO views after composition."""
    if pixels == 0:
        return images
    views = images.chunk(2, -1)
    result = []
    for view in views:
        batch, channels, height, width = view.shape
        padded = F.pad(view, (pixels,) * 4, mode="replicate")
        offsets = torch.randint(2 * pixels + 1, (batch, 2), device=view.device)
        rows = torch.arange(height, device=view.device)[None] + offsets[:, :1]
        cols = torch.arange(width, device=view.device)[None] + offsets[:, 1:]
        selected = padded.gather(2, rows[:, None, :, None].expand(batch, channels, height, width + 2 * pixels))
        result.append(selected.gather(3, cols[:, None, None].expand(batch, channels, height, width)))
    return torch.cat(result, -1)
