# type: ignore
"""
U-Net model for SAR water mask segmentation.
Architecture extracted from DL_water_mask.ipynb.
Input : (B, in_channels, H, W) - normalized SAR bands
Output: (B, 1, H, W) - water probability [0, 1]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# ─── Building Blocks ────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv → BN → ReLU × 2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool → ConvBlock"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """ConvTranspose → concat skip → ConvBlock"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = ConvBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        dh = skip.shape[2] - x.shape[2]
        dw = skip.shape[3] - x.shape[3]
        x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return self.conv(torch.cat([skip, x], dim=1))


# ─── U-Net ───────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """
    4-level U-Net with skip connections.
    Accepts variable in_channels to support both 3-band (VV/VH/ratio)
    and single-band (amplitude-only) inputs.
    """
    def __init__(self, in_channels=3, base_filters=32):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(in_channels, f)
        self.enc2 = Down(f,     f * 2)
        self.enc3 = Down(f * 2, f * 4)
        self.enc4 = Down(f * 4, f * 8)
        self.neck = Down(f * 8, f * 16)
        self.dec4 = Up(f * 16, f * 8, f * 8)
        self.dec3 = Up(f * 8,  f * 4, f * 4)
        self.dec2 = Up(f * 4,  f * 2, f * 2)
        self.dec1 = Up(f * 2,  f,     f)
        self.head = nn.Conv2d(f, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        n  = self.neck(e4)
        d  = self.dec4(n,  e4)
        d  = self.dec3(d,  e3)
        d  = self.dec2(d,  e2)
        d  = self.dec1(d,  e1)
        return torch.sigmoid(self.head(d))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Loss ────────────────────────────────────────────────────────────────────

class BCEDiceLoss(nn.Module):
    """Combined BCE + Dice loss for imbalanced binary segmentation."""
    def __init__(self, bce_weight=0.5, pos_weight=5.0):
        super().__init__()
        self.bce_w = bce_weight
        self.pw    = pos_weight

    def _dice_loss(self, pred, target, smooth=1.0):
        pred   = pred.view(-1)
        target = target.view(-1)
        inter  = (pred * target).sum()
        return 1 - (2 * inter + smooth) / (pred.sum() + target.sum() + smooth)

    def forward(self, pred, target):
        bce = F.binary_cross_entropy(
            pred, target,
            weight=target * (self.pw - 1) + 1
        )
        return self.bce_w * bce + (1 - self.bce_w) * self._dice_loss(pred, target)


# ─── Metrics ─────────────────────────────────────────────────────────────────

def compute_metrics(pred_prob, target, threshold=0.5):
    pred = (pred_prob > threshold).float()
    tp = (pred * target).sum().item()
    fp = (pred * (1 - target)).sum().item()
    fn = ((1 - pred) * target).sum().item()
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    iou       = tp / (tp + fp + fn + 1e-8)
    return {'iou': iou, 'f1': f1, 'precision': precision, 'recall': recall}


# ─── Dataset ─────────────────────────────────────────────────────────────────

class SARDataset(Dataset):
    """PyTorch dataset for SAR image + water mask pairs."""
    def __init__(self, X, Y, augment=False):
        # X: (N, H, W, C) → (N, C, H, W)
        self.X       = torch.from_numpy(X).permute(0, 3, 1, 2).float()
        self.Y       = torch.from_numpy(Y.astype(np.float32)).permute(0, 3, 1, 2)
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x, y = self.X[idx].clone(), self.Y[idx].clone()
        if self.augment:
            if torch.rand(1) > 0.5:
                x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
            if torch.rand(1) > 0.5:
                x, y = torch.flip(x, [-2]), torch.flip(y, [-2])
            k = torch.randint(0, 4, (1,)).item()
            if k:
                x = torch.rot90(x, k, [-2, -1])
                y = torch.rot90(y, k, [-2, -1])
        return x, y


# ─── Normalization ───────────────────────────────────────────────────────────

# Default dB clip ranges per channel (VV, VH, ratio)
_VV_CLIP = (-30, -2)
_VH_CLIP = (-35, -8)
_R_CLIP  = (-5,  20)


def normalize_sar(arr, mode='minmax'):
    """
    Normalize SAR array (H, W, C) independently per band.
    mode: 'minmax' (robust percentile 2-98), 'zscore', or 'db_clip'
    """
    db_ranges = {0: _VV_CLIP, 1: _VH_CLIP, 2: _R_CLIP}
    out = arr.copy()
    for b in range(arr.shape[-1]):
        band  = out[:, :, b]
        valid = band[~np.isnan(band)]
        if len(valid) == 0:
            continue
        if mode == 'zscore':
            mu  = valid.mean()
            sig = valid.std()
            out[:, :, b] = (band - mu) / (sig + 1e-8)
        elif mode == 'db_clip':
            lo, hi = db_ranges.get(b, (_VV_CLIP))
            out[:, :, b] = (np.clip(band, lo, hi) - lo) / (hi - lo + 1e-8)
        else:  # minmax robust
            lo = np.nanpercentile(band, 2)
            hi = np.nanpercentile(band, 98)
            out[:, :, b] = np.clip((band - lo) / (hi - lo + 1e-8), 0, 1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)
