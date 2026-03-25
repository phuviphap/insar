# type: ignore
"""
WaterMaskProcessor - Integrates DL water mask into the VINSAR pipeline.

Flow (from diagram):
  1. Load SAR image stack from stamps export (rslc/) or a custom data_folder
  2. [Optional] Train UNet model if water_mask.train = true in in.json
  3. Predict per-image water mask → save to <result>/data_water_mask/
  4. Build final mask: any date is water → water = 1
  5. After STAMPS, apply final mask to output CSV(s):
       remove PS points whose (LON, LAT) falls on water → *_water_masked.csv

Config keys under in.json["water_mask"]:
    enabled         : bool   - master switch
    train           : bool   - retrain model before predicting
    model_path      : str    - path to saved .pt checkpoint
    threshold       : float  - binary threshold (default 0.5)
    data_folder     : str    - optional: folder with 3-band SAR GeoTIFF images
                               (VV dB, VH dB, VV/VH ratio) for prediction.
                               If empty, amplitude is extracted from rslc files.
    train_sar_dir   : str    - folder with labeled SAR GeoTIFFs for training
    train_mask_dir  : str    - folder with binary water mask GeoTIFFs for training
    patch_size      : int    - patch size for inference tiling (default 256)
    base_filters    : int    - UNet width multiplier (default 32)
"""

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from scipy.spatial import cKDTree

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from modules.water_mask.model import (
    BCEDiceLoss,
    SARDataset,
    UNet,
    compute_metrics,
    normalize_sar,
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _read_rslc(rslc_path, par_path):
    """Read a Gamma RSLC binary file → 2-D float32 amplitude array."""
    width = length = None
    with open(par_path, 'r') as f:
        for line in f:
            if line.startswith('range_samples'):
                width = int(line.split()[1])
            elif line.startswith('azimuth_lines'):
                length = int(line.split()[1])
    if width is None or length is None:
        raise ValueError(f"Cannot read dimensions from {par_path}")

    dtype = np.dtype([('r', np.float32), ('i', np.float32)])
    try:
        raw = np.frombuffer(open(rslc_path, 'rb').read(), dtype=dtype)
    except Exception:
        # Try short-complex fallback
        dtype = np.dtype([('r', np.int16), ('i', np.int16)])
        raw = np.frombuffer(open(rslc_path, 'rb').read(), dtype=dtype)

    camp = raw['r'].astype(np.float32) + 1j * raw['i'].astype(np.float32)
    amp  = np.abs(camp).reshape(length, width)
    return amp


def _amp_to_3ch(amp):
    """
    Create a pseudo-3-channel image from single-pol amplitude.
    Ch0: VV dB  (main signal)
    Ch1: VV dB smoothed (simulate VH – correlated but distinct)
    Ch2: VV/VH ratio dB (here: local contrast proxy)
    Returns (H, W, 3) float32, un-normalized.
    """
    eps   = 1e-8
    vv_db = 20.0 * np.log10(amp + eps)

    # Smooth approximation for Ch1
    from scipy.ndimage import uniform_filter
    vh_proxy = uniform_filter(vv_db, size=5) - 3.0  # rough VH approximation

    ratio = vv_db - vh_proxy  # ratio in dB

    return np.stack([vv_db, vh_proxy, ratio], axis=-1).astype(np.float32)


def _read_geotiff_sar(path):
    """Read a 3-band SAR GeoTIFF (VV dB, VH dB, ratio dB) → (H, W, 3) float32."""
    with rasterio.open(path) as src:
        arr    = src.read().astype(np.float32)   # (3, H, W)
        nodata = src.nodata
    arr = np.transpose(arr, (1, 2, 0))            # (H, W, 3)
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[arr == 0.0] = np.nan
    return arr


def _tile_predict(model, img_3ch, patch_size, stride, device):
    """
    Tile-based inference on a large image (H, W, 3).
    Returns probability map (H, W) in [0, 1].
    """
    H, W, C = img_3ch.shape
    prob_sum   = np.zeros((H, W), dtype=np.float32)
    count_map  = np.zeros((H, W), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for y in range(0, H, stride):
            for x in range(0, W, stride):
                y2 = min(y + patch_size, H)
                x2 = min(x + patch_size, W)
                patch = img_3ch[y:y2, x:x2, :]

                # Pad to patch_size if needed
                ph, pw = patch.shape[:2]
                pad_h  = patch_size - ph
                pad_w  = patch_size - pw
                if pad_h > 0 or pad_w > 0:
                    patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)))

                t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
                out = model(t)[0, 0].cpu().numpy()  # (patch_size, patch_size)

                prob_sum[y:y2, x:x2] += out[:ph, :pw]
                count_map[y:y2, x:x2] += 1.0

    count_map = np.maximum(count_map, 1.0)
    return prob_sum / count_map


def _geo_from_lonlat(lon_grid, lat_grid):
    """
    Derive a regular-grid affine transform and CRS from lon/lat grids.
    Returns (transform, crs, lon_flat, lat_flat).
    """
    valid = (lon_grid != 0) & (lat_grid != 0)
    if valid.sum() == 0:
        raise ValueError("lon/lat grids are all zero – cannot georeference")

    lon_v = lon_grid[valid]
    lat_v = lat_grid[valid]
    lon_min, lon_max = float(lon_v.min()), float(lon_v.max())
    lat_min, lat_max = float(lat_v.min()), float(lat_v.max())

    H, W = lon_grid.shape
    res_lon = (lon_max - lon_min) / max(W - 1, 1)
    res_lat = (lat_max - lat_min) / max(H - 1, 1)
    res     = max(res_lon, res_lat)

    transform = Affine.translation(lon_min, lat_max) * Affine.scale(res, -res)
    crs       = CRS.from_epsg(4326)
    return transform, crs


# ─── Trainer (thin wrapper around notebook Trainer logic) ────────────────────

class _Trainer:
    def __init__(self, splits, cfg, save_path):
        self.cfg     = cfg
        self.device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.save_path = Path(save_path)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

        kw = dict(batch_size=cfg['batch_size'], num_workers=cfg.get('num_workers', 0),
                  pin_memory=(self.device.type == 'cuda'))
        self.train_loader = DataLoader(
            SARDataset(splits['X_train'], splits['Y_train'], augment=True),
            shuffle=True, **kw)
        self.val_loader = DataLoader(
            SARDataset(splits['X_val'], splits['Y_val'], augment=False),
            shuffle=False, **kw)

        in_ch = splits['X_train'].shape[-1]
        self.model     = UNet(in_ch, cfg.get('base_filters', 32)).to(self.device)
        self.criterion = BCEDiceLoss(cfg.get('bce_weight', 0.5), cfg.get('pos_weight', 5.0))
        self.optimizer = AdamW(self.model.parameters(),
                               lr=cfg.get('lr', 3e-4),
                               weight_decay=cfg.get('weight_decay', 1e-4))
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=cfg.get('epochs', 50),
            eta_min=cfg.get('lr', 3e-4) * 0.01)
        self.best_iou = 0.0

        n_params = self.model.count_params()
        print(f"   UNet params: {n_params:,}  device: {self.device}")

    def _train_epoch(self):
        self.model.train()
        total = 0.0
        for X, Y in self.train_loader:
            X, Y = X.to(self.device), Y.to(self.device)
            self.optimizer.zero_grad()
            pred = self.model(X)
            loss = self.criterion(pred, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total += loss.item() * len(X)
        return total / len(self.train_loader.dataset)

    @torch.no_grad()
    def _val_epoch(self, threshold):
        self.model.eval()
        total, n = 0.0, 0
        metrics  = {'iou': 0, 'f1': 0}
        for X, Y in self.val_loader:
            X, Y = X.to(self.device), Y.to(self.device)
            pred = self.model(X)
            total += self.criterion(pred, Y).item() * len(X)
            m = compute_metrics(pred, Y, threshold)
            metrics['iou'] += m['iou'] * len(X)
            metrics['f1']  += m['f1']  * len(X)
            n += len(X)
        return total / n, {k: v / n for k, v in metrics.items()}

    def train(self):
        epochs    = self.cfg.get('epochs', 50)
        threshold = self.cfg.get('threshold', 0.5)
        print(f"\n   {'Ep':>4}  {'TrainLoss':>10}  {'ValLoss':>8}  {'IoU':>7}  {'F1':>7}")
        for ep in range(1, epochs + 1):
            tr  = self._train_epoch()
            vl, m = self._val_epoch(threshold)
            self.scheduler.step()
            flag = ''
            if m['iou'] > self.best_iou:
                self.best_iou = m['iou']
                torch.save({'model_state': self.model.state_dict(), 'cfg': self.cfg},
                           self.save_path)
                flag = ' ★'
            if ep % 5 == 0 or ep == 1:
                print(f"   {ep:4d}  {tr:10.4f}  {vl:8.4f}  {m['iou']:7.4f}  {m['f1']:7.4f}{flag}")
        print(f"\n   Best IoU: {self.best_iou:.4f}  → {self.save_path}")


# ─── Data loaders for training ───────────────────────────────────────────────

def _load_training_data_from_dirs(sar_dir, mask_dir, patch_size=256, stride=128,
                                   min_water=0.01, max_nodata=0.10,
                                   normalize_mode='minmax', val_split=0.15,
                                   seed=42):
    """
    Load paired SAR GeoTIFF / mask GeoTIFF for training.
    Returns splits dict with X_train, Y_train, X_val, Y_val arrays.
    """
    sar_files  = sorted(glob.glob(os.path.join(sar_dir, '*.tif')) +
                        glob.glob(os.path.join(sar_dir, '*.tiff')))
    mask_files = sorted(glob.glob(os.path.join(mask_dir, '*.tif')) +
                        glob.glob(os.path.join(mask_dir, '*.tiff')))

    if not sar_files or not mask_files:
        raise FileNotFoundError(
            f"No GeoTIFF files found in:\n  SAR : {sar_dir}\n  Mask: {mask_dir}"
        )

    patches_X, patches_Y = [], []
    for sf, mf in zip(sar_files, mask_files):
        arr  = _read_geotiff_sar(sf)                  # (H, W, 3)
        norm = normalize_sar(arr, normalize_mode)      # (H, W, 3) in [0,1]

        with rasterio.open(mf) as src:
            msk = src.read(1).astype(np.uint8)         # (H, W)

        H, W = norm.shape[:2]
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                p_x = norm[y:y+patch_size, x:x+patch_size, :]
                p_y = msk[y:y+patch_size, x:x+patch_size]
                nodata_r = np.isnan(p_x).mean()
                water_r  = p_y.mean()
                if nodata_r > max_nodata or water_r < min_water:
                    continue
                patches_X.append(p_x)
                patches_Y.append(p_y[..., np.newaxis])

    if not patches_X:
        raise ValueError("No valid patches found – check min_water/max_nodata thresholds")

    X = np.stack(patches_X)  # (N, H, W, 3)
    Y = np.stack(patches_Y)  # (N, H, W, 1)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_val = max(1, int(len(X) * val_split))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    return {
        'X_train': X[tr_idx], 'Y_train': Y[tr_idx],
        'X_val':   X[val_idx], 'Y_val':   Y[val_idx],
    }


def _load_training_data_from_npz(npz_path):
    """Load pre-processed dataset from .npz file (same format as notebook)."""
    data = np.load(npz_path)
    return {k: data[k] for k in ('X_train', 'Y_train', 'X_val', 'Y_val')}


# ─── Main Processor ──────────────────────────────────────────────────────────

class WaterMaskProcessor:
    """
    Orchestrates DL water mask generation and application within VINSAR.

    Usage (called from vinsar.py after stamps_run):
        wm = WaterMaskProcessor(in_config, result_base_folder, project_name)
        mask_path = wm.run()
        wm.apply_to_results(csv_files, mask_path)
    """

    def __init__(self, in_config: dict, result_base_folder: str, project_name: str):
        wm_cfg = in_config.get('water_mask', {})
        self.train_mode     = bool(wm_cfg.get('train', False))
        self.model_path     = str(wm_cfg.get('model_path', ''))
        self.threshold      = float(wm_cfg.get('threshold', 0.5))
        self.data_folder    = str(wm_cfg.get('data_folder', ''))
        self.train_sar_dir  = str(wm_cfg.get('train_sar_dir', ''))
        self.train_mask_dir = str(wm_cfg.get('train_mask_dir', ''))
        self.patch_size     = int(wm_cfg.get('patch_size', 256))
        self.base_filters   = int(wm_cfg.get('base_filters', 32))
        self.train_cfg      = {
            'epochs'      : int(wm_cfg.get('epochs', 50)),
            'batch_size'  : int(wm_cfg.get('batch_size', 8)),
            'lr'          : float(wm_cfg.get('lr', 3e-4)),
            'weight_decay': float(wm_cfg.get('weight_decay', 1e-4)),
            'bce_weight'  : float(wm_cfg.get('bce_weight', 0.5)),
            'pos_weight'  : float(wm_cfg.get('pos_weight', 5.0)),
            'threshold'   : self.threshold,
            'base_filters': self.base_filters,
            'num_workers' : 0,
        }
        self.result_base    = result_base_folder
        self.project_name   = project_name
        self.device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self):
        """
        Train (if requested) then predict water masks for the full stack.
        Returns path to the final combined water mask GeoTIFF.
        """
        print("\n" + "=" * 60)
        print("WATER MASK PROCESSING")
        print("=" * 60)

        if self.train_mode:
            self.model_path = self._train()

        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Water mask model not found: '{self.model_path}'\n"
                "Set water_mask.model_path in in.json or enable water_mask.train."
            )

        mask_path = self._predict_stack()
        print(f"-> Final water mask saved: {mask_path}")
        return mask_path

    def apply_to_results(self, csv_files, mask_path):
        """
        Apply the water mask to all output CSV files.
        Saves a *_water_masked.csv alongside each original CSV.
        Returns list of masked CSV paths.
        """
        if not mask_path or not os.path.exists(mask_path):
            print("-> Warning: water mask file not found, skipping CSV masking")
            return []

        print("\n-> Applying water mask to PS point outputs...")
        masked_files = []
        for csv_path in csv_files:
            if not os.path.exists(csv_path):
                continue
            try:
                out = self._mask_csv(csv_path, mask_path)
                masked_files.append(out)
            except Exception as e:
                print(f"   -> Warning: could not apply mask to {os.path.basename(csv_path)}: {e}")

        return masked_files

    # ── Training ──────────────────────────────────────────────────────────────

    def _train(self):
        """Train UNet and return path to best checkpoint."""
        print("\n-> Training water mask model...")

        # Determine save path
        save_dir  = os.path.join(self.result_base, 'data_water_mask', 'checkpoints')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'best.pt')

        # Load training data
        train_npz = os.path.join(self.result_base, 'data_water_mask', 'train_dataset.npz')
        if os.path.exists(train_npz):
            print(f"   -> Loading pre-processed training data from {train_npz}")
            splits = _load_training_data_from_npz(train_npz)
        elif self.train_sar_dir and os.path.exists(self.train_sar_dir):
            print(f"   -> Loading training data from:\n"
                  f"      SAR : {self.train_sar_dir}\n"
                  f"      Mask: {self.train_mask_dir}")
            splits = _load_training_data_from_dirs(
                self.train_sar_dir, self.train_mask_dir,
                patch_size=self.patch_size,
            )
        else:
            raise FileNotFoundError(
                "No training data found. Provide either:\n"
                "  • water_mask.train_sar_dir + water_mask.train_mask_dir in in.json\n"
                f"  • Pre-processed .npz at {train_npz}"
            )

        n_tr = len(splits['X_train'])
        n_vl = len(splits['X_val'])
        print(f"   -> Training patches: {n_tr}  |  Validation: {n_vl}")

        trainer = _Trainer(splits, self.train_cfg, save_path)
        trainer.train()
        return save_path

    # ── Prediction ────────────────────────────────────────────────────────────

    def _load_model(self, in_channels=3):
        """Load UNet from checkpoint."""
        ckpt  = torch.load(self.model_path, map_location=self.device)
        cfg   = ckpt.get('cfg', {})
        bf    = cfg.get('base_filters', self.base_filters)
        in_ch = cfg.get('in_channels', in_channels)
        model = UNet(in_ch, bf).to(self.device)
        model.load_state_dict(ckpt['model_state'])
        model.eval()
        return model, in_ch

    def _predict_stack(self):
        """Predict masks for all images → combine → save final mask GeoTIFF."""
        out_dir = os.path.join(self.result_base, 'data_water_mask')
        os.makedirs(out_dir, exist_ok=True)

        # Load images
        if self.data_folder and os.path.exists(self.data_folder):
            images, dates, geo_info = self._load_geotiff_stack()
        else:
            images, dates, geo_info = self._load_rslc_stack()

        if not images:
            raise RuntimeError("No SAR images found for water mask prediction.")

        print(f"-> Predicting water masks for {len(images)} images...")

        model, in_ch = self._load_model(in_channels=images[0].shape[-1])
        stride       = self.patch_size // 2

        per_date_masks = []
        for img, date in zip(images, dates):
            prob = _tile_predict(model, img, self.patch_size, stride, self.device)
            mask = (prob >= self.threshold).astype(np.uint8)
            per_date_masks.append(mask)

            # Save individual mask
            npy_path = os.path.join(out_dir, f"{date}_water_mask.npy")
            np.save(npy_path, mask)

        # Final mask: water if water in ANY date
        final_mask = np.any(np.stack(per_date_masks), axis=0).astype(np.uint8)
        mask_tif   = os.path.join(out_dir, 'final_water_mask.tif')
        self._save_geotiff(final_mask, geo_info, mask_tif)

        water_pct = 100.0 * final_mask.mean()
        print(f"   -> Water coverage: {water_pct:.1f}%")
        return mask_tif

    def _load_rslc_stack(self):
        """
        Load amplitude images from rslc files in all PART/raw/rslc folders.
        Returns (images, dates, geo_info).
        """
        # Find all rslc folders under result_base
        rslc_dirs = []
        for pattern in [
            os.path.join(self.result_base, 'raw', 'rslc'),
            os.path.join(self.result_base, 'PART*', 'raw', 'rslc'),
        ]:
            rslc_dirs.extend(glob.glob(pattern))

        if not rslc_dirs:
            print(f"   -> Warning: no rslc/ folders found under {self.result_base}")
            return [], [], None

        rslc_dir = rslc_dirs[0]
        rslc_files = sorted(glob.glob(os.path.join(rslc_dir, '*.rslc')))
        if not rslc_files:
            return [], [], None

        # Load lon/lat from geo/ folder for georeferencing
        geo_dir    = os.path.join(os.path.dirname(rslc_dir), 'geo')
        lon_files  = glob.glob(os.path.join(geo_dir, '*.lon'))
        lat_files  = glob.glob(os.path.join(geo_dir, '*.lat'))
        geo_info   = None

        if lon_files and lat_files:
            # Determine width from a .par file
            par_files = glob.glob(os.path.join(rslc_dir, '*.par'))
            width = None
            if par_files:
                with open(par_files[0]) as f:
                    for ln in f:
                        if ln.startswith('range_samples'):
                            width = int(ln.split()[1])
            if width:
                try:
                    lon_grid = np.fromfile(lon_files[0], dtype='>f4').reshape(-1, width)
                    lat_grid = np.fromfile(lat_files[0], dtype='>f4').reshape(-1, width)
                    geo_info = _geo_from_lonlat(lon_grid, lat_grid) + (lon_grid, lat_grid)
                except Exception as e:
                    print(f"   -> Warning: could not load geo grids: {e}")

        print(f"   -> Loading {len(rslc_files)} rslc images from {rslc_dir}")
        images, dates = [], []
        for rslc_path in rslc_files:
            par_path = rslc_path + '.par'
            if not os.path.exists(par_path):
                continue
            try:
                amp  = _read_rslc(rslc_path, par_path)
                ch3  = _amp_to_3ch(amp)
                norm = normalize_sar(ch3)
                images.append(norm)
                dates.append(os.path.basename(rslc_path).split('.')[0])
            except Exception as e:
                print(f"   -> Warning: skipping {os.path.basename(rslc_path)}: {e}")

        return images, dates, geo_info

    def _load_geotiff_stack(self):
        """
        Load 3-band SAR GeoTIFF images from data_folder.
        Returns (images, dates, geo_info).
        """
        tif_files = sorted(
            glob.glob(os.path.join(self.data_folder, '*.tif')) +
            glob.glob(os.path.join(self.data_folder, '*.tiff'))
        )
        if not tif_files:
            print(f"   -> Warning: no GeoTIFF files found in {self.data_folder}")
            return [], [], None

        print(f"   -> Loading {len(tif_files)} GeoTIFF images from {self.data_folder}")
        images, dates, geo_info = [], [], None
        for path in tif_files:
            try:
                arr  = _read_geotiff_sar(path)
                norm = normalize_sar(arr)
                images.append(norm)
                dates.append(Path(path).stem)

                if geo_info is None:
                    with rasterio.open(path) as src:
                        geo_info = (src.transform, src.crs, None, None)
            except Exception as e:
                print(f"   -> Warning: skipping {os.path.basename(path)}: {e}")

        return images, dates, geo_info

    def _save_geotiff(self, mask, geo_info, out_path):
        """Save binary mask as single-band uint8 GeoTIFF."""
        if geo_info and geo_info[0] is not None:
            transform, crs = geo_info[0], geo_info[1]
        else:
            # Fallback: unitless transform (pixel = 1 unit)
            transform = Affine.identity()
            crs       = CRS.from_epsg(4326)

        with rasterio.open(
            out_path, 'w',
            driver='GTiff',
            height=mask.shape[0], width=mask.shape[1],
            count=1, dtype=rasterio.uint8,
            crs=crs, transform=transform,
            compress='lzw',
        ) as dst:
            dst.write(mask, 1)

    # ── Apply mask to CSV ─────────────────────────────────────────────────────

    def _mask_csv(self, csv_path, mask_path):
        """
        Remove PS points that fall on water (mask=1).
        Saves the result as *_water_masked.csv and returns the path.
        """
        df = pd.read_csv(csv_path)
        if 'LON' not in df.columns or 'LAT' not in df.columns:
            print(f"   -> {os.path.basename(csv_path)}: no LON/LAT columns, skipping")
            return csv_path

        with rasterio.open(mask_path) as src:
            # Sample mask at each PS point coordinate
            coords     = list(zip(df['LON'].values, df['LAT'].values))
            mask_vals  = np.array([v[0] for v in src.sample(coords)], dtype=np.uint8)

        n_before = len(df)
        df_land  = df[mask_vals == 0].reset_index(drop=True)
        n_water  = n_before - len(df_land)

        out_path = csv_path.replace('_cr.csv', '_water_masked.csv')
        if out_path == csv_path:
            out_path = csv_path.replace('.csv', '_water_masked.csv')

        df_land.to_csv(out_path, index=False)
        print(f"   -> {os.path.basename(csv_path)}: "
              f"{n_before} → {len(df_land)} points "
              f"({n_water} water points removed)")
        print(f"      Saved: {out_path}")
        return out_path
