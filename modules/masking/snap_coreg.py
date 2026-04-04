# type: ignore
"""
SNAP ENVI coregistered I/Q products → DL water mask (test_water_mask_pipeline_snap / DL_water_mask).

Used by WaterMaskProcessor (post-STAMPS) and StampsPrep (pre-STAMPS PS filtering).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional, Tuple, Union

import numpy as np
import torch

from modules.masking.model import UNet, normalize_sar
from modules.masking.processor import _load_reference, _refined_lee_filter, find_latest_checkpoint


def is_snap_coreg_directory(path: Union[str, Path]) -> bool:
    """True if *path* contains at least one ``*.data`` folder (SNAP Export)."""
    p = Path(path)
    return p.is_dir() and any(p.glob("*.data"))


def read_envi_img(hdr_path: Union[str, Path], parse_only: bool = False):
    """
    Read a single-band ENVI image from header path ``*.hdr`` (expects sibling ``*.img``).

    Returns:
        If parse_only: (width, length) as ints.
        Else: 2D ``numpy.ndarray`` shape ``(length, width)``.
    """
    hdr_path = Path(hdr_path)
    img_path = Path(str(hdr_path).replace(".hdr", ".img"))
    meta = {}
    with open(hdr_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    width = int(meta["samples"])
    length = int(meta["lines"])
    if parse_only:
        return width, length
    dt = int(meta["data type"])
    bo = str(meta.get("byte order", "0")).strip()
    pre = ">" if bo == "1" else "<"
    dtype_map = {
        1: np.uint8,
        2: np.dtype(pre + "i2"),
        3: np.dtype(pre + "i4"),
        4: np.dtype(pre + "f4"),
        5: np.dtype(pre + "f8"),
        6: np.complex64,
        9: np.complex128,
    }
    dtype = dtype_map[dt]
    return np.fromfile(img_path, dtype=dtype).reshape(length, width)


def amplitude_from_iq(
    i_arr: np.ndarray, q_arr: np.ndarray, *, flip_range: bool = True
) -> np.ndarray:
    """Linear magnitude sqrt(I^2+Q^2) in float64; optional range-axis flip (rasterio-style)."""
    i64 = np.ascontiguousarray(i_arr).astype(np.float64, copy=False)
    q64 = np.ascontiguousarray(q_arr).astype(np.float64, copy=False)
    amp = np.sqrt(np.clip(i64 * i64 + q64 * q64, 0.0, None))
    if flip_range:
        amp = amp[:, ::-1]
    return amp


def collect_amplitudes_from_snap_coreg(
    data_dir: Union[str, Path],
    *,
    flip_range_axis: bool = True,
    include_master_once: bool = True,
) -> List[np.ndarray]:
    """
    Scan ``data_dir/*.data`` for ``i_*_slv*.hdr`` / ``q_*_slv*.hdr`` pairs; optionally add master once.

    Returns:
        List of 2-D float64 amplitude arrays, each ``(length, width)``.
    """
    data_dir = Path(data_dir)
    data_folders = sorted(data_dir.glob("*.data"))
    amplitudes: List[np.ndarray] = []
    mst_added = False
    for d in data_folders:
        i_slv = list(d.glob("i_*_slv*.hdr"))
        q_slv = list(d.glob("q_*_slv*.hdr"))
        if i_slv and q_slv:
            amplitudes.append(
                amplitude_from_iq(
                    read_envi_img(i_slv[0]),
                    read_envi_img(q_slv[0]),
                    flip_range=flip_range_axis,
                )
            )
        if include_master_once and not mst_added:
            i_mst = list(d.glob("i_*_mst*.hdr"))
            q_mst = list(d.glob("q_*_mst*.hdr"))
            if i_mst and q_mst:
                amplitudes.append(
                    amplitude_from_iq(
                        read_envi_img(i_mst[0]),
                        read_envi_img(q_mst[0]),
                        flip_range=flip_range_axis,
                    )
                )
                mst_added = True
    return amplitudes


def linear_stack_to_amplitude_db(amps: np.ndarray) -> np.ndarray:
    """
    Robust linear (N,H,W) → dB float32, matching DL_water_mask + notebook clamps.

    Args:
        amps: (N,H,W) float64/float32 linear amplitude, non-negative.
    """
    amps = np.asarray(amps, dtype=np.float64)
    fin = amps[np.isfinite(amps)]
    high = float(np.percentile(fin, 99.99)) if fin.size else 1.0
    high = max(high, 1e-6)
    amps = np.clip(np.nan_to_num(amps, nan=0.0, posinf=high, neginf=0.0), 0.0, high)
    if np.nanmax(amps) > 100:
        out = 10 * np.log10(np.maximum(amps, 1e-6) ** 2)
    else:
        out = amps
    out = np.clip(
        np.nan_to_num(out, nan=-50.0, posinf=50.0, neginf=-80.0), -80.0, 50.0
    )
    return out.astype(np.float32, copy=False)


def extract_patches_from_image(
    image: np.ndarray, patch_size: int, stride: int
) -> np.ndarray:
    if image.ndim == 3 and image.shape[0] == 1:
        image = image.squeeze(0)
    h, w = image.shape[-2:]
    patches = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patches.append(image[y : y + patch_size, x : x + patch_size])
    return np.array(patches)


def reconstruct_image_from_patches(
    patches: np.ndarray,
    original_h: int,
    original_w: int,
    patch_size: int,
    stride: int,
) -> np.ndarray:
    acc = np.zeros((original_h, original_w), dtype=np.float32)
    cnt = np.zeros((original_h, original_w), dtype=np.float32)
    idx = 0
    for y in range(0, original_h - patch_size + 1, stride):
        for x in range(0, original_w - patch_size + 1, stride):
            acc[y : y + patch_size, x : x + patch_size] += patches[idx].squeeze()
            cnt[y : y + patch_size, x : x + patch_size] += 1
            idx += 1
    return np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt != 0)


def match_histograms_reference(norm: np.ndarray, ref: np.ndarray) -> np.ndarray:
    from skimage.exposure import match_histograms

    try:
        return match_histograms(norm, ref)
    except TypeError:
        return match_histograms(norm, ref, channel_axis=-1)


def predict_one_image_prob_map_dl_style(
    cur_db: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    reference_data: np.ndarray,
    *,
    patch_size: int = 256,
    patch_stride: int = 128,
    batch_inference: int = 32,
) -> np.ndarray:
    """Single (H,W) dB float32 image → (H,W) float32 probability [0,1]."""
    h, w = cur_db.shape
    patches_np = extract_patches_from_image(cur_db, patch_size, patch_stride)
    processed = []
    for patch_val in patches_np:
        fp = _refined_lee_filter(np.asarray(patch_val, dtype=np.float32), size=7)
        norm = normalize_sar(fp[:, :, np.newaxis], mode="minmax")
        processed.append(match_histograms_reference(norm, reference_data))
    proc_arr = np.array(processed)
    batch_preds = []
    for i in range(0, len(proc_arr), batch_inference):
        batch = proc_arr[i : i + batch_inference]
        t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(device)
        with torch.no_grad():
            pred = model(t).cpu().numpy()
        batch_preds.append(pred)
    predictions_patches = np.concatenate(batch_preds, axis=0)
    return reconstruct_image_from_patches(
        predictions_patches, h, w, patch_size, patch_stride
    )


def predict_water_mask_from_snap_coreg(
    coreg_dir: Union[str, Path],
    *,
    checkpoint_path: Optional[Union[str, Path]] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    threshold: float = 0.5,
    flip_range_axis: bool = True,
    combine: Literal["and", "any"] = "and",
    device: Optional[torch.device] = None,
    reference_npz: Optional[Union[str, Path]] = None,
    verify_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Full pipeline: SNAP ``coreg_dir`` with ``*.data`` → binary ``uint8`` mask (1=water, 0=land).

    Same logic as ``test_water_mask_pipeline_snap.ipynb`` (DL patch grid, Lee, hist match).

    Args:
        coreg_dir: Folder containing SNAP ``*.data`` date folders.
        checkpoint_path: Explicit ``.pt`` file; if None, latest in *checkpoint_dir*.
        checkpoint_dir: Directory with ``*.pt`` (default: ``modules/masking/checkpoint``).
        threshold: Probability threshold for water.
        flip_range_axis: Horizontal flip of range (match rasterio/Colab ENVI read).
        combine: ``and`` = pixel water only if water in *all* dates (notebook permanent);
                 ``any`` = water if *any* date (union).
        verify_shape: If ``(length, width)``, assert mask matches (STAMPS grid).
        reference_npz: Optional path to ``sar_water_dataset.npz`` for histogram ref.

    Returns:
        ``uint8`` array shape ``(length, width)``.
    """
    coreg_dir = Path(coreg_dir)
    if not is_snap_coreg_directory(coreg_dir):
        raise FileNotFoundError(f"Not a SNAP coreg folder (no *.data): {coreg_dir}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path is None:
        cdir = Path(checkpoint_dir) if checkpoint_dir else Path(__file__).resolve().parent / "checkpoint"
        checkpoint_path = find_latest_checkpoint(cdir)
    else:
        checkpoint_path = Path(checkpoint_path)

    ckpt = torch.load(str(checkpoint_path), map_location=device)
    cfg = ckpt.get("cfg", {})
    th = float(cfg.get("threshold", threshold))
    in_ch = int(cfg.get("in_channels", 1))
    bf = int(cfg.get("base_filters", 32))
    if in_ch != 1:
        raise ValueError(
            f"snap_coreg pipeline expects in_channels=1 (got {in_ch}); retrain or use another model."
        )

    model = UNet(in_ch, bf).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if reference_npz is not None:
        data = np.load(str(reference_npz))
        reference_data = data["X_train"][0]
    else:
        reference_data = _load_reference(Path(__file__).resolve().parent)
        if reference_data is None:
            raise FileNotFoundError(
                "sar_water_dataset.npz not found under modules/masking/ (needed for histogram matching)."
            )

    amps = collect_amplitudes_from_snap_coreg(
        coreg_dir,
        flip_range_axis=flip_range_axis,
        include_master_once=True,
    )
    if not amps:
        raise RuntimeError(f"No I/Q scenes found under {coreg_dir}")

    amp_stack = np.stack(amps, axis=0)
    amplitude_db = linear_stack_to_amplitude_db(amp_stack)

    per_probs = []
    for img_idx in range(amplitude_db.shape[0]):
        cur = amplitude_db[img_idx]
        prob = predict_one_image_prob_map_dl_style(
            cur, model, device, reference_data,
            patch_size=256, patch_stride=128, batch_inference=32,
        )
        per_probs.append(prob)

    per_masks = [(p > th).astype(np.uint8) for p in per_probs]
    stacked = np.stack(per_masks, axis=0)
    if combine == "any":
        final = (np.any(stacked > 0, axis=0)).astype(np.uint8)
    else:
        final = (np.all(stacked > 0, axis=0)).astype(np.uint8)

    if verify_shape is not None:
        exp_l, exp_w = verify_shape
        if final.shape != (exp_l, exp_w):
            raise ValueError(
                f"Water mask shape {final.shape} != expected (length,width)=({exp_l},{exp_w})"
            )

    return final


__all__ = [
    "is_snap_coreg_directory",
    "read_envi_img",
    "amplitude_from_iq",
    "collect_amplitudes_from_snap_coreg",
    "linear_stack_to_amplitude_db",
    "extract_patches_from_image",
    "reconstruct_image_from_patches",
    "match_histograms_reference",
    "predict_one_image_prob_map_dl_style",
    "predict_water_mask_from_snap_coreg",
]
