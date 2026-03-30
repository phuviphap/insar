import concurrent.futures
import gc
import glob
import json
import math
import multiprocessing
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor,
                                ThreadPoolExecutor, as_completed, wait)
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import scipy.io as sio
# Set matplotlib backend to non-interactive before importing pyplot
# This prevents "main thread is not in main loop" errors when using matplotlib in parallel threads
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for thread safety
from matplotlib import pyplot as plt
from numpy.fft import fft2, fftshift, ifft2, ifftshift
from scipy import sparse
from scipy.interpolate import griddata
from scipy.signal import convolve, convolve2d, lfilter, resample_poly, windows
from scipy.spatial import Delaunay, cKDTree
from tqdm import tqdm

project_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))))
sys.path.append(project_path)
sys.path.append(os.path.join(project_path, 'modules/triangle'))

from config.parser import ConfigParser
from modules.python.prestamps.ps_parms import Parms
from modules.python.s1.stamps.console_log import install_stamps_console_tee


def _flatten_in_json(cfg):
    """Convert nested in.json structure to flat dict for backward compatibility."""
    if not any(k in cfg for k in ('project', 'search', 'snap', 'stamps', 'tomo', 'vsar', 'crlink')):
        return cfg  # Already flat (old format)
    flat = {}
    proj = cfg.get('project', {})
    flat['PROJECT_NAME'] = proj.get('name', 'default')
    flat['ITYPE'] = proj.get('itype', 1)
    flat['ENGINE'] = proj.get('engine', 'PYTHON')
    search = cfg.get('search', {})
    flat['TOKEN'] = search.get('token', '')
    flat['BBOX'] = search.get('bbox', [])
    flat['DIRECTION'] = search.get('direction', '')
    flat['FRAME'] = search.get('frame')
    flat['MAX_DATE'] = search.get('max_date', 4)
    flat['DOWNLOAD_RANGE'] = search.get('download_range', [])
    flat['imagery_root'] = search.get('imagery_root', '')
    snap = cfg.get('snap', {})
    flat['IW1'] = snap.get('subswath', 'IW1')
    flat['MASTER'] = snap.get('master')
    flat['MAX_PERP'] = snap.get('max_perp', 150)
    flat['MSIZE'] = snap.get('ministack_size', 5)
    flat['REEST'] = snap.get('reestimate', 1)
    flat['RENEW'] = snap.get('renew', 0)
    flat['PROCESS_RANGE'] = snap.get('process_range', [None, None])
    stamps = cfg.get('stamps', {})
    flat['STAMPS'] = stamps.get('mode', 'NORMAL')
    flat['OOBJ'] = stamps.get('output_object', 'normal')
    flat['DA'] = stamps.get('da_threshold', 0.4)
    flat['MASK'] = stamps.get('mask', '')
    flat['FORCED_POINTS'] = stamps.get('forced_points', '')
    flat['TILE_OVERLAP_RATE'] = stamps.get('tile_overlap_rate', 0.2)
    flat['RESULT_FOLDER'] = stamps.get('result_folder', '')
    for k, v in stamps.get('ps_parms', {}).items():
        flat[k] = v
    tomo = cfg.get('tomo', {})
    flat['TOMO_TYPE'] = tomo.get('type', 0)
    flat['UNIFIED'] = tomo.get('unified', 0)
    flat['tomo_phase_linking_method'] = tomo.get('phase_linking_method', 'pta')
    flat['tomo_shp_test'] = tomo.get('shp_test', 'ad')
    vsar = cfg.get('vsar', {})
    flat['VSAR_ENABLED'] = vsar.get('enabled', False)
    flat['vsar_phase_linking_method'] = vsar.get('phase_linking_method', 'emi')
    flat['vsar_shp_test'] = vsar.get('shp_test', 'bws')
    flat['vsar_calwin'] = vsar.get('calwin', [15, 15])
    flat['vsar_alpha'] = vsar.get('alpha', 0.05)
    flat['vsar_bronum_min'] = vsar.get('bronum_min', 5)
    flat['vsar_coh_min'] = vsar.get('coh_min', 0.4)
    flat['vsar_tile_size'] = vsar.get('tile_size', 512)
    flat['vsar_reference_idx'] = vsar.get('reference_idx', 0)
    flat['vsar_exclude_ps'] = vsar.get('exclude_ps', True)
    crlink = cfg.get('crlink', {})
    flat['NROVERS'] = crlink.get('n_rovers', 2)
    return flat


def _unwrap_prefilter_yn(value):
    """Normalize unwrap prefilter / parms value to StaMPS 'y' or 'n' (Goldstein path vs wavelet)."""
    if value is None:
        return 'n'
    if isinstance(value, (bool, np.bool_)):
        return 'y' if value else 'n'
    if isinstance(value, str):
        return 'y' if value.strip().lower() in ('y', 'yes', '1', 'true') else 'n'
    return 'n'


def _unwrap_parallel_bool(value):
    """Normalize unwrap_parallel (IFG-level threading) to bool; default True."""
    if value is None:
        return True
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ('y', 'yes', '1', 'true')
    return True


def _triangle_run_exe(triangle_exe: str, node_path: str, log_path: str) -> int:
    """Run Triangle-2D with stdout/stderr to log_path (avoids shell ``>`` / cwd quirks on Windows)."""
    triangle_cwd = os.path.join(project_path, "modules", "triangle")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    node_abs = os.path.abspath(node_path)
    with open(log_path, "wb") as logf:
        p = subprocess.run(
            [triangle_exe, "-e", node_abs],
            cwd=triangle_cwd,
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
    return p.returncode


def _merge_parms_aps_json(orbit_result_dir: str, updates: dict) -> None:
    """Merge keys into ``<orbit>/process/parms_aps.json`` (StaMPS process folder)."""
    if not updates:
        return
    root = os.path.normpath(orbit_result_dir)
    # Callers sometimes pass ``.../INSAR_*/process`` by mistake — avoid ``.../process/process/parms_aps.json``.
    _bn = os.path.basename(root.rstrip(os.sep))
    if _bn.lower() == "process":
        root = os.path.dirname(root)
    proc = os.path.join(root, "process")
    os.makedirs(proc, exist_ok=True)
    p = os.path.join(proc, "parms_aps.json")
    data = {}
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}
    data.update(updates)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def _tropo_method_uses_era5(tm) -> bool:
    """True if tropo_method selects ERA5 fields in tca (see _ps_plot_tca flags 39–41)."""
    if tm is None:
        return False
    s = str(tm).strip().lower()
    # Do not match a_eh / a_ew — those are ERA-I shortcuts in _ps_plot_tca
    return s in ("a_era5", "a_era5-h", "a_era5-w") or s.startswith("a_era5")


def _unwrap_grid_auto_enabled(parms):
    """
    If True (unwrap_snaphu default): allow grid-size auto pick (IRLS vs SNAPHU) when unwrap_method
    is not explicitly IRLS / IRLS_REFINED / SNAPHU.
    If False (unwrap_snaphu=false in in.json): keep unwrap_method from parms (e.g. IRLS vs IRLS_REFINED).
    """
    v = parms.get('unwrap_snaphu', 'y')
    if isinstance(v, str):
        return v.strip().lower() in ('y', 'yes', '1', 'true')
    return bool(v)


def _subtr_tropo_yes(value):
    """True if subtr_tropo / y-n parms value means subtract troposphere (APS) in unwrap."""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, str):
        return value.strip().lower() in ('y', 'yes', '1', 'true')
    return str(value).lower() in ('y', 'yes', '1', 'true')


# Step-6 IFG checkpoint: shared filename (backed by subtr_tropo + unwrap_backend + phase_hash).
UNWRAP_IFG_CHECKPOINT_FILE = 'uw_ifg_checkpoint.mat'
UNWRAP_LEGACY_IRLS_CHECKPOINT_FILE = 'uw_irls_checkpoint.mat'
UNWRAP_BACKEND_IRLS_GRID = 'IRLS_GRID'


def _unwrap_stat_backend_key(unwrap_method):
    return f'STAT:{str(unwrap_method).upper()}'


def _unwrap_norm_subtr(value):
    """StaMPS-style 'n' / 'y' for subtr_tropo."""
    return 'y' if _subtr_tropo_yes(value) else 'n'


def _unwrap_phase_hash(ph_arr):
    import hashlib
    try:
        flat = np.asarray(ph_arr).flatten()
        step = max(1, flat.size // 10000)
        return hashlib.md5(flat[::step].tobytes()).hexdigest()
    except Exception:
        return None


def _unwrap_ph_grid_2d(ph, n_ps, n_ifg):
    """
    loadmat(..., squeeze_me=True) turns (n_ps, 1) phase into (n_ps,) — restore 2D IFG axis.
    """
    ph = np.asarray(ph)
    n_ps = int(n_ps)
    n_ifg = int(n_ifg)
    if ph.ndim == 1:
        ph = ph.reshape(n_ps, n_ifg)
    return ph


def _unwrap_safe_bperp_range(bperp_arr):
    """
    Positive baseline span for unwrap trial scaling. A single IFG gives max-min == 0;
    fall back to max |bperp| so ratios stay finite.
    """
    b = np.asarray(bperp_arr, dtype=np.float64).ravel()
    if b.size == 0:
        return 1.0
    br = float(np.max(b) - np.min(b))
    if np.isfinite(br) and br > 0:
        return br
    br = float(np.max(np.abs(b)))
    if np.isfinite(br) and br > 0:
        return br
    return 1.0


def _unwrap_edge_ifg_2d_dense(dph, n_ifg):
    """
    uw_space_time dph_noise is (n_edge, n_ifg); loadmat(squeeze_me=True) can drop the IFG
    axis when n_ifg==1. Return dense (n_edge, n_ifg).
    """
    from scipy.sparse import issparse

    if issparse(dph):
        dph = dph.toarray()
    else:
        dph = np.asarray(dph)
    n_ifg = int(n_ifg)
    if dph.ndim == 1:
        dph = dph.reshape(-1, n_ifg)
    return dph


def _unwrap_mat_get_str(d, key, default=None):
    if key not in d:
        return default
    v = d[key]
    if isinstance(v, np.ndarray):
        v = np.squeeze(v)
        if v.shape == ():
            v = v.item()
    return str(v) if v is not None else default


def _unwrap_saved_subtr_from_mat(final_data):
    """'subtr_tropo' if present; else None (legacy file)."""
    raw = _unwrap_mat_get_str(final_data, 'subtr_tropo', None)
    if raw is None:
        return None
    return _unwrap_norm_subtr(raw)


def _unwrap_final_skip_ok(
    final_data, n_ps, n_ifg, cur_subtr, cur_backend, phase_hash_now,
):
    """
    True if uw_phaseuw.mat can be reused as a full unwrap result.
    n→y: legacy or saved subtr 'n' while cur_subtr is 'y' → False.
    """
    if 'ph_uw' not in final_data:
        return False
    phu = final_data['ph_uw']
    if phu.shape != (n_ps, n_ifg):
        return False
    if int(np.sum(np.any(phu != 0, axis=0))) != n_ifg:
        return False
    saved_subtr = _unwrap_saved_subtr_from_mat(final_data)
    if saved_subtr is None:
        if cur_subtr == 'y':
            return False
    else:
        if saved_subtr != cur_subtr:
            return False
    saved_b = _unwrap_mat_get_str(final_data, 'unwrap_backend', None)
    if saved_b is not None and str(saved_b) != str(cur_backend):
        return False
    if phase_hash_now:
        fh = _unwrap_mat_get_str(final_data, 'phase_hash', '')
        if fh and str(fh) != str(phase_hash_now):
            return False
    return True


def _unwrap_ckpt_load_valid(
    path,
    n_ps,
    n_ifg,
    cur_subtr,
    cur_backend,
    phase_hash_now,
    require_backend=False,
):
    """Load IFG checkpoint; return dict or None."""
    if not os.path.exists(path):
        return None
    try:
        cd = sio.loadmat(path, squeeze_me=True)
    except Exception:
        return None
    need = ('ph_uw_all', 'n_ps', 'n_ifg', 'start_ifg')
    if not all(k in cd for k in need):
        return None
    if int(cd['n_ps']) != n_ps or int(cd['n_ifg']) != n_ifg:
        return None
    ck_sub = _unwrap_mat_get_str(cd, 'subtr_tropo', None)
    if ck_sub is not None:
        if _unwrap_norm_subtr(ck_sub) != cur_subtr:
            return None
    else:
        if cur_subtr == 'y':
            return None
    ck_b = _unwrap_mat_get_str(cd, 'unwrap_backend', None)
    if require_backend and ck_b is None:
        return None
    if ck_b is not None and str(ck_b) != str(cur_backend):
        return None
    if phase_hash_now:
        h = _unwrap_mat_get_str(cd, 'phase_hash', '')
        if h and str(h) != str(phase_hash_now):
            return None
    return cd


def _unwrap_ckpt_pack(
    ph_uw_all,
    n_ps,
    n_ifg,
    start_ifg,
    cur_subtr,
    cur_backend,
    phase_hash_now,
    rms_residuals=None,
    msd=None,
):
    d = {
        'ph_uw_all': ph_uw_all.astype(np.float32),
        'n_ps': n_ps,
        'n_ifg': n_ifg,
        'start_ifg': int(start_ifg),
        'subtr_tropo': cur_subtr,
        'unwrap_backend': str(cur_backend),
    }
    if phase_hash_now:
        d['phase_hash'] = str(phase_hash_now)
    if rms_residuals is not None:
        d['rms_residuals'] = rms_residuals
    if msd is not None:
        d['msd'] = msd
    return d


def _clap_strip_worker(args):
    """Top-level picklable worker: run _clap_filt_batch_cpu on one horizontal strip.

    Each ProcessPoolExecutor worker calls this function on its own strip of ph_grid,
    giving true multi-core parallelism across the tile loop.

    args: (ph_strip, alpha, beta, n_win, n_pad, low_pass, pad_top, row_start, row_end)
        ph_strip  : (n_strip_rows, n_j, n_ifg) complex64 — includes overlap padding
        pad_top   : overlap rows added above the real strip (to be trimmed on return)
        row_start : destination row in the full ph_filt output
        row_end   : destination row in the full ph_filt output
    """
    from modules.python.s1.stamps.flow import StaMPSStep
    ph_strip, alpha, beta, n_win, n_pad, low_pass, pad_top, row_start, row_end = args
    ph_filtered = StaMPSStep._clap_filt_batch_cpu(
        ph_strip, alpha, beta, n_win, n_pad, low_pass
    )
    trim_end = pad_top + (row_end - row_start)
    return row_start, row_end, ph_filtered[pad_top:trim_end, :, :]


def _ps_weed_arc_noise_smooth(
    dph_space,
    W_mat,
    W_loo,
    G_all,
    W_sqrt_all,
    GwTGw_all,
    GwT_all,
):
    """Vectorized StaMPS arc noise smoothing (two weighted LS passes per epoch).

    Uses chunked (n_edge,) processing so memory stays ~O(chunk * n_use^2). When CUDA is
    available and a conservative memory estimate fits, chunks run on the GPU; otherwise
    NumPy (multi-threaded BLAS) is used. No user flags — behavior is automatic.
    """
    n_edge, n_use = dph_space.shape
    dph_smooth2 = (dph_space @ W_loo.T).astype(np.complex64)
    if n_use == 0:
        return np.zeros((n_edge, 0), dtype=np.complex64), dph_smooth2

    dph_smooth = np.zeros((n_edge, n_use), dtype=np.complex64)
    chunk = max(1, min(n_edge, int(200_000_000 // max(1, n_use * n_use * 8))))

    torch_mod = None
    use_cuda = False
    dev = None
    try:
        import torch

        torch_mod = torch
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            est_peak = chunk * n_use * n_use * 40 + (n_use ** 3) * 256
            try:
                free_b, _ = torch.cuda.mem_get_info()
                use_cuda = est_peak < 0.40 * float(free_b)
            except Exception:
                use_cuda = n_edge * n_use < 800_000
    except Exception:
        pass

    if use_cuda and torch_mod is not None and dev is not None:
        G_t = torch_mod.from_numpy(G_all).to(dev)
        GwTGw_t = torch_mod.from_numpy(GwTGw_all).to(dev)
        GwT_t = torch_mod.from_numpy(GwT_all).to(dev)
        Wsqrt_t = torch_mod.from_numpy(W_sqrt_all).to(dev)
        Wm_c = torch_mod.from_numpy(W_mat).to(dev, torch_mod.complex64)
        cuda_ok = True
        try:
            for e0 in range(0, n_edge, chunk):
                e1 = min(e0 + chunk, n_edge)
                ds = torch_mod.from_numpy(dph_space[e0:e1]).to(dev, torch_mod.complex64)
                dmean = ds @ Wm_c.T
                dma = torch_mod.angle(
                    ds.unsqueeze(1) * torch_mod.conj(dmean).unsqueeze(2)
                )
                bw = dma.permute(1, 2, 0) * Wsqrt_t.unsqueeze(2)
                rhs = torch_mod.einsum("uik,uke->uie", GwT_t, bw)
                m = torch_mod.linalg.solve(GwTGw_t, rhs)
                fit = torch_mod.einsum("uki,uie->uke", G_t, m)
                dma2 = torch_mod.angle(
                    torch_mod.exp(1j * (dma - fit.permute(2, 0, 1).contiguous()))
                )
                bw2 = dma2.permute(1, 2, 0) * Wsqrt_t.unsqueeze(2)
                rhs2 = torch_mod.einsum("uik,uke->uie", GwT_t, bw2)
                m2 = torch_mod.linalg.solve(GwTGw_t, rhs2)
                sm = dmean * torch_mod.exp(1j * (m[:, 0, :] + m2[:, 0, :]).T)
                dph_smooth[e0:e1, :] = sm.detach().cpu().numpy()
        except RuntimeError:
            cuda_ok = False
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            dph_smooth.fill(0)
        if cuda_ok:
            return dph_smooth, dph_smooth2

    for e0 in range(0, n_edge, chunk):
        e1 = min(e0 + chunk, n_edge)
        ds = dph_space[e0:e1]
        dmean = ds @ W_mat.T
        dma = np.angle(ds[:, np.newaxis, :] * np.conj(dmean)[:, :, np.newaxis])
        bw = dma.transpose(1, 2, 0) * W_sqrt_all[:, :, np.newaxis]
        rhs = np.einsum("uik,uke->uie", GwT_all, bw)
        m = np.linalg.solve(GwTGw_all, rhs)
        fit = np.einsum("uki,uie->uke", G_all, m)
        dma2 = np.angle(np.exp(1j * (dma - np.transpose(fit, (2, 0, 1)))))
        bw2 = dma2.transpose(1, 2, 0) * W_sqrt_all[:, :, np.newaxis]
        rhs2 = np.einsum("uik,uke->uie", GwT_all, bw2)
        m2 = np.linalg.solve(GwTGw_all, rhs2)
        dph_smooth[e0:e1, :] = dmean * np.exp(1j * (m[:, 0, :] + m2[:, 0, :]).T)

    return dph_smooth, dph_smooth2


def _matlab_polyfit_polyval_deg3(x, y, x_eval):
    """Match MATLAB [p,S,mu]=polyfit(x,y,3); polyval(p,x_eval,[],mu) (StaMPS ps_select.m)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape[0] != y.shape[0]:
        raise ValueError("polyfit x,y length mismatch")
    mu1 = np.mean(x)
    mu2 = np.std(x, ddof=1)
    if mu2 == 0:
        mu2 = 1.0
    xhat = (x - mu1) / mu2
    p = np.polyfit(xhat, y, 3)
    x_eval_hat = (np.asarray(x_eval, dtype=np.float64) - mu1) / mu2
    return np.polyval(p, x_eval_hat)


class StaMPSStep:
    def __init__(self, parms: Parms = None, est_gamma_flag=None, patch_list_file=None, stamps_PART_limitation=None):
        self.parms = parms
        self.config_parser = ConfigParser(os.path.join(project_path, 'config', 'config.json'))
        self.config = self.config_parser.get_project_config(self.parms.project_name)
        # Config must point at the orbit/result folder (…/INSAR_*), not …/process — we append process here.
        _cr = self.config["processing_parameters"]["current_result"]
        _cr = os.path.normpath(_cr)
        if os.path.basename(_cr.rstrip(os.sep)).lower() == "process":
            _cr = os.path.dirname(_cr)
        self.config["processing_parameters"]["current_result"] = os.path.join(_cr, "process")
        self.current_result = self.config["processing_parameters"]["current_result"]
        self._load_rslcpar()

        if platform.system() == 'Windows':
            self.triangle_path = os.path.join(project_path, 'modules/triangle/triangle.exe')
        else:
            self.triangle_path = os.path.join(project_path, 'modules/triangle/triangle')

        self.est_gamma_flag = est_gamma_flag
        if self.est_gamma_flag is None:
            self.est_gamma_flag = 0

        self.patch_list_file = patch_list_file
        if self.patch_list_file is None:
            self.patch_list_file = self.current_result.replace("process", "input") + '/patch.list'

        self.start_step = 1
        self.end_step = 8
        self.stamps_PART_limitation = stamps_PART_limitation
        if self.stamps_PART_limitation is None:
            self.stamps_PART_limitation = 0

        self.stamps_PART1_flag = True
        self.stamps_PART2_flag = False
        if self.stamps_PART_limitation == 1:
            self.stamps_PART2_flag = False
        if self.stamps_PART_limitation == 2:
            self.stamps_PART1_flag = False
        
        self.control_flow = {
            1: lambda: self._stamps_1(),
            2: lambda x=self.est_gamma_flag: self._stamps_2(x),
            3: lambda: self._stamps_3(),
            4: lambda: self._stamps_4(),
            5: lambda: self._stamps_5(),
            6: lambda x: self._stamps_6(x),
            7: lambda: self._stamps_7(),
            8: lambda: self._stamps_8(),
        }

        self.quick_est_gamma_flag = self.parms.get('quick_est_gamma_flag')
        self.reest_gamma_flag = self.parms.get('select_reest_gamma_flag')
        self.unwrap_method = self.parms.get('unwrap_method')
        self.unwrap_prefilter_flag = self.parms.get('unwrap_prefilter_flag')
        self.small_baseline_flag = self.parms.get('small_baseline_flag')
        self.insar_processor = self.parms.get('insar_processor')
        self.scn_kriging_flag = self.parms.get('scn_kriging_flag')

        # GPU device detection for accelerated processing (PyTorch)
        self._gpu_device = self._detect_gpu_device()
        if self._gpu_device is not None:
            print(f"   -> GPU available: {self._gpu_device} (will be used for batch topofit & CLAP filtering)")

        self.psver = 1
        
        # Track current processing state for left-off.txt
        self.current_patch_dir = None
        self.current_step = None
        self.left_off_file = None
        
        # Constants
        self.rho = 831000  # mean range
        self.grid_size = float(self.parms.get('filter_grid_size'))
        self.filter_weighting = self.parms.get('filter_weighting')
        self.n_win = int(self.parms.get('clap_win'))
        self.low_pass_wavelength = float(self.parms.get('clap_low_pass_wavelength'))
        self.clap_alpha = float(self.parms.get('clap_alpha'))
        self.clap_beta = float(self.parms.get('clap_beta'))
        self.max_topo_err = float(self.parms.get('max_topo_err'))
        self.lambda_ = float(self.parms.get('lambda'))
        self.gamma_change_convergence = float(self.parms.get('gamma_change_convergence'))
        self.gamma_max_iterations = int(self.parms.get('gamma_max_iterations'))
        self.small_baseline_flag = self.parms.get('small_baseline_flag')

    ########## Load initial gamma ##########

    def _handle_patches(self, patches_flag=None):
        """Handle patch processing logic similar to MATLAB's stamps.m"""
        patch_dirs = []
        
        # Check if patch list file exists
        if os.path.exists(self.patch_list_file):
            with open(self.patch_list_file, 'r') as f:
                patch_dirs = [line.strip() for line in f if line.strip()]
        else:
            # Find all PATCH_* directories except patch_noover.in
            pattern = os.path.join(self.current_result, "PATCH_*")
            patch_dirs = [os.path.basename(d) for d in glob.glob(pattern) if os.path.isdir(d)]
            
            # If default location yielded no patches, check raw/process
            if not patch_dirs:
                # current_result expected to be .../process
                parent = os.path.dirname(self.current_result)
                alt_path = os.path.join(parent, "raw", "process")
                alt_pattern = os.path.join(alt_path, "PATCH_*")
                
                alt_patches = [os.path.basename(d) for d in glob.glob(alt_pattern) if os.path.isdir(d)]
                
                if alt_patches:
                    print(f"DEBUG: Found patches in {alt_path}. Updating current_result.")
                    self.current_result = alt_path
                    self.config["processing_parameters"]["current_result"] = alt_path
                    # Need to update invalid patch_list_file path if it was auto-generated
                    self.patch_list_file = self.current_result.replace("process", "input") + '/patch.list'
                    patch_dirs = alt_patches
        
        if not patch_dirs:
            patches_flag = False
        else:
            self.parms.initialize()
            patches_flag = True
            
        return patch_dirs, patches_flag
    
    def _update_psver(self, psver, patch_dir=None):
        self.psver = psver
        sio.savemat(os.path.join(self.current_result, f'psver.mat'), {'psver': self.psver})
        if patch_dir is not None:
            sio.savemat(os.path.join(self.current_result, patch_dir, f'psver.mat'), {'psver': self.psver})

    def _load_rslcpar(self):
        # Handle Windows paths correctly and find project root results folder
        p = self.current_result
        # Loop until we are out of 'process'/'raw' subdirs or hit root
        while os.path.basename(p) in ['process', 'raw']:
            p = os.path.dirname(p)
        project_root_results = p
        
        folder_name = os.path.basename(project_root_results)
        try:
            master_date = folder_name.split("_")[1]
        except IndexError:
            # Fallback if splitting fails
             master_date = folder_name

        # Construct path to rslc par. It should be in root/raw/rslc
        rslc_file = os.path.join(project_root_results, "raw", "rslc", f"{master_date}.rslc.par")
        with open(rslc_file, 'r') as file:
            for line in file.readlines():
                line = line.strip().split('\t')
                if line[0].startswith('range_pixel_spacing'):
                    self.parms.set('range_pixel_spacing', float(line[1]))
                elif line[0].startswith('near_range_slc'):
                    self.parms.set('near_range_slc', float(line[1]))
                elif line[0].startswith('sar_to_earth_center'):
                    self.parms.set('sar_to_earth_center', float(line[1]))
                elif line[0].startswith('earth_radius_below_sensor'):
                    self.parms.set('earth_radius_below_sensor', float(line[1]))
                elif line[0].startswith('center_range_slc'):
                    self.parms.set('center_range_slc', float(line[1]))
                elif line[0].startswith('azimuth_lines'):
                    self.parms.set('azimuth_lines', float(line[1]))
                elif line[0].startswith('prf'):
                    self.parms.set('prf', float(line[1]))
                elif line[0].startswith('heading'):
                    self.parms.set('heading', float(line[1]))
                elif line[0].startswith('radar_frequency'):
                    self.parms.set('lambda', 299792458 / float(line[1]))
                elif line[0].startswith('sensor'):
                    if 'ASAR' in line[1]:
                        self.parms.set('platform', 'ENVISAT')
                    else:
                        self.parms.set('platform', line[1])
        self.parms.save()
    
    def _fetch_baseline(self, basename):
        if not 'raw' in basename:
            basename = basename.replace("diff0", "raw/diff0")
        with open(basename, 'r') as f:
            values = []
            for line in f.readlines():
                if line.startswith('initial_baseline(TCN):'):
                    B_TCN = line.strip().split(':')[-1].strip().split('\t')[:3]
                    values.append(B_TCN)
                elif line.startswith('initial_baseline_rate:'):
                    BR_TCN = line.strip().split(':')[-1].strip().split('\t')[:3]
                    values.append(BR_TCN)
                elif line.startswith('precision_baseline(TCN):'):
                    P_TCN = line.strip().split(':')[-1].strip().split('\t')[:3]
                    values.append(P_TCN)
                elif line.startswith('precision_baseline_rate:'):
                    PR_TCN = line.strip().split(':')[-1].strip().split('\t')[:3]
                    values.append(PR_TCN)
                elif line.startswith('unwrap_phase_constant:'):
                    unwrap_phase_constant = line.strip().split(':')[-1].strip().split('\t')[:1]
                    values.append(unwrap_phase_constant)
        return values

    def _initialize_ps_info(self):
        """Initialize or load no_ps_info.mat file"""
        if not os.path.exists(os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat')):
            # Create zeros array for first 5 steps only
            self.stamps_step_no_ps = np.zeros((5, 1))
            # Save to mat file
            sio.savemat(os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat'), {'stamps_step_no_ps': self.stamps_step_no_ps})
        else:
            # Load existing file
            self.stamps_step_no_ps = sio.loadmat(os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat'))['stamps_step_no_ps']
    
    def _save_ps_info(self):
        sio.savemat(os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat'), {'stamps_step_no_ps': self.stamps_step_no_ps})

    def _llh2local(self, llh, origin):
        """
        Converts from longitude and latitude to local coordinates given an origin.
        Ignores height. Both `llh` and `origin` are in degrees.
        Output `xy` is in kilometers.

        Parameters:
        - llh: np.ndarray with shape (3, N) — rows: lon, lat, height
        - origin: np.ndarray or list of shape (3,) — lon, lat, height

        Returns:
        - xy: np.ndarray with shape (2, N) — local east-north coordinates in km
        """

        # WGS84 ellipsoid constants
        a = 6378137.0  # semi-major axis (meters)
        e = 0.08209443794970  # eccentricity

        # Convert to radians
        llh = llh.astype(np.float64) * np.pi / 180
        origin = origin.astype(np.float64) * np.pi / 180

        z = llh[1, :] != 0

        dlambda = llh[0, z] - origin[0]

        phi = llh[1, z]

        # Meridian arc length (M)
        M = a * ((1 - e**2/4 - 3*e**4/64 - 5*e**6/256) * phi
                - (3*e**2/8 + 3*e**4/32 + 45*e**6/1024) * np.sin(2*phi)
                + (15*e**4/256 + 45*e**6/1024) * np.sin(4*phi)
                - (35*e**6/3072) * np.sin(6*phi))

        # Meridian arc at origin
        phi0 = origin[1]
        M0 = a * ((1 - e**2/4 - 3*e**4/64 - 5*e**6/256) * phi0
                - (3*e**2/8 + 3*e**4/32 + 45*e**6/1024) * np.sin(2*phi0)
                + (15*e**4/256 + 45*e**6/1024) * np.sin(4*phi0)
                - (35*e**6/3072) * np.sin(6*phi0))

        N = a / np.sqrt(1 - e**2 * np.sin(phi)**2)
        E = dlambda * np.sin(phi)

        xy = np.zeros(llh.shape)

        xy[0, z] = N * 1/np.tan(phi) * np.sin(E)
        xy[1, z] = M - M0 + N * 1/np.tan(phi) * (1 - np.cos(E))

        # Special case: latitude == 0
        dlambda = llh[0, ~z] - origin[0]
        xy[0, ~z] = a * dlambda
        xy[1, ~z] = -M0

        # Convert to kilometers
        xy = xy / 1000.0

        return xy

    def _ps_load_initial_gamma(self):
        """Load initial gamma data"""
        self.parms.load()
        phname   = os.path.join(self.current_result, self.patch_dir, 'pscands.1.ph')
        ijname   = os.path.join(self.current_result, self.patch_dir, 'pscands.1.ij')
        llname   = os.path.join(self.current_result, self.patch_dir, 'pscands.1.ll')
        hgtname  = os.path.join(self.current_result, self.patch_dir, 'pscands.1.hgt')
        daname   = os.path.join(self.current_result, self.patch_dir, 'pscands.1.da')
        forcedname = os.path.join(self.current_result, self.patch_dir, 'pscands.1.forced')
        pscname  = os.path.join(self.current_result.replace("process", "input"), 'pscphase.in')

        self._update_psver(1, self.patch_dir)

        # Read PSC file
        try:
            with open(pscname, 'r') as f:
                ifgs = [line.strip() for line in f.readlines()]
        except FileNotFoundError:
            raise FileNotFoundError(f"{pscname} does not exist")

        # Process IFGs
        ifgs = ifgs[1:]  # Skip first line (width)
        nb = len(ifgs[0])
        master_day = int(ifgs[0][nb-22:nb-14])
        n_ifg = len(ifgs)
        n_image = n_ifg

        # Process days (vectorized)
        day_raw = np.array([int(ifgs[i][nb-13:nb-5]) for i in range(n_ifg)])
        year      = (day_raw // 10000).astype(int)
        month     = ((day_raw - year * 10000) // 100).astype(int)
        monthday  = (day_raw - year * 10000 - month * 100).astype(int)
        day = np.array([pd.Timestamp(f"{y}-{m:02d}-{d:02d}").toordinal()
                        for y, m, d in zip(year, month, monthday)])

        # Process master day
        my = int(master_day // 10000)
        mm = int((master_day - my * 10000) // 100)
        md = int(master_day - my * 10000 - mm * 100)
        master_day = pd.Timestamp(f"{my}-{mm:02d}-{md:02d}").toordinal()

        # Find master index
        master_ix = int(np.sum(day < master_day))
        if master_ix >= len(day) or day[master_ix] != master_day:
            master_master_flag = False
            day = np.concatenate([day[:master_ix], [master_day], day[master_ix:]])
        else:
            master_master_flag = True

        # ── Fast text-file loading (pd.read_csv is 10-20× faster than np.loadtxt) ──
        ij = pd.read_csv(ijname, sep=r'\s+', header=None, dtype=int,
                         engine='c').values          # (n_ps, 3)
        n_ps = ij.shape[0]

        rps  = self.parms.get('range_pixel_spacing')
        rgn  = self.parms.get('near_range_slc')
        se   = self.parms.get('sar_to_earth_center')
        re   = self.parms.get('earth_radius_below_sensor')
        rgc  = self.parms.get('center_range_slc')
        naz  = self.parms.get('azimuth_lines')
        prf  = self.parms.get('prf')

        mean_az = naz / 2 - 0.5
        rg   = rgn + ij[:, 2] * rps
        look = np.arccos((se**2 + rg**2 - re**2) / (2 * se * rg))

        bperp_mat = np.zeros((n_ps, n_image), dtype=np.float32)
        for i in range(n_ifg):
            basename = ifgs[i][:nb-5] + '.base'
            B_TCN  = [float(x) for x in self._fetch_baseline(basename)[0]]
            BR_TCN = [float(x) for x in self._fetch_baseline(basename)[1]]
            bc = B_TCN[1]  + BR_TCN[1]  * (ij[:, 2] - mean_az) / prf
            bn = B_TCN[2]  + BR_TCN[2]  * (ij[:, 2] - mean_az) / prf
            bperp_mat[:, i] = bc * np.cos(look) - bn * np.sin(look)

        bperp = np.mean(bperp_mat, axis=0)
        if not master_master_flag:
            bperp = np.concatenate([bperp[:master_ix], [0], bperp[master_ix:]])

        inci = np.arccos((se**2 - re**2 - rg**2) / (2 * re * rg))
        mean_incidence = float(np.mean(inci))
        mean_range = rgc

        # ── Read phase: single bulk read instead of per-IFG loop ──────────────
        ph_raw = np.fromfile(phname, dtype=np.dtype('>f4')).reshape(n_ifg, n_ps, 2)
        ph = (ph_raw[:, :, 0] + 1j * ph_raw[:, :, 1]).astype(np.complex64).T  # (n_ps, n_ifg)

        # Handle master-master IFG
        if master_master_flag:
            ph[:, master_ix] = 1
        else:
            ph = np.concatenate(
                [ph[:, :master_ix], np.ones((n_ps, 1), dtype=np.complex64), ph[:, master_ix:]], axis=1)
            n_ifg  += 1
            n_image += 1

        # ── Fast text-file loading for lonlat ─────────────────────────────────
        lonlat = pd.read_csv(llname, sep=r'\s+', header=None, dtype=np.float32,
                             engine='c').values.reshape(-1, 2)  # (n_ps, 2)

        # Read forced tag
        if os.path.exists(forcedname):
            forced_tag = pd.read_csv(forcedname, header=None, engine='c')[0].values.astype(
                np.uint8).reshape(-1, 1)
        else:
            forced_tag = np.zeros((n_ps, 1), dtype=np.uint8)

        # Survey lon/lat from points.csv (forced_survey.ll from mt_extract_cands). PSLonLat fills
        # pscands.1.ll with the geocoded radar pixel centre, which is often offset from the true CR/GPS.
        survey_path = os.path.join(self.current_result, self.patch_dir, 'forced_survey.ll')
        if os.path.exists(survey_path):
            try:
                surv = pd.read_csv(
                    survey_path, sep=r'\s+', header=None, dtype=np.float64, engine='c'
                ).values
                ix = np.where(forced_tag.flatten() == 1)[0]
                if surv.shape[0] == len(ix) and surv.shape[1] >= 2:
                    lonlat = lonlat.copy()
                    lonlat[ix, 0] = surv[:, 0].astype(np.float32, copy=False)
                    lonlat[ix, 1] = surv[:, 1].astype(np.float32, copy=False)
                    print(
                        f"   -> Forced PS: {len(ix)} point(s) use survey lon/lat from points.csv "
                        f"(forced_survey.ll), not PSLonLat pixel centres"
                    )
                elif len(ix) > 0:
                    print(
                        f"   -> Warning: forced_survey.ll rows ({surv.shape[0]}) != forced PS count "
                        f"({len(ix)}); survey coordinates not applied"
                    )
            except Exception as _e:
                print(f"   -> Warning: could not apply forced_survey.ll: {_e}")

        # ── Filter 1: lonlat NaN (boolean indexing — no array copy overhead) ──
        valid_ll = ~np.isnan(lonlat).any(axis=1)
        # Keep forced (points.csv) candidates with valid coordinates for downstream GIS
        if forced_tag.shape[0] == valid_ll.shape[0]:
            valid_ll = valid_ll | (
                (forced_tag.flatten() == 1) & np.isfinite(lonlat).all(axis=1)
            )
        if not valid_ll.all():
            lonlat     = lonlat[valid_ll]
            ij         = ij[valid_ll]
            ph         = ph[valid_ll]
            bperp_mat  = bperp_mat[valid_ll]
            forced_tag = forced_tag[valid_ll]
            inci_sub   = inci[valid_ll]
        else:
            inci_sub = inci.copy()

        n_ps = lonlat.shape[0]

        # Calculate center coordinates and sort
        ll0 = (np.amax(lonlat, axis=0) + np.amin(lonlat, axis=0)) / 2
        xy  = self._llh2local(lonlat.T, ll0).T * 1000

        # Rotate coordinates
        heading = float(self.parms.get('heading'))
        theta = (180 - heading) * np.pi / 180
        if theta > np.pi:
            theta -= 2 * np.pi
        rotm = np.array([[np.cos(theta), np.sin(theta)],
                         [-np.sin(theta), np.cos(theta)]])
        xynew = (rotm @ xy.T).T
        if (np.ptp(xynew[:, 0]) < np.ptp(xy[:, 0]) and
                np.ptp(xynew[:, 1]) < np.ptp(xy[:, 1])):
            xy = xynew
            print(f"   -> Rotating by {theta * 180 / np.pi:.2f} degrees")

        sort_ix = np.lexsort((xy[:, 0], xy[:, 1]))
        xy = xy[sort_ix]
        xy = np.column_stack([np.arange(n_ps), xy])
        xy[:, 1:3] = np.round(xy[:, 1:] * 1000) / 1000
        xy = xy.astype(np.float32)

        # ── Apply sort to ALL arrays at once (single indexing per array) ──────
        ph         = ph[sort_ix]
        ij         = ij[sort_ix]
        lonlat     = lonlat[sort_ix]
        bperp_mat  = bperp_mat[sort_ix]
        forced_tag = forced_tag[sort_ix]
        inci_sub   = inci_sub[sort_ix]

        # ── Filter 2: combined (ph NaN + lon==0) in a single boolean pass ─────
        valid_final = ~np.isnan(ph).any(axis=1) & (lonlat[:, 0] != 0)
        if forced_tag.shape[0] == valid_final.shape[0]:
            valid_final = valid_final | (forced_tag.flatten() == 1)
        if not valid_final.all():
            ph         = ph[valid_final]
            lonlat     = lonlat[valid_final]
            ij         = ij[valid_final]
            xy         = xy[valid_final]
            bperp_mat  = bperp_mat[valid_final]
            forced_tag = forced_tag[valid_final]
            inci_sub   = inci_sub[valid_final]

        n_ps = lonlat.shape[0]
        ij[:, 0] = np.arange(n_ps)
        xy[:, 0] = np.arange(n_ps)

        ifgday = np.zeros((n_ifg, 2))
        for i in range(n_ifg):
            ifgday[i, :] = [day[master_ix], day[i]]

        # Save results
        sio.savemat(os.path.join(self.current_result, self.patch_dir, f'step1/ps{self.psver}.mat'), {
            'ij': ij,
            'lonlat': lonlat,
            'xy': xy,
            'bperp': bperp,
            'day': day,
            'ifgday': ifgday,
            'master_day': master_day,
            'master_ix': master_ix,
            'n_ifg': n_ifg,
            'n_image': n_image,
            'n_ps': n_ps,
            'sort_ix': sort_ix,
            'forced_tag': forced_tag,
            'll0': ll0,
            'mean_incidence': mean_incidence,
            'mean_range': mean_range
        })

        # Save psver
        sio.savemat(os.path.join(self.current_result, self.patch_dir, 'psver.mat'), {'psver': self.psver})

        # Save phase data
        sio.savemat(os.path.join(self.current_result, self.patch_dir, f'step1/ph{self.psver}.mat'), {'ph': ph})

        # Save baseline data
        sio.savemat(os.path.join(self.current_result, self.patch_dir, f'step1/bp{self.psver}.mat'), {'bperp_mat': bperp_mat})

        # Save look angle (inci_sub already sorted and filtered in-line above)
        sio.savemat(os.path.join(self.current_result, self.patch_dir, f'step1/la{self.psver}.mat'), {'la': inci_sub})

        # Handle DA file if it exists
        if os.path.exists(daname):
            D_A = pd.read_csv(daname, header=None, engine='c')[0].values.astype(np.float64)
            D_A = D_A[valid_ll][sort_ix][valid_final]
            sio.savemat(os.path.join(self.current_result, self.patch_dir, f'step1/da{self.psver}.mat'), {'D_A': D_A})

        # Handle height file if it exists
        if os.path.exists(hgtname):
            hgt = np.fromfile(hgtname, dtype='>f4').reshape(-1, 1)
            hgt = hgt[valid_ll][sort_ix][valid_final]
            if self.parms.get('dem_vertical_datum', 'orthometric') == 'ellipsoidal':
                print("   -> Applying geoid correction (ellipsoidal → orthometric)...")
                hgt = self._apply_geoid_correction(hgt, lonlat)
            sio.savemat(os.path.join(self.current_result, self.patch_dir, f'step1/hgt{self.psver}.mat'), {'hgt': hgt})

    def _apply_geoid_correction(self, hgt, lonlat):
        """Convert ellipsoidal heights to orthometric heights via pyproj vertical CRS.

        Args:
            hgt: (n_ps, 1) float32 array of ellipsoidal heights in metres
            lonlat: (n_ps, 2) float32 array of [longitude, latitude]
        Returns:
            (n_ps, 1) float32 array of orthometric heights in metres
        """
        try:
            from pyproj import Transformer
        except ImportError:
            print("   -> Warning: pyproj not available, skipping geoid correction")
            return hgt

        model = self.parms.get('geoid_model', 'EGM2008')
        crs_out = "EPSG:4326+3855" if model == 'EGM2008' else "EPSG:4326+5773"

        def _make_transformer():
            return Transformer.from_crs("EPSG:4979", crs_out, always_xy=True)

        try:
            transformer = _make_transformer()
        except Exception:
            try:
                import pyproj
                pyproj.network.set_network_enabled(True)
                transformer = _make_transformer()
            except Exception as e:
                print(f"   -> Warning: Geoid correction failed ({e}), keeping original heights")
                return hgt

        lon = lonlat[:, 0].astype(np.float64)
        lat = lonlat[:, 1].astype(np.float64)
        h_ell = hgt.ravel().astype(np.float64)
        try:
            _, _, h_ortho = transformer.transform(lon, lat, h_ell)
            print(f"   -> Geoid correction applied ({model}): "
                  f"mean undulation N = {float(np.mean(h_ell - h_ortho)):.2f} m")
            return h_ortho.astype(np.float32).reshape(-1, 1)
        except Exception as e:
            print(f"   -> Warning: Geoid correction transform failed ({e}), keeping original heights")
            return hgt

    ########## Estimate PS coherence, phase, and range error ##########

    def _ps_topofit(self, cpxphase, bperp, n_trial_wraps, plotflag=False, asym=None):
        """Find best-fitting range error
        Args:
            cpxphase: Complex phase
            bperp: Perpendicular baseline
            n_trial_wraps: Number of trial wraps
            plotflag: Whether to plot results
            asym: Asymmetry parameter (-1 to +1, default 0)
        Returns:
            K0: Best-fitting range error
            C0: Constant phase offset
            coh0: Coherence
            phase_residual: Phase residual
        """
        if asym is None:
            asym = 0

        if cpxphase.ndim > 1:
            cpxphase = cpxphase.T

        # # Ensure cpxphase is 1D
        cpxphase = np.squeeze(cpxphase)
        bperp = np.squeeze(bperp)

        # Get non-zero indices
        ix = cpxphase != 0
        cpxphase = cpxphase[ix]
        bperp = bperp[ix]
        bperp_range = np.amax(bperp) - np.amin(bperp)

        # Calculate wrapped phase
        wphase = np.angle(cpxphase)

        # Calculate trial phases
        trial_mult = np.arange(-int(np.ceil(8 * n_trial_wraps)), int(np.ceil(8 * n_trial_wraps))) + asym * 8 * n_trial_wraps
        n_trials = len(trial_mult)
        trial_phase = bperp / bperp_range * np.pi / 4
        trial_phase_mat = np.exp(-1j * trial_phase[:, np.newaxis] * trial_mult[np.newaxis, :])
        cpxphase_mat = np.tile(cpxphase, (n_trials, 1)).T
        phaser = trial_phase_mat * cpxphase_mat
        phaser_sum = np.sum(phaser, axis=0)
        C_trial = np.angle(phaser_sum)
        coh_trial = np.abs(phaser_sum) / np.sum(np.abs(cpxphase))

        # Find best fit
        coh_high_max_ix = np.argmax(coh_trial)
        K0 = np.pi / 4 / bperp_range * trial_mult[coh_high_max_ix]
        C0 = C_trial[coh_high_max_ix]
        coh0 = coh_trial[coh_high_max_ix]

        # Linearize and solve
        resphase = cpxphase * np.exp(-1j * (K0 * bperp))
        offset_phase = np.sum(resphase)
        resphase = np.angle(resphase * np.conj(offset_phase))
        weighting = np.abs(cpxphase)
        A = (weighting * bperp).reshape(-1, 1)
        b = (weighting * resphase).reshape(-1, 1)
        mopt = np.linalg.lstsq(A, b, rcond=None)[0]
        K0 = K0 + mopt
        phase_residual = cpxphase * np.exp(-1j * (K0 * bperp))
        mean_phase_residual = np.sum(phase_residual)
        C0 = np.angle(mean_phase_residual)
        coh0 = np.abs(mean_phase_residual) / np.sum(np.abs(phase_residual))

        if plotflag:
            plt.figure()
            plt.subplot(2, 1, 2)
            bvec = np.linspace(np.amin(bperp), np.amax(bperp), 200)
            wphase_hat = np.angle(np.exp(1j * (K0 * bvec + C0)))
            plt.plot(bvec, wphase_hat, 'r', linewidth=2)
            plt.plot(bperp, wphase, 'bo', linewidth=2)
            plt.ylim([-np.pi, np.pi])
            plt.ylabel('Wrapped Phase', fontdict={'fontsize': 12, 'fontweight': 'bold'})
            plt.xlabel('Bperp (m)', fontdict={'fontsize': 12, 'fontweight': 'bold'})
            plt.subplot(2, 1, 1)
            plt.plot(np.pi/4/bperp_range*trial_mult, coh_trial, 'g')
            plt.ylabel('\\gamma_x', fontdict={'fontsize': 12, 'fontweight': 'bold'})
            plt.xlabel('Spatially uncorrelated look angle error (radians/m)', fontdict={'fontsize': 12, 'fontweight': 'bold'})
            plt.tight_layout()
            plt.ylim([0, 1])
            plt.show()

        return K0, C0, coh0, phase_residual

    @staticmethod
    def _ps_topofit_batch(cpxphase_batch, bperp_batch, n_trial_wraps, mini_batch=200):
        """Vectorized batch version of _ps_topofit - processes multiple pixels simultaneously.

        Args:
            cpxphase_batch: (n_ps, n_ifg) complex128 - all values assumed non-zero
            bperp_batch:    (n_ps, n_ifg) float64 perpendicular baseline
            n_trial_wraps:  number of trial wraps
            mini_batch:     pixels per inner batch (memory control)
        Returns:
            K0_all:          (n_ps,) range error
            C0_all:          (n_ps,) constant phase offset
            coh0_all:        (n_ps,) coherence
            ph_residual_all: (n_ps, n_ifg) complex phase residual
        """
        n_ps, n_ifg = cpxphase_batch.shape
        trial_mult = np.arange(-int(np.ceil(8 * n_trial_wraps)), int(np.ceil(8 * n_trial_wraps)))

        bperp_range = np.max(bperp_batch, axis=1) - np.min(bperp_batch, axis=1)  # (n_ps,)
        bperp_range = np.where(bperp_range == 0, 1.0, bperp_range)

        K0_all  = np.zeros(n_ps,  dtype=np.float64)
        C0_all  = np.zeros(n_ps,  dtype=np.float64)
        coh0_all = np.zeros(n_ps, dtype=np.float64)
        ph_residual_all = np.zeros_like(cpxphase_batch)

        for bs in range(0, n_ps, mini_batch):
            be   = min(bs + mini_batch, n_ps)
            cpx  = cpxphase_batch[bs:be]           # (nb, n_ifg) complex128
            bperp = bperp_batch[bs:be]             # (nb, n_ifg)
            brange = bperp_range[bs:be]            # (nb,)

            # trial_phase: (nb, n_ifg)
            trial_phase = bperp / brange[:, None] * np.pi / 4

            # tpm: (nb, n_ifg, n_trials) — exp(-1j * tp * trial_mult)
            tpm = np.exp(-1j * trial_phase[:, :, None] * trial_mult[None, None, :])
            phaser_sum = np.einsum('bi,bit->bt', cpx, tpm)           # (nb, n_trials)

            abs_cpx_sum = np.sum(np.abs(cpx), axis=1, keepdims=True) # (nb, 1)
            coh_trial   = np.abs(phaser_sum) / np.where(abs_cpx_sum > 0, abs_cpx_sum, 1.0)

            best_ix = np.argmax(coh_trial, axis=1)                   # (nb,)
            K0 = np.pi / 4 / brange * trial_mult[best_ix]            # (nb,)

            # Linearize: weighted 1-D lstsq (closed form)
            resphase       = cpx * np.exp(-1j * K0[:, None] * bperp) # (nb, n_ifg)
            offset_phase   = np.sum(resphase, axis=1)                 # (nb,)
            resphase_angle = np.angle(resphase * np.conj(offset_phase[:, None]))

            weighting = np.abs(cpx)                                   # (nb, n_ifg)
            A     = weighting * bperp
            b_vec = weighting * resphase_angle
            denom = np.sum(A * A, axis=1)
            mopt  = np.where(denom > 0, np.sum(A * b_vec, axis=1) / denom, 0.0)
            K0    = K0 + mopt

            phase_residual    = cpx * np.exp(-1j * K0[:, None] * bperp)
            mean_phase_res    = np.sum(phase_residual, axis=1)
            abs_res_sum       = np.sum(np.abs(phase_residual), axis=1)
            C0  = np.angle(mean_phase_res)
            coh0 = np.abs(mean_phase_res) / np.where(abs_res_sum > 0, abs_res_sum, 1.0)

            K0_all[bs:be]           = K0
            C0_all[bs:be]           = C0
            coh0_all[bs:be]         = coh0
            ph_residual_all[bs:be]  = phase_residual

        return K0_all, C0_all, coh0_all, ph_residual_all

    # =========================================================================
    # GPU Utility Methods
    # =========================================================================

    @staticmethod
    def _detect_gpu_device():
        """Detect best available GPU device (CUDA > MPS > None)."""
        try:
            import torch
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif torch.backends.mps.is_available():
                return torch.device('mps')
        except ImportError:
            pass
        return None

    @staticmethod
    def _ps_topofit_batch_gpu(cpxphase_batch, bperp_batch, n_trial_wraps, device, mini_batch=500):
        """GPU-accelerated batch topofit using PyTorch.

        Mirrors _ps_topofit_batch but runs on the given GPU/MPS device.
        Uses real/imag split to avoid complex-number limitations on some backends.

        Args:
            cpxphase_batch: (n_ps, n_ifg) complex array
            bperp_batch:    (n_ps, n_ifg) float array
            n_trial_wraps:  scalar
            device:         torch.device (cuda / mps)
            mini_batch:     pixels per inner GPU batch (memory control)
        Returns:
            K0_all, C0_all, coh0_all, ph_residual_all  — same contract as _ps_topofit_batch
        """
        import torch
        n_ps, n_ifg = cpxphase_batch.shape
        trial_mult_np = np.arange(-int(np.ceil(8 * n_trial_wraps)), int(np.ceil(8 * n_trial_wraps))).astype(np.float32)
        trial_mult_t = torch.from_numpy(trial_mult_np).to(device)  # (n_trials,)

        bperp_range = np.max(bperp_batch, axis=1) - np.min(bperp_batch, axis=1)
        bperp_range = np.where(bperp_range == 0, 1.0, bperp_range)

        K0_all = np.zeros(n_ps, dtype=np.float64)
        C0_all = np.zeros(n_ps, dtype=np.float64)
        coh0_all = np.zeros(n_ps, dtype=np.float64)
        ph_residual_all = np.zeros_like(cpxphase_batch)

        for bs in range(0, n_ps, mini_batch):
            be = min(bs + mini_batch, n_ps)
            cpx_np = cpxphase_batch[bs:be].astype(np.complex64)
            bperp_np = bperp_batch[bs:be].astype(np.float32)
            brange_np = bperp_range[bs:be].astype(np.float32)

            cpx_r = torch.from_numpy(cpx_np.real).to(device)        # (nb, n_ifg)
            cpx_i = torch.from_numpy(cpx_np.imag).to(device)
            bperp_t = torch.from_numpy(bperp_np).to(device)
            brange_t = torch.from_numpy(brange_np).to(device)

            # trial_phase: (nb, n_ifg)
            trial_phase = bperp_t / brange_t.unsqueeze(1) * (math.pi / 4)

            # exp(-1j * tp * trial_mult) per (nb, n_ifg, n_trials)
            tp_tm = trial_phase.unsqueeze(2) * trial_mult_t.unsqueeze(0).unsqueeze(0)
            cos_tp = torch.cos(tp_tm)
            sin_tp = torch.sin(tp_tm)

            # phaser_sum = sum over ifg of (cpx * tpm), shape (nb, n_trials)
            # cpx * tpm: real = r*cos + i*sin,  imag = i*cos - r*sin
            sum_r = (cpx_r.unsqueeze(2) * cos_tp + cpx_i.unsqueeze(2) * sin_tp).sum(dim=1)
            sum_i = (cpx_i.unsqueeze(2) * cos_tp - cpx_r.unsqueeze(2) * sin_tp).sum(dim=1)

            abs_cpx = torch.sqrt(cpx_r ** 2 + cpx_i ** 2)          # (nb, n_ifg)
            abs_cpx_sum = abs_cpx.sum(dim=1, keepdim=True)          # (nb, 1)
            coh_trial = torch.sqrt(sum_r ** 2 + sum_i ** 2) / torch.clamp(abs_cpx_sum, min=1e-10)

            best_ix = torch.argmax(coh_trial, dim=1)                 # (nb,)
            K0_t = (math.pi / 4) / brange_t * trial_mult_t[best_ix] # (nb,)

            # Linearise: weighted closed-form 1-D lstsq
            k0_bperp = K0_t.unsqueeze(1) * bperp_t                  # (nb, n_ifg)
            cos_k = torch.cos(k0_bperp)
            sin_k = torch.sin(k0_bperp)
            # resphase = cpx * exp(-1j * K0 * bperp)
            res_r = cpx_r * cos_k + cpx_i * sin_k
            res_i = cpx_i * cos_k - cpx_r * sin_k

            offset_r = res_r.sum(dim=1)                              # (nb,)
            offset_i = res_i.sum(dim=1)

            # resphase_angle = angle(resphase * conj(offset_phase))
            prod_r = res_r * offset_r.unsqueeze(1) + res_i * offset_i.unsqueeze(1)
            prod_i = res_i * offset_r.unsqueeze(1) - res_r * offset_i.unsqueeze(1)
            resphase_angle = torch.atan2(prod_i, prod_r)

            A_t = abs_cpx * bperp_t
            b_t = abs_cpx * resphase_angle
            denom = (A_t * A_t).sum(dim=1)
            mopt = torch.where(denom > 0, (A_t * b_t).sum(dim=1) / denom, torch.zeros_like(denom))
            K0_t = K0_t + mopt

            # Final residual
            k0_bperp2 = K0_t.unsqueeze(1) * bperp_t
            cos_k2 = torch.cos(k0_bperp2)
            sin_k2 = torch.sin(k0_bperp2)
            fin_r = cpx_r * cos_k2 + cpx_i * sin_k2
            fin_i = cpx_i * cos_k2 - cpx_r * sin_k2

            mean_r = fin_r.sum(dim=1)
            mean_i = fin_i.sum(dim=1)
            abs_res_sum = torch.sqrt(fin_r ** 2 + fin_i ** 2).sum(dim=1)
            C0_t = torch.atan2(mean_i, mean_r)
            coh0_t = torch.sqrt(mean_r ** 2 + mean_i ** 2) / torch.clamp(abs_res_sum, min=1e-10)

            K0_all[bs:be] = K0_t.cpu().numpy().astype(np.float64)
            C0_all[bs:be] = C0_t.cpu().numpy().astype(np.float64)
            coh0_all[bs:be] = coh0_t.cpu().numpy().astype(np.float64)
            ph_residual_all[bs:be] = (fin_r.cpu().numpy() + 1j * fin_i.cpu().numpy()).astype(np.complex128)

            # Free GPU memory
            del cpx_r, cpx_i, bperp_t, cos_tp, sin_tp, sum_r, sum_i, res_r, res_i, fin_r, fin_i

        return K0_all, C0_all, coh0_all, ph_residual_all

    @staticmethod
    def _ps_topofit_batch_hybrid(cpxphase_batch, bperp_batch, n_trial_wraps, device,
                                  gpu_fraction=0.75, cpu_mini_batch=200, gpu_mini_batch=500):
        """Hybrid CPU+GPU topofit: splits pixel set and runs GPU and CPU simultaneously.

        Uses ThreadPoolExecutor(2) so the GPU thread (PyTorch releases GIL during CUDA
        kernels) and the CPU thread run truly in parallel, improving overall throughput
        when the GPU alone leaves CPU cores idle.

        Args:
            cpxphase_batch: (n_ps, n_ifg) complex128 array
            bperp_batch:    (n_ps, n_ifg) float64 array
            n_trial_wraps:  scalar
            device:         torch.device for GPU portion
            gpu_fraction:   fraction of pixels sent to GPU (default 0.75)
            cpu_mini_batch: mini-batch size for CPU worker
            gpu_mini_batch: mini-batch size for GPU worker
        Returns:
            K0, C0, coh0, ph_residual — concatenated in original pixel order
        """
        from concurrent.futures import ThreadPoolExecutor

        n_ps = cpxphase_batch.shape[0]
        n_gpu = max(1, int(n_ps * gpu_fraction))
        n_cpu = n_ps - n_gpu

        if n_cpu == 0:
            return StaMPSStep._ps_topofit_batch_gpu(
                cpxphase_batch, bperp_batch, n_trial_wraps, device, mini_batch=gpu_mini_batch)

        cpx_gpu   = cpxphase_batch[:n_gpu];  bperp_gpu = bperp_batch[:n_gpu]
        cpx_cpu   = cpxphase_batch[n_gpu:];  bperp_cpu = bperp_batch[n_gpu:]

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_gpu = executor.submit(StaMPSStep._ps_topofit_batch_gpu,
                                    cpx_gpu, bperp_gpu, n_trial_wraps, device,
                                    gpu_mini_batch)
            f_cpu = executor.submit(StaMPSStep._ps_topofit_batch,
                                    cpx_cpu, bperp_cpu, n_trial_wraps, cpu_mini_batch)
            K_g, C_g, coh_g, res_g = f_gpu.result()
            K_c, C_c, coh_c, res_c = f_cpu.result()

        return (np.concatenate([K_g, K_c]),
                np.concatenate([C_g, C_c]),
                np.concatenate([coh_g, coh_c]),
                np.concatenate([res_g, res_c], axis=0))

    @staticmethod
    def _clap_filt_batch_gpu(ph_grid, alpha=0.5, beta=0.1, n_win=32, n_pad=0, low_pass=None, device=None):
        """GPU-accelerated CLAP filter processing all n_ifg slices at once.

        Equivalent to calling _clap_filt per-ifg over the 3-D ph_grid array,
        but processes all interferograms in a single batched torch.fft pass.

        Args:
            ph_grid:  (n_i, n_j, n_ifg) complex64 phase grid
            alpha, beta, n_win, n_pad, low_pass: same as _clap_filt
            device:   torch.device (cuda / mps)
        Returns:
            ph_out: (n_i, n_j, n_ifg) complex64 filtered phase grid (numpy)
        """
        import torch
        import torch.nn.functional as F

        n_i, n_j, n_ifg = ph_grid.shape
        n_win = int(n_win)
        n_pad = int(n_pad)
        n_win_ex = n_win + n_pad

        if low_pass is None:
            low_pass = np.zeros((n_win_ex, n_win_ex), dtype=np.float32)

        # Window function (same triangular ramp as CPU version)
        x = np.arange(0, n_win // 2)
        X, Y = np.meshgrid(x, x)
        X = X + Y
        wind_func = np.vstack([np.hstack([X, np.fliplr(X)]),
                               np.flipud(np.hstack([X, np.fliplr(X)]))]).astype(np.float32) + 1e-6

        # Gaussian smoothing kernel for spectrum (7×7, same as CPU)
        gausswin_7 = windows.gaussian(7, std=1.2).astype(np.float32)
        B_np = np.outer(gausswin_7, gausswin_7.T).astype(np.float32)
        B_np /= B_np.sum()

        n_inc = int(np.floor(n_win / 4))
        n_win_i = int(np.ceil(n_i / n_inc)) - 3
        n_win_j = int(np.ceil(n_j / n_inc)) - 3

        # Sanitize input
        ph_work = ph_grid.copy()
        ph_work[np.isnan(ph_work)] = 0

        # Transfer to GPU: (n_i, n_j, n_ifg) → permute to (n_ifg, n_i, n_j) for easier batching
        ph_t = torch.from_numpy(ph_work.astype(np.complex64)).to(device).permute(2, 0, 1)  # (n_ifg, n_i, n_j)
        ph_out_t = torch.zeros_like(ph_t)

        low_pass_t = torch.from_numpy(low_pass.astype(np.float32)).to(device)               # (n_win_ex, n_win_ex)
        wind_func_t = torch.from_numpy(wind_func).to(device)                                # (n_win, n_win)
        # Conv2d kernel: (1,1,7,7) → broadcast over n_ifg via groups
        B_t = torch.from_numpy(B_np).to(device).unsqueeze(0).unsqueeze(0)                   # (1,1,7,7)

        ph_bit = torch.zeros((n_ifg, n_win_ex, n_win_ex), dtype=torch.complex64, device=device)

        for ix1 in range(n_win_i):
            wf = wind_func_t.clone()
            i1 = ix1 * n_inc
            i2 = i1 + n_win
            if i2 > n_i:
                i_shift = i2 - n_i
                i1 = n_i - n_win
                i2 = n_i
                wf = torch.cat([torch.zeros((i_shift, n_win), device=device),
                                wind_func_t[:n_win - i_shift, :]], dim=0)

            for ix2 in range(n_win_j):
                wf2 = wf.clone()
                j1 = ix2 * n_inc
                j2 = j1 + n_win
                if j2 > n_j:
                    j_shift = j2 - n_j
                    j1 = n_j - n_win
                    j2 = n_j
                    wf2 = torch.cat([torch.zeros((n_win, j_shift), device=device),
                                     wf[:, :n_win - j_shift]], dim=1)

                ph_bit.zero_()
                ph_bit[:, :n_win, :n_win] = ph_t[:, i1:i2, j1:j2]  # (n_ifg, n_win, n_win)

                ph_fft = torch.fft.fft2(ph_bit)  # (n_ifg, n_win_ex, n_win_ex)
                H = torch.abs(ph_fft)            # (n_ifg, n_win_ex, n_win_ex)

                # Smooth spectrum via conv2d: treat n_ifg as batch of 1-channel images
                H_s = F.conv2d(
                    torch.fft.fftshift(H, dim=(-2, -1)).unsqueeze(1),  # (n_ifg, 1, nwe, nwe)
                    B_t,           # (1, 1, 7, 7) — single kernel applied to all
                    padding=3,
                ).squeeze(1)                                            # (n_ifg, n_win_ex, n_win_ex)
                H = torch.fft.ifftshift(H_s, dim=(-2, -1))

                meanH = H.reshape(n_ifg, -1).median(dim=1).values.unsqueeze(1).unsqueeze(1)
                H = torch.where(meanH != 0, H / (meanH + 1e-10), H)
                H = torch.clamp(H ** alpha - 1, min=0.0)
                G = H * beta + low_pass_t.unsqueeze(0)                 # (n_ifg, n_win_ex, n_win_ex)

                ph_filt = torch.fft.ifft2(ph_fft * G)[:, :n_win, :n_win]  # (n_ifg, n_win, n_win)
                ph_filt = ph_filt * wf2.unsqueeze(0)                   # broadcast window

                ph_out_t[:, i1:i2, j1:j2] += ph_filt

        # Back to (n_i, n_j, n_ifg)
        return ph_out_t.permute(1, 2, 0).cpu().numpy()

    @staticmethod
    def _clap_filt_batch_cpu(ph_grid, alpha=0.5, beta=0.1, n_win=32, n_pad=0, low_pass=None):
        """CPU-vectorized CLAP filter: all n_ifg interferograms processed simultaneously.

        Uses scipy.fft with workers=-1 to exploit all CPU cores for every FFT call,
        and FFT-based batch Gaussian smoothing — no Python loop over n_ifg in the hot path.

        Args:
            ph_grid:  (n_i, n_j, n_ifg) complex64 phase grid
            alpha, beta, n_win, n_pad, low_pass: same as _clap_filt
        Returns:
            ph_out: (n_i, n_j, n_ifg) complex64 filtered phase grid
        """
        import scipy.fft as sfft

        n_win    = int(n_win)
        n_pad    = int(n_pad)
        n_i, n_j, n_ifg = ph_grid.shape
        n_win_ex = n_win + n_pad
        n_workers = -1  # all CPU cores

        if low_pass is None:
            low_pass = np.zeros((n_win_ex, n_win_ex), dtype=np.float32)

        # Gaussian kernel — precompute its FFT for batch convolution (avoids per-ifg loop)
        gausswin_7 = windows.gaussian(7, std=1.2).astype(np.float32)
        B_np = np.outer(gausswin_7, gausswin_7)
        B_np /= B_np.sum()
        B_padded = np.zeros((n_win_ex, n_win_ex), dtype=np.float32)
        bh, bw = B_np.shape  # 7, 7
        r0, c0 = n_win_ex // 2 - bh // 2, n_win_ex // 2 - bw // 2
        B_padded[r0:r0 + bh, c0:c0 + bw] = B_np
        B_rfft = sfft.rfft2(B_padded, workers=n_workers)  # (n_win_ex, n_win_ex//2+1)

        n_inc    = int(np.floor(n_win / 4))
        n_win_i  = int(np.ceil(n_i / n_inc)) - 3
        n_win_j  = int(np.ceil(n_j / n_inc)) - 3

        # Triangular window function (same as _clap_filt)
        x = np.arange(0, n_win // 2)
        X, Y = np.meshgrid(x, x)
        X = X + Y
        wind_func = (np.vstack([np.hstack([X, np.fliplr(X)]),
                                np.flipud(np.hstack([X, np.fliplr(X)]))]) + 1e-6
                     ).astype(np.float32)  # (n_win, n_win)

        ph_work = ph_grid.copy()
        ph_work[np.isnan(ph_work)] = 0

        # (n_i, n_j, n_ifg) → (n_ifg, n_i, n_j): batch dim first
        ph_t   = ph_work.transpose(2, 0, 1).astype(np.complex64)
        ph_out = np.zeros_like(ph_t)
        ph_bit = np.zeros((n_ifg, n_win_ex, n_win_ex), dtype=np.complex64)

        for ix1 in range(n_win_i):
            wf = wind_func
            i1 = ix1 * n_inc
            i2 = i1 + n_win
            if i2 > n_i:
                i_shift = i2 - n_i
                i1 = n_i - n_win
                i2 = n_i
                wf = np.vstack([np.zeros((i_shift, n_win), dtype=np.float32),
                                wind_func[:n_win - i_shift, :]])

            for ix2 in range(n_win_j):
                wf2 = wf
                j1  = ix2 * n_inc
                j2  = j1 + n_win
                if j2 > n_j:
                    j_shift = j2 - n_j
                    j1  = n_j - n_win
                    j2  = n_j
                    wf2 = np.hstack([np.zeros((n_win, j_shift), dtype=np.float32),
                                     wf[:, :n_win - j_shift]])

                ph_bit[:] = 0
                ph_bit[:, :n_win, :n_win] = ph_t[:, i1:i2, j1:j2]

                # Batch FFT — all CPU cores via scipy.fft workers=-1
                ph_fft = sfft.fft2(ph_bit, axes=(-2, -1), workers=n_workers)
                H = np.abs(ph_fft).astype(np.float32)

                # Batch Gaussian smoothing via FFT convolution (no per-ifg loop)
                H_s    = sfft.fftshift(H, axes=(-2, -1))
                H_rfft = sfft.rfft2(H_s, axes=(-2, -1), workers=n_workers)
                H_conv = sfft.irfft2(H_rfft * B_rfft[np.newaxis],
                                     s=(n_win_ex, n_win_ex), axes=(-2, -1), workers=n_workers)
                H = sfft.ifftshift(H_conv.astype(np.float32), axes=(-2, -1))

                # Per-ifg median normalise + CLAP gain (fully vectorised)
                medH = np.median(H.reshape(n_ifg, -1), axis=1)[:, np.newaxis, np.newaxis]
                H = np.where(medH != 0, H / (medH + 1e-10), H)
                G = (np.maximum(H ** alpha - 1, 0.0) * beta
                     + low_pass[np.newaxis]).astype(np.complex64)

                # Batch inverse FFT — all CPU cores
                ph_filt = sfft.ifft2(ph_fft * G, axes=(-2, -1), workers=n_workers)
                ph_out[:, i1:i2, j1:j2] += ph_filt[:, :n_win, :n_win] * wf2[np.newaxis]

        return ph_out.transpose(1, 2, 0).astype(np.complex64)

    @staticmethod
    def _clap_filt_batch_hybrid(ph_grid, alpha=0.5, beta=0.1, n_win=32, n_pad=0,
                                 low_pass=None, device=None, gpu_fraction=0.75):
        """Hybrid CPU+GPU CLAP filter: splits IFGs between GPU and CPU simultaneously.

        Splits n_ifg interferograms: gpu_fraction → GPU, remainder → CPU.
        Both run in parallel via ThreadPoolExecutor (PyTorch releases GIL on CUDA ops).
        Results are concatenated along axis 2 (n_ifg axis).
        """
        from concurrent.futures import ThreadPoolExecutor
        n_i, n_j, n_ifg = ph_grid.shape
        n_gpu = max(1, int(n_ifg * gpu_fraction))
        n_cpu = n_ifg - n_gpu
        if n_cpu == 0:
            return StaMPSStep._clap_filt_batch_gpu(
                ph_grid, alpha, beta, n_win, n_pad, low_pass, device)
        ph_gpu = ph_grid[:, :, :n_gpu]
        ph_cpu = ph_grid[:, :, n_gpu:]
        with ThreadPoolExecutor(max_workers=2) as executor:
            f_gpu = executor.submit(StaMPSStep._clap_filt_batch_gpu,
                                    ph_gpu, alpha, beta, n_win, n_pad, low_pass, device)
            f_cpu = executor.submit(StaMPSStep._clap_filt_batch_cpu,
                                    ph_cpu, alpha, beta, n_win, n_pad, low_pass)
            out_gpu = f_gpu.result()
            out_cpu = f_cpu.result()
        return np.concatenate([out_gpu, out_cpu], axis=2)

    @staticmethod
    def _ps_select_smooth_gpu(ph_grid, ps_ij_all, i_mins, j_mins, n_win, alpha, beta,
                               low_pass, gauss_kern_2d, device, osf_r=0, mini_batch=None):
        """GPU-accelerated per-pixel CLAP smoothing for _ps_select (step 3).

        Primary path: ph_pad is uploaded to GPU once; every window extraction,
        FFT and center-pixel read happens entirely on GPU — no large H2D transfer
        per mini-batch, keeping the GPU fully saturated.

        Fallback (OOM): CPU numpy fancy-index per batch + H2D transfer, with a
        background thread building the next batch while the GPU processes the
        current one (double-buffered pipeline).

        Args:
            ph_grid:      (n_i, n_j, n_ifg) complex64
            ps_ij_all:    (n_ps, 2) int  grid coords [row, col] of each PS
            i_mins:       (n_ps,) int  top-left row of each window
            j_mins:       (n_ps,) int  top-left col of each window
            n_win:        window size
            alpha, beta:  CLAP parameters
            low_pass:     (n_win, n_win) float32 low-pass filter
            gauss_kern_2d:(7, 7) float32 Gaussian kernel matching MATLAB gausswin(7)*gausswin(7)'
            device:       torch.device
            osf_r:        oversampling radius (pixels to zero around center)
            mini_batch:   pixels per GPU mini-batch (None = auto from free VRAM)
        Returns:
            ph_patch2_out: (n_ps, n_ifg) complex64
        """
        import torch
        from concurrent.futures import ThreadPoolExecutor

        n_ps = len(ps_ij_all)
        n_i, n_j, n_ifg = ph_grid.shape

        # Pad for boundary windows once (CPU side; may also be uploaded to GPU)
        ph_pad_np = np.pad(ph_grid, ((0, n_win), (0, n_win), (0, 0)), mode='constant')

        # --- Try to keep entire padded grid on GPU (eliminates per-batch H2D) ---
        try:
            ph_pad_t = torch.from_numpy(ph_pad_np).to(device)
            gpu_grid = True
        except Exception:
            ph_pad_t = None
            gpu_grid = False

        # Auto-size mini_batch from remaining free VRAM
        if mini_batch is None:
            try:
                free_mem = torch.cuda.mem_get_info(device)[0]
                # working set per pixel: n_win²·n_ifg·8 bytes × ~4 intermediates
                wpp = n_win * n_win * n_ifg * 8 * 4
                mini_batch = max(512, min(n_ps, int(free_mem * 0.7 / wpp)))
            except Exception:
                mini_batch = 512

        ph_out = np.zeros((n_ps, n_ifg), dtype=np.complex64)

        # Pre-compute constant GPU tensors
        low_pass_t = torch.from_numpy(low_pass.astype(np.float32)).to(device)
        lp_b       = low_pass_t[None, None]          # (1, 1, nw, nw)

        # FFT-based linear convolution (same approach as CPU path) — avoids conv2d/fftshift edge cases.
        # Full conv output = n_win + kh - 1; 'same' crop starts at kh//2.
        kh_g      = gauss_kern_2d.shape[0]           # 7
        nw_full_g = n_win + kh_g - 1                 # e.g. 38
        crop_s_g  = kh_g // 2                        # 3
        B_full_g  = np.zeros((nw_full_g, nw_full_g), dtype=np.float32)
        B_full_g[:kh_g, :kh_g] = gauss_kern_2d
        gk_full_rfft_t = torch.fft.rfft2(
            torch.from_numpy(B_full_g).to(device))[None, None]  # (1,1,nw_full,nw_full//2+1)

        # GPU index offsets (used in primary path)
        row_off_t  = torch.arange(n_win, device=device, dtype=torch.long)
        col_off_t  = torch.arange(n_win, device=device, dtype=torch.long)
        ifg_arange = torch.arange(n_ifg, device=device)

        # CPU index offsets (used in fallback path)
        row_off_np = np.arange(n_win, dtype=np.int64)
        col_off_np = np.arange(n_win, dtype=np.int64)
        ifg_np     = np.arange(n_ifg)

        # ------------------------------------------------------------------ #
        #  Helper: build one CPU batch (used only in the fallback path)       #
        # ------------------------------------------------------------------ #
        def _build_cpu_batch(bs, be):
            nb_ = be - bs
            ib_ = i_mins[bs:be].astype(np.int64)
            jb_ = j_mins[bs:be].astype(np.int64)
            ri_ = ib_[:, None, None] + row_off_np[None, :, None]
            ci_ = jb_[:, None, None] + col_off_np[None, None, :]
            w_  = np.nan_to_num(ph_pad_np[ri_, ci_, :], nan=0.0)  # MATLAB: ph(isnan(ph))=0
            bs_ = (ps_ij_all[bs:be, 0] - ib_).clip(0, n_win - 1).astype(np.int32)
            bsj_= (ps_ij_all[bs:be, 1] - jb_).clip(0, n_win - 1).astype(np.int32)
            idx_ = np.arange(nb_)
            for di in range(-osf_r, osf_r + 1):
                for dj in range(-osf_r, osf_r + 1):
                    w_[idx_, np.clip(bs_+di, 0, n_win-1),
                             np.clip(bsj_+dj, 0, n_win-1), :] = 0
            return np.ascontiguousarray(w_.transpose(0, 3, 1, 2)), bs_, bsj_

        # ------------------------------------------------------------------ #
        #  Shared GPU compute kernel (wins_t already on GPU as flat tensor)   #
        # ------------------------------------------------------------------ #
        def _gpu_compute(wins_t, nb):
            fft_t   = torch.fft.fft2(wins_t)                        # (nb*n_ifg, nw, nw)
            H       = torch.abs(fft_t).reshape(nb, n_ifg, n_win, n_win)
            # MATLAB: H = ifftshift(filter2(B, fftshift(H))) — linear conv via FFT with zero-padding
            # Same approach as CPU path: fftshift H, zero-pad, rfft2 multiply, crop, ifftshift.
            H_shifted = torch.fft.fftshift(H, dim=(-2, -1))
            H_pad = torch.zeros(nb, n_ifg, nw_full_g, nw_full_g, device=device)
            H_pad[:, :, :n_win, :n_win] = H_shifted
            H_conv = torch.fft.irfft2(
                torch.fft.rfft2(H_pad) * gk_full_rfft_t, s=(nw_full_g, nw_full_g))
            H = torch.fft.ifftshift(
                H_conv[:, :, crop_s_g:crop_s_g + n_win, crop_s_g:crop_s_g + n_win].contiguous(),
                dim=(-2, -1))
            H = torch.clamp(H, min=0.0)   # guard float32 rounding negatives → NaN on H**alpha
            # Median over spatial dims per (batch, ifg) — matches clap_filt_patch.m (median(H(:)))
            H_flat  = H.reshape(nb, n_ifg, -1)
            medianH = torch.median(H_flat, dim=-1, keepdim=False).values[..., None, None]
            H       = torch.where(medianH != 0, H / (medianH + 1e-10), H)
            G       = (torch.clamp(H ** alpha - 1, min=0.0) * beta + lp_b).to(torch.complex64)
            ph_filt = torch.fft.ifft2(fft_t.reshape(nb, n_ifg, n_win, n_win) * G)
            del fft_t, H, G
            return ph_filt                                           # (nb, n_ifg, nw, nw)

        # ================================================================== #
        #  PRIMARY PATH: ph_pad lives on GPU — zero CPU↔GPU traffic per batch #
        # ================================================================== #
        if gpu_grid:
            nb_t_cache = {}  # cache arange tensors by size

            for bs in range(0, n_ps, mini_batch):
                be  = min(bs + mini_batch, n_ps)
                nb  = be - bs

                ib_t  = torch.from_numpy(i_mins[bs:be].astype(np.int64)).to(device)
                jb_t  = torch.from_numpy(j_mins[bs:be].astype(np.int64)).to(device)

                # Window extraction on GPU: (nb, nw, nw, n_ifg)
                ri_t  = (ib_t[:, None, None] + row_off_t[None, :, None]).expand(-1, n_win, n_win)
                ci_t  = (jb_t[:, None, None] + col_off_t[None, None, :]).expand(-1, n_win, n_win)
                wins_t = ph_pad_t[ri_t, ci_t, :]

                bsi_t = (torch.from_numpy(ps_ij_all[bs:be, 0].astype(np.int64)).to(device)
                         - ib_t).clamp(0, n_win - 1)
                bsj_t = (torch.from_numpy(ps_ij_all[bs:be, 1].astype(np.int64)).to(device)
                         - jb_t).clamp(0, n_win - 1)

                # Zero center pixels on GPU
                if nb not in nb_t_cache:
                    nb_t_cache[nb] = torch.arange(nb, device=device)
                nb_t = nb_t_cache[nb]
                for di in range(-osf_r, osf_r + 1):
                    for dj in range(-osf_r, osf_r + 1):
                        wins_t[nb_t,
                               (bsi_t + di).clamp(0, n_win - 1),
                               (bsj_t + dj).clamp(0, n_win - 1), :] = 0

                wins_t = wins_t.nan_to_num(0.0)   # MATLAB: ph(isnan(ph))=0 in clap_filt_patch
                wins_t = wins_t.permute(0, 3, 1, 2).contiguous().reshape(nb * n_ifg, n_win, n_win)
                ph_filt = _gpu_compute(wins_t, nb)

                # Center-pixel extraction on GPU, then single small D2H copy
                ph_batch = ph_filt[
                    torch.arange(nb, device=device)[:, None],
                    ifg_arange[None, :],
                    bsi_t[:, None], bsj_t[:, None]
                ]
                ph_out[bs:be, :] = ph_batch.cpu().numpy().astype(np.complex64)
                del wins_t, ph_filt, ph_batch

            return ph_out

        # ================================================================== #
        #  FALLBACK PATH: CPU extraction + H2D, double-buffered pipeline      #
        # ================================================================== #
        batches = [(bs, min(bs + mini_batch, n_ps))
                   for bs in range(0, n_ps, mini_batch)]

        with ThreadPoolExecutor(max_workers=1) as pool:
            # Pre-fetch first batch on background thread
            fut = pool.submit(_build_cpu_batch, *batches[0])

            for idx, (bs, be) in enumerate(batches):
                nb = be - bs
                wins_np, bsi, bsj = fut.result()

                # Start next batch on background thread while GPU works
                if idx + 1 < len(batches):
                    fut = pool.submit(_build_cpu_batch, *batches[idx + 1])

                wins_t  = torch.from_numpy(wins_np).to(device, non_blocking=True).reshape(
                    nb * n_ifg, n_win, n_win)
                ph_filt = _gpu_compute(wins_t, nb)

                ph_filt_np = ph_filt.cpu().numpy()
                ph_out[bs:be, :] = ph_filt_np[
                    np.arange(nb)[:, None], ifg_np[None, :],
                    bsi[:, None], bsj[:, None]
                ].astype(np.complex64)
                del wins_t, ph_filt

        return ph_out

    @staticmethod
    def _ps_select_smooth_cpu_batch(ph_grid, ps_ij_all, i_mins, j_mins, n_win, alpha, beta,
                                    low_pass, gauss_kern_2d, osf_r=0, mini_batch=1024):
        """CPU batch FFT smoothing for _ps_select (step 3).

        Uses a double-buffered pipeline so that window assembly (numpy fancy-
        index, single thread) overlaps with scipy.fft multi-core FFT computation:
        while batch k is being processed by all CPU cores, a background thread
        builds batch k+1.  This keeps all cores busy continuously.

        Args:
            ph_grid:       (n_i, n_j, n_ifg) complex64
            ps_ij_all:     (n_ps, 2) int  grid coords [row, col] of each PS
            i_mins:        (n_ps,) int  top-left row of each window
            j_mins:        (n_ps,) int  top-left col of each window
            n_win:         window size
            alpha, beta:   CLAP parameters
            low_pass:      (n_win, n_win) float32 low-pass filter
            gauss_kern_2d: (7, 7) float32 Gaussian kernel matching MATLAB gausswin(7)*gausswin(7)'
            osf_r:         oversampling radius (pixels to zero around centre)
            mini_batch:    pixels per batch
        Returns:
            ph_patch2_out: (n_ps, n_ifg) complex64
        """
        from scipy.fft import fft2 as sfft2, ifft2 as sifft2, rfft2 as srfft2, irfft2 as sirfft2
        from concurrent.futures import ThreadPoolExecutor

        n_ps = len(ps_ij_all)
        n_i, n_j, n_ifg = ph_grid.shape

        ph_out = np.zeros((n_ps, n_ifg), dtype=np.complex64)

        lp_b = np.asarray(low_pass, dtype=np.float32)[None, None, :, :]   # (1,1,nw,nw)

        # FFT-based linear convolution matching MATLAB filter2(B, fftshift(H)) with zero-padding.
        # Full conv output size = n_win + kh - 1; 'same' crop starts at kh//2.
        kh      = gauss_kern_2d.shape[0]        # 7
        nw_full = n_win + kh - 1                # e.g. 38 for n_win=32
        crop_s  = kh // 2                       # 3
        B_full  = np.zeros((nw_full, nw_full), dtype=np.float32)
        B_full[:kh, :kh] = gauss_kern_2d        # kernel at top-left for FFT conv
        gk_full_rfft = srfft2(B_full, workers=-1)[None, None, :, :]  # (1,1,nw_full,nw_full//2+1)

        ph_pad  = np.pad(ph_grid, ((0, n_win), (0, n_win), (0, 0)), mode='constant')

        row_off = np.arange(n_win, dtype=np.int64)
        col_off = np.arange(n_win, dtype=np.int64)
        ifg_idx = np.arange(n_ifg)

        def _build_batch(bs, be):
            """Assemble window array for pixel slice [bs:be] — runs in background."""
            nb_ = be - bs
            ib_ = i_mins[bs:be].astype(np.int64)
            jb_ = j_mins[bs:be].astype(np.int64)
            ri_ = ib_[:, None, None] + row_off[None, :, None]
            ci_ = jb_[:, None, None] + col_off[None, None, :]
            w_  = np.nan_to_num(ph_pad[ri_, ci_, :], nan=0.0)     # MATLAB: ph(isnan(ph))=0
            bs_ = (ps_ij_all[bs:be, 0] - ib_).clip(0, n_win - 1).astype(np.int32)
            bj_ = (ps_ij_all[bs:be, 1] - jb_).clip(0, n_win - 1).astype(np.int32)
            idx_ = np.arange(nb_)
            for di in range(-osf_r, osf_r + 1):
                for dj in range(-osf_r, osf_r + 1):
                    w_[idx_, np.clip(bs_+di, 0, n_win-1),
                             np.clip(bj_+dj, 0, n_win-1), :] = 0
            # Transpose to (nb, n_ifg, nw, nw) and flatten IFG axis for FFT
            return np.ascontiguousarray(w_.transpose(0, 3, 1, 2)), bs_, bj_

        batches = [(bs, min(bs + mini_batch, n_ps))
                   for bs in range(0, n_ps, mini_batch)]

        with ThreadPoolExecutor(max_workers=1) as pool:
            # Pre-fetch first batch while setup finishes
            fut = pool.submit(_build_batch, *batches[0])

            for idx, (bs, be) in enumerate(batches):
                nb = be - bs
                wins_np, bsi, bsj = fut.result()          # (nb, n_ifg, nw, nw)

                # Launch next batch assembly in background
                if idx + 1 < len(batches):
                    fut = pool.submit(_build_batch, *batches[idx + 1])

                # All FFTs use every available core (scipy.fft workers=-1)
                wins_r = wins_np.reshape(nb * n_ifg, n_win, n_win)
                fft_b  = sfft2(wins_r, workers=-1)                  # (nb*n_ifg, nw, nw)

                H = np.abs(fft_b).reshape(nb, n_ifg, n_win, n_win).astype(np.float32)
                # MATLAB: H = ifftshift(filter2(B, fftshift(H)))
                # Linear convolution via FFT with zero-padding — fast (multi-threaded)
                # and accurate (matches MATLAB filter2, no circular wrap-around).
                H_shifted = np.fft.fftshift(H, axes=(-2, -1))
                H_pad = np.zeros((nb, n_ifg, nw_full, nw_full), dtype=np.float32)
                H_pad[:, :, :n_win, :n_win] = H_shifted
                H_conv = sirfft2(srfft2(H_pad, axes=(-2, -1), workers=-1) * gk_full_rfft,
                                  s=(nw_full, nw_full), axes=(-2, -1), workers=-1)
                H = np.fft.ifftshift(
                    H_conv[:, :, crop_s:crop_s + n_win, crop_s:crop_s + n_win],
                    axes=(-2, -1))
                np.maximum(H, 0.0, out=H)   # guard float32 rounding negatives → NaN on H**alpha

                # Median over spatial dims per (batch, ifg) — matches clap_filt_patch.m (median(H(:)))
                medianH = np.median(H.reshape(nb, n_ifg, -1), axis=-1, keepdims=True)[
                    ..., np.newaxis
                ]  # (nb, n_ifg, 1, 1)
                H       = np.where(medianH != 0, H / (medianH + 1e-10), H)
                G       = (np.maximum(H**alpha - 1, 0.0) * beta + lp_b).astype(np.complex64)

                ph_filt = sifft2(fft_b.reshape(nb, n_ifg, n_win, n_win) * G,
                                 axes=(-2,-1), workers=-1)

                ph_out[bs:be, :] = ph_filt[
                    np.arange(nb)[:, None], ifg_idx[None, :],
                    bsi[:, None], bsj[:, None]
                ].astype(np.complex64)

        return ph_out

    def _clap_filt(self, ph_grid, alpha=0.5, beta=0.1, n_win=32, n_pad=0, low_pass=None):
        """Apply CLAP filter to phase grid"""
        n_win = int(n_win)
        n_pad = int(n_pad)

        if low_pass is None:
            low_pass = np.zeros((n_win+n_pad, n_win+n_pad))

        ph_out = np.zeros(ph_grid.shape, dtype=np.complex64)
        n_i, n_j = ph_grid.shape

        n_inc = int(np.floor(n_win/4))
        n_win_i = int(np.ceil(n_i/n_inc))-3
        n_win_j = int(np.ceil(n_j/n_inc))-3

        # Create window function
        x = np.arange(0, n_win//2)
        X, Y = np.meshgrid(x, x)
        X = X+Y
        wind_func = np.vstack([
            np.hstack([X, np.fliplr(X)]),
            np.flipud(np.hstack([X, np.fliplr(X)]))
        ])
        wind_func = wind_func + 1e-6

        # Set NaN values in ph to 0
        ph_grid[np.isnan(ph_grid)] = 0

        # Create Gaussian window filter
        gausswin_7 = windows.gaussian(7, std=1.2)
        B = np.outer(gausswin_7, gausswin_7.T)

        n_win_ex = n_win + n_pad
        ph_bit = np.zeros((n_win_ex, n_win_ex), dtype=np.complex64)

        for ix1 in range(n_win_i):
            wf = wind_func
            i1 = ix1 * n_inc
            i2 = i1 + n_win
            if i2 > n_i:
                i_shift = i2 - n_i
                i2 = n_i
                i1 = n_i - n_win
                wf = np.vstack([np.zeros((i_shift, n_win)), wf[:n_win-i_shift, :]])
            
            for ix2 in range(n_win_j):
                wf2 = wf.copy()
                j1 = ix2 * n_inc
                j2 = j1 + n_win
                if j2 > n_j:
                    j_shift = j2 - n_j
                    j2 = n_j
                    j1 = n_j - n_win
                    wf2 = np.hstack([np.zeros((n_win, j_shift)), wf2[:, :n_win-j_shift]])
                
                ph_bit[:n_win, :n_win] = ph_grid[i1:i2, j1:j2]
                
                ph_fft = fft2(ph_bit)
                H = np.abs(ph_fft)
                
                # Smooth response
                H = ifftshift(convolve(fftshift(H), B, mode='same'))
                
                meanH = np.median(H)
                if meanH != 0:
                    H = H / meanH
                
                H = H ** alpha
                H = H - 1  # set all values under median to zero
                H[H < 0] = 0  # set all values under median to zero
                G = H * beta + low_pass
                ph_filt = ifft2(ph_fft * G)
                ph_filt = ph_filt[:n_win, :n_win] * wf2
                
                if np.isnan(ph_filt[0, 0]):
                    import pdb; pdb.set_trace()
                
                ph_out[i1:i2, j1:j2] = ph_out[i1:i2, j1:j2] + ph_filt
                
        return ph_out
    
    def _ps_est_gamma_quick(self, est_gamma_parm=None):
        """Estimate coherence of PS candidates
        Args:
            patch_dir: Directory containing patch data
            est_gamma_parm: Restart flag (0: new run, 1: restart, 2: restart patch only)
        """
        self.parms.load()
        clap_parallel_workers = self.parms.get('clap_parallel_workers')
        try:
            self.clap_parallel_workers = int(clap_parallel_workers) if clap_parallel_workers else self.config['computing_resources']['cpu']
        except (TypeError, ValueError):
            self.clap_parallel_workers = 0
        print(f"   -> Clap parallel workers: {self.clap_parallel_workers}")

        if est_gamma_parm is None:
            est_gamma_parm = 0

        patch_dir = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir)

        # Set coherence threshold
        if self.small_baseline_flag == 'y':
            low_coh_thresh = 15
        else:
            low_coh_thresh = 15

        # Calculate low pass filter
        freq0 = 1 / self.low_pass_wavelength
        freq_i = np.arange(-(self.n_win-1)/self.grid_size/self.n_win/2, (self.n_win-1)/self.grid_size/self.n_win/2+1/self.grid_size/self.n_win, 1/self.grid_size/self.n_win)
        butter_i = 1 / (1 + (freq_i/freq0)**(2*5))
        self.low_pass = np.outer(butter_i, butter_i)
        self.low_pass = fftshift(self.low_pass)

        # Load data
        psname = f'{patch_dir}/step1/ps{self.psver}.mat'
        laname = f'{patch_dir}/step1/la{self.psver}.mat'
        incname = f'{patch_dir}/step1/inc{self.psver}.mat'
        pmname = f'{patch_dir}/step2/pm{self.psver}.mat'
        daname = f'{patch_dir}/step1/da{self.psver}.mat'
        phname = f'{patch_dir}/step1/ph{self.psver}.mat'
        bpname = f'{patch_dir}/step1/bp{self.psver}.mat'

        ps = sio.loadmat(psname)
        bp = sio.loadmat(bpname)

        # Load DA file if exists
        if os.path.exists(daname):
            da = sio.loadmat(daname)
            D_A = da['D_A']
            del da
        else:
            D_A = np.ones(ps['n_ps'][0])

        if os.path.exists(phname):
            ph = sio.loadmat(phname)
            ph = ph['ph']
        else:
            ph = ps['ph']

        # Handle zero phases
        null_i, null_j = np.where(ph == 0)
        null_i = np.unique(null_i)
        good_ix = np.ones((int(ps['n_ps'][0][0]), 1), dtype=bool)
        good_ix[null_i] = False

        ph = np.delete(ph, ps['master_ix'][0][0], axis=1)
        bperp = np.delete(ps['bperp'], ps['master_ix'][0][0])
        n_ifg = ps['n_ifg'][0][0] - 1
        n_ps = ps['n_ps'][0][0]
        xy = ps['xy']
        del ps
        
        # Normalize phase
        A = np.abs(ph)
        A = np.float32(A)
        A[A == 0] = 1
        ph = ph / A

        # Get incidence angle
        print("   -> Getting incidence angle...")
        if os.path.exists(incname):
            inc = sio.loadmat(incname)
            inc_mean = np.mean(inc['inc'][inc['inc'] != 0])
            del inc
        else:
            if os.path.exists(laname):
                la = sio.loadmat(laname)
                inc_mean = np.mean(la['la']) + 0.052
                del la
            else:
                inc_mean = 21 * np.pi / 180

        # Calculate max K
        print(f"   -> {n_ps} PS candidates to process")
        max_K = self.max_topo_err / (self.lambda_ * self.rho * np.sin(inc_mean) / 4 / np.pi)
        bperp_range = np.amax(bperp) - np.amin(bperp)
        n_trial_wraps = bperp_range * max_K / (2 * np.pi)
        print(f"   -> n_trial_wraps = {n_trial_wraps}")

        if est_gamma_parm > 0:
            print('   -> Restarting previous run...')
            pm = sio.loadmat(pmname)
            for key in pm.keys():
                if key not in locals():
                    locals()[key] = pm[key]
            if 'gamma_change_save' not in locals():
                gamma_change_save = 1
        else:
            print('   -> Initialising random distribution...')
            n_rand = n_ps 
            
            if self.small_baseline_flag == 'y':
                # Đọc ifgday_ix từ file ps.mat (cần đảm bảo đã lưu ở Bước 1)
                ifgday_ix = ps['ifgday_ix'].astype(int) - 1 # Chuyển sang 0-based index
                n_image = ps['n_image'][0][0]
                
                # Tạo nhiễu cho từng ảnh
                np.random.seed(2005) # Giữ seed giống MATLAB
                rand_image = 2 * np.pi * np.random.rand(n_rand, n_image)
                
                # Tính nhiễu interferogram: pha_slave - pha_master
                rand_ifg = rand_image[:, ifgday_ix[:, 1]] - rand_image[:, ifgday_ix[:, 0]]
                del rand_image
            else:
                # Single-Master
                np.random.seed(2005)
                rand_ifg = 2 * np.pi * np.random.rand(n_rand, n_ifg)
            
            cpx_rand = np.exp(1j * rand_ifg).astype(np.complex128)        # (n_rand, n_ifg)
            bperp_rand = np.tile(bperp.T, (n_rand, 1)).astype(np.float64) # (n_rand, n_ifg)
            del rand_ifg
            if self._gpu_device is not None:
                print(f'      -> Hybrid CPU+GPU batch topofit for random distribution ({self._gpu_device})...')
                _, _, coh_rand, _ = self._ps_topofit_batch_hybrid(cpx_rand, bperp_rand, n_trial_wraps, self._gpu_device)
            else:
                print(f'      -> CPU batch topofit for random distribution...')
                _, _, coh_rand, _ = self._ps_topofit_batch(cpx_rand, bperp_rand, n_trial_wraps)

            step = 0.01
            coh_bins = np.arange(0.005, 0.996, step)
            Nr = np.array([np.sum(np.digitize(coh_rand, coh_bins) == i) for i in range(1, len(coh_bins)+1)])
            i = len(Nr) - 1
            while i >= 0 and Nr[i] == 0:
                i -= 1
            Nr_max_nz_ix = i

            step_number = 1

            K_ps = np.zeros((n_ps, 1))
            C_ps = np.zeros((n_ps, 1))
            coh_ps = np.zeros((n_ps, 1))
            coh_ps_save = np.zeros((n_ps, 1))
            N_opt = np.zeros((n_ps, 1))
            self.ph_res = np.zeros((n_ps, n_ifg), dtype=np.complex64)
            self.ph_patch = np.zeros(ph.shape, dtype=np.complex64)
            grid_ij = np.zeros((n_ps, 2))
            grid_ij[:, 0] = np.ceil((xy[:, 2] - np.amin(xy[:, 2]) + 1e-6) / self.grid_size)
            grid_ij[grid_ij[:, 0] == np.amax(grid_ij[:, 0]), 0] = np.amax(grid_ij[:, 0]) - 1
            grid_ij[:, 1] = np.ceil((xy[:, 1] - np.amin(xy[:, 1]) + 1e-6) / self.grid_size)
            grid_ij[grid_ij[:, 1] == np.amax(grid_ij[:, 1]), 1] = np.amax(grid_ij[:, 1]) - 1 
            weighting = 1.0 / D_A
            gamma_change_save = 0

        n_i = int(np.amax(grid_ij[:, 0]))
        n_j = int(np.amax(grid_ij[:, 1]))

        # print(f"   -> {n_ps} PS candidates to process")
        self.loop_end_sw = 0
        i_loop = 1
        while self.loop_end_sw == 0:
            print(f"      -> Iteration #{i_loop}")
            print("      -> Calculating patch phases...")
            self.ph_grid = np.zeros((int(n_i), int(n_j), int(n_ifg)), dtype=np.complex64)
            ph_filt = self.ph_grid.copy()
            ph_weight = ph * np.exp(-1j * bp['bperp_mat'] * K_ps) * weighting.reshape(-1, 1)

            # Vectorized accumulation of PS contributions on the grid
            grid_idx = grid_ij.astype(np.int64) - 1
            grid_idx[:, 0] = np.clip(grid_idx[:, 0], 0, n_i - 1)
            grid_idx[:, 1] = np.clip(grid_idx[:, 1], 0, n_j - 1)
            flat_idx = grid_idx[:, 0] * n_j + grid_idx[:, 1]
            ph_grid_flat = self.ph_grid.reshape(-1, int(n_ifg))
            np.add.at(ph_grid_flat, flat_idx.astype(np.int64), ph_weight)
            self.ph_grid = ph_grid_flat.reshape(int(n_i), int(n_j), int(n_ifg))

            filter_kwargs = {
                "alpha": self.clap_alpha,
                "beta": self.clap_beta,
                "n_win": int(self.n_win * 0.75),
                "n_pad": int(self.n_win * 0.25),
                "low_pass": self.low_pass
            }

            if self._gpu_device is not None:
                # Hybrid path: split IFGs between GPU (75%) and CPU (25%) simultaneously
                print(f"      -> Hybrid CPU+GPU CLAP filtering ({self._gpu_device}) ...")
                ph_filt = self._clap_filt_batch_hybrid(
                    self.ph_grid,
                    filter_kwargs["alpha"],
                    filter_kwargs["beta"],
                    filter_kwargs["n_win"],
                    filter_kwargs["n_pad"],
                    filter_kwargs["low_pass"],
                    device=self._gpu_device,
                    gpu_fraction=0.4,
                )
            else:
                # CPU path: ProcessPoolExecutor over row-strips × batch FFT per strip
                n_cores = self.clap_parallel_workers
                try:
                    n_cores = int(n_cores) if n_cores else os.cpu_count() or 1
                except (TypeError, ValueError):
                    n_cores = os.cpu_count() or 1
                n_cores = min(n_cores, int(n_i))

                pad_req      = max(filter_kwargs["n_win"] + filter_kwargs["n_pad"], 1)
                n_strips     = min(n_cores, int(n_i))
                rows_per_strip = max(1, math.ceil(int(n_i) / n_strips))

                strip_args = []
                for s in range(n_strips):
                    rs = s * rows_per_strip
                    if rs >= int(n_i):
                        break
                    re       = min(rs + rows_per_strip, int(n_i))
                    pt       = min(rs, pad_req)
                    pb       = min(int(n_i) - re, pad_req)
                    ph_strip = np.array(self.ph_grid[rs - pt : re + pb, :, :])
                    strip_args.append((
                        ph_strip,
                        filter_kwargs["alpha"], filter_kwargs["beta"],
                        filter_kwargs["n_win"],  filter_kwargs["n_pad"],
                        filter_kwargs["low_pass"],
                        int(pt), int(rs), int(re),
                    ))

                ph_filt = np.zeros_like(self.ph_grid)
                print(f"      -> CPU CLAP filtering ({len(strip_args)} strips × {n_ifg} ifgs, {n_cores} cores) ...")
                with ProcessPoolExecutor(max_workers=n_cores) as executor:
                    for rs, re, chunk in tqdm(
                        executor.map(_clap_strip_worker, strip_args),
                        total=len(strip_args), desc="      -> Filtering", unit="strip"
                    ):
                        ph_filt[rs:re, :, :] = chunk

            ph_patch_flat = ph_filt.reshape(-1, int(n_ifg))
            self.ph_patch[:, 0:n_ifg] = ph_patch_flat[flat_idx.astype(np.int64), :]

            del ph_filt
            ix = self.ph_patch != 0
            self.ph_patch[ix] = self.ph_patch[ix] / np.abs(self.ph_patch[ix])

            if est_gamma_parm < 2:
                step_number = 2

                # Batch topofit (GPU if available, otherwise vectorised NumPy)
                _ph_all = ph * np.conj(self.ph_patch)              # (n_ps, n_ifg)
                _valid = np.all(_ph_all != 0, axis=1)              # (n_ps,)
                _invalid_idx = np.where(~_valid)[0]
                _valid_idx = np.where(_valid)[0]

                K_ps[_invalid_idx] = np.nan
                coh_ps[_invalid_idx] = 0

                if len(_valid_idx) > 0:
                    _cpx_v = _ph_all[_valid_idx].astype(np.complex128)
                    _bperp_v = bp['bperp_mat'][_valid_idx].astype(np.float64)
                    if self._gpu_device is not None:
                        print(f"      -> Hybrid CPU+GPU topofit ({self._gpu_device}): {len(_valid_idx)} pixels ...")
                        K0_b, C0_b, coh0_b, phres_b = self._ps_topofit_batch_hybrid(
                            _cpx_v, _bperp_v, n_trial_wraps, self._gpu_device)
                    else:
                        print(f"      -> CPU topofit (batch): {len(_valid_idx)} pixels ...")
                        K0_b, C0_b, coh0_b, phres_b = self._ps_topofit_batch(
                            _cpx_v, _bperp_v, n_trial_wraps)
                    K_ps[_valid_idx] = K0_b.reshape(-1, 1)
                    C_ps[_valid_idx] = C0_b.reshape(-1, 1)
                    coh_ps[_valid_idx] = coh0_b.reshape(-1, 1)
                    N_opt[_valid_idx] = 1
                    self.ph_res[_valid_idx] = np.angle(phres_b)

                step_number = 1

                gamma_change_rms = np.sqrt(np.sum((coh_ps - coh_ps_save)**2) / n_ps)
                gamma_change_change = gamma_change_rms - gamma_change_save
                print(f"      -> gamma_change_change = {gamma_change_change}")
                gamma_change_save = gamma_change_rms
                coh_ps_save = coh_ps.copy()

                if abs(gamma_change_change) < self.gamma_change_convergence or i_loop >= self.gamma_max_iterations:
                    self.loop_end_sw = 1
                else:
                    i_loop += 1
                    if self.filter_weighting == 'P-square':
                        # Compute histogram of coherence values
                        Na = np.array([np.sum(np.digitize(coh_ps, coh_bins) == i) for i in range(1, len(coh_bins)+1)])

                        # Scale Nr using low coherence values
                        scale_factor = np.sum(Na[:low_coh_thresh]) / np.sum(Nr[:low_coh_thresh])
                        Nr = Nr * scale_factor

                        # Avoid divide by zero
                        Na[Na == 0] = 1

                        # Calculate probability of being random
                        Prand = Nr / Na

                        # Apply fixed probability for low coherence
                        Prand[:low_coh_thresh] = 1
                        Prand[Nr_max_nz_ix + 1:] = 0
                        Prand[Prand > 1] = 1

                        # Smooth with Gaussian filter
                        gwin = windows.gaussian(7, std=1.2)
                        Prand = lfilter(gwin, [1],np.concatenate([np.ones(7), Prand])) / np.sum(gwin)
                        Prand = Prand[7:]

                        # Interpolate to 1000 samples
                        Prand = resample_poly(np.concatenate([[1], Prand]), 10, 1)
                        Prand = Prand[:-9]

                        # Assign probabilities to each PS
                        Prand_ps = Prand[np.round(coh_ps * 1000).astype(int)]

                        # Compute weighting
                        weighting = (1 - Prand_ps) ** 2
                    else:
                        g = np.mean(A * np.cos(self.ph_res), axis=1)
                        sigma_n = np.sqrt(0.5 * (np.mean(A**2, axis=1) - g**2))
                        weighting[sigma_n == 0] = 0
                        weighting[sigma_n != 0] = g[sigma_n != 0] / sigma_n[sigma_n != 0] # snr
            else:
                self.loop_end_sw = 1

            # Save results
            sio.savemat(pmname, {
                'ph_patch': self.ph_patch,
                'K_ps': K_ps,
                'C_ps': C_ps,
                'coh_ps': coh_ps,
                'N_opt': N_opt,
                'ph_res': self.ph_res,
                'step_number': step_number,
                'ph_grid': self.ph_grid,
                'n_trial_wraps': n_trial_wraps,
                'grid_ij': grid_ij,
                'grid_size': self.grid_size,
                'low_pass': self.low_pass,
                'i_loop': i_loop,
                'ph_weight': ph_weight,
                'Nr': Nr,
                'Nr_max_nz_ix': Nr_max_nz_ix,
                'coh_bins': coh_bins,
                'coh_ps_save': coh_ps_save,
                'gamma_change_save': gamma_change_save
            })

    ############ PS Select ############
    
    def _datenum_to_datetime(dn):
        """Convert MATLAB serial date number to Python datetime"""
        return datetime.fromordinal(int(dn)) + timedelta(days=dn%1) - timedelta(days=366)
    
    def _clap_filt_patch(self, ph, alpha=0.5, beta=0.1, low_pass=None, B=None):
        """Apply CLAP filter to a patch of phase data (can be 2D or 3D vectorized over ifgs)"""
        if low_pass is None:
            low_pass = 0
        
        ph = np.nan_to_num(ph)
        
        if B is None:
            gausswin_7 = windows.gaussian(7, std=1.2)
            B = np.outer(gausswin_7, gausswin_7.T)

        if ph.ndim == 3:
            # Vectorized version for 3D (n_rows, n_cols, n_ifgs)
            B_3d = B[:, :, np.newaxis]
            ph_fft = fft2(ph, axes=(0, 1))
            H = np.abs(ph_fft)
            
            # Smoothing response
            H = ifftshift(convolve(fftshift(H, axes=(0, 1)), B_3d, mode='same'), axes=(0, 1))
            
            meanH = np.median(H, axis=(0, 1), keepdims=True)
            H = np.divide(H, meanH, out=np.zeros_like(H), where=meanH != 0)
            
            H = np.maximum(H ** alpha - 1, 0)
            G = H * beta + low_pass
            ph_out = ifft2(ph_fft * G, axes=(0, 1))
        else:
            # 2D version (original)
            ph_fft = fft2(ph)
            H = np.abs(ph_fft)
            H = ifftshift(convolve(fftshift(H), B, mode='same'))
            
            meanH = np.median(H)
            if meanH != 0:
                H = H / meanH
            
            H = np.maximum(H ** alpha - 1, 0)
            G = H * beta + low_pass
            ph_out = ifft2(ph_fft * G)
            
        return ph_out

    def _ps_select(self, reselect=0):
        if self.psver > 1:
            self._update_psver(1, self.patch_dir)

        self.parms.load()
        clap_parallel_workers = self.parms.get('clap_parallel_workers')
        try:
            self.clap_parallel_workers = int(clap_parallel_workers) if clap_parallel_workers else self.config['computing_resources']['cpu']
        except (TypeError, ValueError):
            self.clap_parallel_workers = 0
        self.slc_osf = self.parms.get('slc_osf')
        self.clap_alpha = self.parms.get('clap_alpha')
        self.clap_beta = self.parms.get('clap_beta')
        self.n_win = self.parms.get('clap_win')
        select_method = self.parms.get('select_method')
        if select_method == 'PERCENT':
            self.max_percent_rand = self.parms.get('percent_rand')
        else:
            self.max_density_rand = self.parms.get('density_rand')
        gamma_stdev_reject = self.parms.get('gamma_stdev_reject')
        small_baseline_flag = self.parms.get('small_baseline_flag')
        drop_ifg_index = self.parms.get('drop_ifg_index')

        if small_baseline_flag == 'y':
            self.low_coh_thresh = 15
        else:
            self.low_coh_thresh = 31

        psname = os.path.join(self.current_result, self.patch_dir, f'step1/ps{self.psver}.mat')
        phname = os.path.join(self.current_result, self.patch_dir, f'step1/ph{self.psver}.mat')
        pmname = os.path.join(self.current_result, self.patch_dir, f'step2/pm{self.psver}.mat')
        selectname = os.path.join(self.current_result, self.patch_dir, f'step3/select{self.psver}.mat')
        daname = os.path.join(self.current_result, self.patch_dir, f'step1/da{self.psver}.mat')
        bpname = os.path.join(self.current_result, self.patch_dir, f'step1/bp{self.psver}.mat')

        ps = sio.loadmat(psname)
        n_ifg = ps['n_ifg'][0][0]
        ifg_index = np.arange(n_ifg)
        if drop_ifg_index:
            # Assuming drop_ifg_index is 1-based (MATLAB convention)
            drop_ix = np.array(drop_ifg_index, dtype=int) - 1
            ifg_index = np.setdiff1d(ifg_index, drop_ix)
        
        if os.path.exists(phname):
            phin=sio.loadmat(phname)
            ph=phin['ph']
            del phin
        else:
            ph=ps['ph']

        bperp=ps['bperp'].flatten()
        if not small_baseline_flag == 'y':
            master_ix=ps['master_ix'][0][0]
            no_master_ix=[f for f in list(range(n_ifg)) if f != master_ix]
            ifg_index = [f for f in ifg_index if f != master_ix]
            ifg_index = [f - 1 if f > master_ix else f for f in ifg_index]
            ph=ph[:,no_master_ix]
            bperp=bperp[no_master_ix]
            n_ifg=len(no_master_ix)
        n_ps=ps['n_ps'][0][0]
        xy=ps['xy']

        pm=sio.loadmat(pmname)
        if os.path.exists(daname):
            da=sio.loadmat(daname)
            D_A=da['D_A'].reshape(-1, 1)[:, 0]
            del da
        else:
            D_A=np.array([])
        if not len(D_A) == 0 and len(D_A) >= 10000:
            D_A_sort = np.sort(D_A).flatten()  # Ensure 1D array
            if len(D_A) >= 50000:
                bin_size = 10000
            else:
                bin_size = 2000
        
            # Create D_A_max with consistent shapes
            # Use size instead of shape[0] for 1D array length
            middle_values = D_A_sort[bin_size::bin_size][:-1]  # Get values at bin_size intervals, excluding last
            D_A_max = np.concatenate(([0], middle_values, [D_A_sort[-1]]))
        
        else:
            D_A_max = np.array([[0], [1]])
            D_A = np.ones((n_ps, n_ifg))
        
        if not select_method == 'PERCENT':
            patch_area=np.prod(np.amax(xy[:, 1:], axis=0) - np.amin(xy[:, 1:], axis=0)) / 1e6 # in km2
            self.max_percent_rand=self.max_density_rand*patch_area/(len(D_A_max)-1)
        min_coh=np.zeros((len(D_A_max)-1, 1))
        D_A_mean=np.zeros((D_A_max.shape[0]-1, 1))
        Nr_dist=pm['Nr'].reshape(-1, 1)[:, 0]
        coh_bins_flat = pm['coh_bins'].flatten()

        def _build_da_histogram(D_A_vals, D_A_edges, coh_vals):
            """Pre-compute D_A means and coherence histograms per DA bin."""
            da_edges = np.asarray(D_A_edges).flatten()
            if da_edges.ndim == 0:
                da_edges = np.array([0, 1])
            D_A_flat = np.asarray(D_A_vals).astype(float).reshape(-1)
            coh_flat = np.asarray(coh_vals).astype(float).reshape(-1)
            n_da_bins = len(da_edges) - 1
            if n_da_bins <= 0:
                return np.zeros((0, len(coh_bins_flat))), np.zeros((0, 1))

            da_idx = np.searchsorted(da_edges, D_A_flat, side='right') - 1
            da_idx = np.clip(da_idx, 0, n_da_bins - 1)

            counts = np.bincount(da_idx, minlength=n_da_bins)
            sums = np.bincount(da_idx, weights=D_A_flat, minlength=n_da_bins)
            da_mean = np.zeros((n_da_bins, 1))
            valid_mean = counts > 0
            da_mean[valid_mean, 0] = sums[valid_mean] / counts[valid_mean]
            da_mean[~valid_mean, 0] = np.nan

            # Exclude zero coherence values from histograms
            valid_coh = coh_flat != 0
            hist = np.zeros((n_da_bins, len(coh_bins_flat)), dtype=np.int64)
            if np.any(valid_coh):
                da_idx_valid = da_idx[valid_coh]
                coh_idx = np.digitize(coh_flat[valid_coh], coh_bins_flat, right=True) - 1
                coh_idx = np.clip(coh_idx, 0, len(coh_bins_flat) - 1)
                np.add.at(hist, (da_idx_valid, coh_idx), 1)

            return hist, da_mean

        def _derive_min_coh(hist_counts):
            """Convert histograms into minimum coherence thresholds per DA bin."""
            min_coh_local = np.zeros((hist_counts.shape[0], 1))
            for bin_idx in range(hist_counts.shape[0]):
                Na = hist_counts[bin_idx].astype(float)
                if np.sum(Na) == 0:
                    min_coh_local[bin_idx] = np.nan
                    continue

                Nr = Nr_dist * np.sum(Na[:self.low_coh_thresh]) / max(np.sum(Nr_dist[:self.low_coh_thresh]), 1)

                Na_safe = Na.copy()
                Na_safe[Na_safe == 0] = 1
                if select_method.upper() == 'PERCENT':
                    percent_rand = np.flip(np.cumsum(np.flip(Nr)) / np.cumsum(np.flip(Na_safe)) * 100)
                else:
                    percent_rand = np.flip(np.cumsum(np.flip(Nr)))

                ok_ix = np.where(percent_rand < self.max_percent_rand)[0]
                if len(ok_ix) == 0:
                    min_coh_local[bin_idx] = 1
                    continue

                min_fit_ix = np.amin(ok_ix) - 3
                if min_fit_ix <= 0:
                    min_coh_local[bin_idx] = np.nan
                    continue

                max_fit_ix = np.amin(ok_ix) + 2
                max_fit_ix = min(max_fit_ix, len(percent_rand))
                if max_fit_ix - min_fit_ix < 4:
                    min_coh_local[bin_idx] = np.nan
                    continue

                # Inclusive end like MATLAB percent_rand(min_fit_ix:max_fit_ix); y = [m*0.01:0.01:M*0.01]
                pr_slice = percent_rand[min_fit_ix:max_fit_ix + 1]
                n_pts = len(pr_slice)
                fit_range = np.linspace(
                    (min_fit_ix + 1) * 0.01, (max_fit_ix + 1) * 0.01, n_pts
                )
                min_coh_local[bin_idx] = _matlab_polyfit_polyval_deg3(
                    pr_slice, fit_range, self.max_percent_rand
                )

            return min_coh_local

        hist_counts, D_A_mean = _build_da_histogram(D_A, D_A_max, pm['coh_ps'])

        if reselect==3:
            coh_thresh=0
            coh_thresh_coeffs=[]
        else:
            min_coh = _derive_min_coh(hist_counts)

            nonnanix = ~np.isnan(min_coh)
            if sum(nonnanix)[0] < 1:
                print('   -> Not enough random phase pixels to set gamma threshold - using default threshold of 0.3')
                coh_thresh = 0.3
                coh_thresh_coeffs = np.array([])
            else:
                min_coh = min_coh[nonnanix.flatten()]
                D_A_mean = D_A_mean[nonnanix.flatten()]
                if min_coh.shape[0] > 1:
                    coh_thresh_coeffs = np.polyfit(D_A_mean.flatten(), min_coh.flatten(), 1)
                    if coh_thresh_coeffs[0] > 0:
                        coh_thresh = np.polyval(coh_thresh_coeffs, D_A)
                    else:
                        coh_thresh = np.polyval(coh_thresh_coeffs, 0.35)
                        coh_thresh_coeffs = np.array([])
                else:
                    coh_thresh = min_coh
                    coh_thresh_coeffs = np.array([])
        coh_thresh = np.array(coh_thresh, ndmin=1)
        coh_thresh[coh_thresh < 0] = 0
        print(f'   -> Initial gamma threshold: {min(coh_thresh)} at D_A={min(D_A_mean)[0]} to {max(coh_thresh)} at D_A={max(D_A_mean)[0]}')

        # Initial PS selection - Flatten all to avoid (N,1) | (N,) broadcasting into (N,N)
        self.ix = np.where((pm['coh_ps'].flatten() > coh_thresh.flatten()) | (ps['forced_tag'].flatten() == 1))[0]
        n_ps = len(self.ix)
        print(f'      -> {n_ps} PS selected initially (including protected CR points)')
        
        n_boot = 100
        if gamma_stdev_reject > 0:
            ph_res_cpx = np.exp(1j * pm['ph_res'][:, ifg_index])
            ph_values = ph_res_cpx[self.ix, :]
            n_samples = ph_values.shape[1]
            if n_samples == 0:
                coh_std = np.zeros((len(self.ix), 1))
            else:
                rng = np.random.default_rng()
                boot_mean = np.zeros((len(self.ix), 1), dtype=np.float64)
                boot_M2 = np.zeros((len(self.ix), 1), dtype=np.float64)
                for b in range(n_boot):
                    sample_idx = rng.integers(0, n_samples, size=n_samples)
                    boot_sample = np.take(ph_values, sample_idx, axis=1)
                    boot_val = np.abs(np.sum(boot_sample, axis=1)) / n_samples
                    boot_val = boot_val.reshape(-1, 1)
                    delta = boot_val - boot_mean
                    boot_mean += delta / (b + 1)
                    boot_M2 += delta * (boot_val - boot_mean)
                denom = max(n_boot - 1, 1)
                coh_std = np.sqrt(boot_M2 / denom)
            del ph_res_cpx
            # Protect forced points from pps rejection
            forced_in_ix = ps['forced_tag'].flatten()[self.ix] == 1
            self.ix = self.ix[(coh_std.flatten() < gamma_stdev_reject) | forced_in_ix]
            n_ps = len(self.ix)
            print(f'      -> {n_ps} PS left after pps rejection (protected points exempt)')

        if reselect != 1:
            _n_invalid_smooth = 0
            _n_nan_topofit = 0
            if reselect != 2:
                for i in range(len(drop_ifg_index)):
                    ifg_day = self._datenum_to_datetime(ps['day'].flatten()[drop_ifg_index[i] - 1])
                    if small_baseline_flag == 'y':
                        print(f'   -> {ifg_day.strftime("%Y-%m-%d")}-{ifg_day.strftime("%Y-%m-%d")} is dropped from noise re-estimation')
                    else:
                        print(f'   -> {ifg_day.strftime("%Y-%m-%d")} is dropped from noise re-estimation')

                reest_smoothing_flag = self.parms.get('reest_smoothing_flag', 'y')

                ph_res2 = np.zeros((n_ps, n_ifg), dtype=np.complex64)
                ph = ph[self.ix, :]

                if len(coh_thresh) > 1:
                    coh_thresh = coh_thresh[self.ix]

                K_ps2 = np.zeros((n_ps, 1))
                C_ps2 = np.zeros((n_ps, 1))
                coh_ps2 = np.zeros((n_ps, 1))

                if reest_smoothing_flag == 'n':
                    # Skip CLAP re-smoothing: reuse ph_patch from step 1 directly
                    print(f'   -> Skipping CLAP smoothing (reest_smoothing_flag=n): reusing ph_patch')
                    ph_patch2 = pm['ph_patch'][self.ix, :].astype(np.complex64)
                    pm.pop('ph_res', None)
                    pm.pop('ph_patch', None)
                else:
                    pm.pop('ph_res', None)
                    pm.pop('ph_patch', None)
                    ph_patch2 = np.zeros((n_ps, n_ifg), dtype=np.complex64)

                    ph_filt = np.zeros((self.n_win, self.n_win, n_ifg), dtype=np.complex64)
                    self.low_pass = np.atleast_2d(pm['low_pass'])
                    hw = self.n_win // 2  # half window size

                self.n_i = int(np.amax(pm['grid_ij'][:, 0]))
                self.n_j = int(np.amax(pm['grid_ij'][:, 1]))

                if reest_smoothing_flag != 'n':
                    # Pre-compute all window bounds for all PS pixels
                    # grid_ij is stored 1-based (same as MATLAB); ph_grid is indexed 0-based
                    # (see ps_est_gamma_quick: grid_idx = grid_ij - 1). Using grid_ij directly
                    # here shifted every CLAP window by one row/col → near-zero ph_patch2.
                    ps_ij_all = pm['grid_ij'][self.ix, :].astype(np.int64) - 1
                    ps_ij_all[:, 0] = np.clip(ps_ij_all[:, 0], 0, self.n_i - 1)
                    ps_ij_all[:, 1] = np.clip(ps_ij_all[:, 1], 0, self.n_j - 1)
                    i_mins = np.maximum(ps_ij_all[:, 0] - hw, 0)
                    i_maxs = np.minimum(i_mins + self.n_win - 1, self.n_i - 1)
                    i_mins = np.maximum(i_mins - np.maximum(i_maxs - (self.n_i - 1), 0), 0)

                    j_mins = np.maximum(ps_ij_all[:, 1] - hw, 0)
                    j_maxs = np.minimum(j_mins + self.n_win - 1, self.n_j - 1)
                    j_mins = np.maximum(j_mins - np.maximum(j_maxs - (self.n_j - 1), 0), 0)

                    # Pre-compute 2D Gaussian kernel — plain 7x7 outer product matching
                    # MATLAB gausswin(7)*gausswin(7)' used in clap_filt_patch.m
                    gausswin_7 = windows.gaussian(7, std=1.2)
                    _gauss_kern_2d = np.outer(gausswin_7, gausswin_7).astype(np.float32)

                    _ph_grid = pm['ph_grid']
                    _nw      = self.n_win
                    _alpha   = self.clap_alpha
                    _beta    = self.clap_beta
                    _lp      = self.low_pass
                    _osf_r   = self.slc_osf - 1 if self.slc_osf > 1 else 0

                    if self._gpu_device is not None:
                        print(f'   -> Smoothing {n_ps} pixels (GPU batch FFT, device={self._gpu_device})')
                        ph_patch2 = self._ps_select_smooth_gpu(
                            _ph_grid, ps_ij_all, i_mins, j_mins,
                            _nw, _alpha, _beta, _lp, _gauss_kern_2d,
                            device=self._gpu_device,
                            osf_r=_osf_r,
                        )
                    else:
                        print(f'   -> Smoothing {n_ps} pixels (CPU batch FFT)')
                        ph_patch2 = self._ps_select_smooth_cpu_batch(
                            _ph_grid, ps_ij_all, i_mins, j_mins,
                            _nw, _alpha, _beta, _lp, _gauss_kern_2d,
                            osf_r=_osf_r,
                        )

                pm.pop('ph_grid', None)
                bp = sio.loadmat(bpname)
                bperp_mat = bp['bperp_mat'][self.ix, :]
                del bp

                _ifg_index_arr = np.array(ifg_index, dtype=int)
                if _ifg_index_arr.size == 0:
                    raise RuntimeError(
                        "ifg_index is empty after drop_ifg_index — check parms / ps.n_ifg"
                    )

                # --- Vectorized batch topofit (replaces per-pixel loop) ---
                _ph_patch2_batch = ph * np.conj(ph_patch2)                  # (n_ps, n_ifg)
                # MATLAB ps_select: sum(psdph==0)==0 on full psdph before topofit(psdph(ifg_index)).
                # Here we only require non-zero |psdph| on IFGs in ifg_index: columns listed in
                # drop_ifg_index are still present in ph/ph_grid but are excluded from topofit and
                # are often zero — requiring them would reject ~all pixels (see StaMPS drop_ifg).
                # Floor: float32 products of two ~unit phasors can sit ~1e-7–1e-5; 1e-10 is too tight.
                _sm_eps = np.float32(1e-6)
                _p2_ifg = _ph_patch2_batch[:, _ifg_index_arr]
                _valid_mask = np.all(np.isfinite(_p2_ifg) & (np.abs(_p2_ifg) > _sm_eps), axis=1)
                if len(_ifg_index_arr) != ph.shape[1]:
                    print(f'      [DEBUG] validity uses {len(_ifg_index_arr)}/{ph.shape[1]} IFGs (excludes drop_ifg_index)')
                else:
                    print(f'      [DEBUG] validity uses all {ph.shape[1]} IFGs (drop_ifg_index empty — subset rule unchanged)')
                _invalid_idx = np.where(~_valid_mask)[0]
                _valid_idx = np.where(_valid_mask)[0]
                _n_invalid_smooth = int(len(_invalid_idx))
                _row_any_nan_p2 = np.any(~np.isfinite(_p2_ifg), axis=1)
                _n_rows_any_nan = int(np.sum(_row_any_nan_p2))
                if _n_invalid_smooth > 0 and n_ps > 0:
                    _vr = float(np.mean(_valid_mask))
                    if _vr < 0.2:
                        print(
                            f'      [DEBUG] rows with any NaN/Inf in psdph (ifg_index): '
                            f'{_n_rows_any_nan}/{n_ps}'
                        )
                        _n_ph_bad = int(np.sum(np.any(~np.isfinite(ph), axis=1)))
                        _n_p2_bad = int(np.sum(np.any(~np.isfinite(ph_patch2), axis=1)))
                        print(
                            f'      [DEBUG] rows with any NaN/Inf in ph: {_n_ph_bad}, '
                            f'in ph_patch2: {_n_p2_bad}'
                        )
                        _abs_inv = np.abs(_p2_ifg[~_valid_mask]).ravel()
                        _s_fin = _abs_inv[np.isfinite(_abs_inv)]
                        if _s_fin.size > 0:
                            _take = min(_s_fin.size, 2_000_000)
                            _t = _s_fin[:_take]
                            print(
                                '      [DEBUG] invalid |psdph| (finite values only): '
                                f'min={np.min(_t):.2e} p50={np.percentile(_t, 50):.2e} '
                                f'p90={np.percentile(_t, 90):.2e} '
                                f'(eps={_sm_eps:.1e}; valid_frac={_vr:.1%})'
                            )
                        else:
                            print(
                                '      [DEBUG] invalid |psdph|: no finite values in invalid '
                                f'(likely all-NaN/Inf rows; eps={_sm_eps:.1e}; valid_frac={_vr:.1%})'
                            )

                K_ps2[_invalid_idx, 0]   = np.nan
                C_ps2[_invalid_idx, 0]   = np.nan
                coh_ps2[_invalid_idx, 0] = np.nan

                if len(_valid_idx) > 0:
                    _abs_b = np.abs(_ph_patch2_batch[_valid_idx].astype(np.complex128))
                    _cpx_n = _ph_patch2_batch[_valid_idx].astype(np.complex128) / np.where(_abs_b > 0, _abs_b, 1.0)
                    _cpx_sel   = _cpx_n[:, _ifg_index_arr]
                    _bperp_sel = bperp_mat[_valid_idx][:, _ifg_index_arr].astype(np.float64)

                    _n_trials = int(np.ceil(8 * pm['n_trial_wraps'][0][0])) * 2
                    try:
                        import psutil as _psu
                        _avail_gb = _psu.virtual_memory().available / (1024 ** 3)
                    except Exception:
                        _avail_gb = 4.0
                    _topofit_batch = max(50, min(500, int(_avail_gb * 0.15 * 1024**3 / max(len(_ifg_index_arr) * _n_trials * 16, 1))))

                    if self._gpu_device is not None:
                        print(f'   -> Re-estimating coherence: {len(_valid_idx)} pixels (hybrid CPU+GPU, device={self._gpu_device})')
                        K0_b, C0_b, coh0_b, phres_b = self._ps_topofit_batch_hybrid(
                            _cpx_sel, _bperp_sel, pm['n_trial_wraps'][0][0],
                            self._gpu_device, gpu_mini_batch=_topofit_batch,
                        )
                    else:
                        print(f'   -> Re-estimating coherence: {len(_valid_idx)} pixels (CPU batch={_topofit_batch})')
                        K0_b, C0_b, coh0_b, phres_b = self._ps_topofit_batch(
                            _cpx_sel, _bperp_sel, pm['n_trial_wraps'][0][0], mini_batch=_topofit_batch
                        )
                    K_ps2[_valid_idx, 0]   = K0_b
                    C_ps2[_valid_idx, 0]   = C0_b
                    coh_ps2[_valid_idx, 0] = coh0_b
                    ph_res2[np.ix_(_valid_idx, _ifg_index_arr)] = np.angle(phres_b)
                    _n_nan_topofit = int(np.sum(np.isnan(coh0_b)))
                else:
                    _n_nan_topofit = 0

            else:
                sl = sio.loadmat(selectname)
                self.ix = sl['ix']
                coh_ps2 = sl['coh_ps2']
                K_ps2 = sl['K_ps2']
                C_ps2 = sl['C_ps2']
                ph_res2 = sl['ph_res2']
                ph_patch2 = sl['ph_patch2']

            pm['coh_ps'][self.ix] = coh_ps2
            hist_counts, D_A_mean = _build_da_histogram(D_A, D_A_max, pm['coh_ps'])
            min_coh = _derive_min_coh(hist_counts)

            nonnanix = ~np.isnan(min_coh)
            if sum(nonnanix.flatten()) < 1:
                coh_thresh = np.array([0.3])
                coh_thresh_coeffs = np.array([])
            else:
                min_coh = min_coh[nonnanix]
                D_A_mean = D_A_mean[nonnanix]
                if min_coh.shape[0] > 1:
                    coh_thresh_coeffs = np.polyfit(D_A_mean.flatten(), min_coh.flatten(), 1)
                    if coh_thresh_coeffs[0] > 0:
                        coh_thresh = np.polyval(coh_thresh_coeffs, D_A[self.ix])
                    else:
                        coh_thresh = np.polyval(coh_thresh_coeffs, 0.35)
                        coh_thresh_coeffs = np.array([])
                else:
                    coh_thresh = min_coh
                    coh_thresh_coeffs = np.array([])

            coh_thresh = np.array(coh_thresh, ndmin=1)
            coh_thresh[coh_thresh < 0] = 0
            print(f'   -> Reestimation gamma threshold: {np.amin(coh_thresh)} at D_A={np.amin(D_A_mean)} to {np.amax(coh_thresh)} at D_A={np.amax(D_A_mean)}')

            # Calculate final selection, protecting forced points
            bperp_range = np.amax(bperp) - np.amin(bperp)
            forced_tag_subset = ps['forced_tag'].flatten()[self.ix]
            # Flatten everything to avoid broadcasting errors
            coh_ps2_flat = coh_ps2.flatten()
            coh_thresh_flat = coh_thresh.flatten()
            K_ps_subset = pm['K_ps'][self.ix].flatten()
            K_ps2_flat = K_ps2.flatten()

            # --- Diagnostics ---
            _n_nan_coh    = int(np.sum(np.isnan(coh_ps2_flat)))
            _n_low_coh    = int(np.sum(~np.isnan(coh_ps2_flat) & (coh_ps2_flat <= coh_thresh_flat)))
            _k_tol        = 2 * np.pi / bperp_range
            _k_diff       = np.abs(K_ps_subset - K_ps2_flat)
            _n_k_fail     = int(np.sum(~np.isnan(_k_diff) & (_k_diff >= _k_tol)))
            _n_both_fail  = int(np.sum(~np.isnan(coh_ps2_flat) & (coh_ps2_flat <= coh_thresh_flat)
                                       & ~np.isnan(_k_diff) & (_k_diff >= _k_tol)))
            print(f'      [DEBUG] bperp_range={bperp_range:.2f} m  K_tol={_k_tol:.4f} rad/m')
            print(f'      [DEBUG] rows with |ph*conj(ph_patch2)|<=eps or non-finite: {_n_invalid_smooth}')
            print(f'      [DEBUG] coh_ps2 NaN after topofit (among valid rows): {_n_nan_topofit}')
            print(f'      [DEBUG] coh_ps2 NaN (total):                     {_n_nan_coh}')
            print(f'      [DEBUG] coh_ps2 <= coh_thresh:           {_n_low_coh}')
            print(f'      [DEBUG] |K - K2| >= K_tol:               {_n_k_fail}')
            print(f'      [DEBUG] both low-coh AND K-fail:         {_n_both_fail}')
            if not np.isnan(coh_ps2_flat).all():
                _valid_coh = coh_ps2_flat[~np.isnan(coh_ps2_flat)]
                print(f'      [DEBUG] coh_ps2 (valid) min={_valid_coh.min():.3f} mean={_valid_coh.mean():.3f} max={_valid_coh.max():.3f}')
            # --- End diagnostics ---

            keep_ix = (coh_ps2_flat > coh_thresh_flat) & (np.abs(K_ps_subset - K_ps2_flat) < 2 * np.pi / bperp_range)
            keep_ix = keep_ix | (forced_tag_subset == 1)

            del pm
            print(f'      -> {np.sum(keep_ix)} PS selected after re-estimation (protected points exempt)')
        else:
            pm.pop('ph_grid', None)
            ph_patch2 = pm['ph_patch'][self.ix, :]
            ph_res2 = pm['ph_res'][self.ix, :]
            K_ps2 = pm['K_ps'][self.ix]
            C_ps2 = pm['C_ps'][self.ix]
            coh_ps2 = pm['coh_ps'][self.ix]
            keep_ix = np.ones(len(self.ix), dtype=bool)

        if not os.path.exists(os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat')):
            stamps_step_no_ps = np.zeros((5, 1))
        else:
            stamps_step_no_ps = sio.loadmat(os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat'))['stamps_step_no_ps']
            stamps_step_no_ps[2:] = 0
        
        if np.sum(keep_ix) == 0:
            print(' -> No PS points left. Updating the stamps log for this\n')
            stamps_step_no_ps[2] = 1
        sio.savemat(os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat'), {'stamps_step_no_ps': stamps_step_no_ps})
        
        sio.savemat(os.path.join(self.current_result, self.patch_dir, selectname),
                    {'ix': self.ix,
                     'keep_ix': keep_ix,
                     'ph_patch2': ph_patch2,
                     'ph_res2': ph_res2,
                     'K_ps2': K_ps2,
                     'C_ps2': C_ps2,
                     'coh_ps2': coh_ps2,
                     'coh_thresh': coh_thresh, 
                     'coh_thresh_coeffs': coh_thresh_coeffs,
                     'clap_alpha': self.clap_alpha,
                     'clap_beta': self.clap_beta,
                     'n_win': self.n_win,
                     'max_percent_rand': self.max_percent_rand,
                     'gamma_stdev_reject': gamma_stdev_reject,
                     'small_baseline_flag': small_baseline_flag,
                     'ifg_index': ifg_index})
        
    ########## Weed PS ##########
    
    def _ps_weed(self, all_da_flag=False, no_weed_adjacent=False, no_weed_noisy=False, use_triangle=False):
        print(f'   -> Weeding PS')
        if all_da_flag is None:
            all_da_flag = False

        self.parms.load()
        time_win = self.parms.get('weed_time_win')
        weed_standard_dev = self.parms.get('weed_standard_dev')
        weed_max_noise = self.parms.get('weed_max_noise')
        weed_zero_elevation = self.parms.get('weed_zero_elevation')
        weed_neighbours = self.parms.get('weed_neighbours')
        drop_ifg_index = self.parms.get('drop_ifg_index')
        small_baseline_flag = self.parms.get('small_baseline_flag')

        if weed_neighbours == 'y':
            no_weed_adjacent = False
        else:
            no_weed_adjacent = True

        if weed_standard_dev >= np.pi and weed_max_noise >= np.pi:
            no_weed_noisy = True
        else:
            no_weed_noisy = False
        
        self._update_psver(1, self.patch_dir)
        psname = f'{self.current_result}/{self.patch_dir}/step1/ps{self.psver}.mat'
        pmname = f'{self.current_result}/{self.patch_dir}/step2/pm{self.psver}.mat'
        phname = f'{self.current_result}/{self.patch_dir}/step1/ph{self.psver}.mat'
        selectname = f'{self.current_result}/{self.patch_dir}/step3/select{self.psver}.mat'
        hgtname = f'{self.current_result}/{self.patch_dir}/step1/hgt{self.psver}.mat'
        laname = f'{self.current_result}/{self.patch_dir}/step1/la{self.psver}.mat'
        incname = f'{self.current_result}/{self.patch_dir}/step1/inc{self.psver}.mat'
        bpname = f'{self.current_result}/{self.patch_dir}/step1/bp{self.psver}.mat'
        psothername = 'ps_other'
        pmothername = 'pm_other'
        selectothername = 'select_other'
        hgtothername = 'hgt_other'
        laothername = 'la_other'
        incothername = 'inc_other'
        bpothername = 'bp_other'

        ps = sio.loadmat(psname)
        ifg_index = []
        for idx in range(len(ps['day'][0])):
            if not (idx + 1) in drop_ifg_index:
                ifg_index.append(idx)

        sl = sio.loadmat(selectname)

        if os.path.exists(phname):
            phin = sio.loadmat(phname)
            ph = phin['ph']
            del phin
        else:
            ph = ps['ph']

        day = ps['day'][0]
        bperp = ps['bperp'][0]

        if 'keep_ix' in sl:
            keep_ix = sl['keep_ix'].astype(bool)
            ix2 = sl['ix'][0][keep_ix.flatten()]
            K_ps2 = sl['K_ps2'][:, 0][keep_ix.flatten()]
            C_ps2 = sl['C_ps2'][:, 0][keep_ix.flatten()]
            coh_ps2 = sl['coh_ps2'][:, 0][keep_ix.flatten()]
        else:
            ix2 = sl['ix2'][0]
            K_ps2 = sl['K_ps2'][0]
            C_ps2 = sl['C_ps2'][0]
            coh_ps2 = sl['coh_ps2'][0]

        ij2 = ps['ij'][ix2, :]
        xy2 = ps['xy'][ix2, :]
        ph2 = ph[ix2, :]
        lonlat2 = ps['lonlat'][ix2, :]
        forced_tag2 = ps['forced_tag'].flatten()[ix2]

        pm = sio.loadmat(pmname)
        ph_patch2 = pm['ph_patch'][ix2, :]
        if 'ph_res2' in sl:
            ph_res2 = sl['ph_res2'][keep_ix.flatten(), :]
        else:
            ph_res2 = np.array([])
        del pm
        del sl
        del ph
        if 'ph' in ps:
            ps.pop('ph')

        for field in ['xy', 'ij', 'lonlat', 'sort_ix']:
            ps.pop(field, None)

        if all_da_flag:
            pso = sio.loadmat(psothername)
            slo = sio.loadmat(selectothername)
            ix_other = slo['ix_other']
            n_ps_other = np.sum(ix_other)
            K_ps_other2 = pso['K_ps_other'][ix_other]
            C_ps_other2 = pso['C_ps_other'][ix_other]
            coh_ps_other2 = pso['coh_ps_other'][ix_other]
            ph_res_other2 = pso['ph_res_other'][ix_other, :]
            ij2 = np.concatenate((ij2, pso['ij_other'][ix_other, :]), axis=0)
            xy2 = np.concatenate((xy2, pso['xy_other'][ix_other, :]), axis=0)
            ph2 = np.concatenate((ph2, pso['ph_other'][ix_other, :]), axis=0)
            lonlat2 = np.concatenate((lonlat2, pso['lonlat_other'][ix_other, :]), axis=0)

            del pso
            del slo

            pmo = sio.loadmat(pmothername)
            ph_patch_other2 = pmo['ph_patch_other'][ix_other, :]
            del pmo

            K_ps2 = np.concatenate((K_ps2, K_ps_other2), axis=0)
            C_ps2 = np.concatenate((C_ps2, C_ps_other2), axis=0)
            coh_ps2 = np.concatenate((coh_ps2, coh_ps_other2), axis=0)
            ph_patch2 = np.concatenate((ph_patch2, ph_patch_other2), axis=0)
            ph_res2 = np.concatenate((ph_res2, ph_res_other2), axis=0)
            # Add zeros for forced_tag for other points
            forced_tag2 = np.concatenate((forced_tag2, np.zeros((n_ps_other, 1), dtype=forced_tag2.dtype)), axis=0)
        else:
            n_ps_other = 0

        if os.path.exists(hgtname):
            ht = sio.loadmat(hgtname)
            hgt = ht['hgt'][ix2]
            del ht
            if all_da_flag:
                hto = sio.loadmat(hgtothername)
                hgt = np.concatenate((hgt, hto['hgt_other'][ix_other]), axis=0)
                del hto

        n_ps_low_D_A = len(ix2)
        n_ps = n_ps_low_D_A + n_ps_other
        ix_weed = np.ones((n_ps, 1), dtype=bool)
        print(f'      -> {n_ps_low_D_A} low D_A PS, {n_ps_other} high D_A PS')

        if n_ps < 4:
            print(f"      -> Warning: Only {n_ps} PS. Skipping weeding (need at least 4 points for triangulation).")
            _nf = int(np.sum(forced_tag2.flatten() == 1))
            if _nf > 0:
                print(
                    f"      [DEBUG] step4 forced_tag: {_nf}/{_nf} survived (weeding skipped, n_ps={n_ps}; "
                    f"patch {self.patch_dir})"
                )
            # Save minimal ps_weed.mat to allow Step 5+ to run
            save_dict = {
                'ph_patch2': ph_patch2, 'ph_res2': ph_res2, 'coh_ps2': coh_ps2,
                'K_ps2': K_ps2, 'C_ps2': C_ps2, 'forced_tag2': forced_tag2,
                'ij2': ij2, 'xy2': xy2, 'ph2': ph2, 'lonlat2': lonlat2, 'ix_weed': ix_weed
            }
            if 'hgt' in locals(): save_dict['hgt'] = hgt
            sio.savemat(os.path.join(self.current_result, self.patch_dir, 'step4/ps_weed.mat'), save_dict)
            return
        
        if no_weed_adjacent == False:
            print('      -> Removing adjacent PS')
            ij_shift = ij2[:, 1:3] + (np.array([2, 2]) - np.min(ij2[:, 1:3], axis=0))
            neigh_ix = np.zeros((int(np.max(ij_shift[:, 0])) + 2, int(np.max(ij_shift[:, 1])) + 2), dtype=int)
            miss_middle = np.ones((3, 3), dtype=bool)
            miss_middle[1, 1] = False

            for i in tqdm(range(n_ps), desc='         -> Generating neighbour matrix', unit=' ps'):
                neigh_this = neigh_ix[int(ij_shift[i, 0]-1):int(ij_shift[i, 0] + 2), int(ij_shift[i, 1]-1):int(ij_shift[i, 1] + 2)]
                neigh_this[(neigh_this == 0) & miss_middle] = i
                neigh_ix[int(ij_shift[i, 0]-1):int(ij_shift[i, 0] + 2), int(ij_shift[i, 1]-1):int(ij_shift[i, 1] + 2)] = neigh_this
            
            neigh_ps = [[] for _ in range(n_ps)]
            for i in tqdm(range(n_ps), desc='         -> Finding neighbours', unit=' ps'):
                my_neigh_ix = neigh_ix[int(ij_shift[i, 0]), int(ij_shift[i, 1])]
                if my_neigh_ix != 0:
                    neigh_ps[my_neigh_ix].append(i)

            del neigh_ix
            for i in tqdm(range(n_ps), desc='         -> Select best PS', unit=' ps'):
                if len(neigh_ps[i]) > 0:
                    same_ps = [i]
                    i2 = 0
                    while i2 < len(same_ps):
                        ps_i = same_ps[i2]
                        same_ps.extend(neigh_ps[ps_i])
                        neigh_ps[ps_i] = []
                        i2 += 1
                    
                    same_ps = np.sort(np.unique(same_ps))
                    # Protect forced points: if any in group is forced, prioritize it
                    forced_in_group = forced_tag2[same_ps].flatten() != 0
                    if np.any(forced_in_group):
                        # Keep the first forced point found (or keep all forced if preferred, but usually we just want to protect the CR)
                        # To be safe, let's keep all forced points in the group and only weed non-forced ones
                        # Actually, usually there's only one CR at a location.
                        # Let's mark all non-forced ones in this group for weeding
                        ix_weed[same_ps[~forced_in_group]] = False
                    else:
                        # Neighbours in a blob often share nearly the same coherence; argmax alone is
                        # order-dependent. Prefer max coh, then smallest PS index (stable, reproducible).
                        coh_s = coh_ps2[same_ps].reshape(-1)
                        high_coh_idx = int(np.lexsort((same_ps, -coh_s))[0])
                        low_coh_idx = np.ones(same_ps.shape[0], dtype=bool)
                        low_coh_idx[high_coh_idx] = False
                        ix_weed[same_ps[low_coh_idx]] = False

            print(f'         -> {np.sum(ix_weed)} PS kept after dropping adjacent pixels')

        if weed_zero_elevation == 'y' and hgt in locals():
            sea_ix = np.asarray(hgt < 1e-6).reshape(-1)
            forced_f = (forced_tag2.flatten() != 0)
            # Do not drop forced (points.csv) PS for zero elevation / sea mask
            sea_drop = sea_ix & (~forced_f)
            ix_weed_flat = ix_weed.flatten()
            ix_weed_flat[sea_drop] = False
            ix_weed = ix_weed_flat.reshape(-1, 1)
            print(f'      -> {np.sum(ix_weed)} PS kept after weeding zero elevation')

        # Forced PS must remain in the triangulation / noise set (survive step 4)
        ix_weed = (ix_weed.flatten() | (forced_tag2.flatten() != 0)).reshape(-1, 1)

        xy_weed = xy2[ix_weed.flatten(), :]
        # Match StaMPS ps_weed.m / TSX port: drop non-adjacent PS that share identical xy
        # columns (geocode duplicates); keep highest coherence, unless forced (then drop non-forced only).
        if xy_weed.shape[0] > 0:
            ix_weed_num = np.flatnonzero(ix_weed.flatten())
            _, group_labels = np.unique(xy_weed[:, 1:3], axis=0, return_inverse=True)
            group_sizes = np.bincount(group_labels)
            dup_group_ids = np.flatnonzero(group_sizes > 1)
            n_removed_dup = 0
            if dup_group_ids.size > 0:
                coh_flat = coh_ps2.flatten()
                forced_flat = forced_tag2.flatten()
                for g in tqdm(dup_group_ids, desc='      -> Removing duplicate PS', unit=' grp'):
                    in_group = np.flatnonzero(group_labels == g)
                    glob = ix_weed_num[in_group]
                    forced_g = forced_flat[glob] != 0
                    if np.any(forced_g):
                        to_drop = glob[~forced_g]
                    else:
                        # Same coh on duplicate xy is common; pick max coh then min PS index (stable).
                        gsort = np.sort(glob)
                        cg = coh_flat[gsort]
                        best = int(gsort[np.lexsort((gsort, -cg))[0]])
                        to_drop = glob[glob != best]
                    if to_drop.size > 0:
                        ix_weed[to_drop] = False
                        n_removed_dup += int(to_drop.size)
            if n_removed_dup > 0:
                print(f'         -> {n_removed_dup} PS with duplicate coordinates removed')
                xy_weed = xy2[ix_weed.flatten(), :]

        # Near-duplicate xy (~0.5–1 m): exact match above misses slightly different local coords with same coh.
        # Local xy columns 1:2 are km; optional single-linkage merge within weed_proximity_m (meters).
        weed_proximity_m = float(self.parms.get('weed_proximity_m', 0) or 0)
        if weed_proximity_m > 0:
            xy_weed = xy2[ix_weed.flatten(), :]
            if xy_weed.shape[0] > 1:
                ix_weed_num = np.flatnonzero(ix_weed.flatten())
                pts = np.ascontiguousarray(xy_weed[:, 1:3], dtype=np.float64)
                r_km = weed_proximity_m / 1000.0
                tree = cKDTree(pts)
                pairs = tree.query_pairs(r=r_km, p=2, output_type='ndarray')
                nloc = pts.shape[0]
                if pairs.size > 0:
                    parent = np.arange(nloc, dtype=np.int32)

                    def uf_find(x):
                        while parent[x] != x:
                            parent[x] = parent[parent[x]]
                            x = parent[x]
                        return int(x)

                    def uf_union(a, b):
                        ra, rb = uf_find(a), uf_find(b)
                        if ra != rb:
                            parent[ra] = rb

                    for a, b in pairs:
                        uf_union(int(a), int(b))
                    root = np.array([uf_find(i) for i in range(nloc)], dtype=np.int32)
                    buckets = {}
                    for i in range(nloc):
                        r = int(root[i])
                        buckets.setdefault(r, []).append(i)
                    coh_flat = coh_ps2.flatten()
                    forced_flat = forced_tag2.flatten()
                    n_removed_prox = 0
                    for members in buckets.values():
                        if len(members) < 2:
                            continue
                        locs = np.array(members, dtype=np.int64)
                        glob = ix_weed_num[locs]
                        forced_g = forced_flat[glob] != 0
                        if np.any(forced_g):
                            to_drop = glob[~forced_g]
                        else:
                            gsort = np.sort(glob)
                            cg = coh_flat[gsort]
                            best = int(gsort[np.lexsort((gsort, -cg))[0]])
                            to_drop = glob[glob != best]
                        if to_drop.size > 0:
                            ix_weed[to_drop] = False
                            n_removed_prox += int(to_drop.size)
                    if n_removed_prox > 0:
                        print(
                            f'         -> {n_removed_prox} PS removed (proximity ≤ {weed_proximity_m:g} m, local xy)'
                        )
                    xy_weed = xy2[ix_weed.flatten(), :]

        n_ps = len(xy_weed)
        ix_weed2 = np.ones((n_ps, 1), dtype=bool)
        ix_weed2[:, 0] = True

        ps_std = np.zeros((n_ps, 1))
        ps_max = np.zeros((n_ps, 1))

        if n_ps != 0 and no_weed_noisy == False:
            try:
                base_dir = self.config["processing_parameters"]["current_result"]
                if not 'process' in base_dir:
                    base_dir += '/process' 
                nodename = os.path.join(base_dir, self.patch_dir, 'step4', 'psweed.1.node')
                # Write .node file, matching MATLAB 1-based and float output
                with open(nodename, 'w') as fid:
                    fid.write(f"{n_ps} 2 0 0\n")
                    for i in range(n_ps):
                        # MATLAB uses 1-based indexing and writes as floats.
                        fid.write(f"{i} {xy_weed[i, 1]:.7f} {xy_weed[i, 2]:.7f}\n")
                # Call triangle; save log in triangle_weed.log (match ps_weed.m logic)
                triangle_log = os.path.join(base_dir, self.patch_dir, 'step4', 'triangle_weed.log')
                ret = _triangle_run_exe(self.triangle_path, nodename, triangle_log)
                if ret != 0:
                    raise RuntimeError("triangle command failed")
                os.chdir(self.config["processing_parameters"]["current_result"])
                # Read .edge file (step4/psweed.2.edge)
                edge_fname = os.path.join(base_dir, self.patch_dir, 'step4', 'psweed.2.edge')
                with open(edge_fname, 'r') as fid:
                    header = fid.readline()
                    header_vals = [int(val) for val in header.strip().split()]
                    N = header_vals[0]
                    edgs = []
                    for _ in range(N):
                        parts = fid.readline().strip().split()
                        # MATLAB code: edgs(i,:)=str2num(fgetl(fid));
                        edgs.append([int(x) for x in parts])
                edgs = np.array(edgs)
                # Select columns 1 and 2 from MATLAB (2:3 zero-based = 1:3 in Python)
                edgs = edgs[:, 1:3]
                n_edge = edgs.shape[0]
                if n_edge != N:
                    raise RuntimeError('missing lines in psweed.2.edge')
            except Exception as _tri_e:
                print(f"      -> triangle edge read failed ({_tri_e}); using scipy Delaunay for weeding graph")
                # xy_weed is (n, 3); columns 1:2 match MATLAB xy(:,2:3)
                points = xy_weed[:, 1:3]
                delaunay = Delaunay(points)
                triangles = delaunay.simplices
                edges = set()
                for tri in triangles:
                    edges.update([
                        tuple(sorted((tri[0], tri[1]))),
                        tuple(sorted((tri[1], tri[2]))),
                        tuple(sorted((tri[2], tri[0])))
                    ])
                edgs = np.array(list(edges))

            n_edge = edgs.shape[0]
            # Calculate phase for weeded points with proper array shapes
            K_ps_weeded = K_ps2[ix_weed.flatten()].reshape(-1, 1)  # Ensure 2D array
            bperp_reshaped = bperp.reshape(1, -1)  # Ensure 2D array
            ph_weed = ph2[ix_weed.flatten(), :] * np.exp(-1j * (K_ps_weeded @ bperp_reshaped))
            ph_weed /= np.abs(ph_weed)
            
            if small_baseline_flag != 'y':
                ph_weed[:, ps['master_ix'][0][0]] = np.exp(1j * C_ps2[ix_weed.flatten()].flatten())
            
            edge_std = np.zeros((n_edge, 1))
            edge_max = np.zeros((n_edge, 1))
            dph_space = ph_weed[edgs[:, 1], :] * np.conj(ph_weed[edgs[:, 0], :])
            dph_space = dph_space[:, ifg_index]
            n_use = len(ifg_index)
            
            for i in range(len(drop_ifg_index)):
                print(f"      -> Dropping IFG {drop_ifg_index[i]} from noise estimation")

            if small_baseline_flag != 'y':
                print("      -> Estimating noise for all arcs...")
                # (n_use, n_use) Gaussian weight matrix, normalized per row
                days_use = day[ifg_index].astype(np.float64)
                time_diff_mat = days_use[:, None] - days_use[None, :]
                W_mat = np.exp(-(time_diff_mat**2) / (2.0 * time_win**2))
                W_mat /= W_mat.sum(axis=1, keepdims=True)

                G_all = np.concatenate(
                    [
                        np.ones((n_use, n_use, 1), dtype=np.float64),
                        time_diff_mat[:, :, np.newaxis],
                    ],
                    axis=2,
                )
                W_sqrt_all = np.sqrt(W_mat)
                G_w_all = G_all * W_sqrt_all[:, :, None]
                GwTGw_all = np.einsum('ijk,ijl->ikl', G_w_all, G_w_all)
                GwT_all = G_w_all.transpose(0, 2, 1)

                W_loo = W_mat.copy()
                np.fill_diagonal(W_loo, 0.0)
                row_sums_loo = W_loo.sum(axis=1, keepdims=True)
                nz = row_sums_loo.flatten() > 0
                W_loo[nz] /= row_sums_loo[nz]
                W_loo[~nz] = W_mat[~nz]

                dph_smooth, dph_smooth2 = _ps_weed_arc_noise_smooth(
                    dph_space, W_mat, W_loo, G_all, W_sqrt_all, GwTGw_all, GwT_all
                )
                dph_noise = np.angle(dph_space * np.conj(dph_smooth))
                dph_noise2 = np.angle(dph_space * np.conj(dph_smooth2))
                ifg_var = np.var(dph_noise2, axis=0, ddof=0)
                ifg_var[ifg_var == 0] = 1e-6
                
                W = np.diag(1.0 / ifg_var)  # (n_ifg, n_ifg)
                G = bperp[ifg_index][:, None]   # (n_ifg, 1)
                
                # Estimate arc DEM error (K) using WLS
                GTWG = G.T @ W @ G
                GTWd = G.T @ W @ dph_noise.T
                K = np.linalg.solve(GTWG, GTWd).T # (n_edge, 1)
                
                dph_noise = dph_noise - K @ bperp[ifg_index][None, :]
                edge_std = np.std(dph_noise, axis=1, ddof=0)
                edge_max = np.amax(np.abs(dph_noise), axis=1)
                del dph_space, dph_smooth, dph_smooth2, dph_noise2, dph_noise
            else:
                # SBAS branch - estimate arc DEM error directly from phasors/angles
                print("      -> Estimating arc DEM error for small baselines...")
                ifg_ph_space = np.angle(dph_space)
                ifg_var = np.var(ifg_ph_space, axis=0, ddof=0)
                ifg_var[ifg_var == 0] = 1e-6
                
                W = np.diag(1.0 / ifg_var)
                G = bperp[ifg_index][:, None]
                
                GTWG = G.T @ W @ G
                GTWd = G.T @ W @ ifg_ph_space.T
                K = np.linalg.solve(GTWG, GTWd).T # (n_edge, 1)
                
                dph_noise = ifg_ph_space - K @ bperp[ifg_index][None, :]
                edge_std = np.std(dph_noise, axis=1, ddof=0)
                edge_max = np.amax(np.abs(dph_noise), axis=1)
                del dph_space, ifg_ph_space, dph_noise

            print("      -> Estimating max noise for all pixels...")
            ps_std = np.full(n_ps, np.inf, dtype=np.float32)
            ps_max = np.full(n_ps, np.inf, dtype=np.float32)

            for i in range(n_edge):
                ps_std[edgs[i]] = np.min([ps_std[edgs[i]], [edge_std[i], edge_std[i]]], axis=0)
                ps_max[edgs[i]] = np.min([ps_max[edgs[i]], [edge_max[i], edge_max[i]]], axis=0)
            ix_weed2 = (ps_std < weed_standard_dev) & (ps_max < weed_max_noise)
            # Protect forced points in ix_weed2 (which corresponds to points currently in ix_weed)
            forced_in_ix_weed = forced_tag2[ix_weed.flatten()].flatten() == 1
            ix_weed2 = ix_weed2 | forced_in_ix_weed
            
            ix_weed[ix_weed.flatten()] = ix_weed2.reshape(-1, 1)
            # Belt-and-suspenders: forced points always survive noisy-pixel weeding
            ix_weed = (ix_weed.flatten() | (forced_tag2.flatten() != 0)).reshape(-1, 1)
            n_ps = np.sum(ix_weed)
            print(f"      -> {n_ps} PS kept after dropping noisy pixels (protected points exempt)")

        n_forced_in = int(np.sum(forced_tag2.flatten() == 1))
        if n_forced_in > 0:
            n_forced_kept = int(np.sum(forced_tag2[ix_weed.flatten()].flatten() == 1))
            _nps = int(np.sum(ix_weed))
            if n_forced_kept < n_forced_in:
                print(
                    f"      [DEBUG] step4 forced_tag: {n_forced_kept}/{n_forced_in} survived after weeding "
                    f"(patch {self.patch_dir}; n_ps={_nps}); "
                    f"{n_forced_in - n_forced_kept} removed (adjacent / zero-elevation / noise)"
                )
            else:
                print(
                    f"      [DEBUG] step4 forced_tag: {n_forced_kept}/{n_forced_in} survived after weeding "
                    f"(patch {self.patch_dir}; n_ps={_nps}) — all forced retained"
                )

        if not os.path.exists(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'no_ps_info.mat')):
            self.stamps_step_no_ps = np.zeros((5, 1))
        else:
            self.stamps_step_no_ps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'no_ps_info.mat'))['stamps_step_no_ps']
        
        if n_ps == 0:
            print('   -> No PS left. Updating the stamps log for this')
            self.stamps_step_no_ps[3] = 1
            
        self._save_ps_info()
            
        # Save the results
        weedname = f'{self.current_result}/{self.patch_dir}/step4/weed{self.psver}.mat'
        sio.savemat(weedname, {'ix_weed': ix_weed, 'ix_weed2': ix_weed2, 'ps_std': ps_std, 'ps_max': ps_max, 'ifg_index': ifg_index})

        coh_ps = coh_ps2[ix_weed.flatten()]
        K_ps = K_ps2[ix_weed.flatten()]
        C_ps = C_ps2[ix_weed.flatten()]
        ph_patch = ph_patch2[ix_weed.flatten(), :]
        if ph_res2.shape[1] > 0 :
            ph_res = ph_res2[ix_weed.flatten(), :]
        else:
            ph_res = ph_res2

        pmname = f'{self.current_result}/{self.patch_dir}/step4/pm{self.psver+1}.mat'
        sio.savemat(pmname, {'ph_patch': ph_patch, 'ph_res': ph_res, 'coh_ps': coh_ps, 'K_ps': K_ps, 'C_ps': C_ps})
        del ph_patch
        del ph_res
        del coh_ps
        del K_ps
        del C_ps
        del ph_patch2
        del ph_res2
        del coh_ps2
        del K_ps2
        del C_ps2

        ph2 = ph2[ix_weed.flatten(), :]
        ph = ph2
        phname = f'{self.current_result}/{self.patch_dir}/step4/ph{self.psver+1}.mat'
        sio.savemat(phname, {'ph': ph})
        del ph

        xy2 = xy2[ix_weed.flatten(), :]
        ij2 = ij2[ix_weed.flatten(), :]
        lonlat2 = lonlat2[ix_weed.flatten(), :]
        psname = f'{self.current_result}/{self.patch_dir}/step4/ps{self.psver+1}.mat'
        forced_tag_weeded = forced_tag2[ix_weed.flatten()].reshape(-1, 1)
        save_dict = {
            'xy': xy2,
            'ij': ij2,
            'lonlat': lonlat2,
            'n_ps': ph2.shape[0],
            'forced_tag': forced_tag_weeded,
        }
        # Add remaining keys from ps (forced_tag must match weeded n_ps)
        for key in ps.keys():
            if key not in ('xy', 'ij', 'lonlat', 'n_ps', 'forced_tag'):
                save_dict[key] = ps[key]
        sio.savemat(psname, save_dict)
        del ps
        del xy2
        del ij2
        del lonlat2

        if os.path.exists(hgtname):
            hgt = hgt[ix_weed]
            hgtname = f'{self.current_result}/{self.patch_dir}/step4/hgt{self.psver+1}.mat'
            sio.savemat(hgtname, {'hgt': hgt})
            del hgt

        if os.path.exists(laname):
            la = sio.loadmat(laname)
            la = la['la'].reshape(-1, 1)[ix2]
            if all_da_flag:
                laothername = f'{self.current_result}/{self.patch_dir}/step4/la_other{self.psver+1}.mat'
                lao = sio.loadmat(laothername)
                la = np.concatenate([la, lao['la_other'][ix_other]])
                del lao
            la = la[ix_weed]
            sio.savemat(f'{self.current_result}/{self.patch_dir}/step4/la{self.psver+1}.mat', {'la': la})
            del la

        if os.path.exists(incname):
            inc = sio.loadmat(incname)
            inc = inc['inc'][ix2]
            if all_da_flag:
                incothername = f'{self.current_result}/{self.patch_dir}/step4/inc_other{self.psver+1}.mat'
                inco = sio.loadmat(incothername)
                inc = np.concatenate([inc, inco['inc_other'][ix_other]])
                del inco
            inc = inc[ix_weed]
            sio.savemat(f'{self.current_result}/{self.patch_dir}/step4/inc{self.psver+1}.mat', {'inc': inc})
            del inc

        if os.path.exists(bpname):
            bp = sio.loadmat(bpname)
            bperp_mat = bp['bperp_mat'][ix2, :]
            del bp
            if all_da_flag:
                bpo = sio.loadmat(bpothername)
                bperp_mat = np.concatenate([bperp_mat, bpo['bperp_other'][ix_other, :]])
                del bpo
            bperp_mat = bperp_mat[ix_weed.flatten(), :]
            sio.savemat(f'{self.current_result}/{self.patch_dir}/step4/bp{self.psver+1}.mat', {'bperp_mat': bperp_mat})
            del bperp_mat

        if os.path.exists(f'{self.current_result}/{self.patch_dir}/step7/scla_smooth{self.psver+1}.mat'):
            os.remove(f'{self.current_result}/{self.patch_dir}/step7/scla_smooth{self.psver+1}.mat')
        if os.path.exists(f'{self.current_result}/{self.patch_dir}/step7/scla{self.psver+1}.mat'):
            os.remove(f'{self.current_result}/{self.patch_dir}/step7/scla{self.psver+1}.mat')
        if os.path.exists(f'{self.current_result}/{self.patch_dir}/step7/scla_smooth_sb{self.psver+1}.mat'):
            os.remove(f'{self.current_result}/{self.patch_dir}/step7/scla_smooth_sb{self.psver+1}.mat')
        if os.path.exists(f'{self.current_result}/{self.patch_dir}/step7/scla_sb{self.psver+1}.mat'):
            os.remove(f'{self.current_result}/{self.patch_dir}/step7/scla_sb{self.psver+1}.mat')
        if os.path.exists(f'{self.current_result}/{self.patch_dir}/step7/aps{self.psver+1}.mat'):
            os.remove(f'{self.current_result}/{self.patch_dir}/step7/aps{self.psver+1}.mat')
        if os.path.exists(f'{self.current_result}/{self.patch_dir}/step7/scn{self.psver+1}.mat'):
            os.remove(f'{self.current_result}/{self.patch_dir}/step7/scn{self.psver+1}.mat')

        self._update_psver(self.psver + 1, self.patch_dir)

    ########## Correct PS phase ##########
    
    def _ps_correct_phase(self):
        print("   -> Correcting PS phase for look angle error...")

        self._update_psver(2, self.patch_dir)
        psname = f'{self.current_result}/{self.patch_dir}/step4/ps{self.psver}.mat'
        phname = f'{self.current_result}/{self.patch_dir}/step4/ph{self.psver}.mat'
        pmname = f'{self.current_result}/{self.patch_dir}/step4/pm{self.psver}.mat'
        rcname = f'{self.current_result}/{self.patch_dir}/step5/rc{self.psver}.mat'
        bpname = f'{self.current_result}/{self.patch_dir}/step4/bp{self.psver}.mat'

        ps = sio.loadmat(psname)
        pm = sio.loadmat(pmname)
        bp = sio.loadmat(bpname)

        if os.path.exists(phname):
            ph = sio.loadmat(phname)['ph']
        else:
            ph = ps['ph']
            
        K_ps = pm['K_ps']

        if self.small_baseline_flag == 'y':
            # SBAS branch: Correction for all IFGs in the network
            if K_ps.ndim == 1:
                K_ps = K_ps.reshape(-1, 1)
            elif K_ps.shape[0] == 1 and K_ps.shape[1] > 1:
                K_ps = K_ps.T
            
            ph_rc = ph * np.exp(-1j * (K_ps * bp['bperp_mat']))
            sio.savemat(rcname, {'ph_rc': ph_rc})
            print(f"      -> Corrected {ph.shape[1]} SBAS interferograms.")
        else:
            # Single-master branch
            C_ps = pm['C_ps']
            # Reshape C_ps and K_ps to (n_ps, 1)
            if C_ps.ndim == 1:
                C_ps = C_ps.reshape(-1, 1)
            elif C_ps.shape[0] == 1 and C_ps.shape[1] > 1:
                C_ps = C_ps.T

            if K_ps.ndim == 1:
                K_ps = K_ps.reshape(-1, 1)
            elif K_ps.shape[0] == 1 and K_ps.shape[1] > 1:
                K_ps = K_ps.T
                
            master_ix = int(ps['master_ix'][0][0])
            bperp_mat = bp['bperp_mat']
            
            # Ensure bperp_mat is aligned with ph by inserting master if missing
            if bperp_mat.shape[1] == ph.shape[1] - 1:
                bperp_mat = np.hstack([
                    bperp_mat[:, :master_ix],
                    np.zeros((ph.shape[0], 1), dtype=np.float32),
                    bperp_mat[:, master_ix:]
                ])

            # Compute ph_rc (range-corrected phase)
            ph_rc = ph * np.exp(-1j * (K_ps * bperp_mat + C_ps))

            # Prepare ph_reref with ones at master index
            ph_patch = pm['ph_patch'].astype(np.complex64)
            if ph_patch.shape[1] == ph.shape[1]:
                ph_reref = ph_patch
            else:
                ph_reref = np.hstack([
                    ph_patch[:, :master_ix],
                    np.ones((ph.shape[0], 1), dtype=np.complex64), 
                    ph_patch[:, master_ix:]
                ])
            
            # Save to .mat file
            sio.savemat(rcname, {'ph_rc': ph_rc, 'ph_reref': ph_reref})
            print(f"      -> Corrected {ph.shape[1]} single-master interferograms.")

    ########## Merge patches ##########
    
    def _ps_merge_patches(self):
        print("   -> Merging patches...")
        self._update_psver(2)
        small_baseline_flag = self.parms.get('small_baseline_flag')
        grid_size = self.parms.get('merge_resample_size')
        merge_stdev = self.parms.get('merge_standard_dev')
        phase_accuracy = 10 * np.pi / 180 # minimum possible accuracy for a pixel
        min_weight = 1 / merge_stdev ** 2
        max_coh = np.abs(np.sum(np.exp(1j * np.random.randn(1000, 1) * phase_accuracy))) / 1000

        psname = f'step4/ps{self.psver}.mat'
        phname = f'step4/ph{self.psver}.mat'
        rcname = f'step5/rc{self.psver}.mat'
        pmname = f'step4/pm{self.psver}.mat'
        phuwname = f'step5/phuw{self.psver}.mat'
        sclaname = f'step5/scla{self.psver}.mat'
        sclasbname = f'step5/scla_sb{self.psver}.mat'
        scnname = f'step5/scn{self.psver}.mat'
        bpname = f'step4/bp{self.psver}.mat'
        laname = f'step4/la{self.psver}.mat'
        incname = f'step4/inc{self.psver}.mat'
        hgtname = f'step4/hgt{self.psver}.mat'
        
        if len(self.patch_dirs) > 1:
            if os.path.exists(f"{self.current_result.replace('process', 'input')}/patch.list"):
                with open(f"{self.current_result.replace('process', 'input')}/patch.list", 'r') as f:
                    dirname = [line.strip() for line in f.readlines()]
        else:
            dirname = [self.patch_dir]

        n_patch = len(dirname)
        remove_ix = np.array([], dtype=np.bool_)
        forced_merged = None

        for i in tqdm(range(n_patch), desc="      -> Processing patches"):    
            if not os.path.exists(f"{self.current_result}/{dirname[i]}"):
                continue
            self.ps = sio.loadmat(f"{self.current_result}/{dirname[i]}/{psname}")
            n_ps_patch = int(self.ps['n_ps'][0][0])
            if 'forced_tag' in self.ps:
                _ft = np.asarray(self.ps['forced_tag']).reshape(-1)
                forced_ps = (
                    _ft.astype(np.uint8)
                    if _ft.size == n_ps_patch
                    else np.zeros(n_ps_patch, dtype=np.uint8)
                )
            else:
                forced_ps = np.zeros(n_ps_patch, dtype=np.uint8)
            n_ifg = self.ps['n_ifg'][0][0]
            if 'n_image' in self.ps:
                n_image = self.ps['n_image'][0][0]
            else:
                n_image = self.ps['n_ifg'][0][0]
                
            patch_ij = open(f"{self.current_result}/{dirname[i]}/patch_noover.in", 'r').read().splitlines()
            patch_ij = [int(x) for x in patch_ij]
            ix = (
                (self.ps['ij'][:, 1] >= patch_ij[2] - 1) &
                (self.ps['ij'][:, 1] <= patch_ij[3] - 1) &
                (self.ps['ij'][:, 2] >= patch_ij[0] - 1) &
                (self.ps['ij'][:, 2] <= patch_ij[1] - 1)
            )
            ix = ix | (forced_ps == 1)
            if np.sum(ix) == 0:
                ix_no_ps = True
            else:
                ix_no_ps = False
            
            if grid_size == 0:
                ij = np.zeros_like(self.ps['ij'])[:, 1:]
                C, IA, IB = np.intersect1d(self.ps['ij'][ix, 1:], ij, return_indices=True)
                remove_ix = np.concatenate([remove_ix, IB])
                C, IA, IB = np.intersect1d(self.ps['ij'][:, 1:], ij, return_indices=True)
                ix_ex = np.ones(self.ps['n_ps'][0][0], dtype=np.bool_)
                ix_ex[IA] = False
                ix[ix_ex] = True
                
                # Update pixels coordinates
                ij = self.ps['ij'][ix, 1:3]
                lonlat = self.ps['lonlat'][ix]

                # Update phase
                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{phname}"):
                    phin = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{phname}")
                    ph_w = phin['ph']
                    del phin
                else:
                    ph_w = self.ps['ph']
                ph = ph_w[ix, :]
                rc = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{rcname}")
                ph_rc = rc['ph_rc'][ix,:]
                if small_baseline_flag != 'y':
                    ph_reref = rc['ph_reref'][ix,:]
                pm = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{pmname}")
                ph_patch = pm['ph_patch'][ix,:]
                if 'ph_res' in pm:
                    ph_res = pm['ph_res'][ix,:]
                if 'K_ps' in pm:
                    K_ps = pm['K_ps'].T[ix,:]
                if 'C_ps' in pm:
                    C_ps = pm['C_ps'].T[ix,:]
                if 'coh_ps' in pm:
                    coh_ps = pm['coh_ps'].T[ix,:]
                forced_merged = forced_ps[ix].reshape(-1, 1)
                bp = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{bpname}")
                bperp_mat = bp['bperp_mat'][ix,:]
                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{laname}"):
                    lain = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{laname}")
                    la = lain['la'].T[ix,:]
                
                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{incname}"):
                    incin = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{incname}")
                    inc = incin['inc'].T[ix,:]
            
                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{hgtname}"):
                    hgtin = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{hgtname}")
                    hgt = hgtin['hgt'].T[ix,:]

                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{phuwname}"):
                    phuw = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{phuwname}")
                    if not len(C) == 0:
                        ph_uw_diff = np.mean(phuw['ph_uw'][IA,:] - ph_uw[IB,:], axis=1)
                        if small_baseline_flag != 'y':
                            ph_uw_diff = np.round(ph_uw_diff / 2 / np.pi) * 2 * np.pi
                    else:
                        ph_uw_diff = np.zeros((1, phuw['ph_uw'].shape[1]))
                    ph_uw = phuw['ph_uw'][ix,:] - np.tile(ph_uw_diff, (sum(ix), 1))
                    del phuw
                else:
                    ph_uw = np.zeros((sum(ix), n_image), dtype=np.float32)
                    
                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{sclaname}"):
                    scla = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{sclaname}")
                    if not len(C) == 0:
                        ph_scla_diff = np.mean(scla['ph_scla'][IA,:] - ph_scla[IB,:])
                        K_ps_diff = np.mean(scla['K_ps_uw'][IA,:] - K_ps_uw[IB,:])
                        C_ps_diff = np.mean(scla['C_ps_uw'][IA,:] - C_ps_uw[IB,:])
                    else:
                        ph_scla_diff = np.zeros((1, phuw['ph_uw'].shape[1]))
                        K_ps_diff = 0
                        C_ps_diff = 0
                    ph_scla = scla['ph_scla'][ix,:] - np.tile(ph_scla_diff, (sum(ix), 1))
                    K_ps_uw = scla['K_ps_uw'][ix,:] - np.tile(K_ps_diff, (sum(ix), 1))
                    C_ps_uw = scla['C_ps_uw'][ix,:] - np.tile(C_ps_diff, (sum(ix), 1))
                    del scla
        
                if small_baseline_flag == 'y':
                    if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{sclasbname}"):
                        sclasb = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{sclasbname}")
                        ph_scla_diff = np.mean(sclasb['ph_scla'][IA,:] - ph_scla_sb[IB,:])
                        K_ps_diff = np.mean(sclasb['K_ps_uw'][IA,:] - K_ps_uw_sb[IB,:])
                        C_ps_diff = np.mean(sclasb['C_ps_uw'][IA,:] - C_ps_uw_sb[IB,:])
                        ph_scla_sb = sclasb['ph_scla'][ix,:] - np.tile(ph_scla_diff, (sum(ix), 1))
                        K_ps_uw_sb = sclasb['K_ps_uw'][ix,:] - np.tile(K_ps_diff, (sum(ix), 1))
                        C_ps_uw_sb = sclasb['C_ps_uw'][ix,:] - np.tile(C_ps_diff, (sum(ix), 1))
                        del sclasb
                
                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{scnname}"):
                    scn = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{scnname}")
                    if not len(C) == 0:
                        ph_scn_diff = np.mean(scn['ph_scn_slave'][IA,:] - ph_scn_slave[IB,:])
                    else:
                        ph_scn_diff = np.zeros((1, scn['ph_scn_slave'].shape[1]))
                    ph_scn_slave = scn['ph_scn_slave'][ix,:] - np.tile(ph_scn_diff, (sum(ix), 1))
                    del scn
            elif grid_size != 0 and ix_no_ps == False:
                # Initialize and compute grid indices
                g_ij = np.zeros((np.sum(ix), 2), dtype=int)
                xy_min = np.min(self.ps['xy'][ix, :], axis=0)
                g_ij[:, 0] = np.ceil((self.ps['xy'][ix, 2] - xy_min[2] + 1e-9) / grid_size).astype(int)
                g_ij[:, 1] = np.ceil((self.ps['xy'][ix, 1] - xy_min[1] + 1e-9) / grid_size).astype(int)

                # Unique grid positions
                g_ij_unique, indices, g_ix = np.unique(g_ij, axis=0, return_index=True, return_inverse=True)
                sort_ix = np.argsort(g_ix)
                g_ix = g_ix[sort_ix]
                ix = np.where(ix)[0][sort_ix]

                # Load patch residuals
                pm = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{pmname}")
                pm['ph_res'] = np.angle(np.exp(1j * (pm['ph_res'] - np.tile(pm['C_ps'], (pm['ph_res'].shape[1], 1)).reshape(pm['ph_res'].shape))))
                if small_baseline_flag != 'y':
                    try:
                        pm['ph_res'] = np.hstack((pm['ph_res'], pm['C_ps']))
                    except:
                        pm['ph_res'] = np.hstack((pm['ph_res'], pm['C_ps'].T))

                sigsq_noise = np.var(pm['ph_res'], axis=1)
                coh_ps_all = np.abs(np.sum(np.exp(1j * pm['ph_res']), axis=1)) / n_ifg
                coh_ps_all[coh_ps_all > max_coh] = max_coh
                sigsq_noise[sigsq_noise < phase_accuracy**2] = phase_accuracy**2

                ps_weight = 1.0 / sigsq_noise[ix]
                ps_snr = 1.0 / (1.0 / coh_ps_all[ix]**2 - 1.0)
                forced_in_sub = forced_ps[ix].astype(np.uint8)

                # Grid filtering
                l_ix = np.append(np.where(np.diff(g_ix))[0], len(g_ix))
                f_ix = np.append([0], l_ix[:-1] + 1)
                n_ps_g = len(f_ix)

                weightsave = np.zeros((n_ps_g, 1), dtype=np.float32)
                for k in range(n_ps_g):
                    weights = ps_weight[f_ix[k]:l_ix[k] + 1]
                    weightsum = np.sum(weights)
                    weightsave[k] = weightsum
                    if weightsum < min_weight:
                        sl = slice(f_ix[k], l_ix[k] + 1)
                        if not np.any(forced_in_sub[sl]):
                            ix[sl] = 0

                # Final filtering
                _nz = ix > 0
                g_ix = g_ix[_nz]
                if len(g_ix) == 0:
                    ix_no_ps = True  # All PS rejected due to low weight

                l_ix = np.append(np.where(np.diff(g_ix))[0], len(g_ix) - 1)
                f_ix = np.append([0], l_ix[:-1] + 1)
                ps_weight = ps_weight[_nz]
                ps_snr = ps_snr[_nz]
                forced_in_sub = forced_in_sub[_nz]
                ix = ix[_nz]
                n_ps_g = len(f_ix)

                forced_merged = np.zeros((n_ps_g, 1), dtype=np.uint8)
                for _kk in range(n_ps_g):
                    _sl = slice(f_ix[_kk], l_ix[_kk] + 1)
                    forced_merged[_kk, 0] = int(np.any(forced_in_sub[_sl]))

                # Update coordinates
                ij_g = np.zeros((n_ps_g, 2))
                lonlat_g = np.zeros((n_ps_g, 2))
                self.ps['ij'] = self.ps['ij'][ix]
                self.ps['lonlat'] = self.ps['lonlat'][ix]
                for k in range(n_ps_g):
                    weights = np.tile(ps_weight[f_ix[k]:l_ix[k] + 1][:, np.newaxis], (1, 2))
                    ij_g[k, :] = np.round(np.sum(self.ps['ij'][f_ix[k]:l_ix[k] + 1, 1:3] * weights, axis=0) / np.sum(weights[:, 0]))
                    lonlat_g[k, :] = np.sum(self.ps['lonlat'][f_ix[k]:l_ix[k] + 1] * weights, axis=0) / np.sum(weights[:, 0])

                ij = ij_g
                lonlat = lonlat_g
                
                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{phname}"):
                    phin = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{phname}")
                    ph_w = phin['ph']
                    del phin
                elif 'ph' in self.ps:
                    ph_w = self.ps['ph']

                ph_w = ph_w[ix, :]
                ph_g = np.zeros((n_ps_g, n_ifg), dtype=np.complex64)
                for k in range(n_ps_g):
                    weights = np.tile(ps_snr[f_ix[k]:l_ix[k] + 1][:, np.newaxis], (1, n_ifg))
                    ph_g[k, :] = np.sum(ph_w[f_ix[k]:l_ix[k] + 1, :] * weights, axis=0) / np.sum(weights[:, 0])
                ph = ph_g
                del ph_g
                
                rc = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{rcname}")
                if ix_no_ps == False:
                    rc['ph_rc'] = rc['ph_rc'][ix, :]
                    ph_g = np.zeros((n_ps_g, n_ifg), dtype=np.complex64)
                    if small_baseline_flag != 'y':
                        rc['ph_reref'] = rc['ph_reref'][ix, :]
                        ph_reref_g = np.zeros((n_ps_g, n_ifg), dtype=np.complex64)
                    for k in range(n_ps_g):
                        weights = np.tile(ps_snr[f_ix[k]:l_ix[k] + 1][:, np.newaxis], (1, n_ifg))
                        ph_g[k, :] = np.sum(rc['ph_rc'][f_ix[k]:l_ix[k] + 1, :] * weights, axis=0) / np.sum(weights[:, 0])
                        if small_baseline_flag != 'y':
                            ph_reref_g[k, :] = np.sum(rc['ph_reref'][f_ix[k]:l_ix[k] + 1, :] * weights, axis=0) / np.sum(weights[:, 0])
                    ph_rc = np.complex128(ph_g)
                    del ph_g
                    if small_baseline_flag != 'y':
                        ph_reref = ph_reref_g
                        del ph_reref_g
                del rc
                pm = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{pmname}")
                pm['ph_patch'] = pm['ph_patch'][ix, :]
                ph_g = np.zeros((n_ps_g, pm['ph_patch'].shape[1]), dtype=np.complex64)
                if 'ph_res' in pm:
                    pm['ph_res'] = pm['ph_res'][ix, :]
                    ph_res_g = ph_g
                if 'K_ps' in pm:
                    try:
                        pm['K_ps'] = pm['K_ps'][ix, :]
                    except:
                        pm['K_ps'] = pm['K_ps'].T[ix, :]
                    K_ps_g = np.zeros((n_ps_g, 1), dtype=np.float32)
                if 'C_ps' in pm:
                    try:
                        pm['C_ps'] = pm['C_ps'][ix, :]
                    except:
                        pm['C_ps'] = pm['C_ps'].T[ix, :]
                    C_ps_g = np.zeros((n_ps_g, 1), dtype=np.float32)
                if 'coh_ps' in pm:
                    try:
                        pm['coh_ps'] = pm['coh_ps'][ix, :]
                    except:
                        pm['coh_ps'] = pm['coh_ps'].T[ix, :]
                    coh_ps_g = np.zeros((n_ps_g, 1), dtype=np.float32)
                
                # if not os.path.exists(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/ph_g_temp.mat"):
                def process_group(k, f_ix, l_ix, ps_snr, ps_weight, pm, ph_g, ph_res_g, coh_ps_g, K_ps_g, C_ps_g):
                    weights = np.tile(ps_snr[f_ix[k]:l_ix[k]+1][:, np.newaxis], (1, ph_g.shape[1]))
                    ph_g[k, :] = np.sum(pm['ph_patch'][f_ix[k]:l_ix[k]+1, :] * weights, axis=0) / np.sum(weights, axis=0)
                    if 'ph_res' in pm:
                        ph_res_g[k, :] = np.sum(pm['ph_res'][f_ix[k]:l_ix[k]+1, :] * weights, axis=0) / np.sum(weights, axis=0)
                    if 'coh_ps' in pm:
                        snr = np.sqrt(np.sum(weights[:, 0]**2, axis=0))
                        coh_ps_g[k] = np.sqrt(1./(1+1./snr))
                    weights = ps_weight[f_ix[k]:l_ix[k]+1][:, np.newaxis]
                    if 'K_ps' in pm:
                        K_ps_g[k] = np.sum(pm['K_ps'][f_ix[k]:l_ix[k]+1, :] * weights, axis=0) / np.sum(weights)
                    if 'C_ps' in pm:
                        C_ps_g[k] = np.sum(pm['C_ps'][f_ix[k]:l_ix[k]+1, :] * weights, axis=0) / np.sum(weights)

                    if np.sum(np.sum(np.isnan(C_ps_g)))>0 or np.sum(np.sum(np.isnan(weights)))>0 or np.sum(np.sum(np.isnan(np.abs(ph_g))))>0 or np.sum(np.sum(np.isnan(K_ps_g)))>0 or np.sum(np.sum(np.isnan(coh_ps_g)))>0 or np.sum(np.sum(np.isnan(snr)))>0:
                        import pdb
                        pdb.set_trace()

                def process_batch(batch_indices, *args):
                    for k in batch_indices:
                        process_group(k, *args)

                batch_size = 200  # Process groups in batches of 100
                with ThreadPoolExecutor(max_workers=self.config["computing_resources"]["cpu"]) as executor:
                    process_args = (f_ix, l_ix, ps_snr, ps_weight, pm, ph_g, ph_res_g, coh_ps_g, K_ps_g, C_ps_g)
                    
                    # Create batches of indices
                    batches = [range(i, min(i + batch_size, n_ps_g)) for i in range(0, n_ps_g, batch_size)]
                    
                    # Process each batch in parallel
                    futures = [executor.submit(process_batch, batch, *process_args) for batch in batches]
                    
                    # Show progress
                    for _ in tqdm(concurrent.futures.as_completed(futures),
                                total=len(batches),
                                desc="         -> Collocating phase over groups",
                                unit=" batch"):
                        pass
                sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/ph_g_temp.mat", {'ph_g': ph_g})
                # else:
                #     ph_g = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/ph_g_temp.mat")['ph_g']

                ph_patch = ph_g
                del ph_g
                if 'ph_res' in pm:
                    ph_res = ph_res_g
                    del ph_res_g
                if 'K_ps' in pm:
                    K_ps = K_ps_g
                    del K_ps_g
                if 'C_ps' in pm:
                    C_ps = C_ps_g
                    del C_ps_g
                if 'coh_ps' in pm:
                    coh_ps = coh_ps_g
                    del coh_ps_g
                del pm

                bp = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{bpname}")
                bperp_g = np.zeros((n_ps_g, bp['bperp_mat'].shape[1]), dtype=np.float32)
                bp['bperp_mat'] = bp['bperp_mat'][ix,:]
                for k in tqdm(range(n_ps_g), desc="         -> Collocating bperp over groups", unit=" group"):
                    weights = np.tile(ps_weight[f_ix[k]:l_ix[k] + 1][:, np.newaxis], (1, bperp_g.shape[1]))
                    weights[weights == 0] = 1e-9
                    bperp_g[k,:] = np.sum(bp['bperp_mat'][f_ix[k]:l_ix[k] + 1, :] * weights, axis=0) / np.sum(weights)
                bperp_mat = bperp_g
                del bperp_g
                del bp

                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{laname}"):
                    lain = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{laname}")
                    la_g = np.zeros((n_ps_g, 1), dtype=np.float32)
                    try:
                        lain['la'] = lain['la'][ix,:]
                    except:
                        lain['la'] = lain['la'].T[ix, :]
                    for k in tqdm(range(n_ps_g), desc="         -> Collocating line of sight over groups", unit=" group"):
                        weights = ps_weight[f_ix[k]:l_ix[k] + 1][:, np.newaxis]
                        la_g[k] = np.sum(lain['la'][f_ix[k]:l_ix[k] + 1] * weights, axis=0) / np.sum(weights)
                    la = la_g
                    del la_g
                    del lain

                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{incname}"):
                    incin = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{incname}")
                    inc_g = np.zeros((n_ps_g, 1), dtype=np.float32)
                    incin['inc'] = incin['inc'][ix,:]
                    for k in tqdm(range(n_ps_g), desc="         -> Collocating incidence over groups", unit=" group"):
                        weights = ps_weight[f_ix[k]:l_ix[k] + 1][:, np.newaxis]
                        inc_g[k] = np.sum(incin['inc'][f_ix[k]:l_ix[k] + 1] * weights, axis=0) / np.sum(weights)
                    inc = inc_g
                    del inc_g
                    del incin

                if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{hgtname}"):
                    hgtin = sio.loadmat(f"{self.config['processing_parameters']['current_result']}/{dirname[i]}/{hgtname}")
                    hgt_g = np.zeros((n_ps_g, 1), dtype=np.float64)
                    try:
                        hgtin['hgt'] = hgtin['hgt'][ix,:]
                    except:
                        hgtin['hgt'] = hgtin['hgt'].T[ix, :]
                    for k in tqdm(range(n_ps_g), desc="         -> Collocating height over groups", unit=" group"):
                        weights = ps_weight[f_ix[k]:l_ix[k] + 1][:, np.newaxis]
                        with np.errstate(divide='ignore', invalid='ignore'):
                            hgt_g[k] = np.sum(hgtin['hgt'][f_ix[k]:l_ix[k] + 1] * weights, axis=0) / np.sum(weights)
                    hgt = hgt_g
                    del hgt_g
                    del hgtin
                        
        ps_new = self.ps
        n_ps_orig = ij.shape[0]
        if forced_merged is None or int(forced_merged.shape[0]) != n_ps_orig:
            forced_merged = np.zeros((n_ps_orig, 1), dtype=np.uint8)
        forced_ft = np.asarray(forced_merged, dtype=np.uint8).reshape(-1)
        keep_ix = np.ones(n_ps_orig, dtype=np.bool_)
        keep_ix[remove_ix] = False
        keep_ix |= (forced_ft == 1)
        lonlat_save = lonlat
        coh_ps_weed = coh_ps[keep_ix]
        lonlat = lonlat[keep_ix, :]

        _, group_labels_ll = np.unique(lonlat, axis=0, return_inverse=True)
        group_sizes_ll = np.bincount(group_labels_ll)
        keep_ix_num = np.where(keep_ix)[0]
        dups_exist = np.any(group_sizes_ll > 1)

        if dups_exist:
            forced_surv = forced_ft[keep_ix]
            # Vectorized: sort by (group ASC, coh DESC), keeper = first per group
            sort_order_ll = np.lexsort((-coh_ps_weed, group_labels_ll))
            ranks_ll = np.empty(len(sort_order_ll), dtype=np.int64)
            ranks_ll[sort_order_ll] = np.arange(len(sort_order_ll), dtype=np.int64)

            group_starts_ll = np.concatenate([[0], np.cumsum(group_sizes_ll[:-1])])
            is_keeper_ll = (ranks_ll == group_starts_ll[group_labels_ll]) | (
                forced_surv.astype(bool)
            )

            removed_global_ll = keep_ix_num[~is_keeper_ll]
            keep_ix[removed_global_ll] = False

            lonlat = lonlat_save[keep_ix, :]
            n_removed_ll = int((~is_keeper_ll).sum())
            if n_removed_ll > 0:
                print(f"      -> {n_removed_ll} pixel with duplicate lon/lat dropped")

        del lonlat_save
        ll0 = (np.amax(lonlat, axis=0) + np.amin(lonlat, axis=0)) / 2
        xy = self._llh2local(lonlat.T, ll0).T * 1000

        heading = self.parms.get('heading')
        if heading is None:
            heading = 0
        theta = (180 - heading) * np.pi / 180
        if theta > np.pi:
            theta = theta - 2 * np.pi

        rotm = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        xy = xy.T
        xynew = rotm @ xy
        if max(xynew[0, :]) - min(xynew[0, :]) < max(xy[0, :]) - min(xy[0, :]) and max(xynew[1, :]) - min(xynew[1, :]) < max(xy[1, :]) - min(xy[1, :]):
            xy = xynew
            print(f"   -> Rotating xy by {theta * 180 / np.pi} degrees")
        del xynew

        xy = xy.T.astype(np.float32)
        sort_ix = np.lexsort((xy[:, 0], xy[:, 1]))
        xy = np.column_stack([np.arange(len(xy)).reshape(-1, 1), xy])
        xy[:, 1:] = np.round(xy[:, 1:] * 1000) / 1000
        lonlat = lonlat[sort_ix, :]

        all_ix = np.arange(len(ij)).T
        keep_ix = all_ix[keep_ix]
        sort_ix = keep_ix[sort_ix]

        self.n_ps = len(sort_ix)
        print(f"   -> Writing merged dataset (contains {self.n_ps} pixels)")

        ij = ij[sort_ix,:]
        ph_rc = ph_rc[sort_ix,:]
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            ph_rc[ph_rc!=0] = ph_rc[ph_rc!=0]/np.abs(ph_rc[ph_rc!=0])
        if small_baseline_flag != 'y':
            ph_reref = ph_reref[sort_ix,:]
        
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{rcname}", {'ph_rc': ph_rc, 'ph_reref': ph_reref})
        del ph_rc
        del ph_reref

        if grid_size == 0:
            if ph_uw.shape[0] == n_ps_orig:
                ph_uw = ph_uw[sort_ix,:]
        else:
            ph_uw = np.array([])
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{phuwname}", {'ph_uw': ph_uw})
        del ph_uw

        ph_patch = ph_patch[sort_ix,:]
        if ph_res.shape[0] == n_ps_orig:
            ph_res = ph_res[sort_ix,:]
        else:
            ph_res = np.array([])
        if K_ps.shape[0] == n_ps_orig:
            K_ps = K_ps[sort_ix,:]
        else:
            K_ps = np.array([])
        if C_ps.shape[0] == n_ps_orig:
            C_ps = C_ps[sort_ix,:]
        else:
            C_ps = np.array([])
        if coh_ps.shape[0] == n_ps_orig:
            coh_ps = coh_ps[sort_ix,:]
        else:
            coh_ps = np.array([])
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{pmname}", {'ph_patch': ph_patch, 'ph_res': ph_res, 'K_ps': K_ps, 'C_ps': C_ps, 'coh_ps': coh_ps})
        del ph_patch
        del ph_res
        del K_ps
        del C_ps
        del coh_ps

        if grid_size == 0:
            if ph_scla.shape[0] == self.n_ps:
                ph_scla = ph_scla[sort_ix,:]
                K_ps_uw = K_ps_uw[sort_ix,:]
                C_ps_uw = C_ps_uw[sort_ix,:]
                sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{sclaname}", {'ph_scla': ph_scla, 'K_ps_uw': K_ps_uw, 'C_ps_uw': C_ps_uw})
                del ph_scla
                del K_ps_uw
                del C_ps_uw

            if ph_scla_sb.shape[0] == self.n_ps and small_baseline_flag == "y":
                ph_scla = ph_scla_sb[sort_ix,:]
                K_ps_uw = K_ps_uw_sb[sort_ix,:]
                C_ps_uw = C_ps_uw_sb[sort_ix,:]
                sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{sclasbname}", {'ph_scla': ph_scla, 'K_ps_uw': K_ps_uw, 'C_ps_uw': C_ps_uw})
                del ph_scla
                del K_ps_uw
                del C_ps_uw

            if ph_scn_slave.shape[0] == self.n_ps:
                ph_scn_slave = ph_scn_slave[sort_ix,:]
                sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{scnname}", {'ph_scn_slave': ph_scn_slave})
                del ph_scn_slave
        else:
            ph_scla = np.zeros((len(sort_ix), n_ifg), dtype=np.float32)
            K_ps_uw = np.array((len(sort_ix), n_ifg), dtype=np.float32)
            C_ps_uw = np.array((len(sort_ix), n_ifg), dtype=np.float32)
            if small_baseline_flag != "y":
                sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{sclaname}", {'ph_scla': ph_scla, 'K_ps_uw': K_ps_uw, 'C_ps_uw': C_ps_uw})
            else:
                sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{sclasbname}", {'ph_scla': ph_scla, 'K_ps_uw': K_ps_uw, 'C_ps_uw': C_ps_uw})
            del ph_scla
            del K_ps_uw
            del C_ps_uw

            ph_scn_slave = np.array((len(sort_ix), n_ifg), dtype=np.float32)
            sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{scnname}", {'ph_scn_slave': ph_scn_slave})
            del ph_scn_slave

        if ph.shape[0] == n_ps_orig:
            ph = ph[sort_ix,:]
        else:
            ph = np.array([])
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{phname}", {'ph': ph})
        del ph

        if la.shape[0] == n_ps_orig:
            la = la[sort_ix,:]
        else:
            la = np.array([])
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{laname}", {'la': la})
        del la

        if os.path.exists(f"{self.config['processing_parameters']['current_result']}/{incname}"):
            if inc.shape[0] == n_ps_orig:
                inc = inc[sort_ix,:]
            else:
                inc = np.array([])
            sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{incname}", {'inc': inc})
            del inc

        if hgt.shape[0] == n_ps_orig:
            hgt = hgt[sort_ix,:]
        else:
            hgt = np.array([])
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{hgtname}", {'hgt': hgt})
        del hgt

        bperp_mat = bperp_mat[sort_ix,:]
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{bpname}", {'bperp_mat': bperp_mat})
        del bperp_mat

        ps_new['n_ps'] = self.n_ps
        ps_new['ij'] = np.hstack([np.arange(0, self.n_ps).reshape(-1, 1), ij])
        ps_new['xy'] = xy[sort_ix, :]
        ps_new['lonlat'] = lonlat[sort_ix, :]
        ps_new['forced_tag'] = forced_ft[sort_ix].reshape(-1, 1)
        ps_dict = {}
        for key, value in ps_new.items():
            ps_dict[key] = value
        sio.savemat(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/{psname}", ps_dict)
        del ps_new
        del ps_dict

        self._update_psver(2, self.patch_dir)

    def _ps_calc_ifg_std(self):
        print("   -> Estimating noise standard deviation (mm)...")
        small_baseline_flag = self.parms.get('small_baseline_flag')
        patch_dir = os.path.join(self.config['processing_parameters']['current_result'], self.patch_dir)
        psver = self.psver
        psname = f'step4/ps{psver}.mat'
        phname = f'step4/ph{psver}.mat'
        pmname = f'step4/pm{psver}.mat'
        bpname = f'step4/bp{psver}.mat'
        ifgstdname = f'step5/ifgstd{psver}.mat'

        ps = sio.loadmat(os.path.join(patch_dir, psname))
        pm = sio.loadmat(os.path.join(patch_dir, pmname))
        bp = sio.loadmat(os.path.join(patch_dir, bpname))
        
        if os.path.exists(os.path.join(patch_dir, phname)):
            ph = sio.loadmat(os.path.join(patch_dir, phname))['ph']
        else:
            ph = ps['ph']

        # Read MAX_PERP from config
        max_bperp = float(self.config['processing_parameters']['max_perp'])
        if max_bperp is None:
            print("WARNING: MAX_PERP not found in the file.")
            max_bperp = 150.0  # fallback

        n_ps = ps['xy'].shape[0]
        master_ix = np.sum(ps['master_day'] > ps['day']) + 1

        # Handle overflow by computing in chunks
        chunk_size = 1000
        n_chunks = (n_ps + chunk_size - 1) // chunk_size
        ph_diff = np.zeros((n_ps, ps['n_ifg'][0][0]), dtype=np.float64)

        # Pre-load and reshape K_ps and C_ps
        K_ps_full = pm['K_ps']
        if K_ps_full.ndim == 1:
            K_ps_full = K_ps_full.reshape(-1, 1)
        elif K_ps_full.shape[0] == 1 and K_ps_full.shape[1] > 1:
            K_ps_full = K_ps_full.T
            
        C_ps_full = None
        if 'C_ps' in pm:
            C_ps_full = pm['C_ps']
            if C_ps_full.ndim == 1:
                C_ps_full = C_ps_full.reshape(-1, 1)
            elif C_ps_full.shape[0] == 1 and C_ps_full.shape[1] > 1:
                C_ps_full = C_ps_full.T

        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_ps)
            
            if small_baseline_flag == 'y':
                # Process chunk for SBAS
                ph_chunk = ph[start_idx:end_idx]
                ph_patch_chunk = pm['ph_patch'][start_idx:end_idx]
                K_ps_chunk = K_ps_full[start_idx:end_idx]
                bperp_mat_chunk = bp['bperp_mat'][start_idx:end_idx]
                    
                # Difference phase: residuals - DEM component
                ph_diff[start_idx:end_idx] = np.angle(ph_chunk * np.conj(ph_patch_chunk) * np.exp(-1j * (K_ps_chunk * bperp_mat_chunk)))
            else:
                # Single-master branch
                master_ix = int(ps['master_ix'][0][0])
                bperp_mat = bp['bperp_mat']
                
                # Align BP and Patch if needed
                if bperp_mat.shape[1] == ph.shape[1] - 1:
                    bperp_mat_chunk = np.hstack([
                        bperp_mat[start_idx:end_idx, :master_ix],
                        np.zeros((end_idx-start_idx, 1), dtype=np.float32),
                        bperp_mat[start_idx:end_idx, master_ix:]
                    ])
                else:
                    bperp_mat_chunk = bperp_mat[start_idx:end_idx, :]
                
                ph_patch_chunk = pm['ph_patch'][start_idx:end_idx]
                if ph_patch_chunk.shape[1] == ph.shape[1] - 1:
                    ph_patch_full = np.hstack([
                        ph_patch_chunk[:, :master_ix],
                        np.ones((end_idx-start_idx, 1), dtype=np.complex128),
                        ph_patch_chunk[:, master_ix:]
                    ])
                else:
                    ph_patch_full = ph_patch_chunk
                
                K = K_ps_full[start_idx:end_idx]
                C = C_ps_full[start_idx:end_idx]

                ph_diff[start_idx:end_idx] = np.angle(ph[start_idx:end_idx] * np.conj(ph_patch_full) * np.exp(-1j * (K * bperp_mat_chunk + C)))

        ifg_std = np.sqrt(np.sum(ph_diff ** 2, axis=0) / n_ps) * 180 / np.pi

        # Print results
        if small_baseline_flag == 'y':
            for i in range(ps['n_ifg'][0][0]):
                print(f"      {i+1:3d} IFG {i+1:3d} {ifg_std[i]/180*np.pi*self.parms['lambda']/4/np.pi*1000:3.6f} mm")
        else:
            for i in range(ps['n_ifg'][0][0]):
                date = datetime(1,1,1) + timedelta(days=int(ps['day'][0][i])-1)
                print(f"      {i+1:3d} {date.strftime('%Y-%b-%d')} {ifg_std[i]/180*np.pi*self.parms['lambda']/4/np.pi*1000:3.6f} mm")

        sio.savemat(os.path.join(self.config['processing_parameters']['current_result'], self.patch_dir, ifgstdname), {'ifg_std': ifg_std})

    ########## Unwraping phase ##########
    def _ps_plot_tca(self, aps, aps_flag):
        """Process and return the selected APS correction and a string describing the correction.
        
        Args:
            aps: Dictionary containing APS correction data
            aps_flag: String or integer indicating which APS correction to use
            
        Returns:
            tuple: (aps_corr, fig_name_tca, aps_flag)
                - aps_corr: The selected APS correction
                - fig_name_tca: String describing the correction
                - aps_flag: Integer flag indicating the correction type
        """
        # Convert string flags to integers if needed
        if isinstance(aps_flag, str):
            if aps_flag in ['a_linear', 'a_l']:
                aps_flag = 1  # aps topo correlated linear correction
            elif aps_flag in ['a_powerlaw', 'a_p']:
                aps_flag = 2  # aps topo correlated powerlaw correction
            elif aps_flag in ['a_meris', 'a_m']:
                aps_flag = 3  # aps topo correlated meris correction
            elif aps_flag in ['a_erai', 'a_e']:
                aps_flag = 4  # aps topo correlated ERA-I correction
            elif aps_flag in ['a_erai-h', 'a_eh']:
                aps_flag = 5  # aps hydrostatic ERA-I correction
            elif aps_flag in ['a_erai-w', 'a_ew']:
                aps_flag = 6  # aps topo correlated ERA-I correction
            elif aps_flag in ['a_wrf', 'a_w']:
                aps_flag = 7  # aps topo correlated WRF correction
            elif aps_flag in ['a_wrf-h', 'a_wh']:
                aps_flag = 8  # aps hydrostatic WRF correction
            elif aps_flag in ['a_wrf-w', 'a_ww']:
                aps_flag = 9  # aps topo correlated WRF correction
            elif aps_flag in ['a_meris-ni', 'a_mi']:
                aps_flag = 10  # aps topo correlated MERIS (non-interpolated)
            elif aps_flag in ['a_powerlaw-k', 'a_pk']:
                aps_flag = 11  # Spatial maps of the coefficient relating phase and tropo for power-law
            elif aps_flag in ['a_modis', 'a_M']:
                aps_flag = 12  # aps topo correlated modis correction
            elif aps_flag in ['a_modis-ni', 'a_MI']:
                aps_flag = 13  # aps topo correlated modis (non-interpolated)
            elif aps_flag in ['a_meris+a_erai-h', 'a_m+a_eh']:
                aps_flag = 14  # aps topo correlated MERIS plus a hydrostatic component from ERA-I
            elif aps_flag in ['a_meris-ni+a_erai-h', 'a_mi+a_eh']:
                aps_flag = 15  # aps topo correlated MERIS (non-interpolated) plus a hydrostatic component from ERA-I
            elif aps_flag in ['a_modis+a_erai-h', 'a_M+a_eh']:
                aps_flag = 16  # aps topo correlated modis plus a hydrostatic component from ERA-I
            elif aps_flag in ['a_modis-ni+a_erai-h', 'a_MI+a_eh']:
                aps_flag = 17  # aps topo correlated modis (non-interpolated) plus a hydrostatic component from ERA-I
            elif aps_flag in ['a_linear-man', 'a_lman']:
                aps_flag = 18  # aps topo correlated manually estimated
            elif aps_flag in ['a_recalmodis', 'a_RM']:
                aps_flag = 19  # aps topo correlated modis recalibrated correction
            elif aps_flag in ['a_recalmodis-ni', 'a_RMI']:
                aps_flag = 20  # aps topo correlated modis recalibrated (non-interpolated)
            elif aps_flag in ['a_recalmodis+a_erai-h', 'a_RM+a_eh']:
                aps_flag = 21  # aps topo correlated modis recalibrated plus a hydrostatic component from ERA-I
            elif aps_flag in ['a_recalmodis-ni+a_erai-h', 'a_RMI+a_eh']:
                aps_flag = 22  # aps topo correlated modis recalibrated (non-interpolated) plus a hydrostatic component from ERA-I
            elif aps_flag in ['a_meris+a_wrf-h', 'a_m+a_wh']:
                aps_flag = 23  # aps topo correlated MERIS plus a hydrostatic component from WRF
            elif aps_flag in ['a_meris-ni+a_wrf-h', 'a_mi+a_wh']:
                aps_flag = 24  # aps topo correlated MERIS (non-interpolated) plus a hydrostatic component from WRF
            elif aps_flag in ['a_modis+a_wrf-h', 'a_M+a_wh']:
                aps_flag = 25  # aps topo correlated modis plus a hydrostatic component from WRF
            elif aps_flag in ['a_modis-ni+a_wrf-h', 'a_MI+a_wh']:
                aps_flag = 26  # aps topo correlated modis (non-interpolated) plus a hydrostatic component from WRF
            elif aps_flag in ['a_recalmodis+a_wrf-h', 'a_RM+a_wh']:
                aps_flag = 27  # aps topo correlated modis recalibrated plus a hydrostatic component from WRF
            elif aps_flag in ['a_recalmodis-ni+a_wrf-h', 'a_RMI+a_wh']:
                aps_flag = 28  # aps topo correlated modis recalibrated (non-interpolated) plus a hydrostatic component from WRF
            elif aps_flag == 'a_merra':
                aps_flag = 29  # MERRA correction
            elif aps_flag == 'a_merra2':
                aps_flag = 30  # MERRA-2 correction
            elif aps_flag == 'a_merra-h':
                aps_flag = 31  # MERRA hydro correction
            elif aps_flag == 'a_merra2-h':
                aps_flag = 32  # MERRA-2 hydro correction
            elif aps_flag == 'a_merra-w':
                aps_flag = 33  # MERRA wet correction
            elif aps_flag == 'a_merra2-w':
                aps_flag = 34  # MERRA-2 wet correction
            elif aps_flag == 'a_gacos':
                aps_flag = 35  # GACOS correction
            elif aps_flag == 'a_narr':
                aps_flag = 36  # NARR correction
            elif aps_flag == 'a_narr-h':
                aps_flag = 37  # NARR hydro correction
            elif aps_flag == 'a_narr-w':
                aps_flag = 38  # NARR wet correction
            elif aps_flag in ['a_era5', 'a_e']:
                aps_flag = 39  # ERA5 correction
            elif aps_flag in ['a_era5-h', 'a_eh']:
                aps_flag = 40  # ERA5 hydro correction
            elif aps_flag in ['a_era5-w', 'a_ew']:
                aps_flag = 41  # ERA5 wet correction

        # Select the appropriate correction based on the flag
        if aps_flag == 1:  # linear correction
            aps_corr = aps['ph_tropo_linear']
            fig_name_tca = ' (linear)'
        elif aps_flag == 2:  # powerlaw correlation
            aps_corr = aps['ph_tropo_powerlaw']
            fig_name_tca = ' (powerlaw)'
        elif aps_flag == 3:  # meris correction
            aps_corr = aps['ph_tropo_meris']
            fig_name_tca = ' (meris)'
        elif aps_flag == 4:  # ERA-I & ERA5 correction
            aps_corr = aps['ph_tropo_era']
            fig_name_tca = ' (era)'
        elif aps_flag == 5:  # ERA-I & ERA5 correction
            aps_corr = aps['ph_tropo_era_hydro']
            fig_name_tca = ' (era hydro)'
        elif aps_flag == 6:  # ERA-I & ERA5 correction
            aps_corr = aps['ph_tropo_era_wet']
            fig_name_tca = ' (era wet)'
        elif aps_flag == 7:  # WRF correction
            aps_corr = aps['ph_tropo_wrf']
            fig_name_tca = ' (wrf)'
        elif aps_flag == 8:  # ERA-I correction
            aps_corr = aps['ph_tropo_wrf_hydro']
            fig_name_tca = ' (wrf hydro)'
        elif aps_flag == 9:  # ERA-I correction
            aps_corr = aps['ph_tropo_wrf_wet']
            fig_name_tca = ' (wrf wet)'
        elif aps_flag == 10:  # meris correction (not interpolated)
            aps_corr = aps['ph_tropo_meris_no_interp']
            fig_name_tca = ' (meris)'
        elif aps_flag == 11:  # power-law spatial maps of K
            aps_corr = aps['K_tropo_powerlaw']
            fig_name_tca = ' (powerlaw - spatial K map)'
        elif aps_flag == 12:  # modis correction
            aps_corr = aps['ph_tropo_modis']
            fig_name_tca = ' (modis)'
        elif aps_flag == 13:  # modis correction (not interpolated)
            aps_corr = aps['ph_tropo_modis_no_interp']
            fig_name_tca = ' (modis)'
        elif aps_flag == 14:  # meris correction + ERA hydro component
            ix_no_meris = np.where(np.sum(aps['ph_tropo_meris'], axis=0) == 0)[0]
            aps_corr = aps['ph_tropo_meris'] + aps['ph_tropo_era_hydro']
            aps_corr[:, ix_no_meris] = 0
            fig_name_tca = ' (meris + ERA hydro)'
        elif aps_flag == 15:  # meris correction (not interpolated) + ERA hydro component
            aps_corr = aps['ph_tropo_meris_no_interp'] + aps['ph_tropo_era_hydro']
            fig_name_tca = ' (meris + ERA hydro)'
        elif aps_flag == 16:  # modis correction + ERA hydro component
            ix_no_modis = np.where(np.sum(aps['ph_tropo_modis'], axis=0) == 0)[0]
            aps_corr = aps['ph_tropo_modis'] + aps['ph_tropo_era_hydro']
            aps_corr[:, ix_no_modis] = 0
            fig_name_tca = ' (modis + ERA hydro)'
        elif aps_flag == 17:  # modis correction (not interpolated)
            aps_corr = aps['ph_tropo_modis_no_interp'] + aps['ph_tropo_era_hydro']
            fig_name_tca = ' (modis + ERA hydro)'
        elif aps_flag == 18:  # current implementation of aps correction (manually estimated)
            aps_corr = aps['strat_corr']
            fig_name_tca = ' (linear)'
        elif aps_flag == 19:  # modis correction
            aps_corr = aps['ph_tropo_modis_recal']
            fig_name_tca = ' (modis recal)'
        elif aps_flag == 20:  # modis correction (not interpolated)
            aps_corr = aps['ph_tropo_modis_no_interp_recal']
            fig_name_tca = ' (modis recal)'
        elif aps_flag == 21:  # modis recal correction + ERA hydro component
            ix_no_modis = np.where(np.sum(aps['ph_tropo_modis'], axis=0) == 0)[0]
            aps_corr = aps['ph_tropo_modis_recal'] + aps['ph_tropo_era_hydro']
            aps_corr[:, ix_no_modis] = 0
            fig_name_tca = ' (modis recal + ERA hydro)'
        elif aps_flag == 22:  # modis recal correction (not interpolated)
            aps_corr = aps['ph_tropo_modis_no_interp_recal'] + aps['ph_tropo_era_hydro']
            fig_name_tca = ' (modis recal + ERA hydro)'
        elif aps_flag == 23:  # MERIS + WRF hydro component
            ix_no_meris = np.where(np.sum(aps['ph_tropo_meris'], axis=0) == 0)[0]
            aps_corr = aps['ph_tropo_meris'] + aps['ph_tropo_wrf_hydro']
            aps_corr[:, ix_no_meris] = 0
            fig_name_tca = ' (meris + WRF hydro)'
        elif aps_flag == 24:  # MERIS (non-interpolated) + WRF hydro component
            aps_corr = aps['ph_tropo_meris_no_interp'] + aps['ph_tropo_wrf_hydro']
            fig_name_tca = ' (meris + WRF hydro)'
        elif aps_flag == 25:  # modis + WRF hydro component
            ix_no_modis = np.where(np.sum(aps['ph_tropo_modis'], axis=0) == 0)[0]
            aps_corr = aps['ph_tropo_modis'] + aps['ph_tropo_wrf_hydro']
            aps_corr[:, ix_no_modis] = 0
            fig_name_tca = ' (modis + WRF hydro)'
        elif aps_flag == 26:  # modis (non-interpolated) + WRF hydro component
            aps_corr = aps['ph_tropo_modis_no_interp'] + aps['ph_tropo_wrf_hydro']
            fig_name_tca = ' (modis + WRF hydro)'
        elif aps_flag == 27:  # modis recalibrated + WRF hydro component
            ix_no_modis = np.where(np.sum(aps['ph_tropo_modis'], axis=0) == 0)[0]
            aps_corr = aps['ph_tropo_modis_recal'] + aps['ph_tropo_wrf_hydro']
            aps_corr[:, ix_no_modis] = 0
            fig_name_tca = ' (modis recal + WRF hydro)'
        elif aps_flag == 28:  # modis recalibrated (non-interpolated) + WRF hydro component
            aps_corr = aps['ph_tropo_modis_no_interp_recal'] + aps['ph_tropo_wrf_hydro']
            fig_name_tca = ' (modis recal + WRF hydro)'
        elif aps_flag == 29:  # MERRA correction
            aps_corr = aps['ph_tropo_merra']
            fig_name_tca = ' (MERRA)'
        elif aps_flag == 30:  # MERRA-2 correction
            aps_corr = aps['ph_tropo_merra2']
            fig_name_tca = ' (MERRA-2)'
        elif aps_flag == 31:  # MERRA hydro correction
            aps_corr = aps['ph_tropo_merra_hydro']
            fig_name_tca = ' (MERRA hydro)'
        elif aps_flag == 32:  # MERRA-2 hydro correction
            aps_corr = aps['ph_tropo_merra2_hydro']
            fig_name_tca = ' (MERRA-2 hydro)'
        elif aps_flag == 33:  # MERRA wet correction
            aps_corr = aps['ph_tropo_merra_wet']
            fig_name_tca = ' (MERRA wet)'
        elif aps_flag == 34:  # MERRA-2 wet correction
            aps_corr = aps['ph_tropo_merra2_wet']
            fig_name_tca = ' (MERRA-2 wet)'
        elif aps_flag == 35:  # GACOS correction
            aps_corr = aps['ph_tropo_gacos']
            fig_name_tca = ' (GACOS)'
        elif aps_flag == 36:  # NARR correction total
            aps_corr = aps['ph_tropo_narr']
            fig_name_tca = ' (NARR)'
        elif aps_flag == 37:  # NARR correction hydro
            aps_corr = aps['ph_tropo_narr_hydro']
            fig_name_tca = ' (NARR hydro)'
        elif aps_flag == 38:  # NARR correction wet
            aps_corr = aps['ph_tropo_narr_wet']
            fig_name_tca = ' (NARR wet)'
        elif aps_flag == 39:  # ERA5 correction
            aps_corr = aps['ph_tropo_era5']
            fig_name_tca = ' (era5)'
        elif aps_flag == 40:  # ERA5 hydro correction
            aps_corr = aps['ph_tropo_era5_hydro']
            fig_name_tca = ' (era hydro5)'
        elif aps_flag == 41:  # ERA5 wet correction
            aps_corr = aps['ph_tropo_era5_wet']
            fig_name_tca = ' (era wet5)'
        else:
            raise ValueError('not a valid APS option')

        return aps_corr, fig_name_tca, aps_flag

    # ---------------------------
    # --- Wavelet denoising (single complex image)
    # ---------------------------
    @staticmethod
    def vector_soft_shrink(real, imag, thresh):
        """
        Soft threshold for complex coefficients (magnitude shrinkage).
        """
        mag = np.sqrt(real**2 + imag**2)
        eps = 1e-12
        shrink = np.maximum(mag - thresh, 0) / (mag + eps)
        return real * shrink, imag * shrink

    @staticmethod
    def mad(x):
        """Median Absolute Deviation (robust noise estimator)."""
        return np.median(np.abs(x - np.median(x))) / 0.6745

    def denoise_complex_wavelet(self, complex_img_2d,
                                wavelet='sym4',
                                level=3,
                                base_thresh=350.0,
                                vector_strength=30.0,
                                detail_mix=0.0):
        """
        Denoise a single 2D complex image (H, W).
        Returns denoised complex image (H, W).
        Parameters can be tuned.
        """
        # ensure 2D
        if complex_img_2d.ndim != 2:
            raise ValueError("complex_img_2d must be 2D (H, W)")

        # Save original magnitude and mask zeros
        orig_mag = np.abs(complex_img_2d)
        zero_mask = (orig_mag == 0)
        
        # If all zeros, return original
        if np.all(zero_mask):
            return complex_img_2d.copy()

        re = complex_img_2d.real.copy()
        im = complex_img_2d.imag.copy()

        # Save original shape
        orig_shape = re.shape

        # Normalize for numeric stability (only on non-zero pixels)
        non_zero_mask = ~zero_mask
        if np.any(non_zero_mask):
            scale = max(np.std(re[non_zero_mask]), np.std(im[non_zero_mask]), 1e-6)
        else:
            scale = 1.0
        re = re / scale
        im = im / scale

        # Wavelet decomposition (2D)
        coeffs_re = pywt.wavedec2(re, wavelet, level=level)
        coeffs_im = pywt.wavedec2(im, wavelet, level=level)

        cA_re = coeffs_re[0]
        cA_im = coeffs_im[0]

        denoised_details_re = []
        denoised_details_im = []

        # iterate detail levels
        for i, (d_re, d_im) in enumerate(zip(coeffs_re[1:], coeffs_im[1:])):
            cH_re, cV_re, cD_re = d_re
            cH_im, cV_im, cD_im = d_im

            # estimate noise using horizontal high-frequency band (conservative: use max of I/Q)
            sigma = max(self.mad(cH_re), self.mad(cH_im), 1e-6)

            # scale threshold per-level (VisuShrink-like, scaled down for lower freq)
            thresh = (base_thresh / (i + 1)) * sigma * np.sqrt(2 * np.log(re.size))

            # apply vector shrinkage to each band
            br_d, bi_d = self.vector_soft_shrink(cH_re, cH_im, thresh * vector_strength)
            cH_re_d, cH_im_d = br_d, bi_d

            br_d, bi_d = self.vector_soft_shrink(cV_re, cV_im, thresh * vector_strength)
            cV_re_d, cV_im_d = br_d, bi_d

            br_d, bi_d = self.vector_soft_shrink(cD_re, cD_im, thresh * vector_strength)
            cD_re_d, cD_im_d = br_d, bi_d

            denoised_details_re.append((cH_re_d, cV_re_d, cD_re_d))
            denoised_details_im.append((cH_im_d, cV_im_d, cD_im_d))

        # Build new coeffs lists
        coeffs_re_d = [cA_re] + denoised_details_re
        coeffs_im_d = [cA_im] + denoised_details_im

        # Reconstruct
        re_d = pywt.waverec2(coeffs_re_d, wavelet)
        im_d = pywt.waverec2(coeffs_im_d, wavelet)

        # Crop to original shape (waverec2 might give larger shape)
        if re_d.shape != orig_shape:
            re_d = re_d[:orig_shape[0], :orig_shape[1]]
        if im_d.shape != orig_shape:
            im_d = im_d[:orig_shape[0], :orig_shape[1]]

        # Optional detail reinjection (improves perceptual quality)
        if detail_mix > 0:
            re_d = re_d + detail_mix * (re - re_d)
            im_d = im_d + detail_mix * (im - im_d)

        # Re-scale back
        denoised = (re_d + 1j * im_d) * scale
        
        # Preserve original magnitude (like _wrap_filt does) - only filter phase
        denoised = np.abs(denoised) * np.exp(1j * np.angle(denoised))
        
        # Restore zeros
        denoised[zero_mask] = 0
        
        return denoised

    def _wavelet_filt(self, ph, wavelet='sym4', level=3, base_thresh=350.0,
                      vector_strength=30.0, detail_mix=0.0, grid_size=None):
        """
        Wavelet denoising for complex phase images (based on _wrap_filt pattern).
        Parameters are automatically adjusted based on pixel spacing (grid_size).

        Parameters:
        ph : 2D ndarray
            Input complex phase image
        wavelet : str, optional
            Wavelet type (default: 'sym4')
        level : int, optional
            Decomposition level (default: 2, auto-adjusted if grid_size provided)
        base_thresh : float, optional
            Base threshold scaling factor (default: 0.6, auto-adjusted if grid_size provided)
        vector_strength : float, optional
            Vector shrinkage strength multiplier (default: 1.0)
        detail_mix : float, optional
            Detail reinjection factor (default: 0.0)
        grid_size : float, optional
            Pixel spacing in meters (default: None). If provided, parameters are adjusted.

        Returns:
        ph_out : 2D ndarray
            Denoised complex phase image
        """
        
        return self.denoise_complex_wavelet(ph, wavelet, level, base_thresh,
                                           vector_strength, detail_mix)
    
    def _wrap_filt(self, ph, n_win, alpha, n_pad=[], low_flag='n'):
        """
        Goldstein adaptive and lowpass filtering

        Parameters:
        ph : 2D ndarray
            Input wrapped phase image
        n_win : int
            Window size
        alpha : float
            Goldstein filter exponent
        n_pad : int, optional
            Padding size (defaults to 25% of window size)
        low_flag : str, optional
            If 'y', also compute lowpass filtered output

        Returns:
        ph_out : 2D ndarray
            Filtered phase image (Goldstein)
        ph_out_low : 2D ndarray or None
            Lowpass filtered phase image if low_flag=='y', else None
        """
        if len(n_pad) == 0 or n_pad is None:
            n_pad = round(n_win * 0.25)

        if low_flag is None:
            low_flag = 'n'

        n_i, n_j = ph.shape
        n_inc = n_win // 2
        n_win_i = int(np.ceil(n_i / n_inc)) - 1
        n_win_j = int(np.ceil(n_j / n_inc)) - 1

        ph_out = np.zeros_like(ph, dtype=complex)
        if low_flag.lower() == 'y':
            ph_out_low = np.zeros_like(ph, dtype=complex)
        else:
            ph_out_low = None

        # Create windowing function
        x = np.arange(0, n_win//2)
        X, Y = np.meshgrid(x, x)
        X = X + Y
        wind_func = np.block([[X, np.fliplr(X)], [np.flipud(X), np.flipud(np.fliplr(X))]])

        # Replace NaNs with zeros
        ph = np.nan_to_num(ph, nan=0)
        
        # Create smoothing kernel
        B = np.outer(windows.gaussian(7, std=1.2), windows.gaussian(7, std=1.2))
        ph_bit = np.zeros((n_win + n_pad, n_win + n_pad), dtype=complex)

        # Create lowpass filter
        L = ifftshift(np.outer(windows.gaussian(n_win + n_pad, std=16), 
                             windows.gaussian(n_win + n_pad, std=16)))

        for ix1 in range(n_win_i):
            wf = wind_func.copy()
            i1 = ix1 * n_inc
            i2 = i1 + n_win
            
            if i2 > n_i:
                i_shift = i2 - n_i
                i2 = n_i
                i1 = n_i - n_win
                wf = np.vstack((np.zeros((i_shift, n_win)), wf[:(n_win-i_shift),:]))

            for ix2 in range(n_win_j):
                wf2 = wf.copy()
                j1 = ix2 * n_inc
                j2 = j1 + n_win
                
                if j2 > n_j:
                    j_shift = j2 - n_j
                    j2 = n_j
                    j1 = n_j - n_win
                    wf2 = np.hstack((np.zeros((n_win, j_shift)), wf2[:,:(n_win-j_shift)]))

                ph_bit[:n_win,:n_win] = ph[i1:i2,j1:j2]
                ph_fft = fft2(ph_bit)
                H = np.abs(ph_fft)
                H = ifftshift(convolve2d(fftshift(H), B, mode='same'))
                meanH = np.median(H)
                
                if meanH != 0:
                    H = H / meanH
                H = H ** alpha

                ph_filt = ifft2(ph_fft * H)
                ph_filt = ph_filt[:n_win,:n_win] * wf2

                if low_flag.lower() == 'y':
                    ph_filt_low = ifft2(ph_fft * L)
                    ph_filt_low = ph_filt_low[:n_win,:n_win] * wf2

                if np.isnan(ph_filt[0,0]):
                    raise ValueError('Filtered phase contains NaNs in _wrap_filt')

                ph_out[i1:i2,j1:j2] += ph_filt
                if low_flag.lower() == 'y':
                    ph_out_low[i1:i2,j1:j2] += ph_filt_low

        # Reset magnitude to original values
        ph_out = np.abs(ph) * np.exp(1j * np.angle(ph_out))
        if low_flag.lower() == 'y':
            ph_out_low = np.abs(ph) * np.exp(1j * np.angle(ph_out_low))
            return ph_out, ph_out_low
        else:
            return ph_out, None
    
    def _uw_grid_wrapped(self, ph_in, xy_in, options):
        print('      -> Resampling phase to grid...')
        if not 'grid_size' in options:
            options['grid_size'] = 200
        if not 'prefilt_win' in options:
            options['prefilt_win'] = 32
        # Use only options['goldfilt_flag'] from parms (unwrap_prefilter_flag) via _ps._ps_unwrap;
        # do not re-read in.json here (avoids conflicting duplicate keys in stamps.ps_parms).
        options['goldfilt_flag'] = _unwrap_prefilter_yn(options.get('goldfilt_flag', 'n'))
        if options['goldfilt_flag'] == 'y':
            options['lowfilt_flag'] = 'y'
            options['wavelet_filt_flag'] = 'n'
        else:
            options['lowfilt_flag'] = 'n'
            options['wavelet_filt_flag'] = 'y'
        if not 'gold_alpha' in options:
            options['gold_alpha'] = 0.8
        if not 'ph_uw_predef' in options:
            options['ph_uw_predef'] = np.array([])

        ph_in_predef = options['ph_uw_predef']
        if ph_in_predef.shape[0] == 0:
            predef_flag = 'n'
        else:
            predef_flag = 'y'
            
        n_ps, n_ifg = ph_in.shape

        print(f"         Number of interferograms  : {n_ifg}")
        print(f"         Number of points per ifg  : {n_ps}")

        if not np.iscomplexobj(ph_in) and np.sum(ph_in == 0) > 0:
            raise ValueError("Some phase values are zero")

        xy_in[:, 0] = np.arange(0, n_ps)

        if options['grid_size'] == 0:
            grid_x_min = 0
            grid_y_min = 0
            n_i = int(np.max(xy_in[:, 1]))
            n_j = int(np.max(xy_in[:, 2]))
            grid_ij = np.column_stack((xy_in[:, 1], xy_in[:, 2]))
        else:
            grid_x_min = np.min(xy_in[:, 1])
            grid_y_min = np.min(xy_in[:, 2])

            grid_ij = np.zeros((n_ps, 2))
            grid_ij[:, 0] = np.ceil((xy_in[:, 2] - grid_y_min + 1e-3) / options['grid_size'])
            grid_ij[grid_ij[:, 0] == np.amax(grid_ij[:, 0]), 0] = np.amax(grid_ij[:, 0]) - 1
            grid_ij[:, 1] = np.ceil((xy_in[:, 1] - grid_x_min + 1e-3) / options['grid_size'])
            grid_ij[grid_ij[:, 1] == np.amax(grid_ij[:, 1]), 1] = np.amax(grid_ij[:, 1]) - 1

            n_i = int(np.amax(grid_ij[:, 0]))
            n_j = int(np.amax(grid_ij[:, 1]))

        ph_grid = np.zeros((n_i, n_j), dtype=complex)
        if predef_flag == 'y':
            ph_grid_uw = np.zeros((n_i, n_j), dtype=complex)
            N_grid_uw = np.zeros((n_i, n_j), dtype=complex)

        if min(ph_grid.shape) < options['prefilt_win']:
            raise ValueError(
                f"Minimum dimension of resampled grid ({min(ph_grid.shape)}) "
                f"is less than prefilter window size ({options['prefilt_win']})"
            )

        # Pre-compute grid indices as integers for vectorized operations (if grid_size != 0)
        if options['grid_size'] != 0:
            grid_r = (grid_ij[:, 0] - 1).astype(int)
            grid_c = (grid_ij[:, 1] - 1).astype(int)
        else:
            grid_r = (xy_in[:, 2].astype(int) - 1)
            grid_c = (xy_in[:, 1].astype(int) - 1)

        # --- Build full 3D phase grid for all IFGs in one vectorised pass ---
        print("      -> Building 3D phase grid...")
        if np.isrealobj(ph_in):
            ph_complex = np.exp(1j * ph_in).astype(np.complex64)  # (n_ps, n_ifg)
        else:
            ph_complex = ph_in.astype(np.complex64)

        ph_grid_3d = np.zeros((n_i, n_j, n_ifg), dtype=np.complex64)
        if options['grid_size'] == 0:
            ph_grid_3d[grid_r, grid_c, :] = ph_complex
        else:
            np.add.at(ph_grid_3d, (grid_r, grid_c), ph_complex)

        # PS-occupancy mask — identical for every IFG since all share the same PS locations
        nzix = np.any(ph_grid_3d != 0, axis=2)
        n_ps_grid = int(np.sum(nzix))
        nz_i, nz_j = np.where(nzix)

        print(f"         Number of resampled grid cells: {n_ps_grid}")
        print(f"         Number of preserved points: {ph_in.shape[0]}")

        # --- Batch filtering ---
        if options['wavelet_filt_flag'] == 'y':
            from joblib import Parallel, delayed
            print("      -> Applying wavelet filter (parallel over IFGs)...")
            ph_filt_list = Parallel(n_jobs=-1, prefer='threads')(
                delayed(self._wavelet_filt)(ph_grid_3d[:, :, k])
                for k in tqdm(range(n_ifg), desc="         Wavelet", leave=False)
            )
            ph_grid_filt = np.stack(ph_filt_list, axis=2).astype(np.complex64)
            # goldfilt_flag=='n' in wavelet path → store original grid (matches original behaviour)
            ph = ph_grid_3d[nzix]   # (n_ps_grid, n_ifg)
            ph_lowpass = np.array([])
        else:
            # Goldstein CLAP: all IFGs at once
            if self._gpu_device is not None:
                print(f"      -> Applying batch Goldstein filter (hybrid CPU+GPU, {self._gpu_device})...")
            else:
                print("      -> Applying batch Goldstein filter (CPU)...")
            ph_grid_filt = StaMPSStep._clap_filt_batch_hybrid(
                ph_grid_3d, alpha=options['gold_alpha'], n_win=options['prefilt_win'],
                device=self._gpu_device
            )
            ph = ph_grid_filt[nzix]   # (n_ps_grid, n_ifg)
            if options['lowfilt_flag'].lower() == 'y':
                from scipy.ndimage import gaussian_filter
                sigma = max(options['prefilt_win'] // 8, 2)
                ph_lowpass_3d = np.empty_like(ph_grid_3d)
                for k in range(n_ifg):
                    sl = ph_grid_3d[:, :, k]
                    ph_lowpass_3d[:, :, k] = (
                        gaussian_filter(sl.real, sigma=sigma) +
                        1j * gaussian_filter(sl.imag, sigma=sigma)
                    ).astype(np.complex64)
                ph_lowpass = ph_lowpass_3d[nzix]   # (n_ps_grid, n_ifg)
                del ph_lowpass_3d
            else:
                ph_lowpass = np.array([])

        # --- Handle predefined unwrapped phase ---
        if predef_flag == 'y':
            ph_uw_predef = np.zeros((n_ps_grid, n_ifg), dtype=float)
            N_grid_uw = np.zeros((n_i, n_j), dtype=float)
            for i1 in range(n_ifg):
                ph_this_uw = ph_in_predef[:, i1]
                valid_mask_ps = ~np.isnan(ph_this_uw)
                if np.any(valid_mask_ps):
                    ph_grid_uw = np.zeros((n_i, n_j), dtype=float)
                    N_grid_uw.fill(0)
                    np.add.at(ph_grid_uw,
                              (grid_r[valid_mask_ps], grid_c[valid_mask_ps]),
                              ph_this_uw[valid_mask_ps])
                    np.add.at(N_grid_uw,
                              (grid_r[valid_mask_ps], grid_c[valid_mask_ps]), 1)
                    valid_cells = N_grid_uw > 0
                    ph_grid_uw[valid_cells] /= N_grid_uw[valid_cells]
                    ph_uw_predef[:, i1] = ph_grid_uw[nzix]
            for i1 in range(n_ifg):
                ix = ~np.isnan(ph_uw_predef[:, i1])
                ph_diff = np.angle(ph[ix, i1] * np.conj(np.exp(1j * ph_uw_predef[ix, i1])))
                ph_diff[np.abs(ph_diff) > 1] = np.nan
                ph_uw_predef[ix, i1] = ph_uw_predef[ix, i1] + ph_diff
        else:
            ph_uw_predef = np.array([])

        n_ps = n_ps_grid
        ij = np.column_stack([nz_i, nz_j])

        if options['grid_size'] == 0:
            xy = xy_in
        else:
            xy = np.column_stack([
                np.arange(0, n_ps_grid),
                (nz_j - 0.5) * options['grid_size'],
                (nz_i - 0.5) * options['grid_size']
            ])

        sio.savemat(os.path.join(self.config["processing_parameters"]["current_result"], 
                                self.patch_dir, 'step6/uw_grid.mat'),
                   {'ph': ph, 'ph_in': ph_in, 'ph_lowpass': ph_lowpass,
                    'ph_uw_predef': ph_uw_predef, 'ph_in_predef': ph_in_predef,
                    'xy': xy, 'ij': ij, 'nzix': nzix,
                    'grid_x_min': grid_x_min, 'grid_y_min': grid_y_min,
                    'n_i': n_i, 'n_j': n_j, 'n_ifg': n_ifg, 'n_ps': n_ps,
                    'grid_ij': grid_ij, 'pix_size': options['grid_size']})

        time.sleep(1)

    def _uw_interp(self):
        print('      -> Interpolating grid...')

        uw = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_grid.mat', squeeze_me=True)
        n_ps = int(uw['n_ps'])
        nzix = uw['nzix']
        nrow, ncol = nzix.shape

        y, x = np.where(nzix)
        xy = np.column_stack((np.arange(n_ps), x, y))

        try:
            base_dir = self.config["processing_parameters"]["current_result"]
            if not 'process' in base_dir:
                base_dir += '/process' 
            nodename = os.path.join(base_dir, self.patch_dir, 'step6', 'unwrap.1.node')
            with open(nodename, 'w') as fid:
                fid.write(f"{n_ps} 2 0 0\n")
                for row in xy:
                    fid.write(f"{row[0]} {row[1]} {row[2]}\n")

            _tri_log = os.path.join(base_dir, self.patch_dir, 'step6', 'triangle.log')
            ret = _triangle_run_exe(self.triangle_path, nodename, _tri_log)
            if ret != 0:
                raise RuntimeError("triangle command failed (unwrap mesh)")

            # Read edges
            with open(os.path.join(base_dir, self.patch_dir, 'step6', 'unwrap.2.edge'), 'r') as fid:
                header = list(map(int, fid.readline().split()))
                N = header[0]
                edgs = []
                for _ in range(N):
                    edgs.append(list(map(int, fid.readline().split())))
            n_edge = len(edgs)
            if n_edge != N:
                raise RuntimeError('missing lines in unwrap.2.edge')

            # Read elements
            with open(os.path.join(base_dir, self.patch_dir, 'step6', 'unwrap.2.ele'), 'r') as fid:
                header = list(map(int, fid.readline().split()))
                N = header[0]
                ele = []
                for _ in range(N):
                    ele.append(list(map(int, fid.readline().split())))
            n_ele = len(ele)
            if n_ele != N:
                raise RuntimeError('missing lines in unwrap.2.ele')
        except Exception as e:
            print(f"Warning: Error in _uw_interp: {e}")
            pass

        # Grid mesh
        X, Y = np.meshgrid(np.arange(ncol), np.arange(nrow))
        grid_points = np.vstack((X.ravel(), Y.ravel())).T
        xy_nodes = xy[:, 1:3]

        tree = cKDTree(xy_nodes)
        _, Z_flat = tree.query(grid_points)
        Z = Z_flat.reshape(nrow, ncol)

        # Construct grid edges
        Zvec = Z.ravel()
        grid_edges = np.column_stack((Zvec[:-nrow], Zvec[nrow:]))  # vertical edges
        Zvec_row = Z.T.ravel()
        grid_edges = np.vstack((grid_edges, np.column_stack((Zvec_row[:-ncol], Zvec_row[ncol:]))))  # horizontal edges

        sort_edges = np.sort(grid_edges, axis=1)
        edge_sign = np.where(grid_edges[:, 0] < grid_edges[:, 1], 1, -1)

        alledges, J2 = np.unique(sort_edges, axis=0, return_inverse=True)
        sameix = alledges[:, 0] == alledges[:, 1]
        alledges[sameix] = 0

        edgs_unique, J3 = np.unique(alledges, axis=0, return_inverse=True)
        edgs_final = edgs_unique[1:]  # skip dummy edge
        edgs_final = np.column_stack((np.arange(len(edgs_final)), edgs_final))

        gridedgeix = (J3[J2] - 1) * edge_sign

        colix = gridedgeix[:nrow * (ncol - 1)].reshape(nrow, ncol - 1)
        rowix = gridedgeix[nrow * (ncol - 1):].reshape(ncol, nrow - 1).T

        print(f"         Number of unique edges in grid: {len(edgs_final)}")

        sio.savemat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_interp.mat', {
            'edgs': edgs_final,
            'n_edge': len(edgs_final),
            'rowix': rowix,
            'colix': colix,
            'Z': Z
        })

    def _uw_sb_smooth_unwrap(self,bounds, OPTIONS, G, W, dph, x1, *args):

        if OPTIONS is None or len(OPTIONS) == 0:
            scale, runs, grid = 4, 3, 4
            ts = np.linspace(1.5, 2.5, runs)
            matrix, newton, talk = 0, 0, 1
        else:
            OPTIONS = list(OPTIONS) + [0] * (8 - len(OPTIONS))  # pad to length 8
            scale = OPTIONS[0] if OPTIONS[0] else 4
            runs = OPTIONS[1] if OPTIONS[1] else 3
            grid = OPTIONS[2] if OPTIONS[2] else 4
            ts = np.full(runs, OPTIONS[3]) if OPTIONS[3] else np.linspace(2, 3, runs)
            matrix, newton, talk = OPTIONS[4:7]

        if np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("All the values in the first column of bounds must be less than those in the second.")

        p = bounds.shape[0]
        n = G.shape[1]

        count = np.zeros(runs, dtype=int)
        energy = np.full((100 * scale * 9, runs), np.inf)
        vals = np.concatenate([2.0 ** -np.arange(1, grid + 1), [0], -2.0 ** -np.arange(1, grid + 1)])
        delta = 0.5 * np.abs(bounds[:, 0] - bounds[:, 1])
        mhat = np.zeros((p, runs))
        F = np.zeros(runs)
        model = {}

        for k in tqdm(range(runs), desc="            Progress: "):
            c = 0
            bestmodel = np.random.rand(p, 100) * (bounds[:, 1] - bounds[:, 0])[:, None] + bounds[:, 0][:, None]
            O = np.zeros(100)

            for e in range(100):
                m = bestmodel[:, e]
                step_hat = m[0] * x1 + m[1] * n / 2 * np.sin(2 * np.pi / n * x1 - m[2]) + m[3] * n / 2 * np.sin(4 * np.pi / n * x1 - m[4])
                dph_hat = G @ step_hat
                dph_r = (dph - dph_hat) / (2 * np.pi)
                dph_r = W @ (np.abs(dph_r - np.round(dph_r))) * 2 * np.pi
                O[e] = np.sum(dph_r) + np.sum(np.abs(np.diff(step_hat))) / 5

            tc = np.log10(np.mean(O)) - ts[k]
            bestmodel = bestmodel[:, [np.argmin(O)]]

            if talk:
                print(f"\n\nBeginning run #{k + 1:02d}. Critical temperature at {10 ** tc:.2f}.")
                print("------------------------------------------------")
                print("f-Calls\t\tTemperature\tMinimum f-Value")
                print("------------------------------------------------")

            x = scale * np.array([1, 2, 4, 6, 10, 6, 4, 2, 1])
            t = np.sum(x)
            temp = np.logspace(tc + 1, tc - 1, 9)
            T = np.repeat(temp, x)
            
            # Store all model states and energies for this run
            run_models = []
            run_energies = []

            for w in range(t):
                temperature = T[w]
                c += 1
                if talk and c % 10 == 0:
                    print(f"{count[k]:7d}\t\t{temperature:7.2f}\t\t{np.min(energy[:c - 1, k]):7.2f}")

                for px in range(p):
                    if delta[px] == 0:
                        continue
                    v = bestmodel[px] + vals * delta[px]
                    v = v[(v <= bounds[px, 1]) & (v >= bounds[px, 0])]
                    mm = np.tile(bestmodel, (1, len(v)))
                    mm[px, :] = v
                    NM = mm.shape[1]
                    count[k] += NM
                    O = np.zeros(NM)

                    for e in range(NM):
                        step_hat = mm[0, e] * x1 + mm[1, e] * n / 2 * np.sin(2 * np.pi / n * x1 - mm[2, e]) + \
                                    mm[3, e] * n / 2 * np.sin(4 * np.pi / n * x1 - mm[4, e])
                        dph_hat = G @ step_hat
                        dph_r = (dph - dph_hat) / (2 * np.pi)
                        dph_r = np.abs(W @ (dph_r - np.round(dph_r))) * 2 * np.pi
                        O[e] = np.sum(dph_r) + np.sum(np.abs(np.diff(step_hat))) / 5

                    dist, nanflag = StaMPSStep._make_pdf_static(temperature, O)
                    if isinstance(nanflag, np.ndarray) and len(nanflag):
                        for u in nanflag:
                            print("Warning: NaN in cost function for model:", mm[:, u])

                    s = np.where(np.cumsum(dist) >= np.random.rand())[0]
                    if len(s) == 0:
                        raise RuntimeError("Probability distribution is empty.")

                    s = s[0]
                    bestmodel[px, 0] = mm[px, s]
                    energy[c - 1, k] = O[s]
                    model[(k, c)] = bestmodel[:, 0].copy()
                    
                    # Store model and energy for this iteration
                    run_models.append(bestmodel[:, 0].copy())
                    run_energies.append(O[s])

            # Find the model with minimum energy for this run
            F[k] = np.min(energy[:, k])
            min_energy_idx = np.argmin(run_energies)
            mhat[:, k] = run_models[min_energy_idx]

        i = np.argmin(F)
        m = mhat[:, i]
        dph_smooth_series = m[0] * x1 + m[1] * n / 2 * np.sin(2 * np.pi / n * x1 - m[2]) + m[3] * n / 2 * np.sin(4 * np.pi / n * x1 - m[4])

        return dph_smooth_series

    @staticmethod
    def _eprob_static(temp, v):
        """Static version of _eprob function for parallel processing."""
        toobig = 708.3964185322641
        pdf = v / temp
        mpdf = np.max(pdf)
        if mpdf > toobig:
            scale = mpdf / toobig
            pdf = np.exp(-pdf / scale)
            pdf = (pdf / np.max(pdf)) ** scale
        else:
            pdf = np.exp(-pdf)
            pdf /= np.max(pdf)
        return pdf / np.sum(pdf)

    @staticmethod
    def _make_pdf_static(temp, v):
        """Static version of _make_pdf function for parallel processing."""
        bad = np.isnan(v)
        if not np.any(bad):
            return StaMPSStep._eprob_static(temp, v), 0
        else:
            good = ~bad
            w = v[good]
            pdf = StaMPSStep._eprob_static(temp, w)
            full_pdf = np.zeros_like(v)
            full_pdf[good] = pdf
            return full_pdf, np.where(bad)[0]

    @staticmethod
    def _uw_sb_smooth_unwrap_static(bounds, OPTIONS, G, W, dph, x1):
        """Static version of _uw_sb_smooth_unwrap for parallel processing - optimized for speed."""

        if OPTIONS is None or len(OPTIONS) == 0:
            scale, runs, grid = 4, 3, 4
            ts = np.linspace(1.5, 2.5, runs)
            matrix, newton, talk = 0, 0, 1
        else:
            OPTIONS = list(OPTIONS) + [0] * (8 - len(OPTIONS))  # pad to length 8
            scale = OPTIONS[0] if OPTIONS[0] else 4
            runs = OPTIONS[1] if OPTIONS[1] else 3
            grid = OPTIONS[2] if OPTIONS[2] else 4
            ts = np.full(runs, OPTIONS[3]) if OPTIONS[3] else np.linspace(2, 3, runs)
            matrix, newton, talk = OPTIONS[4:7]

        if np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("All the values in the first column of bounds must be less than those in the second.")

        p = bounds.shape[0]
        n = G.shape[1]
        
        # Pre-compute constants to avoid repeated calculations
        n_half = n / 2
        two_pi_over_n = 2 * np.pi / n
        four_pi_over_n = 4 * np.pi / n
        two_pi = 2 * np.pi
        inv_two_pi = 1.0 / two_pi
        diff_scale = 1.0 / 5.0

        count = np.zeros(runs, dtype=int)
        energy = np.full((100 * scale * 9, runs), np.inf)
        vals = np.concatenate([2.0 ** -np.arange(1, grid + 1), [0], -2.0 ** -np.arange(1, grid + 1)])
        delta = 0.5 * np.abs(bounds[:, 0] - bounds[:, 1])
        mhat = np.zeros((p, runs))
        F = np.zeros(runs)
        model = {}
        
        # Pre-compute sin arguments for x1 (used frequently)
        x1_sin_arg1 = two_pi_over_n * x1
        x1_sin_arg2 = four_pi_over_n * x1

        # Pre-compute bounds range for faster random generation
        bounds_range = bounds[:, 1] - bounds[:, 0]
        bounds_min = bounds[:, 0]
        
        for k in range(runs):
            c = 0
            # Optimized random generation
            bestmodel = np.random.rand(p, 100) * bounds_range[:, None] + bounds_min[:, None]
            
            # Optimized evaluation of initial 100 models
            O = np.zeros(100, dtype=np.float32)  # Use float32 for speed
            # Pre-compute diff of x1 once (used in all iterations)
            x1_diff = np.abs(np.diff(x1)) * diff_scale
            
            for e in range(100):
                m = bestmodel[:, e]
                # Optimized step_hat computation
                step_hat = m[0] * x1 + n_half * (m[1] * np.sin(x1_sin_arg1 - m[2]) + m[3] * np.sin(x1_sin_arg2 - m[4]))
                dph_hat = G @ step_hat
                dph_r = (dph - dph_hat) * inv_two_pi
                dph_r = W @ (np.abs(dph_r - np.round(dph_r))) * two_pi
                # Use pre-computed diff
                step_diff = np.abs(np.diff(step_hat))
                O[e] = np.sum(dph_r) + np.sum(step_diff) * diff_scale

            tc = np.log10(np.mean(O)) - ts[k]
            best_idx = np.argmin(O)
            bestmodel = bestmodel[:, best_idx:best_idx+1]

            if talk:
                print(f"\n\nBeginning run #{k + 1:02d}. Critical temperature at {10 ** tc:.2f}.")
                print("------------------------------------------------")
                print("f-Calls\t\tTemperature\tMinimum f-Value")
                print("------------------------------------------------")

            x = scale * np.array([1, 2, 4, 6, 10, 6, 4, 2, 1])
            t = np.sum(x)
            temp = np.logspace(tc + 1, tc - 1, 9)
            T = np.repeat(temp, x)

            # Store all model states and energies for this run
            run_models = []
            run_energies = []
            best_energy = np.inf
            no_improvement_count = 0

            for w in range(t):
                temperature = T[w]
                c += 1
                if talk and c % 10 == 0:
                    print(f"{count[k]:7d}\t\t{temperature:7.2f}\t\t{np.min(energy[:c - 1, k]):7.2f}")

                for px in range(p):
                    if delta[px] == 0:
                        continue
                    v = bestmodel[px, 0] + vals * delta[px]
                    v = v[(v <= bounds[px, 1]) & (v >= bounds[px, 0])]
                    if len(v) == 0:
                        continue
                    
                    NM = len(v)
                    if NM == 0:
                        continue
                    mm = np.tile(bestmodel, (1, NM))
                    mm[px, :] = v
                    count[k] += NM
                    O = np.zeros(NM)

                    # Optimized inner loop - compute step_hat for all candidates
                    for e in range(NM):
                        # Optimized step_hat computation using pre-computed values
                        step_hat = mm[0, e] * x1 + n_half * (mm[1, e] * np.sin(x1_sin_arg1 - mm[2, e]) + 
                                                               mm[3, e] * np.sin(x1_sin_arg2 - mm[4, e]))
                        dph_hat = G @ step_hat
                        dph_r = (dph - dph_hat) * inv_two_pi
                        dph_r = W @ (np.abs(dph_r - np.round(dph_r))) * two_pi
                        # Optimized diff computation
                        step_diff = np.abs(np.diff(step_hat))
                        O[e] = np.sum(dph_r) + np.sum(step_diff) * diff_scale

                    dist, nanflag = StaMPSStep._make_pdf_static(temperature, O)
                    if isinstance(nanflag, np.ndarray) and len(nanflag):
                        for u in nanflag:
                            print("Warning: NaN in cost function for model:", mm[:, u])

                    # Optimized random selection
                    cumsum_dist = np.cumsum(dist)
                    r = np.random.rand()
                    s = np.searchsorted(cumsum_dist, r)
                    if s >= len(dist):
                        s = len(dist) - 1

                    bestmodel[px, 0] = mm[px, s]
                    current_energy = O[s]
                    energy[c - 1, k] = current_energy
                    
                    # Store model and energy (avoid unnecessary copy)
                    run_models.append(bestmodel[:, 0].copy())
                    run_energies.append(current_energy)
                    
                    # Early termination if energy improves significantly
                    if current_energy < best_energy - 1e-6:
                        best_energy = current_energy
                        no_improvement_count = 0
                    else:
                        no_improvement_count += 1
                        # Early exit if no improvement for many iterations (only in later stages)
                        if w > t // 2 and no_improvement_count > 50:
                            break
                
                if no_improvement_count > 50:
                    break

            # Find the model with minimum energy for this run
            F[k] = np.min(energy[:c, k])
            if run_energies:
                min_energy_idx = np.argmin(run_energies)
                mhat[:, k] = run_models[min_energy_idx]

        i = np.argmin(F)
        m = mhat[:, i]
        # Optimized final computation
        dph_smooth_series = m[0] * x1 + n_half * (m[1] * np.sin(x1_sin_arg1 - m[2]) + m[3] * np.sin(x1_sin_arg2 - m[4]))

        return dph_smooth_series

    @staticmethod
    def _process_edge_chunk_worker(args):
        """Worker function for parallel processing of edge chunks."""
        chunk_indices, m_minmax, anneal_opts, G, W, ph_slice, x = args
        results = []
        for i, original_idx in enumerate(chunk_indices):
            # Extract phase from the slice (already extracted for this chunk)
            dph = np.angle(ph_slice[i, :])
            # Process using the core simulated annealing routine
            res = StaMPSStep._uw_sb_smooth_unwrap_static(m_minmax, anneal_opts, G, W, dph, x)
            results.append((original_idx, res))
        return results

    def _gradient_filt(self, ph, n_win):
        """
        Determine 2-D gradient through FFT.

        Parameters:
            ph (ndarray): Phase grid (2D array)
            n_win (int): Window size

        Returns:
            ifreq (ndarray): i-direction gradient frequency map
            jfreq (ndarray): j-direction gradient frequency map
            ij (ndarray): Center positions of each window
            Hmag (ndarray): Normalized FFT magnitude per window
        """
        n_i, n_j = ph.shape
        n_inc = n_win // 4
        n_win_i = (n_i + n_inc - 1) // n_inc - 3
        n_win_j = (n_j + n_inc - 1) // n_inc - 3

        ph = np.nan_to_num(ph)
        ph_bit = np.zeros((n_win, n_win))

        Hmag = np.full((n_win_i, n_win_j), np.nan)
        ifreq = np.full_like(Hmag, np.nan)
        jfreq = np.full_like(Hmag, np.nan)
        ij = np.full((n_win_i * n_win_j, 2), np.nan)

        i = 0
        for ix1 in range(n_win_i):
            i1 = ix1 * n_inc
            i2 = i1 + n_win
            if i2 > n_i:
                i2 = n_i
                i1 = n_i - n_win
            for ix2 in range(n_win_j):
                j1 = ix2 * n_inc
                j2 = j1 + n_win
                if j2 > n_j:
                    j2 = n_j
                    j1 = n_j - n_win

                ph_bit[:, :] = ph[i1:i2, j1:j2]

                if np.sum(ph_bit != 0) < 6:
                    continue

                ph_fft = fft2(ph_bit)
                H = np.abs(ph_fft)
                Hmag_this = np.max(H)
                Hmag[ix1, ix2] = Hmag_this / np.mean(H)

                I = np.argmax(H)
                I1 = I % n_win
                I2 = I // n_win

                I1 = (I1 + n_win // 2) % n_win
                I1 = n_win if I1 == 0 else I1
                I2 = (I2 + n_win // 2) % n_win
                I2 = n_win if I2 == 0 else I2

                ifreq[ix1, ix2] = (I1 - n_win // 2 - 1) * 2 * np.pi / n_win
                jfreq[ix1, ix2] = (I2 - n_win // 2 - 1) * -2 * np.pi / n_win

                ij[i, :] = [(i1 + i2) / 2, (j1 + j2) / 2]
                i += 1

        return ifreq.T, jfreq.T, ij[:i, :], Hmag.T
    
    def _uw_sb_unwrap_space_time(self, day, ifgday_ix, bperp, options):
        print('      -> Unwrapping in time-space...')
        start_time = time.perf_counter()
        
        # Initialize parallel workers if not already set
        if not hasattr(self, 'clap_parallel_workers'):
            self.parms.load()
            clap_parallel_workers = self.parms.get('clap_parallel_workers')
            try:
                self.clap_parallel_workers = int(clap_parallel_workers) if clap_parallel_workers else self.config['computing_resources']['cpu']
            except (TypeError, ValueError):
                self.clap_parallel_workers = 0
        
        uw = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_grid.mat', squeeze_me=True)
        ui = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_interp.mat', squeeze_me=True)

        n_ifg = int(uw['n_ifg'])
        n_ps = int(uw['n_ps'])
        nzix = uw['nzix']
        ij = uw['ij']

        ph_grid = _unwrap_ph_grid_2d(uw['ph'], n_ps, n_ifg)

        if uw['ph_uw_predef'].shape[0] == 0:
            predef_flag = False
        else:
            predef_flag = True

        n_image = day.shape[0]
        nrow, ncol = ui['Z'].shape

        day_pos_ix = np.where(day.flatten() != 0)[0]
        dph_space = ph_grid[ui['edgs'][:, 2], :] * np.conj(ph_grid[ui['edgs'][:, 1], :])
        dph_space = dph_space.astype(np.complex128)
        if predef_flag:
            dph_space_uw = uw['ph_uw_predef'][ui['edgs'][:, 2]] - uw['ph_uw_predef'][ui['edgs'][:, 1]]
            predef_ix = ~np.isnan(dph_space_uw)
            dph_space_uw = dph_space_uw[predef_ix]
        else:
            predef_ix = np.array([])

        del uw
        
        with np.errstate(divide='ignore', invalid='ignore'):
            dph_space = dph_space / np.abs(dph_space)
        ifreq_ij = []
        jfreq_ij = []

        G = np.zeros((n_ifg, n_image), dtype=np.float32)
        for i in range(n_ifg):
            G[i, int(ifgday_ix[i, 0])] = -1
            G[i, int(ifgday_ix[i, 1])] = 1
        
        nzc_ix = np.sum(np.abs(G), axis=0) != 0  # Non-zero columns
        day = day[nzc_ix]
        n_image = day.shape[0]
        G = G[:, nzc_ix]

        zc_ix = np.where(nzc_ix==False)[0]
        zc_ix = np.sort(zc_ix)[::-1]  # Descending sort

        for idx in zc_ix:
            ifgday_ix[ifgday_ix > idx] -= 1
        n = G.shape[1]
        
        if options['la_flag'].lower() == 'y':
            print(f"         -> Estimating look angle error (elapsed time={round(time.perf_counter() - start_time)}s)")
            
            # Checkpoint file for edge reestimation results
            step6_dir = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'step6')
            os.makedirs(step6_dir, exist_ok=True)
            checkpoint_file = os.path.join(step6_dir, 'edge_reestimation_checkpoint.mat')
            
            # Try to load checkpoint
            checkpoint_loaded = False
            if os.path.exists(checkpoint_file):
                try:
                    checkpoint_data = sio.loadmat(checkpoint_file, squeeze_me=True)
                    # Validate checkpoint data
                    if ('K' in checkpoint_data and 'coh' in checkpoint_data and 
                        'n_edge' in checkpoint_data and 'n_ifg' in checkpoint_data):
                        checkpoint_n_edge = int(checkpoint_data['n_edge'])
                        checkpoint_n_ifg = int(checkpoint_data['n_ifg'])
                        
                        # Check if subtr_tropo matches (critical for checkpoint validity)
                        checkpoint_subtr_tropo = checkpoint_data.get('subtr_tropo', None)
                        current_subtr_tropo = self.parms.get("subtr_tropo")
                        
                        # Convert to string and normalize
                        if isinstance(checkpoint_subtr_tropo, np.ndarray):
                            checkpoint_subtr_tropo = checkpoint_subtr_tropo.item()
                        if isinstance(checkpoint_subtr_tropo, str):
                            checkpoint_subtr_tropo = checkpoint_subtr_tropo.lower()
                        else:
                            checkpoint_subtr_tropo = str(checkpoint_subtr_tropo).lower() if checkpoint_subtr_tropo is not None else None
                        
                        current_subtr_tropo = str(current_subtr_tropo).lower()
                        
                        # Verify dimensions match
                        if (checkpoint_n_edge == ui['n_edge'] and checkpoint_n_ifg == n_ifg):
                            # Check if subtr_tropo matches
                            if checkpoint_subtr_tropo == current_subtr_tropo:
                                K = checkpoint_data['K'].astype(np.float32)
                                coh = checkpoint_data['coh'].astype(np.float32)
                                
                                # Ensure correct shape
                                if K.shape == (ui['n_edge'],) and coh.shape == (ui['n_edge'],):
                                    checkpoint_loaded = True
                                    print(f"         -> Loaded edge reestimation checkpoint ({checkpoint_n_edge} edges, {n_ifg} IFGs, subtr_tropo={current_subtr_tropo})")
                                else:
                                    print(f"         -> Warning: Checkpoint shape mismatch, recomputing...")
                            else:
                                print(f"         -> Warning: Checkpoint subtr_tropo mismatch (checkpoint: {checkpoint_subtr_tropo}, current: {current_subtr_tropo}), recomputing...")
                        else:
                            print(f"         -> Warning: Checkpoint dimensions mismatch (edges: {checkpoint_n_edge} vs {ui['n_edge']}, IFGs: {checkpoint_n_ifg} vs {n_ifg}), recomputing...")
                    else:
                        print(f"         -> Warning: Checkpoint file missing required fields, recomputing...")
                except Exception as e:
                    print(f"         -> Warning: Failed to load checkpoint ({e}), recomputing...")

            # Process edges if checkpoint not loaded
            if not checkpoint_loaded:
                bperp_range = _unwrap_safe_bperp_range(bperp)
                ix = np.where(np.abs(np.diff(ifgday_ix, axis=1)) == 1)[0]
                if len(ix) >= len(day) - 1:
                    print('         -> Single image sequential daisy chain of interferograms')
                    dph_sub = dph_space[:, ix]
                    bperp_sub = bperp[ix]
                    bperp_range_sub = _unwrap_safe_bperp_range(bperp_sub)
                    n_trial_wraps = options['n_trial_wraps'] * (bperp_range_sub / bperp_range)
                else:
                    ifgs_per_image = np.sum(np.abs(G), axis=0)
                    max_ifgs_per_image = np.amax(ifgs_per_image)
                    max_ix = np.argmax(ifgs_per_image)
                    if max_ifgs_per_image >= len(day) - 2:
                        print('         -> Multiple image sequential daisy chain of interferograms')
                        # Select interferograms using the chosen master image
                        ix = G[:, max_ix] != 0
                        gsub = G[ix, max_ix]
                        sign_ix = -np.sign(gsub.astype(np.float32))

                        dph_sub = dph_space[:, ix]  # dph for selected interferograms
                        bperp_sub = bperp[ix].copy()

                        # Flip bperp sign for negative direction
                        bperp_sub[sign_ix == -1] = -bperp_sub[sign_ix == -1]

                        # Add master bperp (0) at the end
                        bperp_sub = np.concatenate([bperp_sub, [0]])

                        # Flip dph sign by taking conjugate where needed
                        sign_matrix = np.tile(sign_ix, (ui['n_edge'], 1))  # shape: (n_edge, num_selected_ifgs)
                        dph_sub[sign_matrix == -1] = np.conj(dph_sub[sign_matrix == -1])

                        # Add master interferogram with zero phase (mean magnitude)
                        dph_sub = np.hstack([dph_sub, np.mean(np.abs(dph_sub), axis=1, keepdims=True)])

                        # Get slave image indices relative to max_ix (master)
                        slave_ix = np.sum(ifgday_ix[ix, :], axis=1) - max_ix
                        slave_ix = slave_ix.astype(np.int32)
                        day_sub = day[np.concatenate([slave_ix, [max_ix]])]
                        sort_ix = np.argsort(day_sub, axis=0)
                        day_sub = np.sort(day_sub, axis=0)

                        # Sort by ascending day
                        dph_sub = dph_sub[:, sort_ix]
                        bperp_sub = bperp_sub[sort_ix]
                        # Compute perpendicular baseline differences between sequential image pairs
                        bperp_sub = np.diff(bperp_sub, axis=0)
                        bperp_range_sub = _unwrap_safe_bperp_range(bperp_sub)
                        n_trial_wraps = options['n_trial_wraps'] * (bperp_range_sub / bperp_range)
                        n_sub = len(day_sub)

                        # Sequential phase differences between adjacent acquisitions
                        dph_sub = dph_sub[:, 1:] * np.conj(dph_sub[:, :-1])

                        # Normalize to unit magnitude
                        with np.errstate(divide='ignore', invalid='ignore'):
                            dph_sub /= np.abs(dph_sub)
                    else:
                        dph_sub = dph_space
                        bperp_sub = bperp
                        bperp_range_sub = bperp_range
                        n_trial_wraps = options['n_trial_wraps'] * (bperp_range_sub / bperp_range)

                n_trial_wraps = float(np.asarray(n_trial_wraps).reshape(-1)[0])
                if not np.isfinite(n_trial_wraps) or n_trial_wraps <= 0:
                    n_trial_wraps = float(options['n_trial_wraps'])

                trial_mult = np.arange(-int(np.ceil(8 * n_trial_wraps).item()), int(np.ceil(8 * n_trial_wraps).item()))
                n_trials = len(trial_mult)
                trial_phase = np.atleast_1d(
                    np.asarray(bperp_sub, dtype=np.float64) / float(bperp_range_sub) * (np.pi / 4)
                )
                trial_phase_mat = np.exp(-1j * trial_phase[:, np.newaxis] * trial_mult[np.newaxis, :])
                K = np.zeros(ui['n_edge'], dtype=np.float32)
                coh = np.zeros(ui['n_edge'], dtype=np.float32)
                
                # Vectorized batch computation for all edges (replaces per-edge loop)
                _n_edge = ui['n_edge']
                print(f'         -> Reestimating edges info (vectorized, {_n_edge} edges)...', end='', flush=True)
                # Phase matching via single matmul: (n_edge, n_sub) @ (n_sub, n_trials)
                _phaser_sums = dph_sub @ trial_phase_mat          # (n_edge, n_trials) complex
                _abs_sums = np.abs(dph_sub).sum(axis=1, keepdims=True).clip(1e-10)
                _coh_all = np.abs(_phaser_sums) / _abs_sums       # (n_edge, n_trials)
                _cmx_ix = np.argmax(_coh_all, axis=1)             # (n_edge,)
                _coh_max = _coh_all[np.arange(_n_edge), _cmx_ix]  # (n_edge,)
                # Suppress peak region to find second-best (vectorized)
                _pw = max(3, n_trials // 20)
                _ir = np.arange(n_trials)
                _in_peak = ((_ir[np.newaxis, :] >= np.maximum(0, _cmx_ix[:, np.newaxis] - _pw)) &
                            (_ir[np.newaxis, :] <= np.minimum(n_trials - 1, _cmx_ix[:, np.newaxis] + _pw)))
                _second_max = np.where(_in_peak, 0.0, _coh_all).max(axis=1)
                _valid = (_coh_max - _second_max) > 0.1
                _K0_all = (np.pi / 4 / bperp_range_sub) * trial_mult[_cmx_ix].astype(np.float64)
                if _valid.any():
                    _vi = np.where(_valid)[0]
                    _dph_v = dph_sub[_vi]                          # (n_valid, n_sub)
                    _K0_v = _K0_all[_vi]
                    _rph = _dph_v * np.exp(-1j * _K0_v[:, np.newaxis] * bperp_sub[np.newaxis, :])
                    _off = _rph.sum(axis=1, keepdims=True)
                    _rph_ang = np.angle(_rph * np.conj(_off))      # (n_valid, n_sub)
                    _wt = np.abs(_dph_v)
                    _wb = _wt * bperp_sub[np.newaxis, :]
                    _wr = _wt * _rph_ang
                    _denom = (_wb * _wb).sum(axis=1)
                    _mopt = np.where(_denom > 0, (_wb * _wr).sum(axis=1) / _denom, 0.0)
                    _Kv = (_K0_v + _mopt).astype(np.float32)
                    _pr = _dph_v * np.exp(-1j * _Kv[:, np.newaxis] * bperp_sub[np.newaxis, :])
                    _coh_v = (np.abs(_pr.sum(axis=1)) / np.abs(_pr).sum(axis=1).clip(1e-10)).astype(np.float32)
                    K[_vi] = _Kv
                    coh[_vi] = _coh_v
                print(f' done ({_valid.sum()} valid / {_n_edge} edges)')
                
                # Save checkpoint after computing K and coh
                try:
                    current_subtr_tropo = self.parms.get("subtr_tropo")
                    sio.savemat(checkpoint_file, {
                        'K': K,
                        'coh': coh,
                        'n_edge': ui['n_edge'],
                        'n_ifg': n_ifg,
                        'subtr_tropo': current_subtr_tropo  # Save subtr_tropo value
                    }, do_compression=True)
                    # print(f"         -> Saved edge reestimation checkpoint to {checkpoint_file} (subtr_tropo={current_subtr_tropo})")
                except Exception as e:
                    print(f"         -> Warning: Failed to save checkpoint: {e}")
                
                del trial_phase_mat
                del dph_sub
            
            # Apply coherence threshold (even if loaded from checkpoint)
            K[coh < 0.31] = 0
            dph_space = dph_space * np.exp(-1j * np.outer(K, bperp.T))
            if predef_flag:
                dph_scla = K * bperp.T
                dph_space_uw = dph_space_uw - dph_scla[predef_ix]
                del dph_scla
        
        spread = sparse.lil_matrix((ui['n_edge'], n_ifg), dtype=np.float32)
        if options['unwrap_method'] == '2D':
            dph_space_uw = np.angle(dph_space)
            if options['la_flag'].lower() == 'y':
                dph_space_uw = dph_space_uw + K * bperp.T
            dph_noise = np.array([], dtype=np.complex128)
            sio.savemat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_space_time.mat', {'dph_space_uw': dph_space_uw, 'spread': spread, 'dph_noise': dph_noise})
        elif options['unwrap_method'] == '3D_NO_DEF':
            dph_noise = np.angle(dph_space)
            dph_space_uw = np.angle(dph_space)
            if options['la_flag'].lower() == 'y':
                dph_space_uw = dph_space_uw + K * bperp.T
            sio.savemat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_space_time.mat', {'dph_space_uw': dph_space_uw, 'dph_noise': dph_noise, 'spread': spread})
        else:
            print(f'         -> Smoothing in time (elapsed time={round(time.perf_counter() - start_time)}s)')
            if options['unwrap_method'] == '3D_FULL':
                # Initialize smoothed interferogram with NaNs
                dph_smooth_ifg = np.full_like(dph_space, np.nan, dtype=np.float32)

                for i in range(n_image):
                    ix = G[:, i] != 0
                    if np.sum(ix) >= n_image - 2:
                        gsub = G[ix, i]
                        dph_sub = dph_space[:, ix]

                        sign_ix = -np.sign(gsub.astype(np.float32))[np.newaxis, :]
                        sign_ix = np.tile(sign_ix, (ui['n_edge'], 1))
                        dph_sub = np.where(sign_ix == -1, np.conj(dph_sub), dph_sub)

                        slave_ix = np.sum(ifgday_ix[ix, :], axis=1) - i
                        slave_ix = slave_ix.astype(np.int32)
                        day_sub = day[slave_ix]

                        sort_ix = np.argsort(day_sub)
                        day_sub = day_sub[sort_ix]
                        dph_sub = dph_sub[:, sort_ix]
                        if dph_sub.ndim != 2:
                            dph_sub = dph_sub.squeeze()

                        dph_sub_angle = np.angle(dph_sub)
                        n_sub = len(day_sub)
                        dph_smooth = np.zeros((ui['n_edge'], n_sub), dtype=complex)
                        
                        # Pre-compute time differences matrix (n_sub x n_sub)
                        time_win_sq = 2 * options['time_win']**2
                        time_diff_matrix = day_sub[:, np.newaxis] - day_sub[np.newaxis, :]  # (n_sub, n_sub)
                        
                        # Pre-compute all weight factors at once
                        weight_matrix = np.exp(-(time_diff_matrix**2) / time_win_sq)  # (n_sub, n_sub)
                        weight_matrix = weight_matrix / np.sum(weight_matrix, axis=1, keepdims=True)  # Normalize each row
                        
                        # Vectorized computation for all time points
                        for i1 in range(n_sub):
                            weight_factor = weight_matrix[i1, :].reshape(-1, 1)  # (n_sub, 1)
                            time_diff = time_diff_matrix[i1, :].astype(np.float64)  # (n_sub,)

                            # Vectorized weighted mean computation
                            dph_mean = np.sum(dph_sub * weight_factor.T, axis=1)  # (n_edge,)

                            # Subtract weighted phase mean (wrapped)
                            dph_mean_angle = np.angle(dph_mean)
                            dph_mean_adj = np.mod(dph_sub_angle - dph_mean_angle[:, np.newaxis] + np.pi, 2 * np.pi) - np.pi  # (n_edge, n_sub)

                            GG = np.column_stack([np.ones(n_sub), time_diff])  # (n_sub, 2)

                            if GG.shape[0] > 1:
                                GG_tilde = GG * weight_factor         # L^{-1} G
                                dph_mean_adj_tilde = dph_mean_adj.T * weight_factor     # L^{-1} ph
                                m = np.linalg.lstsq(GG_tilde, dph_mean_adj_tilde, rcond=None)[0]
                            else:
                                m = np.zeros((GG.shape[1], ui['n_edge']))

                            # Reconstruct smoothed complex phase
                            dph_smooth[:, i1] = dph_mean * np.exp(1j * m[0, :])

                        phase_1 = np.angle(dph_smooth[:, 0])
                        delta_phase = np.angle(dph_smooth[:, 1:] * np.conj(dph_smooth[:, :-1]))
                        dph_smooth_sub = np.cumsum(np.hstack([phase_1[:, np.newaxis], delta_phase]), axis=1)
                        close_master_ix = np.where(slave_ix - i > 0)[0]
                        if len(close_master_ix) == 0:
                            close_master_ix = np.array([n_sub - 1])
                        else:
                            j = close_master_ix[0]
                            if j > 0:
                                close_master_ix = np.array([j - 1, j])
                            else:
                                close_master_ix = np.array([j])

                        dph_close_master = np.mean(dph_smooth_sub[:, close_master_ix], axis=1, keepdims=True)
                        ref_angle = np.angle(np.exp(1j * dph_close_master))
                        dph_smooth_sub = dph_smooth_sub - dph_close_master + ref_angle
                        dph_smooth_sub *= sign_ix

                        already_sub_ix = np.where(~np.isnan(dph_smooth_ifg[0, ix]))[0]
                        ix_true = np.where(ix)[0]
                        already_ix = ix_true[already_sub_ix]

                        std_noise1 = np.std(np.angle(dph_space[:, already_ix] * np.exp(-1j * dph_smooth_ifg[:, already_ix])), axis=0)
                        std_noise2 = np.std(np.angle(dph_space[:, already_ix] * np.exp(-1j * dph_smooth_sub[:, already_sub_ix])), axis=0)

                        keep_ix = np.ones(n_sub, dtype=bool)
                        keep_ix[already_sub_ix[std_noise1 < std_noise2]] = False

                        dph_smooth_ifg[:, ix_true[keep_ix]] = dph_smooth_sub[:, keep_ix]

                # Final noise filtering
                dph_noise = np.angle(dph_space * np.exp(-1j * dph_smooth_ifg))
                noisy_rows = np.std(dph_noise, axis=1, ddof=1) > 1.2
                dph_noise[noisy_rows, :] = np.nan
                
            else:
                # Use dates for smoothing
                x = (day - day[0]) * (n - 1) / (day[-1] - day[0])

                if predef_flag:
                    n_dph = dph_space.shape[0]
                    dph_space_angle = np.angle(dph_space)
                    dph_space_angle[predef_ix] = dph_space_uw
                    dph_space_series = np.zeros((n, n_dph))
                    
                    # Vectorized batched WLS (replaces per-edge loop over n_dph)
                    _A = G[:, 1:].astype(np.float64)                    # (n_obs, n_param)
                    _W = predef_ix.astype(np.float64) + 0.01            # (n_dph, n_obs)
                    # RHS batched: A.T @ diag(W_i) @ b_i = (W_i * b_i) @ A
                    _ATWb = (_W * dph_space_angle.astype(np.float64)) @ _A  # (n_dph, n_param)
                    # LHS batched in chunks to control memory
                    _CHUNK = 2000
                    for _c in range(0, n_dph, _CHUNK):
                        _sl = slice(_c, min(_c + _CHUNK, n_dph))
                        _Wc = _W[_sl]                                    # (C, n_obs)
                        _WA = _Wc[:, :, np.newaxis] * _A[np.newaxis, :, :]   # (C, n_obs, n_param)
                        _ATA = _WA.transpose(0, 2, 1) @ _A[np.newaxis, :, :] # (C, n_param, n_param)
                        _xc = np.linalg.solve(_ATA, _ATWb[_sl, :, np.newaxis])  # (C, n_param, 1)
                        dph_space_series[1:, _sl] = _xc[:, :, 0].T
                else:
                    # Stack zeros with least squares solution
                    dph_space_series = np.vstack([
                        np.zeros((1, ui['n_edge'])),
                        np.linalg.solve(G[:,1:].astype(np.float64), np.angle(dph_space).T.astype(np.float64))
                    ])

                # Vectorized Gaussian temporal smoothing: single matrix multiply
                _tw2 = 2.0 * options['time_win'] ** 2
                _td = (day[:, np.newaxis] - day[np.newaxis, :]) ** 2   # (n, n)
                _wm = np.exp(-_td / _tw2)
                _wm /= _wm.sum(axis=1, keepdims=True)
                dph_smooth_series = (_wm @ dph_space_series).astype(np.float32)  # (n, n_edge)

                dph_smooth_ifg = (G @ dph_smooth_series).T
                dph_noise = np.angle(dph_space * np.exp(-1j * dph_smooth_ifg))

                if options['unwrap_method'] in ['3D_SMALL_DEF', '3D_QUICK']:
                    not_small_ix = np.where(np.std(dph_noise, axis=1) > 1.3)[0]
                    print(f'   {len(not_small_ix)} edges with high std dev in time (elapsed time={round(time.time()-start_time)}s)')
                    dph_noise[not_small_ix,:] = np.nan
                    
                else: # 3D (including SNAPHU and IRLS_REFINED)
                    uw = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_grid.mat')
                    phg = _unwrap_ph_grid_2d(uw['ph'], n_ps, n_ifg)
                    # Use ph_lowpass if available, otherwise fallback to phase itself for noise estimation
                    if 'ph_lowpass' in uw and uw['ph_lowpass'].size > 0:
                        plp = _unwrap_ph_grid_2d(uw['ph_lowpass'], n_ps, n_ifg)
                        ph_noise = np.angle(phg * np.conj(plp))
                    else:
                        ph_noise = np.angle(phg)  # Local phase as fallback
                    del uw
                    
                    dph_noise_sf = ph_noise[ui['edgs'][:,2].astype(int),:] - ph_noise[ui['edgs'][:,1].astype(int),:]
                    
                    # Default to skip time-consuming annealing for all standard methods as requested
                    # This saves significant processing time (hours/days)
                    methods_to_skip = ['3D', '3D_FULL', 'IRLS', 'IRLS_REFINED', '3D_QUICK']
                    skip_annealing = self.parms.get('skip_annealing') != 'n' or options['unwrap_method'] in methods_to_skip
                    
                    if skip_annealing:
                        print(f'         -> Skipping Simulated Annealing as requested (speed priority)')
                        # dph_smooth_series remains zeros or uses basic linear model already computed
                        # No change to dph_noise, it will be handled directly by spatial solver
                    else:
                        m_minmax = np.array([-np.pi, np.pi])[np.newaxis,:] * np.array([0.5,0.25,1,0.25,1])[:,np.newaxis]
                        
                        # Set base annealing options
                        if self.parms.get('sensor') == 'Capella':
                            base_runs = 30
                            anneal_opts = np.array([2, base_runs, 0, 0, 0, 0, 0])
                        else:
                            base_runs = 15
                            anneal_opts = np.array([1, base_runs, 0, 0, 0, 0, 0])
                        
                        # Optimized covariance computation
                        covm = np.cov(dph_noise_sf.T) # Estimate covariance
                        try:
                            # Use more efficient matrix inversion
                            covm_inv = np.linalg.inv(covm)
                            W = np.linalg.cholesky(covm_inv).T # Weighting matrix
                            del covm_inv  # Free memory
                        except:
                            # Fallback: use diagonal approximation (faster)
                            diag_covm = np.diag(covm)
                            W = np.diag(1.0 / np.sqrt(diag_covm))
                        del covm  # Free memory
                            
                        not_small_ix = np.where(np.std(dph_noise, axis=1) > 1)[0]
                        total_edges = len(not_small_ix)
                        print(f'         -> Performing complex smoothing on {total_edges} edges (elapsed time={round(time.time()-start_time)}s)')
                        
                        # Check if we should use faster processing for large datasets
                        # For very large edge counts, reduce simulated annealing runs for speed
                        fast_mode = total_edges > 100000  # Use faster mode for >100k edges
                        if fast_mode:
                            # Reduce simulated annealing runs for faster processing
                            reduced_runs = max(5, base_runs // 2) if base_runs == 15 else max(10, base_runs // 2)
                            anneal_opts[1] = reduced_runs
                            print(f'         -> Fast mode enabled: Reduced simulated annealing runs from {base_runs} to {reduced_runs} for faster processing')
                        
                        # Parallel processing: Process edges in chunks for better performance
                        n_cores = self.config.get('computing_resources', {}).get('cpu', os.cpu_count())
                        n_cores = min(n_cores, os.cpu_count(), 32) # Cap at 32 cores for stability
                        
                        print(f'         -> Parallel processing enabled using {n_cores} cores')
                        
                        # Split edges into chunks for parallel workers
                        chunk_size = max(100, total_edges // (n_cores * 15)) 
                        edge_indices_chunks = [not_small_ix[i:i + chunk_size] for i in range(0, total_edges, chunk_size)]
                        
                        tasks_args = []
                        for chunk in edge_indices_chunks:
                            tasks_args.append((chunk, m_minmax, anneal_opts, G, W, dph_space[chunk, :], x))

                        print(f'         -> Processing {total_edges} edges in {len(edge_indices_chunks)} chunks')
                        
                        self.checkpoint_file = f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_unwrap_time.mat'
                        processed_count = 0
                        
                        with ProcessPoolExecutor(max_workers=n_cores) as executor:
                            futures = [executor.submit(StaMPSStep._process_edge_chunk_worker, arg) for arg in tasks_args]
                            for future in tqdm(as_completed(futures), total=len(futures), desc="            Processing edges (parallel)"):
                                try:
                                    chunk_results = future.result()
                                    for idx, result in chunk_results:
                                        dph_smooth_series[:, idx] = result
                                        processed_count += 1
                                    
                                    if (processed_count // chunk_size) % 10 == 0:
                                        sio.savemat(self.checkpoint_file,
                                                {'G': G, 'dph_space': dph_space, 'dph_smooth_series': dph_smooth_series},
                                                do_compression=True)
                                except Exception as e:
                                    print(f"\n   -> Warning: A worker chunk failed: {e}")

                        print(f'         -> Completed processing {total_edges} edges')
                            
                    dph_smooth_ifg = (G @ dph_smooth_series).T
                    dph_noise = np.angle(dph_space * np.exp(-1j * dph_smooth_ifg))
                
            del dph_space
            dph_space_uw = dph_smooth_ifg + dph_noise
            del dph_smooth_ifg

            if options['la_flag'].lower() == 'y':
                dph_space_uw = dph_space_uw + K[:, np.newaxis] * bperp[np.newaxis, :]
            
            if options['scf_flag'].lower() == 'y':
                print(f"         -> Calculating local phase gradients (elapsed time={round(time.time() - start_time)}s)")

                ifreq_ij = np.full((n_ps, n_ifg), np.nan, dtype=np.float32)
                jfreq_ij = np.full((n_ps, n_ifg), np.nan, dtype=np.float32)
                uw = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_grid.mat')
                ph_scf = _unwrap_ph_grid_2d(uw['ph'], n_ps, n_ifg)
                Z = ui['Z']  # Grid to PS mapping matrix
                
                # Pre-compute valid mask and Z indices for faster indexing
                valid_mask = (Z >= 0) & (Z < ph_scf.shape[0])
                Z_valid = Z[valid_mask]  # Flattened valid Z indices
                valid_mask_flat = valid_mask.flatten()
                
                # Pre-extract phase angles for all IFGs (vectorized)
                ph_angle = np.angle(ph_scf)  # Shape: (n_ps, n_ifg)

                # Parallel processing function for gradient calculation
                def _process_gradient(i):
                    # Map PS point phase data to grid using Z mapping (optimized)
                    # Use pre-computed valid mask and pre-extracted phase angles
                    ifgw = np.zeros((nrow, ncol), dtype=np.float32)
                    # Direct assignment using pre-computed indices (much faster)
                    ifgw.flat[valid_mask_flat] = ph_angle[Z_valid, i]
                    # Set invalid grid positions to zero
                    ifgw[~nzix] = 0.0
                    
                    ifreq, jfreq, grad_ij, Hmag = self._gradient_filt(ifgw, options['prefilt_win'])

                    ifreq_result = np.full(n_ps, np.nan, dtype=np.float32)
                    jfreq_result = np.full(n_ps, np.nan, dtype=np.float32)

                    # Optimize griddata calls by checking validity first
                    ix_ifreq = ~np.isnan(ifreq) & (Hmag / (np.abs(ifreq) + 1) > 3)
                    if np.sum(ix_ifreq) > 2:
                        # Use 'nearest' method for speed if few valid points, otherwise 'linear'
                        if np.sum(ix_ifreq) < 100:
                            method_ifreq = 'nearest'
                        else:
                            method_ifreq = 'linear'
                        ifreq_result = griddata(
                            (grad_ij[ix_ifreq, 1], grad_ij[ix_ifreq, 0]), 
                            ifreq[ix_ifreq], 
                            (ij[:, 1], ij[:, 0]), 
                            method=method_ifreq,
                            fill_value=np.nan
                        )

                    ix_jfreq = ~np.isnan(jfreq) & (Hmag / (np.abs(jfreq) + 1) > 3)
                    if np.sum(ix_jfreq) > 2:
                        # Use 'nearest' method for speed if few valid points, otherwise 'linear'
                        if np.sum(ix_jfreq) < 100:
                            method_jfreq = 'nearest'
                        else:
                            method_jfreq = 'linear'
                        jfreq_result = griddata(
                            (grad_ij[ix_jfreq, 1], grad_ij[ix_jfreq, 0]), 
                            jfreq[ix_jfreq], 
                            (ij[:, 1], ij[:, 0]), 
                            method=method_jfreq,
                            fill_value=np.nan
                        )

                    return i, ifreq_result, jfreq_result

                # Parallel execution
                max_workers = self.clap_parallel_workers
                if not max_workers or max_workers < 1:
                    max_workers = os.cpu_count() or 1
                max_workers = min(int(max_workers), n_ifg)

                if max_workers > 1 and n_ifg > 1:
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = {executor.submit(_process_gradient, i): i for i in range(n_ifg)}
                        for future in tqdm(as_completed(futures), total=n_ifg, desc='         -> Computing gradients', unit='ifg'):
                            i, ifreq_result, jfreq_result = future.result()
                            ifreq_ij[:, i] = ifreq_result
                            jfreq_ij[:, i] = jfreq_result
                else:
                    for i in range(n_ifg):
                        _, ifreq_result, jfreq_result = _process_gradient(i)
                        ifreq_ij[:, i] = ifreq_result
                        jfreq_ij[:, i] = jfreq_result

                del uw, ph_angle, Z_valid, valid_mask_flat

                spread2 = np.zeros_like(spread, dtype=np.float32)
                dph_smooth_uw2 = np.full((ui['n_edge'], n_ifg), np.nan, dtype=np.float32)

                print(f"         -> Smoothing using local phase gradients (elapsed time={round(time.time() - start_time)}s)")

                # Vectorize edge processing loop for better performance
                edges = ui['edgs'][:, 1:3].astype(int)  # Shape: (n_edge, 2)
                nodes_ix_0 = edges[:, 0]  # First node indices
                nodes_ix_1 = edges[:, 1]  # Second node indices
                
                # Compute differences vectorized (for spatial coordinates)
                diff_i = ij[nodes_ix_1, 0] - ij[nodes_ix_0, 0]  # Shape: (n_edge,)
                diff_j = ij[nodes_ix_1, 1] - ij[nodes_ix_0, 1]  # Shape: (n_edge,)
                
                # Vectorized computation: mean of frequency gradients for each edge
                # Stack the two node frequencies: shape (n_edge, 2, n_ifg)
                ifreq_nodes = np.stack([ifreq_ij[nodes_ix_0, :], ifreq_ij[nodes_ix_1, :]], axis=1)
                jfreq_nodes = np.stack([jfreq_ij[nodes_ix_0, :], jfreq_ij[nodes_ix_1, :]], axis=1)
                
                # Compute mean along node dimension: shape (n_edge, n_ifg)
                ifreq_edge = np.nanmean(ifreq_nodes, axis=1)
                jfreq_edge = np.nanmean(jfreq_nodes, axis=1)
                
                # Vectorized computation for all edges and IFGs
                dph_smooth_uw2 = (diff_i[:, np.newaxis] * ifreq_edge + 
                                 diff_j[:, np.newaxis] * jfreq_edge)
                
                # Compute spread vectorized: difference between nodes for each edge
                spread2 = (ifreq_ij[nodes_ix_1, :] - ifreq_ij[nodes_ix_0, :] + 
                          jfreq_ij[nodes_ix_1, :] - jfreq_ij[nodes_ix_0, :])

                print(f"         -> Choosing between time and phase gradient smoothing (elapsed time={round(time.time() - start_time)}s)")

                std_noise = np.nanstd(dph_noise, axis=1)
                dph_noise2 = np.angle(np.exp(1j * (dph_space_uw - dph_smooth_uw2)))
                std_noise2 = np.nanstd(dph_noise2, axis=1)
                dph_noise2[std_noise2 > 1.3, :] = np.nan

                shaky_ix = np.isnan(std_noise) | (std_noise > std_noise2)

                print(f"         -> {ui['n_edge'] - np.sum(shaky_ix)} arcs smoothed in time, {np.sum(shaky_ix)} in space (elapsed time={round(time.time() - start_time)}s)")

                dph_noise[shaky_ix, :] = dph_noise2[shaky_ix, :]
                dph_space_uw[shaky_ix, :] = dph_smooth_uw2[shaky_ix, :] + dph_noise2[shaky_ix, :]
                spread[shaky_ix, :] = spread2[shaky_ix, :]
            else:
                shaky_ix = np.array([])
                
            sio.savemat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_space_time.mat', {'dph_space_uw': dph_space_uw, 'dph_noise': dph_noise, 'G': G, 'spread': spread, 'ifreq_ij': ifreq_ij, 'jfreq_ij': jfreq_ij, 'shaky_ix': shaky_ix, 'predef_ix': predef_ix})

    def _writecpx(self, filename, data, precision='float32', endian='native'):
        interleaved = np.empty(data.shape + (2,), dtype=precision)
        interleaved[..., 0] = np.real(data)
        interleaved[..., 1] = np.imag(data)
        interleaved = interleaved.reshape(-1)
        interleaved.tofile(filename)

    def _writefloat(self, filename, data, precision='float32', endian='native'):
        data.astype(precision).tofile(filename)

    @staticmethod
    def _process_chunk(args):
        """Vectorized chunk processing for better performance"""
        chunk_indices, rowix_in, colix_in = args
        rowix_chunk = rowix_in.copy().astype(float)
        colix_chunk = colix_in.copy().astype(float)
        
        # Vectorized operations instead of loops
        if len(chunk_indices) > 0:
            row_abs = np.abs(rowix_in).astype(int)
            col_abs = np.abs(colix_in).astype(int)
            
            # Create masks for all indices at once
            row_mask = np.isin(row_abs, chunk_indices)
            col_mask = np.isin(col_abs, chunk_indices)
            
            # Apply masks
            rowix_chunk[row_mask] = np.nan
            colix_chunk[col_mask] = np.nan
            
        return rowix_chunk, colix_chunk

    def _uw_stat_costs(self, unwrap_method='3D', variance=None, subset_ifg_index=None):
        print('      -> Phase stats and costs...')

        # Dynamic parameter configuration from config - use MATLAB defaults
        try:
            cost_params = self.config.get('unwrapping', {})
            costscale = cost_params.get('costscale', 100)  # Standard MATLAB value
            nshortcycle = cost_params.get('nshortcycle', 200)  # Standard MATLAB value  
            maxshort = cost_params.get('maxshort', 32000)
        except Exception as e:
            costscale = 80
            nshortcycle = 200  # Use standard MATLAB default
            maxshort = 16000
        
        print(f'         -> Cost parameters: scale={costscale}, nshortcycle={nshortcycle}, maxshort={maxshort}')

        # Load required data files
        try:
            uw = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_grid.mat')
            ui = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_interp.mat')
            ut = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_space_time.mat', squeeze_me=True)
            ifgstd = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step5/ifgstd2.mat')
        except Exception as e:
            raise RuntimeError(f"Failed to load required MAT files: {e}")
        ps2 = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'step4/ps2.mat'))

        n_ps = ps2['n_ps'][0][0]
        n_ifg = uw['n_ifg'][0][0]
        ph = _unwrap_ph_grid_2d(uw['ph'], n_ps, n_ifg)
        grid_ij = uw['grid_ij']
        nzix = uw['nzix'].astype(bool)
        pix_size = uw['pix_size'][0][0]
        diff_folder = os.path.join(self.config["processing_parameters"]["current_result"].replace("process", "raw"), 'diff0')
        diff_files = [f for f in os.listdir(diff_folder) if f.endswith('.base')]
        days = [f'D{f.split(".")[0]}' for f in sorted(diff_files)]

        if subset_ifg_index is None:
            subset_ifg_index = list([int(i) for i in range(ph.shape[1])])

        _ifg_idx_list = list(subset_ifg_index)
        # Refined IRLS always runs IFGs sequentially (single GPU solver + CPU prefetch). Parallel IFGs
        # oversubscribe GPU and are typically slower than this staged pipeline.

        # Convert sparse matrices from COO to CSC format if needed (scipy.io.loadmat may load as sparse COO)
        # CSC format supports efficient column slicing ([:, i1])
        from scipy.sparse import issparse, csc_matrix
        if issparse(ut['dph_space_uw']):
            dph_space_uw_dense = csc_matrix(ut['dph_space_uw'])
        else:
            dph_space_uw_dense = _unwrap_edge_ifg_2d_dense(ut['dph_space_uw'], n_ifg)
        
        predef_flag = False
        predef_ix_dense = None
        if 'predef_ix' in ut and ut['predef_ix'].shape[0] > 0:
            predef_flag = True
            if issparse(ut['predef_ix']):
                predef_ix_dense = csc_matrix(ut['predef_ix'])
            else:
                predef_ix_dense = np.asarray(ut['predef_ix'])

        nrow, ncol = nzix.shape
        y, x = np.where(nzix)
        colix = np.asarray(ui['colix'], dtype=float)
        rowix = np.asarray(ui['rowix'], dtype=float)
        Z = ui['Z']

        grid_edges = np.concatenate((np.abs(colix[colix > 0]), np.abs(rowix[rowix > 0])))
        n_edges = np.histogram(np.abs(grid_edges), bins=np.arange(ui['n_edge'][0][0]+1))[0].T
        if unwrap_method.upper() == '2D':
            edge_length = np.sqrt(np.sum(np.diff([x[ui['edgs'][:, 1]], y[ui['edgs'][:, 1]]], axis=0) ** 2, axis=0))
            if len(variance) > 0:
                sigsq_noise = variance[ui['edgs'][:, 1].astype(int)] + variance[ui['edgs'][:, 2].astype(int)]
            else:
                sigsq_noise = np.zeros(edge_length.shape)

            if uw['pix_size'][0][0] == 0:
                pix_size = 10
            else:
                pix_size = uw['pix_size'][0][0]

            sigsq_aps = (2 * np.pi) ** 2
            aps_range = 20000
            sigsq_noise += sigsq_aps * (1 - np.exp(-edge_length * pix_size * 3 / aps_range))
            sigsq_noise /= 10
            dph_smooth = dph_space_uw_dense
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                dph_noise = _unwrap_edge_ifg_2d_dense(ut['dph_noise'], n_ifg)  # (nedges, nifg)

                # Robust per-edge noise variance using MAD + shrinkage
                finite = np.isfinite(dph_noise)
                n_valid_ifg = finite.sum(axis=1)         # number of valid IFGs per edge
                valid_edges = n_valid_ifg >= 3          # require a few samples to trust edge stats

                sigsq_noise = np.full(dph_noise.shape[0], np.nan, dtype=np.float32)

                if np.any(valid_edges):
                    # Use only well-sampled edges to build robust local + global model
                    dph_valid = dph_noise[valid_edges, :]
                    med = np.nanmedian(dph_valid, axis=1, keepdims=True)
                    mad = np.nanmedian(np.abs(dph_valid - med), axis=1)

                    # Robust σ from MAD, then variance in cycles
                    sigsq_local = (1.4826 * mad / (2 * np.pi)) ** 2
                    sigsq_local = np.maximum(sigsq_local, 1e-3)
                    sigsq_noise[valid_edges] = sigsq_local

                    global_med = float(np.nanmedian(sigsq_local))
                else:
                    global_med = 0.1  # fallback if everything is bad

                if not np.isfinite(global_med) or global_med <= 0:
                    global_med = 0.1

                # Edge-wise shrinkage towards global median:
                #   alpha_e = n_valid_ifg / (n_valid_ifg + k)
                k = 20.0
                alpha = n_valid_ifg.astype(np.float32) / (n_valid_ifg + k)
                alpha = np.clip(alpha, 0.0, 1.0)

                # Fill remaining NaNs with global median, then shrink
                nan_edges = np.isnan(sigsq_noise)
                sigsq_noise[nan_edges] = global_med
                sigsq_noise = alpha * sigsq_noise + (1.0 - alpha) * global_med
                sigsq_noise = np.maximum(sigsq_noise, 1e-3)
            # Convert dph_noise from COO to CSC if needed (dph_noise already 2D dense above)
            if issparse(ut['dph_noise']):
                dph_noise_dense = csc_matrix(dph_noise)
            else:
                dph_noise_dense = dph_noise
            dph_smooth = dph_space_uw_dense - dph_noise_dense

        # Clean up memory
        if 'dph_noise' in ut:
            del ut['dph_noise']
            
        nostats_ix = np.where(np.isnan(sigsq_noise))[0]
        
        # Adaptive CPU usage
        n_cores = min(
            self.config.get('computing_resources', {}).get('cpu', os.cpu_count()),
            os.cpu_count(),
            max(1, len(nostats_ix) // 100)  # Avoid too many small chunks
        )
        
        if len(nostats_ix) > 0:
            chunk_size = max(1, len(nostats_ix) // n_cores)
            chunks = [nostats_ix[i:i + chunk_size] for i in range(0, len(nostats_ix), chunk_size)]

            # Flatten and prepare args as tuples for each worker
            args = [(chunk, rowix, colix) for chunk in chunks]

            print(f'         -> Processing {len(nostats_ix)} no-stats edges using {n_cores} cores')

            # Run in parallel with error handling
            try:
                with concurrent.futures.ProcessPoolExecutor(max_workers=n_cores) as pool:
                    results = list(tqdm(
                        pool.map(StaMPSStep._process_chunk, args),
                        total=len(chunks),
                        desc='         -> Removing edges with no stats',
                        unit='chunks'
                    ))

                # Combine results efficiently
                for chunk_rowix, chunk_colix in results:
                    nan_mask_row = np.isnan(chunk_rowix)
                    nan_mask_col = np.isnan(chunk_colix)
                    rowix[nan_mask_row] = np.nan
                    colix[nan_mask_col] = np.nan
                    
            except Exception as e:
                print(f'         -> Warning: Parallel processing failed ({e}), falling back to sequential')
                # Fallback to sequential processing
                for chunk in nostats_ix:
                    rowix[np.abs(rowix).astype(int) == chunk] = np.nan
                    colix[np.abs(colix).astype(int) == chunk] = np.nan

        sio.savemat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_nostats_ix.mat', {'rowix': rowix, 'colix': colix})
        # Calculate sigma squared - standard MATLAB approach
        with np.errstate(divide='ignore', invalid='ignore'):
            # Standard cost formula
            sigsq = np.round((sigsq_noise * (nshortcycle ** 2) * n_edges) / costscale).astype(np.int16)

        # Standard bounds checking
        sigsq = np.clip(sigsq, 1, maxshort)

        # Pre-allocate cost arrays with memory-efficient data types
        print(f'         -> Allocating cost arrays: {(nrow-1)*ncol*4 + nrow*(ncol-1)*4} elements')
        rowcost = np.zeros(((nrow-1), ncol * 4), dtype=np.int16)
        colcost = np.zeros((nrow, (ncol-1) * 4), dtype=np.int16)

        nzrowix = np.abs(rowix) > 0
        nzcolix = np.abs(colix) > 0

        rowstdgrid = np.ones(rowix.shape, dtype=np.int16)
        colstdgrid = np.ones(colix.shape, dtype=np.int16)

        rowcost[:, 2::4] = maxshort
        colcost[:, 2::4] = maxshort

        stats_ix = ~np.isnan(rowix)
        rowcost[:, 3::4] = np.int16(stats_ix) * (-1 - maxshort) + 1
        stats_ix = ~np.isnan(colix)
        colcost[:, 3::4] = np.int16(stats_ix) * (-1 - maxshort) + 1

        # Initialize output arrays
        ph_uw = np.zeros((n_ps, n_ifg), dtype=np.float32)
        msd = np.zeros((n_ifg, 1), dtype=np.float32)

        self.parms.load()
        cur_subtr_stat = _unwrap_norm_subtr(self.parms.get('subtr_tropo', 'n'))
        cur_backend_stat = _unwrap_stat_backend_key(unwrap_method)
        step6_stat_dir = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'step6')
        os.makedirs(step6_stat_dir, exist_ok=True)
        ck_stat_path = os.path.join(step6_stat_dir, UNWRAP_IFG_CHECKPOINT_FILE)
        final_stat_path = os.path.join(step6_stat_dir, 'uw_phaseuw.mat')
        inp_stat_paths = [
            os.path.join(step6_stat_dir, 'uw_grid.mat'),
            os.path.join(step6_stat_dir, 'uw_interp.mat'),
            os.path.join(step6_stat_dir, 'uw_space_time.mat'),
        ]
        input_mod_stat = False
        if os.path.exists(final_stat_path):
            omt = os.path.getmtime(final_stat_path)
            for _ip in inp_stat_paths:
                if os.path.exists(_ip) and os.path.getmtime(_ip) > omt:
                    input_mod_stat = True
                    print(f"         -> STAT unwrap reset: {os.path.basename(_ip)} newer than uw_phaseuw.mat")
                    break
        ph_hash_stat = _unwrap_phase_hash(ph)
        stat_skip_all = False
        stat_start_ifg = 0
        if not input_mod_stat and os.path.exists(final_stat_path):
            try:
                fd = sio.loadmat(final_stat_path, squeeze_me=True)
                if _unwrap_final_skip_ok(fd, n_ps, n_ifg, cur_subtr_stat, cur_backend_stat, ph_hash_stat):
                    ph_uw = fd['ph_uw'].astype(np.float32)
                    if 'msd' in fd:
                        _ms = np.asarray(fd['msd'], dtype=np.float32)
                        if _ms.ndim == 2 and _ms.shape[0] == n_ifg:
                            msd = _ms
                        else:
                            msd = np.zeros((n_ifg, 1), dtype=np.float32)
                    stat_skip_all = True
                    print(f"         -> STAT unwrap ({unwrap_method}) already complete; skip (subtr_tropo={cur_subtr_stat}).")
            except Exception as _e:
                print(f"         -> Warning: STAT fast-skip check failed: {_e}")
        if input_mod_stat and os.path.exists(ck_stat_path):
            try:
                os.remove(ck_stat_path)
            except OSError:
                pass
        if not stat_skip_all:
            _scd = _unwrap_ckpt_load_valid(
                ck_stat_path, n_ps, n_ifg, cur_subtr_stat, cur_backend_stat, ph_hash_stat, require_backend=True,
            )
            if _scd is not None:
                ph_uw = np.asarray(_scd['ph_uw_all'], dtype=np.float32)
                stat_start_ifg = min(int(_scd['start_ifg']), n_ifg)
                if 'msd' in _scd:
                    _ms = np.asarray(_scd['msd'], dtype=np.float32)
                    if _ms.ndim == 2 and _ms.shape[0] >= n_ifg and _ms.shape[1] >= 1:
                        msd[:, 0] = _ms[:n_ifg, 0]
                print(f"         -> STAT IFG checkpoint: resume from IFG {stat_start_ifg}/{n_ifg} (subtr_tropo={cur_subtr_stat}).")

        failed_ifgs = []
        # IRLS_REFINED: collect final PCG RMS (rad) per IFG for irls_refined_rms_residual_report.txt
        irls_refined_rms_residuals = []

        if not stat_skip_all:
            loop_list = [k for k in _ifg_idx_list if k >= stat_start_ifg]
            # Pre-create IRLS engine once for sequential refined IRLS (parallel uses one solver per IFG)
            _cpu_pool = None
            if unwrap_method.upper() == 'IRLS_REFINED':
                from modules.snaphu.py.snaphu import SNAPHU
                from modules.snaphu.py.config import SNAPHUConfig, IRLSINIT, DEFO, FLOAT_DATA
                from modules.snaphu.py.irls_solver import RefinedIRLSSolver
                from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
                _irls_config = SNAPHUConfig()
                _irls_config.initmethod = IRLSINIT
                _irls_config.costmode = DEFO
                _irls_config.infileformat = FLOAT_DATA
                _irls_config.outfileformat = FLOAT_DATA
                _irls_config.verbose = False
                _irls_config.irls_iter = int(self.parms.get('unwrap_irls_iter', 50))
                _irls_config.irls_target_rms = float(self.parms.get('unwrap_irls_target_rms', 0.01))
                _irls_config.irls_epsilon = float(self.parms.get('unwrap_irls_epsilon', 0.001))

                # Convert spread to CSC once for efficient column slicing in background threads
                _spread_csc = csc_matrix(ut['spread']) if issparse(ut['spread']) else None

                def _prepare_irls_refined_phase(i1, solver):
                    """CPU: costs + MCF init for one IFG; solver is a RefinedIRLSSolver instance."""
                    if _spread_csc is not None:
                        sr = _spread_csc[:, i1].toarray()
                    else:
                        sr = ut['spread'][:, i1:i1+1]
                    if sr.ndim == 1:
                        sr = sr[:, np.newaxis]
                    spread_i = np.round(
                        (np.abs(sr) * (nshortcycle**2)) / (6 * costscale) * n_edges[:, None]
                    ).astype(np.int16).ravel()
                    sigsqtot_i = (sigsq + spread_i).astype(np.float32)

                    if predef_flag:
                        pc = predef_ix_dense[:, i1]
                        if issparse(pc):
                            pc = pc.toarray().flatten().astype(bool)
                        else:
                            pc = np.asarray(pc).flatten().astype(bool)
                        sigsqtot_i[pc] = 1.0

                    row_c = np.ones(rowix.shape, dtype=np.float32)
                    col_c = np.ones(colix.shape, dtype=np.float32)
                    rf = np.isfinite(rowix); rb = np.zeros_like(rowix, dtype=bool)
                    cf = np.isfinite(colix); cb = np.zeros_like(colix, dtype=bool)
                    n_s = len(sigsqtot_i)
                    if rf.any(): rb[rf] = np.abs(rowix[rf]).astype(int) < n_s
                    if cf.any(): cb[cf] = np.abs(colix[cf]).astype(int) < n_s
                    vmr = nzrowix & rf & rb
                    vmc = nzcolix & cf & cb
                    row_c[vmr] = sigsqtot_i[np.abs(rowix[vmr]).astype(int)]
                    col_c[vmc] = sigsqtot_i[np.abs(colix[vmc]).astype(int)]
                    costs_i = {'row_costs': row_c, 'col_costs': col_c}

                    ifgw = ph[Z, i1].reshape(nrow, ncol)
                    phase = np.where(np.abs(ifgw) > 0, np.angle(ifgw).astype(np.float32), np.nan)
                    jumps = solver._mcf_initialization(phase, costs=costs_i)
                    return phase, ifgw, costs_i, jumps

                _direct_solver = RefinedIRLSSolver()

                def _cpu_prepare_ifg(i1):
                    phase, ifgw, costs_i, jumps = _prepare_irls_refined_phase(i1, _direct_solver)
                    return i1, phase, ifgw, costs_i, jumps

                _cpu_pool = _ThreadPoolExecutor(max_workers=1, thread_name_prefix='irls_cpu')
                _cpu_futures = {}
                for _k in loop_list[:2]:
                    _cpu_futures[_k] = _cpu_pool.submit(_cpu_prepare_ifg, _k)

            # Create SNAPHU configuration template (write once, reuse)
            snaphu_config_template = (
                f"INFILE  {self.config['processing_parameters']['current_result']}/{self.patch_dir}/step6/snaphu.in\n"
                f"OUTFILE {self.config['processing_parameters']['current_result']}/{self.patch_dir}/step6/snaphu.out\n"
                f"COSTINFILE {self.config['processing_parameters']['current_result']}/{self.patch_dir}/step6/snaphu.costinfile\n"
                "INITMETHOD MCF\n"
                "NTILEROW 10\n"
                "NTILECOL 10\n"
                "ROWOVRLP 500\n"
                "COLOVRLP 500\n"
                f"NPROC {self.config['computing_resources']['cpu']}\n"
                "STATCOSTMODE  DEFO\n"
                "INFILEFORMAT  FLOAT_DATA\n"
                "OUTFILEFORMAT FLOAT_DATA\n"
            )
        
            snaphu_config_path = f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/snaphu.conf'
            Path(snaphu_config_path).write_text(snaphu_config_template)
        
            def nearest_index(vals, grid):
                idx_right = np.searchsorted(grid, vals, side='left')
                idx_right = np.clip(idx_right, 1, grid.size - 1)
                idx_left = idx_right - 1
                take_right = (vals - grid[idx_left]) > (grid[idx_right] - vals)
                return np.where(take_right, idx_right, idx_left)

            # Get lat/lon from PS2
            lons = ps2['lonlat'][:,0]
            lats = ps2['lonlat'][:,1]

            # For before unwrapping plot
            lon_grid = np.zeros(Z.shape)
            lat_grid = np.zeros(Z.shape)

            # Fill grids with lat/lon values where we have data
            for i in range(len(lons)):
                row_idx_b = int(grid_ij[i,0] - 1)
                col_idx_b = int(grid_ij[i,1] - 1)
                # Only fill if indices are within bounds
                if 0 <= row_idx_b < lon_grid.shape[0] and 0 <= col_idx_b < lon_grid.shape[1]:
                    lon_grid[row_idx_b, col_idx_b] = lons[i]
                    lat_grid[row_idx_b, col_idx_b] = lats[i]

            # For after unwrapping plot
            lon_min, lon_max = lons.min(), lons.max()
            lat_min, lat_max = lats.min(), lats.max()

            lon_reg = np.linspace(lon_min, lon_max, ncol)  # x/columns
            lat_reg = np.linspace(lat_min, lat_max, nrow)  # y/rows
            lon_mesh, lat_mesh = np.meshgrid(lon_reg, lat_reg)
        
            # Grid coordinates corresponding to PS
            row_idx = nearest_index(lats, lat_reg)
            col_idx = nearest_index(lons, lon_reg)
            ps_lons_v = lon_mesh[row_idx, col_idx]
            ps_lats_v = lat_mesh[row_idx, col_idx]
        
            # Enhanced progress monitoring and processing
            print(f'         -> Processing {len(loop_list)} interferograms (subtr_tropo={cur_subtr_stat})')

            def _compute_msd_grid(grid):
                d1 = grid[:-1, :] - grid[1:, :]; d1 = d1[d1 != 0]
                d2 = grid[:, :-1] - grid[:, 1:]; d2 = d2[d2 != 0]
                return (np.sum(d1**2) + np.sum(d2**2)) / (d1.size + d2.size) if d1.size + d2.size > 0 else np.nan

            with tqdm(loop_list, desc='         -> Processing IFGs', unit='IFGs') as pbar:
                for _loop_idx, i1 in enumerate(loop_list):
                    try:
                        irls_pcg_rms = np.nan  # IRLS_REFINED: last PCG inner RMS from _irls_core (rad)
                        if unwrap_method.upper() == 'IRLS_REFINED':
                            # ── CPU data already prepared by background thread ──────────
                            _, phase, ifgw, costs_i, jumps = _cpu_futures.pop(i1).result()

                            # Submit prefetch 2 ahead so CPU+GPU overlap continues
                            _nxt_idx = _loop_idx + 2
                            if _nxt_idx < len(loop_list):
                                _ni = loop_list[_nxt_idx]
                                if _ni not in _cpu_futures:
                                    _cpu_futures[_ni] = _cpu_pool.submit(_cpu_prepare_ifg, _ni)

                            # Before-unwrapping plot
                            valid_mask_p = (Z >= 0) & (Z < ph.shape[0])
                            phase_grid = np.full(Z.shape, np.nan, dtype=np.float32)
                            phase_grid[valid_mask_p] = np.angle(ph[Z[valid_mask_p], i1]) * self.parms['lambda'] / 4 / np.pi * 1000
                            plot_mask = (lon_grid != 0) & (lat_grid != 0) & (~np.isnan(phase_grid))
                            plt.figure(figsize=(12, 6))
                            plt.scatter(lon_grid[plot_mask], lat_grid[plot_mask], c=phase_grid[plot_mask], cmap='jet', s=0.5)
                            plt.colorbar(label='Phase (mm)')
                            plt.xlabel('Longitude'); plt.ylabel('Latitude')
                            plt.title(f'[BU] {days[i1]}'); plt.grid(True); plt.tight_layout()
                            plt.savefig(os.path.join(self.config["processing_parameters"]["current_result"],
                                                    self.patch_dir, f'img_results/6_{days[i1]}_bu.png'),
                                    dpi=150, bbox_inches='tight')
                            plt.close()

                            # ── GPU: integrate + IRLS PCG (no file I/O) ────────────────
                            init_guess = _direct_solver._integrate_phase(phase, jumps)
                            unwrapped, rms_pcg = _direct_solver._irls_core(
                                phase, weights=costs_i, init_guess=init_guess,
                                max_iter=_irls_config.irls_iter,
                                target_rms=_irls_config.irls_target_rms,
                                epsilon=_irls_config.irls_epsilon
                            )
                            irls_pcg_rms = float(rms_pcg) if np.isfinite(rms_pcg) else np.nan
                            ifguw = unwrapped.reshape(nrow, ncol)
                            # Fix residual 2π streak artifacts from MCF branch-cuts.
                            # Only keep if MSD improves — large phase gradients can fool
                            # the row/col median heuristic and create new artifacts.
                            _ifguw_fixed = RefinedIRLSSolver._fix_streak_artifacts(phase, ifguw)
                            _msd_before_fix = _compute_msd_grid(ifguw)
                            _msd_after_fix  = _compute_msd_grid(_ifguw_fixed)
                            if not np.isnan(_msd_after_fix) and _msd_after_fix < _msd_before_fix:
                                ifguw = _ifguw_fixed

                        else:
                            # ── Standard SNAPHU binary path ─────────────────────────────
                            if issparse(ut['spread']):
                                spread_csc = csc_matrix(ut['spread'])
                                spread_raw = spread_csc[:, i1].toarray()
                            else:
                                spread_raw = ut['spread'][:, i1:i1+1]
                            if spread_raw.ndim == 1:
                                spread_raw = spread_raw[:, np.newaxis]

                            spread = np.round(
                                (np.abs(spread_raw) * (nshortcycle**2)) / (6 * costscale) * n_edges[:, None]
                            ).astype(np.int16).ravel()
                            sigsqtot = sigsq + spread

                            if predef_flag:
                                predef_col = predef_ix_dense[:, i1]
                                if issparse(predef_col):
                                    predef_col = predef_col.toarray().flatten().astype(bool)
                                else:
                                    predef_col = np.asarray(predef_col).flatten().astype(bool)
                                sigsqtot[predef_col] = 1

                            row_finite_mask = np.isfinite(rowix); col_finite_mask = np.isfinite(colix)
                            row_bounds_ok = np.zeros_like(rowix, dtype=bool); col_bounds_ok = np.zeros_like(colix, dtype=bool)
                            if np.any(row_finite_mask):
                                row_bounds_ok[row_finite_mask] = np.abs(rowix[row_finite_mask]).astype(int) < len(sigsqtot)
                            if np.any(col_finite_mask):
                                col_bounds_ok[col_finite_mask] = np.abs(colix[col_finite_mask]).astype(int) < len(sigsqtot)
                            valid_row_mask = nzrowix & row_finite_mask & row_bounds_ok
                            valid_col_mask = nzcolix & col_finite_mask & col_bounds_ok

                            rowstdgrid[valid_row_mask] = sigsqtot[np.abs(rowix[valid_row_mask].astype(int))]
                            rowcost[:, 1::4] = rowstdgrid
                            colstdgrid[valid_col_mask] = sigsqtot[np.abs(colix[valid_col_mask].astype(int))]
                            colcost[:, 1::4] = colstdgrid

                            dph_col = dph_space_uw_dense[:, i1]
                            if issparse(dph_col): dph_col = dph_col.toarray().flatten()
                            else: dph_col = np.asarray(dph_col).flatten()
                            dph_smooth_col = dph_smooth[:, i1]
                            if issparse(dph_smooth_col): dph_smooth_col = dph_smooth_col.toarray().flatten()
                            else: dph_smooth_col = np.asarray(dph_smooth_col).flatten()
                            offset_cycle = np.nan_to_num((dph_col - dph_smooth_col) / (2 * np.pi))

                            offgrid_row = np.zeros(rowix.shape, dtype=np.int16)
                            with np.errstate(divide='ignore', invalid='ignore'):
                                offgrid_row[valid_row_mask] = np.round(
                                    offset_cycle[np.abs(rowix[valid_row_mask].astype(int))] *
                                    np.sign(rowix[valid_row_mask]) * nshortcycle).astype(np.int16)
                            rowcost[:, 0::4] = -offgrid_row

                            offgrid_col = np.zeros(colix.shape, dtype=np.int16)
                            with np.errstate(divide='ignore', invalid='ignore'):
                                offgrid_col[valid_col_mask] = np.round(
                                    offset_cycle[np.abs(colix[valid_col_mask].astype(int))] *
                                    np.sign(colix[valid_col_mask]) * nshortcycle).astype(np.int16)
                            colcost[:, 0::4] = offgrid_col

                            with open(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/snaphu.costinfile', 'wb') as fid:
                                fid.write(rowcost.astype(np.int16).tobytes())
                                fid.write(colcost.astype(np.int16).tobytes())

                            ifgw = ph[Z, i1].reshape(nrow, ncol)
                            valid_mask_p = (Z >= 0) & (Z < ph.shape[0])
                            phase_grid = np.full(Z.shape, np.nan, dtype=np.float32)
                            phase_grid[valid_mask_p] = np.angle(ph[Z[valid_mask_p], i1]) * self.parms['lambda'] / 4 / np.pi * 1000
                            plot_mask = (lon_grid != 0) & (lat_grid != 0) & (~np.isnan(phase_grid))
                            plt.figure(figsize=(12, 6))
                            plt.scatter(lon_grid[plot_mask], lat_grid[plot_mask], c=phase_grid[plot_mask], cmap='jet', s=0.5)
                            plt.colorbar(label='Phase (mm)'); plt.xlabel('Longitude'); plt.ylabel('Latitude')
                            plt.title(f'[BU] {days[i1]}'); plt.grid(True); plt.tight_layout()
                            plt.savefig(os.path.join(self.config["processing_parameters"]["current_result"],
                                                    self.patch_dir, f'img_results/6_{days[i1]}_bu.png'),
                                    dpi=150, bbox_inches='tight')
                            plt.close()

                            self._writefloat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/snaphu.in', np.angle(ifgw))
                            output_file = f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/snaphu.out'
                            _step6_dir = os.path.normpath(os.path.join(
                                self.config["processing_parameters"]["current_result"], self.patch_dir, "step6"
                            ))
                            snaphu_log = os.path.abspath(os.path.join(_step6_dir, "snaphu.log"))
                            snaphu_config_abs = os.path.abspath(snaphu_config_path)
                            _snaphu_bin = os.path.normpath(os.path.join(project_path, "modules", "snaphu", "bin"))
                            _snaphu_name = "snaphu.exe" if platform.system() == "Windows" else "snaphu"
                            _snaphu_cmd = os.path.join(_snaphu_bin, _snaphu_name)
                            if not os.path.isfile(_snaphu_cmd):
                                _snaphu_cmd = _snaphu_name
                            try:
                                with open(snaphu_log, "wb") as logf:
                                    result = subprocess.run(
                                        [_snaphu_cmd, "-f", snaphu_config_abs, str(ncol)],
                                        cwd=_snaphu_bin,
                                        stdout=logf,
                                        stderr=subprocess.STDOUT,
                                    )
                                if result.returncode != 0:
                                    raise RuntimeError(f"SNAPHU failed with return code {result.returncode}")
                            finally:
                                if os.path.isdir(_step6_dir):
                                    for file in os.listdir(_step6_dir):
                                        if file.startswith("snaphu_tiles_"):
                                            shutil.rmtree(os.path.join(_step6_dir, file))

                            if not os.path.exists(output_file):
                                raise FileNotFoundError(f"SNAPHU output file not found: {output_file}")
                            ifguw = np.fromfile(output_file, dtype=np.float32).reshape((nrow, ncol))

                        # ── Common: MSD, optional retry, extract PS, after-plot, store ──
                        msd[i1] = _compute_msd_grid(ifguw)

                        # Retry IRLS with tighter convergence for high-MSD interferograms
                        _msd_retry_thresh = float(self.parms.get('unwrap_msd_retry_thresh', 0.6))
                        if (unwrap_method.upper() == 'IRLS_REFINED'
                                and not np.isnan(msd[i1, 0])
                                and float(msd[i1, 0]) > _msd_retry_thresh):
                            _retry_unwrapped, rms_retry = _direct_solver._irls_core(
                                phase, weights=costs_i,
                                init_guess=ifguw.ravel(),
                                max_iter=_irls_config.irls_iter * 3,
                                target_rms=_irls_config.irls_target_rms * 0.1,
                                epsilon=_irls_config.irls_epsilon * 0.1,
                            )
                            _retry_ifguw = RefinedIRLSSolver._fix_streak_artifacts(
                                phase, _retry_unwrapped.reshape(nrow, ncol)
                            )
                            _msd_after = _compute_msd_grid(_retry_ifguw)
                            if not np.isnan(_msd_after) and _msd_after < float(msd[i1, 0]):
                                pbar.write(
                                    f'         -> IFG {days[i1]}: MSD retry '
                                    f'{float(msd[i1, 0]):.4f} → {_msd_after:.4f} rad²  '
                                    f'({float(np.sqrt(msd[i1, 0]) * self.parms["lambda"] / (4 * np.pi) * 1000):.2f}'
                                    f' → {float(np.sqrt(_msd_after) * self.parms["lambda"] / (4 * np.pi) * 1000):.2f} mm)'
                                )
                                ifguw = _retry_ifguw
                                msd[i1] = _msd_after
                                if np.isfinite(rms_retry):
                                    irls_pcg_rms = float(rms_retry)

                        ps_ifguw = ifguw[row_idx, col_idx].ravel()

                        ifg_std_val = ifgstd['ifg_std'].flatten()[i1] * self.parms['lambda'] / 4 / 180.0 * 1000
                        plt.figure(figsize=(12, 6))
                        plot_mask = (lon_grid != 0) & (lat_grid != 0) & (~np.isnan(ifguw))
                        plt.scatter(lon_grid[plot_mask], lat_grid[plot_mask], c=ifguw[plot_mask] * self.parms['lambda'] / 4 / np.pi * 1000, cmap='jet_r', s=0.5)
                        plt.colorbar(label='Unwrapped Phase (mm)'); plt.xlabel('Longitude'); plt.ylabel('Latitude')
                        plt.title(f'[AU] {days[i1]} - Std: {float(ifg_std_val):.2f} mm, MSD: {float(np.sqrt(msd[i1, 0]) * self.parms["lambda"] / (4 * np.pi) * 1000):.2f} mm')
                        plt.grid(True); plt.tight_layout()
                        plt.savefig(os.path.join(self.config["processing_parameters"]["current_result"],
                                                self.patch_dir, f'img_results/6_{days[i1]}_au.png'),
                                dpi=150, bbox_inches='tight')
                        plt.close()

                        ph_uw[:, i1] = ps_ifguw.ravel()
                        if unwrap_method.upper() == 'IRLS_REFINED':
                            irls_refined_rms_residuals.append((str(days[i1]), float(irls_pcg_rms)))
                        pbar.set_postfix({'MSD': f'{np.sqrt(msd[i1, 0]):.4f}', 'Failed': len(failed_ifgs)})
                        pbar.update(1)
                        try:
                            sio.savemat(
                                ck_stat_path,
                                _unwrap_ckpt_pack(
                                    ph_uw, n_ps, n_ifg, i1 + 1,
                                    cur_subtr_stat, cur_backend_stat, ph_hash_stat,
                                    msd=msd,
                                ),
                                do_compression=True,
                            )
                        except Exception as _ck_e:
                            print(f'            Warning: STAT IFG checkpoint save failed: {_ck_e}')

                    except Exception as e:
                        import traceback
                        error_details = traceback.format_exc()
                        failed_ifgs.append((i1, str(e)))
                        pbar.set_postfix({'Failed': len(failed_ifgs), 'Last_Error': str(e)[:30]})
                        pbar.update(1)
                        print(f'\n         -> Warning: IFG {i1} failed: {e}')
                        print(f'         -> Error traceback:\n{error_details}')
                        continue

            # IRLS_REFINED: write PCG RMS report (same rad unit as irls_rms_residual_report.txt for grid IRLS)
            if unwrap_method.upper() == 'IRLS_REFINED' and irls_refined_rms_residuals:
                _step6_rpt = os.path.join(
                    self.config["processing_parameters"]["current_result"], self.patch_dir, "step6"
                )
                os.makedirs(_step6_rpt, exist_ok=True)
                _rpt_path = os.path.join(_step6_rpt, "irls_refined_rms_residual_report.txt")
                with open(_rpt_path, "w", encoding="utf-8") as _rf:
                    _rf.write("IRLS_REFINED — PCG residual RMS (last inner PCG iteration), per IFG\n")
                    _rf.write("(Comparable to irls_rms_residual_report.txt from grid IRLS; units: rad)\n")
                    _rf.write("=" * 60 + "\n")
                    _rf.write(f"Total IFGs recorded: {len(irls_refined_rms_residuals)}\n")
                    _rf.write("=" * 60 + "\n\n")
                    _rf.write(f"{'IFG ID':<30} {'PCG RMS residual (rad)':<24}\n")
                    _rf.write("-" * 60 + "\n")
                    _rms_vals = []
                    for _lbl, _rv in irls_refined_rms_residuals:
                        try:
                            _fv = float(_rv)
                            if np.isfinite(_fv):
                                _rms_vals.append(_fv)
                            _rf.write(f"{_lbl:<30} {_fv:<24.6e}\n")
                        except (TypeError, ValueError):
                            _rf.write(f"{_lbl:<30} {'NaN':<24}\n")
                    _rf.write("-" * 60 + "\n")
                    if _rms_vals:
                        _rf.write("\nStatistics:\n")
                        _rf.write(f"  Mean PCG RMS: {np.mean(_rms_vals):.6e} rad\n")
                        _rf.write(f"  Median PCG RMS: {np.median(_rms_vals):.6e} rad\n")
                        _rf.write(f"  Min PCG RMS: {np.min(_rms_vals):.6e} rad\n")
                        _rf.write(f"  Max PCG RMS: {np.max(_rms_vals):.6e} rad\n")
                        _rf.write(f"  Std PCG RMS: {np.std(_rms_vals):.6e} rad\n")
                        _rf.write("\n")
                print(f"         -> Wrote {_rpt_path}")

            # Shutdown sequential prefetch pool (Refined IRLS sequential path only)
            if unwrap_method.upper() == 'IRLS_REFINED' and _cpu_pool is not None:
                _cpu_pool.shutdown(wait=False)
                    
        if failed_ifgs:
            print(f'         -> Warning: {len(failed_ifgs)} interferograms failed to process')
            for ifg_id, error in failed_ifgs:
                print(f'           - IFG {ifg_id}: {error}')
        if len(uw['ph_in_predef']) > 0:
            predef_ix = ~np.isnan(uw['ph_in_predef'])
            meandiff = np.nanmean(ph_uw - uw['ph_in_predef'])
            meandiff = 2 * np.pi * np.round(meandiff / 2 / np.pi)
            uw['ph_in_predef'] = uw['ph_in_predef'] + np.tile(meandiff, (n_ps, 1))
            ph_uw[predef_ix] = uw['ph_in_predef'][predef_ix]

        _lonlat_out = ps2['lonlat'] if stat_skip_all else np.column_stack([ps_lons_v, ps_lats_v])
        if not stat_skip_all:
            _uw_mat = {
                'ph_uw': ph_uw,
                'msd': msd,
                'lonlat': _lonlat_out,
                'subtr_tropo': cur_subtr_stat,
                'unwrap_backend': cur_backend_stat,
                'phase_hash': ph_hash_stat if ph_hash_stat else '',
            }
            if unwrap_method.upper() == 'IRLS_REFINED' and irls_refined_rms_residuals:
                _uw_mat['irls_refined_ifg_labels'] = np.array(
                    [x[0] for x in irls_refined_rms_residuals], dtype=object
                )
                _uw_mat['irls_refined_pcg_rms_rad'] = np.array(
                    [x[1] for x in irls_refined_rms_residuals], dtype=np.float64
                )
            sio.savemat(
                f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_phaseuw.mat',
                _uw_mat,
            )
            if os.path.exists(ck_stat_path):
                try:
                    os.remove(ck_stat_path)
                except OSError:
                    pass

        return ph_uw, msd
    
    def _uw_3d(self, ph_w, xy, day, ifgday_ix, bperp=np.array([]), options={}):
        """Perform 3D unwrapping of phase.
        
        This method performs 3D unwrapping of phase using the unwrap3d function.
        
        Args:

        """
        if len(ifgday_ix) == 0:
            single_master_flag = False
        else:
            single_master_flag = True
            
        valid_options = ['la_flag', 'scf_flag', 'master_day', 'grid_size', 'prefilt_win', 'time_win', 'unwrap_method', 'temporal_irls_lambda', 'temporal_irls_max_iter', 'temporal_irls_tol', 'goldfilt_flag', 'lowfilt_flag', 'gold_alpha', 'n_trial_wraps', 'temp', 'n_temp_wraps', 'max_bperp_for_temp_est', 'variance', 'ph_uw_predef', 'unwrap_parallel']
        invalid_options = set(options.keys()) - set(valid_options)
        if len(invalid_options) > 0:
            raise ValueError(f"Invalid options: {invalid_options}")
            
        if not 'master_day' in options:
            options['master_day'] = 0
            
        if not 'grid_size' in options:
            options['grid_size'] = 5
            
        if not 'prefilt_win' in options:
            options['prefilt_win'] = 16
            
        if not 'time_win' in options:
            options['time_win'] = 365

        if not 'unwrap_method' in options:
            if single_master_flag:
                options['unwrap_method'] = '3D'
            else:
                options['unwrap_method'] = '3D_FULL'

        if not 'goldfilt_flag' in options:
            options['goldfilt_flag'] = 'n'
            
        if not 'lowfilt_flag' in options:
            options['lowfilt_flag'] = 'n'
            
        if not 'gold_alpha' in options:
            options['gold_alpha'] = 0.8
            
        if not 'n_trial_wraps' in options:
            options['n_trial_wraps'] = 6
            
        if not 'la_flag' in options:
            options['la_flag'] = 'y'

        if not 'scf_flag' in options:
            options['scf_flag'] = 'y'

        if not 'temp' in options:
            options['temp'] = np.array([])
        else:
            if not np.sum(options['temp']) == 0 and len(options['temp']) != ph_w.shape[1]:
                raise ValueError('options.temp must be M x 1 vector where M is no. of ifgs')

        if not 'n_temp_wraps' in options:
            options['n_temp_wraps'] = 2

        if not 'max_bperp_for_temp_est' in options:
            options['max_bperp_for_temp_est'] = 100

        if not 'variance' in options:
            options['variance'] = np.zeros_like(ph_w, dtype=float)
        if not 'ph_uw_predef' in options:
            options['ph_uw_predef'] = np.array([])
        
        # Temporal IRLS smoothing options (mandatory for IRLS unwrapping)
        if not 'temporal_irls_lambda' in options:
            options['temporal_irls_lambda'] = 1.0  # Increased default for stronger smoothing
        if not 'temporal_irls_max_iter' in options:
            options['temporal_irls_max_iter'] = 20  # Increased for better convergence
        else:
            # Ensure it's an integer (might come from JSON as float)
            options['temporal_irls_max_iter'] = int(options['temporal_irls_max_iter'])
        if not 'temporal_irls_tol' in options:
            options['temporal_irls_tol'] = 1e-4  # Tighter tolerance

        if xy.shape[1] == 2:
            xy[:, 1:3] = xy[:, 0:2]
        
        if day.shape[0] == 1:
            day = day.T

        if options['unwrap_method'] == '3D' or options['unwrap_method'] == '3D_NEW':
            if len(np.unique(ifgday_ix[:, 0])) == 1:
                options['unwrap_method'] = '3D_FULL'

        # Common preprocessing steps for both IRLS and SNAPHU
        self._uw_grid_wrapped(ph_w, xy, options)
        del ph_w
        self._uw_interp()
        self._uw_sb_unwrap_space_time(day, ifgday_ix, bperp, options)
        
        # Switch between IRLS and SNAPHU unwrapping methods
        if options['unwrap_method'] == 'IRLS':
            # IRLS unwrapping - uses preprocessed grid data
            print("      -> Using IRLS unwrapping method")
            ph_uw, msd = self._uw_irls(options)
            return ph_uw, msd
        else:
            # SNAPHU unwrapping - standard flow
            ph_uw, msd = self._uw_stat_costs(options['unwrap_method'], options['variance'], None)
            return ph_uw, msd
    
    # =========================================================================
    # IRLS Unwrapping Methods
    # =========================================================================

    @staticmethod
    def _irls_unwrap_2d(phase, weight=None, device=None, max_iter=10, tol=1e-2,
                        cg_max_iter=10, cg_tol=1e-3, epsilon=1e-2, debug=False):
        """
        Internal: Unwrap 2D phase using GPU/CPU-accelerated Iteratively Reweighted Least Squares (L1 norm).
        """
        import time
        try:
            import torch
            from torch_dct import dct_2d, idct_2d
        except ImportError:
            if debug:
                print("Warning: torch or torch_dct not found. IRLS unwrapping requires these packages.")
            raise ImportError("torch and torch_dct are required for IRLS unwrapping.")

        # Validate and set device
        if device is None or device == 'auto':
            # Auto-select best available device
            if torch.cuda.is_available():
                device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                device = torch.device('mps')
            else:
                device = torch.device('cpu')
        elif isinstance(device, str):
            if device == 'tpu':
                try:
                    import torch_xla.core.xla_model as xm #type: ignore
                    device = xm.xla_device()
                except ImportError:
                    print("Warning: torch_xla not found, falling back to CPU")
                    device = torch.device('cpu')
            else:
                device = torch.device(device)

        # Check availability
        device_type = device.type if hasattr(device, 'type') else str(device)
        if device_type == 'cuda' and not torch.cuda.is_available():
             print("Warning: CUDA requested but not available. Falling back to CPU.")
             device = torch.device('cpu')
        if device_type == 'mps' and not torch.backends.mps.is_available():
             print("Warning: MPS requested but not available. Falling back to CPU.")
             device = torch.device('cpu')

        if debug:
            print(f"DEBUG: Using device: {device}")

        height, width = phase.shape
        dtype = torch.float32
        np_dtype = np.float32

        # Handle NaN values
        nan_mask = np.isnan(phase)
        if np.all(nan_mask):
            return np.full_like(phase, np.nan), np.nan

        valid_mask = ~nan_mask
        phase_filled = np.where(nan_mask, 0.0, phase)

        if weight is not None:
            weight_nan_mask = np.isnan(weight)
            weight_filled = np.where(nan_mask | weight_nan_mask, 0.0, weight)
            weight_filled = np.clip(weight_filled, 0.01, 1.0)
        else:
            weight_filled = np.where(nan_mask, 0.0, 1.0)

        # To Torch
        phi = torch.from_numpy(phase_filled.astype(np_dtype)).to(device)
        w = torch.from_numpy(weight_filled.astype(np_dtype)).to(device)
        valid = torch.from_numpy(valid_mask).to(device)

        # Target Gradients
        dx_target = torch.zeros_like(phi)
        dy_target = torch.zeros_like(phi)
        dx_target[:, :-1] = phi[:, 1:] - phi[:, :-1]
        dy_target[:-1, :] = phi[1:, :] - phi[:-1, :]

        # Wrap
        dx_target = torch.atan2(torch.sin(dx_target), torch.cos(dx_target))
        dy_target = torch.atan2(torch.sin(dy_target), torch.cos(dy_target))

        # Edge weights
        wx = torch.zeros_like(w)
        wy = torch.zeros_like(w)
        wx[:, :-1] = (w[:, :-1] + w[:, 1:]) / 2
        wy[:-1, :] = (w[:-1, :] + w[1:, :]) / 2
        wx[:, :-1] *= (valid[:, :-1] & valid[:, 1:]).to(dtype)
        wy[:-1, :] *= (valid[:-1, :] & valid[1:, :]).to(dtype)

        # Pad to FFT-friendly size (avoids prime-factor slowdown in cuFFT)
        from scipy.fft import next_fast_len as _nfl
        h_pad = _nfl(height)
        w_pad = _nfl(width)

        # Precompute DCT eigenvalues for padded dimensions (float64 on CPU for precision)
        i_idx = torch.arange(h_pad, dtype=torch.float64)
        j_idx = torch.arange(w_pad, dtype=torch.float64)
        cos_i = torch.cos(torch.pi * i_idx / h_pad)
        cos_j = torch.cos(torch.pi * j_idx / w_pad)
        eigenvalues = (2 * cos_i.unsqueeze(1) + 2 * cos_j.unsqueeze(0) - 4).to(dtype).to(device)
        eigenvalues[0, 0] = 1.0
        _prec_buf = torch.zeros((h_pad, w_pad), dtype=dtype, device=device)

        # Buffers
        _dx_buf = torch.zeros_like(phi)
        _dy_buf = torch.zeros_like(phi)
        _result_buf = torch.zeros_like(phi)

        def apply_laplacian(x, wx_irls, wy_irls):
            _dx_buf.zero_()
            _dy_buf.zero_()
            _dx_buf[:, :-1] = x[:, 1:] - x[:, :-1]
            _dy_buf[:-1, :] = x[1:, :] - x[:-1, :]
            _dx_buf.mul_(wx_irls)
            _dy_buf.mul_(wy_irls)
            _result_buf.zero_()
            _result_buf[:, 1:].sub_(_dx_buf[:, :-1])
            _result_buf[:, :-1].add_(_dx_buf[:, :-1])
            _result_buf[1:, :].sub_(_dy_buf[:-1, :])
            _result_buf[:-1, :].add_(_dy_buf[:-1, :])
            return _result_buf.neg()

        def apply_preconditioner(r):
            _prec_buf.zero_()
            _prec_buf[:height, :width] = r
            r_dct = dct_2d(_prec_buf)
            r_dct.div_(-eigenvalues + 1e-10)
            r_dct[0, 0] = 0.0
            return idct_2d(r_dct)[:height, :width]

        def conjugate_gradient(b, wx_irls, wy_irls, x0, max_iter_cg, tol_cg):
            x = x0
            r = b - apply_laplacian(x, wx_irls, wy_irls)
            if not torch.isfinite(r).all(): return x0
            z = apply_preconditioner(r)
            p = z.clone()
            rz = torch.sum(r * z)
            for i in range(max_iter_cg):
                Ap = apply_laplacian(p, wx_irls, wy_irls).clone()
                pAp = torch.sum(p * Ap)
                if pAp.abs() < 1e-15 or not torch.isfinite(pAp): break
                alpha = rz / pAp
                alpha = torch.clamp(alpha, -1e6, 1e6).item()
                x.add_(p, alpha=alpha)
                r.sub_(Ap, alpha=alpha)
                if not torch.isfinite(x).all(): break
                if torch.sqrt(torch.sum(r * r)) < tol_cg: break
                z = apply_preconditioner(r)
                rz_new = torch.sum(r * z)
                if rz.abs() < 1e-15: break
                beta = (rz_new / rz)
                beta = torch.clamp(beta, -1e6, 1e6).item()
                p.mul_(beta).add_(z)
                rz = rz_new
            return x

        # DCT Initialization (L2) — use padded buffer for fast FFT
        rho = torch.zeros_like(phi)
        rho[:, 1:] += wx[:, :-1] * dx_target[:, :-1]
        rho[:, :-1] -= wx[:, :-1] * dx_target[:, :-1]
        rho[1:, :] += wy[:-1, :] * dy_target[:-1, :]
        rho[:-1, :] -= wy[:-1, :] * dy_target[:-1, :]

        _prec_buf.zero_()
        _prec_buf[:height, :width] = rho
        u_dct = dct_2d(_prec_buf) / (-eigenvalues + 1e-10)
        u_dct[0, 0] = 0.0
        u = idct_2d(u_dct)[:height, :width]

        if not torch.isfinite(u).all():
             u = torch.where(torch.isfinite(u), u, torch.zeros_like(u))
        
        if valid.any():
            u.sub_(u[valid].mean())

        # IRLS Loop
        u_best = u.clone()
        best_residual = float('inf')
        
        rx = torch.zeros_like(u)
        ry = torch.zeros_like(u)
        wx_irls = torch.zeros_like(u)
        wy_irls = torch.zeros_like(u)
        b = torch.zeros_like(u)
        u_prev = torch.zeros_like(u)
        dx_u = torch.zeros_like(u)
        dy_u = torch.zeros_like(u)
        eps_sq = epsilon * epsilon

        for iteration in range(max_iter):
            u_prev.copy_(u)
            if valid.any(): u.sub_(u[valid].mean())
            
            dx_u.zero_(); dy_u.zero_()
            dx_u[:, :-1] = u[:, 1:] - u[:, :-1]
            dy_u[:-1, :] = u[1:, :] - u[:-1, :]
            
            torch.sub(dx_u, dx_target, out=rx)
            torch.sub(dy_u, dy_target, out=ry)
            
            current_res = (torch.sum(rx*rx) + torch.sum(ry*ry)).item()
            if current_res < best_residual and torch.isfinite(u).all():
                best_residual = current_res
                u_best.copy_(u)
            
            torch.addcmul(torch.full_like(rx, eps_sq), rx, rx, out=wx_irls)
            wx_irls.sqrt_()
            torch.div(wx, wx_irls, out=wx_irls)
            
            torch.addcmul(torch.full_like(ry, eps_sq), ry, ry, out=wy_irls)
            wy_irls.sqrt_()
            torch.div(wy, wy_irls, out=wy_irls)
            
            wx_irls.clamp_(1e-6, 1e6)
            wy_irls.clamp_(1e-6, 1e6)
            
            b.zero_()
            b[:, 1:].addcmul_(wx_irls[:, :-1], dx_target[:, :-1])
            b[:, :-1].addcmul_(wx_irls[:, :-1], dx_target[:, :-1], value=-1)
            b[1:, :].addcmul_(wy_irls[:-1, :], dy_target[:-1, :])
            b[:-1, :].addcmul_(wy_irls[:-1, :], dy_target[:-1, :], value=-1)
            
            u = conjugate_gradient(b, wx_irls, wy_irls, u, cg_max_iter, cg_tol)
            
            if not torch.isfinite(u).all():
                u = u_best.clone()
                break
                
            diff = torch.norm(u - u_prev)
            if (diff / (torch.norm(u) + 1e-10)).item() < tol:
                break
                
        if not torch.isfinite(u).all():
            u = u_best
        
        # Calculate final RMS residual using the final unwrapped result
        u_final = u.clone()
        if valid.any():
            u_final.sub_(u_final[valid].mean())
        
        dx_u_final = torch.zeros_like(u_final)
        dy_u_final = torch.zeros_like(u_final)
        dx_u_final[:, :-1] = u_final[:, 1:] - u_final[:, :-1]
        dy_u_final[:-1, :] = u_final[1:, :] - u_final[:-1, :]
        
        rx_final = dx_u_final - dx_target
        ry_final = dy_u_final - dy_target
        
        # Calculate RMS residual only over valid pixels
        valid_edges_x = (valid[:, :-1] & valid[:, 1:]).sum().item()
        valid_edges_y = (valid[:-1, :] & valid[1:, :]).sum().item()
        n_valid_edges = valid_edges_x + valid_edges_y
        
        if n_valid_edges > 0:
            sum_sq_residual = (torch.sum(rx_final[:, :-1]**2) + torch.sum(ry_final[:-1, :]**2)).item()
            rms_residual = np.sqrt(sum_sq_residual / n_valid_edges)
        else:
            rms_residual = np.nan
            
        unwrapped = u.cpu().numpy().astype(np.float32)
        if not np.isfinite(unwrapped[~nan_mask]).all():
             return np.full_like(phase, np.nan, dtype=np.float32), np.nan
             
        unwrapped[nan_mask] = np.nan
        
        # Rewrap check correction
        if np.any(valid_mask):
            diff = unwrapped[valid_mask] - phase[valid_mask]
            k_median = np.median(np.round(diff / (2 * np.pi)))
            unwrapped[valid_mask] -= k_median * 2 * np.pi
            
        return unwrapped, rms_residual

    @staticmethod
    def _estimate_comp_offset(unwrapped, mask_i, mask_j, close_i, close_j, n_neigh=5):
        rows_i, cols_i = np.where(mask_i)
        rows_j, cols_j = np.where(mask_j)
        
        dist_i = np.sqrt((rows_i - close_i[0])**2 + (cols_i - close_i[1])**2)
        dist_j = np.sqrt((rows_j - close_j[0])**2 + (cols_j - close_j[1])**2)
        
        n_i, n_j = min(n_neigh, len(dist_i)), min(n_neigh, len(dist_j))
        if n_i < 3 or n_j < 3: return 0, 0.0
        
        idx_i = np.argpartition(dist_i, n_i-1)[:n_i]
        idx_j = np.argpartition(dist_j, n_j-1)[:n_j]
        
        p_i = unwrapped[rows_i[idx_i], cols_i[idx_i]]
        p_j = unwrapped[rows_j[idx_j], cols_j[idx_j]]
        
        # Filter nan
        p_i = p_i[~np.isnan(p_i)]
        p_j = p_j[~np.isnan(p_j)]
        
        if len(p_i) < 3 or len(p_j) < 3: return 0, 0.0
        
        delta = np.median(p_i) - np.median(p_j)
        k = int(np.round(delta / (2*np.pi)))
        
        frac = 1.0 - 2 * abs((delta / (2*np.pi)) - k)
        std_conf = max(0, 1.0 - (np.std(p_i) + np.std(p_j)) / (2*np.pi))
        
        return k, frac * std_conf

    @staticmethod
    def _link_components_2d(phase, min_size=100, gap=None, link_size=5, link_count=30, debug=False):
        try:
            from scipy.spatial.distance import cdist
            from ortools.sat.python import cp_model # type: ignore
            from scipy import ndimage
        except ImportError:
            if debug: print("Warning: scipy or ortools not found. Skipping component linking.")
            return phase

        valid_mask = ~np.isnan(phase)
        if not np.any(valid_mask): return phase
        
        # Connected components
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        labeled, n_total = ndimage.label(valid_mask, structure=structure)
        if n_total == 0: return phase
        
        sizes = np.bincount(labeled.ravel(), minlength=n_total+1)
        slices = ndimage.find_objects(labeled)
        
        comps = [
            {'label': i+1, 'size': sizes[i+1], 'slices': slices[i]}
            for i in np.argsort(sizes[1:])[::-1]
            if sizes[i+1] >= max(min_size, 4) and slices[i] is not None
        ]
        
        if len(comps) < 2: return phase
        
        comp_masks = [(labeled == c['label']) for c in comps]
        n_comps = len(comps)
        
        # Coords and centroids
        coords = []
        centroids = []
        sizes = []
        for m in comp_masks:
            r, c = np.where(m)
            coords.append(np.column_stack([r, c]))
            centroids.append((np.mean(r), np.mean(c)))
            sizes.append(len(r))
        centroids = np.array(centroids)
        
        # Find connections
        connections = []
        for i in range(n_comps):
            # Simple distance finding (can be optimized but adequate for now)
            dists = np.sqrt(np.sum((centroids - centroids[i])**2, axis=1))
            dists[i] = np.inf
            
            # Weighted score: prefer large close neighbors
            scores = np.log1p(sizes) / (dists + 1)
            scores[i] = -np.inf
            
            # Top neighbors
            candidates = np.argpartition(scores, -min(link_count, n_comps-1))[-min(link_count, n_comps-1):]
            
            for j in candidates:
                if j <= i: continue # Unique pairs
                
                # Check actual pixel distance
                # Subsample for speed
                c_i = coords[i]
                c_j = coords[j]
                if len(c_i) > 200: c_i = c_i[np.random.choice(len(c_i), 200, replace=False)]
                if len(c_j) > 200: c_j = c_j[np.random.choice(len(c_j), 200, replace=False)]
                
                d = cdist(c_i, c_j).min()
                
                if gap is not None and d > gap: continue
                
                # Find closest points (full search for selected pairs)
                # re-full search
                d_full = cdist(coords[i], coords[j])
                min_idx = np.unravel_index(np.argmin(d_full), d_full.shape)
                p_i = tuple(coords[i][min_idx[0]])
                p_j = tuple(coords[j][min_idx[1]])
                dist_val = d_full[min_idx]
                
                connections.append((i, j, p_i, p_j, dist_val))

        if not connections: return phase
        
        # ILP SOLVER
        model = cp_model.CpModel()
        k_vars = [model.NewIntVar(-100, 100, f'k_{i}') for i in range(n_comps)]
        model.Add(k_vars[0] == 0)
        
        abs_vars = []
        scale = 1000
        
        for comp_i, comp_j, close_i, close_j, dist in connections:
            k_off, conf = StaMPSStep._estimate_comp_offset(phase, comp_masks[comp_i], comp_masks[comp_j], close_i, close_j, link_size)
            weight = int(scale * conf / (dist + 1.0))
            
            diff = model.NewIntVar(-200, 200, f'd_{comp_i}_{comp_j}')
            model.Add(diff == k_off - k_vars[comp_j] + k_vars[comp_i])
            abs_v = model.NewIntVar(0, 200, f'a_{comp_i}_{comp_j}')
            model.AddAbsEquality(abs_v, diff)
            abs_vars.append((abs_v, weight))
            
        model.Minimize(sum(w * v for v, w in abs_vars))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 60.0
        status = solver.Solve(model)
        
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            res = phase.copy()
            for i, m in enumerate(comp_masks):
                kv = solver.Value(k_vars[i])
                if kv != 0:
                    res[m] += kv * 2 * np.pi
            return res
            
        return phase

    # Cache for D2 matrices (key: n_valid, value: (D2, D2T_D2_structure))
    _d2_cache = {}
    
    @staticmethod
    def _get_d2_matrix(n_valid):
        """Get or create cached D2 matrix for given n_valid."""
        if n_valid in StaMPSStep._d2_cache:
            return StaMPSStep._d2_cache[n_valid]
        
        import numpy as np
        from scipy import sparse
        
        if n_valid >= 3:
            # Build second-order difference matrix efficiently
            n_diff = n_valid - 2
            rows = np.repeat(np.arange(n_diff), 3)
            cols = np.concatenate([np.arange(n_diff), np.arange(1, n_diff + 1), np.arange(2, n_diff + 2)])
            data = np.tile([1.0, -2.0, 1.0], n_diff)
            D2 = sparse.csr_matrix((data, (rows, cols)), shape=(n_diff, n_valid), dtype=np.float64)
        else:
            # Fallback to first-order
            n_diff = n_valid - 1
            rows = np.repeat(np.arange(n_diff), 2)
            cols = np.concatenate([np.arange(n_diff), np.arange(1, n_diff + 1)])
            data = np.tile([-1.0, 1.0], n_diff)
            D2 = sparse.csr_matrix((data, (rows, cols)), shape=(n_diff, n_valid), dtype=np.float64)
        
        # Pre-compute D2.T @ D2 structure (sparsity pattern) for faster operations
        D2T_D2 = D2.T @ D2
        StaMPSStep._d2_cache[n_valid] = (D2, D2T_D2)
        return D2, D2T_D2
    
    @staticmethod
    def _temporal_irls_phase(ph_ts, valid_mask, max_iter=10, tol=1e-3, lambda_reg=1.0, epsilon=1e-6):
        """
        Apply temporal IRLS smoothing on phase time series (ROBUST L1-L1 VERSION).
        
        Conceptually: Smooths displacement while being robust to unwrapping errors.
        Implementation: Works directly on phase values.
        
        Minimizes: ||W_data * (ph - ph_smooth)||_1 + lambda_reg * ||D2 * ph_smooth||_1
        
        This penalizes BOTH:
        1. Rapid changes in acceleration (L1 Trend Filtering)
        2. Large deviations from data (L1 Data Fidelity) - crucial for ignoring outliers/unwrapping errors
        
        Parameters:
        - ph_ts: phase time series (1D array, shape: n_ifg)
        - valid_mask: boolean mask for valid time points
        - max_iter: maximum IRLS iterations
        - tol: convergence tolerance (relative)
        - lambda_reg: regularization parameter (controls smoothing strength)
        - epsilon: small value to avoid division by zero
        
        Returns:
        - ph_smooth: smoothed phase time series (same shape as ph_ts)
        """
        import numpy as np
        from scipy import sparse
        from scipy.sparse.linalg import cg, spsolve
        from scipy.signal import medfilt
        
        ph_smooth = ph_ts.copy()
        
        # Extract valid phase values
        valid_indices = np.where(valid_mask)[0]
        n_valid = len(valid_indices)
        
        if n_valid < 3:
            # Not enough points for smoothing
            return ph_smooth
        
        ph_valid = ph_ts[valid_indices].astype(np.float64)
        
        # For very small datasets, use simple median filter for robustness
        if n_valid <= 5:
            k = 3 if n_valid >= 3 else 1
            if k > 1:
                ph_smooth_valid = medfilt(ph_valid, kernel_size=k)
            else:
                ph_smooth_valid = ph_valid.copy()
            ph_smooth[valid_indices] = ph_smooth_valid.astype(np.float32)
            return ph_smooth
        
        # Get cached D2 matrix (or create if not cached)
        D2, _ = StaMPSStep._get_d2_matrix(n_valid)
        
        # Initialize smoothed phase with median filter (robust start)
        k_init = 5 if n_valid >= 5 else 3
        ph_smooth_valid = medfilt(ph_valid, kernel_size=k_init)
        
        # Scale lambda by the magnitude of the data for better adaptation
        # Use IQR for robust scale estimation
        q75, q25 = np.percentile(ph_valid, [75, 25])
        iqr = q75 - q25
        data_scale = iqr / 1.349 if iqr > 0 else (np.std(ph_valid) if np.std(ph_valid) > 0 else 1.0)
        lambda_scaled = lambda_reg * data_scale
        
        # Pre-compute initial diff2
        diff2 = D2 @ ph_smooth_valid
        
        # IRLS loop (Robust L1-L1)
        for iteration in range(max_iter):
            ph_smooth_old = ph_smooth_valid.copy()
            
            # 1. Update Regularization weights: w_reg = 1 / (|D2 * x| + eps)
            weights_reg = 1.0 / (np.abs(diff2) + epsilon)
            W_reg = sparse.diags(weights_reg, format='csr', dtype=np.float64)
            
            # 2. Update Data weights: w_data = 1 / (|x - y| + eps)
            # This makes the fit robust to outliers (L1 fidelity)
            residuals = np.abs(ph_smooth_valid - ph_valid)
            weights_data = 1.0 / (residuals + epsilon)
            # Clip weights to avoid numerical instability with very small residuals
            weights_data = np.clip(weights_data, 1e-6, 1e6)
            W_data = sparse.diags(weights_data, format='csr', dtype=np.float64)
            
            # 3. Build system: (W_data + lambda * D2.T * W_reg * D2) * x = W_data * y
            # A * x = b
            A = W_data + lambda_scaled * D2.T @ W_reg @ D2
            b = W_data @ ph_valid
            
            # Add small regularization to diagonal to prevent singular matrices
            A.data[A.indptr[:-1]] += 1e-10
            
            # Solve
            try:
                if n_valid > 20:
                    ph_smooth_valid, info = cg(A, b, x0=ph_smooth_old, tol=1e-6, maxiter=50)
                    if info != 0:
                        ph_smooth_valid = spsolve(A, b)
                else:
                    ph_smooth_valid = spsolve(A, b)
            except Exception:
                break
            
            # Compute new diff2 for next iteration
            diff2 = D2 @ ph_smooth_valid
            
            # Check convergence
            max_diff = np.max(np.abs(ph_smooth_valid - ph_smooth_old))
            max_old = np.max(np.abs(ph_smooth_old))
            
            if max_old > 0:
                if (max_diff / max_old) < tol:
                    break
            elif max_diff < tol:
                break
        
        # Map smoothed values back to full time series
        ph_smooth[valid_indices] = ph_smooth_valid.astype(np.float32)
        
        return ph_smooth

    @staticmethod
    def _temporal_irls_phase_batch(ph_ts_batch, max_iter=10, tol=1e-3, lambda_reg=1.0, epsilon=1e-6):
        """
        Temporal IRLS smoothing using banded Cholesky solver.

        The normal-equation matrix A is symmetric pentadiagonal (bandwidth 2), so we
        factor it as A = L L^T with a banded Cholesky and solve in O(N·T) instead of
        O(N·T³) for the dense solver.  Memory drops from O(N·T²) to O(N·T).

        ph_ts_batch: (N, T) array of valid phase time series
        """
        from scipy.ndimage import median_filter

        N, T = ph_ts_batch.shape
        if T < 3:
            return ph_ts_batch

        y = ph_ts_batch.astype(np.float64)
        ph_smooth = median_filter(y, size=(1, 5), mode='mirror')

        data_scale = np.std(y, axis=1, keepdims=True)
        lambda_scaled = lambda_reg * np.clip(data_scale, 1e-6, None)

        # Pre-allocate band storage and work buffers (reused across iterations)
        d0 = np.empty((N, T),   dtype=np.float64)   # main diagonal of A
        d1 = np.empty((N, T-1), dtype=np.float64)   # 1st superdiag of A
        L0 = np.empty((N, T),   dtype=np.float64)   # Cholesky main diag
        L1 = np.empty((N, T-1), dtype=np.float64)   # Cholesky 1st subdiag
        L2 = np.empty((N, T-2), dtype=np.float64)   # Cholesky 2nd subdiag
        zv = np.empty((N, T),   dtype=np.float64)   # forward-sub result
        xv = np.empty((N, T),   dtype=np.float64)   # solution

        for iteration in range(max_iter):
            ph_smooth_old = ph_smooth

            diff2 = ph_smooth[:, :-2] - 2.0*ph_smooth[:, 1:-1] + ph_smooth[:, 2:]
            weights_reg  = 1.0 / (np.abs(diff2) + epsilon)                           # (N, T-2)
            weights_data = np.clip(1.0 / (np.abs(ph_smooth - y) + epsilon), 1e-6, 1e6)  # (N, T)

            l_reg = lambda_scaled * weights_reg   # (N, T-2)

            # ── Build banded form of A (fully vectorized, no Python loops) ────────
            # Main diagonal: data fidelity + regularization contributions
            np.add(weights_data, 1e-10, out=d0)
            d0[:, :T-2] += l_reg          # from D2^T W D2: term t  → pos t
            d0[:, 1:T-1] += 4.0 * l_reg  # from D2^T W D2: term t  → pos t+1
            d0[:, 2:]    += l_reg          # from D2^T W D2: term t  → pos t+2

            # 1st superdiagonal: A[k, k+1] = -2*l_reg[k] - 2*l_reg[k-1]
            d1[:] = 0.0
            d1[:, :T-2] -= 2.0 * l_reg   # term s=k
            d1[:, 1:]   -= 2.0 * l_reg   # term s=k-1  (d1[:,1:T-1] ← l_reg[:,0:T-2])

            # 2nd superdiagonal: A[k, k+2] = l_reg[k]
            # d2 = l_reg  (used read-only in factorization below)

            # RHS
            b = weights_data * y          # (N, T)

            # ── Banded Cholesky: A = L L^T ────────────────────────────────────────
            # L0[t] = L[t,t],  L1[t] = L[t+1,t],  L2[t] = L[t+2,t]
            for t in range(T):
                s = d0[:, t]
                if t >= 1: s = s - L1[:, t-1] * L1[:, t-1]
                if t >= 2: s = s - L2[:, t-2] * L2[:, t-2]
                np.sqrt(np.maximum(s, 1e-30), out=L0[:, t])

                if t < T-1:
                    numer = d1[:, t]
                    if t >= 1: numer = numer - L2[:, t-1] * L1[:, t-1]
                    np.divide(numer, L0[:, t], out=L1[:, t])

                if t < T-2:
                    np.divide(l_reg[:, t], L0[:, t], out=L2[:, t])

            # ── Forward substitution: L z = b ────────────────────────────────────
            for t in range(T):
                s = b[:, t]
                if t >= 1: s = s - L1[:, t-1] * zv[:, t-1]
                if t >= 2: s = s - L2[:, t-2] * zv[:, t-2]
                np.divide(s, L0[:, t], out=zv[:, t])

            # ── Backward substitution: L^T x = z ─────────────────────────────────
            for t in range(T-1, -1, -1):
                s = zv[:, t]
                if t < T-1: s = s - L1[:, t] * xv[:, t+1]
                if t < T-2: s = s - L2[:, t] * xv[:, t+2]
                np.divide(s, L0[:, t], out=xv[:, t])

            ph_smooth = xv.copy()

            if np.max(np.abs(ph_smooth - ph_smooth_old)) < tol:
                break

        return ph_smooth.astype(np.float32)

    def _uw_irls(self, options={}):
        """
        Integration method for IRLS unwrapping in StaMPS flow.
        Uses preprocessed grid data from common steps.
        """
        print("         -> Unwrapping using IRLS Method (GPU/CPU)...")
        import matplotlib.pyplot as plt
        
        link_components = options.get('link_components', True)
        
        # Load preprocessed data files (same as _uw_stat_costs)
        try:
            uw = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_grid.mat')
            ui = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_interp.mat')
            ut = sio.loadmat(f'{self.config["processing_parameters"]["current_result"]}/{self.patch_dir}/step6/uw_space_time.mat', squeeze_me=True)
        except Exception as e:
            raise RuntimeError(f"Failed to load required MAT files: {e}")
        ps2 = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'step4/ps2.mat'))

        n_ps = ps2['n_ps'][0][0]
        n_ifg = uw['n_ifg'][0][0]
        ph = _unwrap_ph_grid_2d(uw['ph'], n_ps, n_ifg)  # Gridded phase data
        grid_ij = uw['grid_ij']
        nzix = uw['nzix'].astype(bool)
        Z = ui['Z']  # Grid to PS mapping
        
        # Get IFG names
        diff_folder = os.path.join(self.config["processing_parameters"]["current_result"].replace("process", "raw"), 'diff0')
        if os.path.exists(diff_folder):
            diff_files = [f for f in os.listdir(diff_folder) if f.endswith('.base')]
            days = [f'D{f.split(".")[0]}' for f in sorted(diff_files)]
        else:
            days = [f'IFG_{j}' for j in range(n_ifg)]
        
        # Grid dimensions
        nrow, ncol = nzix.shape
        print(f"            Grid size: {nrow} x {ncol}")
        
        # Prepare plotting directory
        img_dir = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'img_results')
        os.makedirs(img_dir, exist_ok=True)
        
        # Get PS coordinates for plotting
        lons_plot = ps2['lonlat'][:, 0]
        lats_plot = ps2['lonlat'][:, 1]
        
        # Checkpoint file for unwrapping progress (IFG-level resume; invalidated on subtr_tropo / backend / phase change)
        step6_dir = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'step6')
        os.makedirs(step6_dir, exist_ok=True)
        checkpoint_file = os.path.join(step6_dir, UNWRAP_IFG_CHECKPOINT_FILE)
        legacy_checkpoint_file = os.path.join(step6_dir, UNWRAP_LEGACY_IRLS_CHECKPOINT_FILE)
        final_output_file = os.path.join(step6_dir, 'uw_phaseuw.mat')
        self.parms.load()
        cur_subtr_unwrap = _unwrap_norm_subtr(self.parms.get('subtr_tropo', 'n'))
        cur_backend_irls = UNWRAP_BACKEND_IRLS_GRID
        
        # Input files that determine if unwrapping should be reset
        input_files = [
            os.path.join(step6_dir, 'uw_grid.mat'),
            os.path.join(step6_dir, 'uw_interp.mat'),
            os.path.join(step6_dir, 'uw_space_time.mat')
        ]
        
        # Check if input files are newer than output (indicating phase data has changed)
        input_modified = False
        if os.path.exists(final_output_file):
            output_mtime = os.path.getmtime(final_output_file)
            for input_file in input_files:
                if os.path.exists(input_file):
                    input_mtime = os.path.getmtime(input_file)
                    if input_mtime > output_mtime:
                        input_modified = True
                        print(f"         -> Input file {os.path.basename(input_file)} is newer than output, resetting unwrapping...")
                        break
        
        # Also compute a hash of the phase data to detect changes even if timestamps are same
        import hashlib
        phase_hash = None
        try:
            # Compute hash of phase data (using a sample to avoid memory issues)
            ph_sample = ph.flatten()[::max(1, ph.size // 10000)]  # Sample every Nth element
            phase_hash = hashlib.md5(ph_sample.tobytes()).hexdigest()
        except Exception as e:
            print(f"         -> Warning: Could not compute phase hash: {e}")
        
        # Check if final output exists and is complete
        unwrapping_complete = False
        start_ifg = 0
        
        if os.path.exists(final_output_file) and not input_modified:
            try:
                final_data = sio.loadmat(final_output_file, squeeze_me=True)
                if _unwrap_final_skip_ok(
                    final_data, n_ps, n_ifg, cur_subtr_unwrap, cur_backend_irls, phase_hash,
                ):
                    ph_uw_all = final_data['ph_uw'].astype(np.float32)
                    rms_residuals = []
                    if 'rms_residuals' in final_data:
                        rms_data = final_data['rms_residuals']
                        if isinstance(rms_data, np.ndarray):
                            if rms_data.dtype.names:
                                rms_residuals = [(str(row[0]), float(row[1])) for row in rms_data]
                            elif rms_data.ndim == 0:
                                rms_residuals = []
                            else:
                                try:
                                    rms_residuals = rms_data.tolist()
                                    if rms_residuals and not isinstance(rms_residuals[0], tuple):
                                        rms_residuals = []
                                except Exception:
                                    rms_residuals = []
                        elif isinstance(rms_data, list):
                            if rms_data and isinstance(rms_data[0], (tuple, list)):
                                rms_residuals = [(str(t[0]), float(t[1])) if len(t) >= 2 else (str(t[0]), np.nan) for t in rms_data]
                            else:
                                rms_residuals = []
                    unwrapping_complete = True
                    print(f"         -> IRLS grid unwrapping already complete ({n_ifg}/{n_ifg} IFGs), subtr_tropo={cur_subtr_unwrap}; skipping.")
                elif phase_hash is not None and 'phase_hash' in final_data:
                    if str(final_data['phase_hash']) != str(phase_hash):
                        print(f"         -> Phase data hash mismatch, resetting unwrapping...")
            except Exception as e:
                print(f"         -> Warning: Could not verify final output ({e}), will check checkpoint...")
        
        # If input was modified, remove old checkpoint and output to force fresh unwrapping
        if input_modified:
            for _ck in (checkpoint_file, legacy_checkpoint_file):
                if os.path.exists(_ck):
                    try:
                        os.remove(_ck)
                        print(f"         -> Removed checkpoint {os.path.basename(_ck)} (input data changed)")
                    except Exception as e:
                        print(f"         -> Warning: Could not remove checkpoint file: {e}")
        
        # If not complete, try to load checkpoint
        if not unwrapping_complete:
            checkpoint_loaded = False
            for _ck_path, _req_b in (
                (checkpoint_file, True),
                (legacy_checkpoint_file, False),
            ):
                checkpoint_data = _unwrap_ckpt_load_valid(
                    _ck_path, n_ps, n_ifg, cur_subtr_unwrap, cur_backend_irls, phase_hash, require_backend=_req_b
                )
                if checkpoint_data is None:
                    continue
                if _ck_path == legacy_checkpoint_file:
                    lb = _unwrap_mat_get_str(checkpoint_data, 'unwrap_backend', None)
                    if lb is not None and str(lb) != UNWRAP_BACKEND_IRLS_GRID:
                        continue
                    if str(cur_backend_irls) != UNWRAP_BACKEND_IRLS_GRID:
                        continue
                try:
                    ph_uw_all = checkpoint_data['ph_uw_all'].astype(np.float32)
                    if 'rms_residuals' in checkpoint_data:
                        rms_data = checkpoint_data['rms_residuals']
                        if isinstance(rms_data, np.ndarray):
                            if rms_data.dtype.names:
                                rms_residuals = [(str(row[0]), float(row[1])) for row in rms_data]
                            else:
                                rms_residuals = rms_data.tolist()
                        elif isinstance(rms_data, list):
                            rms_residuals = rms_data
                        else:
                            rms_residuals = []
                    else:
                        rms_residuals = []
                    start_ifg = int(checkpoint_data['start_ifg'])
                    checkpoint_loaded = True
                    print(f"         -> Loaded unwrapping checkpoint (resuming from IFG {start_ifg}/{n_ifg}, subtr_tropo={cur_subtr_unwrap})")
                    break
                except Exception as e:
                    print(f"         -> Warning: Failed to apply checkpoint ({e}), trying next...")
            
            # Initialize arrays if checkpoint not loaded
            if not checkpoint_loaded:
                ph_uw_all = np.zeros((n_ps, n_ifg), dtype=np.float32)
                rms_residuals = []
                start_ifg = 0
        
        # Process each interferogram (only if not complete)
        if not unwrapping_complete:
            # Helper function to process a single IFG (for parallelization)
            def process_single_ifg(i):
                """Process a single IFG - thread-safe function for parallel processing."""
                # matplotlib backend is already set to 'Agg' at module level
                # No need to set it again here
                
                ifg_id = days[i] if i < len(days) else f"IFG_{i}"
                
                # Extract gridded phase for this IFG using Z mapping
                ifgw = ph[Z, i].reshape(nrow, ncol)
                grid_phase = np.angle(ifgw)
                grid_phase[~nzix] = np.nan
                
                # --- BU Plot (Wrapped) ---
                try:
                    plt.imsave(os.path.join(img_dir, f'6_{ifg_id}_bu_irls.png'),
                               grid_phase, cmap='hsv', vmin=-np.pi, vmax=np.pi)
                except Exception as e:
                    print(f"            Warning: Could not save BU plot for {ifg_id}: {e}")

                # Unwrap using IRLS
                ps_unwrapped_col = np.zeros(n_ps, dtype=np.float32)
                rms_residual = np.nan

                try:
                    unwrapped_grid, rms_residual = StaMPSStep._irls_unwrap_2d(grid_phase, debug=False)

                    # Link Components
                    if link_components:
                        unwrapped_grid = StaMPSStep._link_components_2d(unwrapped_grid)

                    # Map unwrapped grid back to PS points
                    row_idx_ps = (grid_ij[:, 0] - 1).astype(int)
                    col_idx_ps = (grid_ij[:, 1] - 1).astype(int)
                    valid_mask = (row_idx_ps >= 0) & (row_idx_ps < nrow) & (col_idx_ps >= 0) & (col_idx_ps < ncol)

                    if valid_mask.any():
                        ps_unwrapped = unwrapped_grid[row_idx_ps[valid_mask], col_idx_ps[valid_mask]]
                        ps_wrapped = grid_phase[row_idx_ps[valid_mask], col_idx_ps[valid_mask]]
                        diff = ps_unwrapped - ps_wrapped
                        k = np.round(diff / (2 * np.pi))
                        ps_unwrapped = ps_wrapped + k * 2 * np.pi
                        ps_unwrapped_col[valid_mask] = ps_unwrapped

                    # --- AU Plot (Unwrapped) ---
                    try:
                        plt.imsave(os.path.join(img_dir, f'6_{ifg_id}_au_irls.png'),
                                   unwrapped_grid, cmap='jet')
                    except Exception as e:
                        print(f"            Warning: Could not save AU plot for {ifg_id}: {e}")

                except Exception as e:
                    print(f"            Error unwrapping IFG {i}: {e}")
                
                return i, ifg_id, ps_unwrapped_col, rms_residual
            
            # Determine if we should use parallel processing
            unwrap_parallel = _unwrap_parallel_bool(options.get('unwrap_parallel', True))
            n_ifgs_to_process = n_ifg - start_ifg
            
            if unwrap_parallel and n_ifgs_to_process > 1:
                # Use parallel processing
                n_workers = min(multiprocessing.cpu_count(), 8, max(1, n_ifgs_to_process // 2))
                print(f"         -> Processing {n_ifgs_to_process} IFGs in parallel ({n_workers} workers)...")
                
                # Process IFGs in parallel batches to allow checkpoint saving
                batch_size = max(1, n_workers)  # Process in batches equal to number of workers
                ifg_indices = list(range(start_ifg, n_ifg))
                
                with ThreadPoolExecutor(max_workers=n_workers) as executor:
                    # Process in batches to allow periodic checkpoint saving
                    n_batches = (len(ifg_indices) + batch_size - 1) // batch_size
                    with tqdm(total=len(ifg_indices), desc="            Unwrapping IFGs", initial=start_ifg) as pbar:
                        for batch_start in range(0, len(ifg_indices), batch_size):
                            batch_end = min(batch_start + batch_size, len(ifg_indices))
                            batch_indices = ifg_indices[batch_start:batch_end]
                            
                            # Process batch
                            results = list(executor.map(process_single_ifg, batch_indices))
                            
                            # Update results
                            for i, ifg_id, ps_unwrapped_col, rms_residual in results:
                                ph_uw_all[:, i] = ps_unwrapped_col
                                # Convert rms_residual to Python float to avoid type issues
                                try:
                                    rms_residual_float = float(rms_residual)
                                    if np.isnan(rms_residual_float):
                                        rms_residual_float = np.nan
                                except (ValueError, TypeError):
                                    rms_residual_float = np.nan
                                rms_residuals.append((ifg_id, rms_residual_float))
                            
                            # Update progress bar
                            pbar.update(len(batch_indices))
                            
                            # Save checkpoint after each batch
                            try:
                                sio.savemat(
                                    checkpoint_file,
                                    _unwrap_ckpt_pack(
                                        ph_uw_all, n_ps, n_ifg,
                                        batch_indices[-1] + 1,
                                        cur_subtr_unwrap, cur_backend_irls, phase_hash,
                                        rms_residuals=rms_residuals,
                                    ),
                                    do_compression=True,
                                )
                            except Exception as e:
                                print(f"            Warning: Failed to save checkpoint: {e}")
            else:
                # Sequential processing (for small datasets or when parallel disabled)
                for i in tqdm(range(start_ifg, n_ifg), desc="            Unwrapping IFGs", initial=start_ifg, total=n_ifg):
                    _, ifg_id, ps_unwrapped_col, rms_residual = process_single_ifg(i)
                    ph_uw_all[:, i] = ps_unwrapped_col
                    # Convert rms_residual to Python float to avoid type issues
                    try:
                        rms_residual_float = float(rms_residual)
                        if np.isnan(rms_residual_float):
                            rms_residual_float = np.nan
                    except (ValueError, TypeError):
                        rms_residual_float = np.nan
                    rms_residuals.append((ifg_id, rms_residual_float))
                    
                    # Save checkpoint after each IFG
                    try:
                        sio.savemat(
                            checkpoint_file,
                            _unwrap_ckpt_pack(
                                ph_uw_all, n_ps, n_ifg, i + 1,
                                cur_subtr_unwrap, cur_backend_irls, phase_hash,
                                rms_residuals=rms_residuals,
                            ),
                            do_compression=True,
                        )
                    except Exception as e:
                        print(f"            Warning: Failed to save checkpoint: {e}")
        
        # Write RMS residual report to step6 folder
        step6_dir = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'step6')
        os.makedirs(step6_dir, exist_ok=True)
        rms_report_path = os.path.join(step6_dir, 'irls_rms_residual_report.txt')
        
        with open(rms_report_path, 'w') as f:
            f.write("IRLS Unwrapping RMS Residual Report\n")
            f.write("=" * 60 + "\n")
            f.write(f"Total Interferograms: {len(rms_residuals)}\n")
            f.write(f"Grid Size: {nrow} x {ncol}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"{'IFG ID':<30} {'RMS Residual (rad)':<20}\n")
            f.write("-" * 60 + "\n")
            
            valid_residuals = []
            for ifg_id, rms_val in rms_residuals:
                # Convert to float and check if NaN
                try:
                    rms_val_float = float(rms_val)
                    if not np.isnan(rms_val_float):
                        valid_residuals.append(rms_val_float)
                        f.write(f"{ifg_id:<30} {rms_val_float:<20.6e}\n")
                    else:
                        f.write(f"{ifg_id:<30} {'NaN':<20}\n")
                except (ValueError, TypeError):
                    # If conversion fails, treat as NaN
                    f.write(f"{ifg_id:<30} {'NaN':<20}\n")
            
            f.write("-" * 60 + "\n")
            if valid_residuals:
                f.write(f"\nStatistics:\n")
                f.write(f"  Mean RMS Residual: {np.mean(valid_residuals):.6e} rad\n")
                f.write(f"  Median RMS Residual: {np.median(valid_residuals):.6e} rad\n")
                f.write(f"  Min RMS Residual: {np.min(valid_residuals):.6e} rad\n")
                f.write(f"  Max RMS Residual: {np.max(valid_residuals):.6e} rad\n")
                f.write(f"  Std RMS Residual: {np.std(valid_residuals):.6e} rad\n")
            else:
                f.write("\nNo valid RMS residuals calculated.\n")
        
        # Save final output and remove checkpoint if unwrapping is complete
        if not unwrapping_complete:
            # Save final unwrapped phase (before temporal smoothing) to uw_phaseuw.mat
            # This is the intermediate file that will be used by _ps_unwrap
            try:
                # Load lonlat from ps2 if available
                try:
                    lonlat = ps2['lonlat']
                except:
                    lonlat = np.column_stack([lons_plot, lats_plot])
                
                # Use the phase_hash computed earlier (or recompute if not available)
                if 'phase_hash' not in locals() or phase_hash is None:
                    import hashlib
                    try:
                        ph_sample = ph.flatten()[::max(1, ph.size // 10000)]
                        phase_hash = hashlib.md5(ph_sample.tobytes()).hexdigest()
                    except:
                        phase_hash = ''
                
                sio.savemat(final_output_file, {
                    'ph_uw': ph_uw_all,
                    'msd': np.zeros((n_ifg, 1)),
                    'lonlat': lonlat,
                    'rms_residuals': rms_residuals,
                    'unwrapping_complete': True,
                    'phase_hash': phase_hash if phase_hash else '',
                    'subtr_tropo': cur_subtr_unwrap,
                    'unwrap_backend': cur_backend_irls,
                }, do_compression=True)
                
                for _rm in (checkpoint_file, legacy_checkpoint_file):
                    if os.path.exists(_rm):
                        try:
                            os.remove(_rm)
                        except Exception as e:
                            print(f"         -> Warning: Could not remove checkpoint file: {e}")
            except Exception as e:
                print(f"         -> Warning: Failed to save final output: {e}")
        
        # Temporal IRLS smoothing on phase (conceptually smooths displacement)
        # MANDATORY for IRLS unwrapping - always applied
        # This addresses the issue where IRLS unwrapping produces robust results
        # but displacement fluctuates too much without revealing trends
        # Uses second-order differences to penalize rapid changes in slope
        temporal_irls_lambda = options.get('temporal_irls_lambda', 10.0)  # Increased default for stronger smoothing
        temporal_irls_max_iter = int(options.get('temporal_irls_max_iter', 5))  # Reduced default for speed (was 10)
        temporal_irls_tol = options.get('temporal_irls_tol', 5e-3)  # Relaxed for faster convergence (was 1e-3)
        temporal_irls_parallel = options.get('temporal_irls_parallel', True)  # Enable parallel processing by default
        
        print("         -> Applying temporal smoothing (Vectorized)...")
        
        # Vectorized identification of points to process
        valid_mask = (ph_uw_all != 0.0)
        valid_counts = np.sum(valid_mask, axis=1)
        ps_indices_to_process = np.where(valid_counts >= 3)[0]
        smoothed_count = len(ps_indices_to_process)
        
        if smoothed_count > 0:
            # Group points by unique valid_mask to process in batches
            # Usually in StaMPS, most PS points share the same mask
            masks_to_process = valid_mask[ps_indices_to_process]
            # Fast path: check if all masks identical (common case) before calling np.unique
            # np.unique(axis=0) is O(n_ps * n_ifg * log(n_ps)) — very slow for large datasets
            packed = np.packbits(masks_to_process, axis=1)
            if np.all(packed == packed[0:1]):
                unique_masks = masks_to_process[0:1]
                inverse_indices = np.zeros(len(ps_indices_to_process), dtype=np.intp)
            else:
                unique_masks, inverse_indices = np.unique(masks_to_process, axis=0, return_inverse=True)

            print(f"            -> Applied temporal smoothing to {smoothed_count} PS points ({len(unique_masks)} unique mask group(s))")
            
            for mask_idx, mask in enumerate(unique_masks):
                group_indices = ps_indices_to_process[inverse_indices == mask_idx]
                n_group = len(group_indices)
                valid_cols = np.where(mask)[0]
                T_valid = len(valid_cols)
                
                if T_valid < 3:
                    continue
                
                # Extract data for this group
                data_group = ph_uw_all[group_indices[:, None], valid_cols]
                
                # Process in large chunks to leverage dense BLAS/LAPACK performance
                # Block size of 5000 is a good trade-off between performance and memory usage
                chunk_size = 5000
                
                desc = f"               Processing Group {mask_idx+1}/{len(unique_masks)}"
                pbar = tqdm(total=n_group, desc=desc, leave=False) if n_group > chunk_size else None
                
                for start_idx in range(0, n_group, chunk_size):
                    end_idx = min(start_idx + chunk_size, n_group)
                    chunk = data_group[start_idx:end_idx]
                    actual_indices = group_indices[start_idx:end_idx]
                    
                    # Call vectorized batch smoother
                    smoothed_chunk = StaMPSStep._temporal_irls_phase_batch(
                        chunk,
                        max_iter=temporal_irls_max_iter,
                        tol=temporal_irls_tol,
                        lambda_reg=temporal_irls_lambda
                    )
                    
                    # Update back to original array
                    ph_uw_all[actual_indices[:, None], valid_cols] = smoothed_chunk
                    
                    if pbar: pbar.update(end_idx - start_idx)
                
                if pbar: pbar.close()
            
            print(f"            -> Applied temporal smoothing to {smoothed_count} PS points (lambda={temporal_irls_lambda}, max_iter={temporal_irls_max_iter})")
        
        # Use the same smoothed result for both uw_phaseuw and uw_phaseuw_corrected
        ph_uw_corrected = ph_uw_all.copy()
        corrected_count = smoothed_count
        
        # Save corrected version to uw_phaseuw_corrected.mat
        # This file will be used in step7 instead of uw_phaseuw.mat
        # Note: This is saved BEFORE APS/SCLA corrections are added back
        if corrected_count > 0:
            corrected_filename = os.path.join(
                self.config["processing_parameters"]["current_result"], 
                self.patch_dir, 
                'step6/uw_phaseuw_corrected.mat'
            )
            
            # Load lonlat from existing uw_phaseuw.mat if it exists, otherwise use ps2 lonlat
            try:
                uuw_existing = sio.loadmat(os.path.join(
                    self.config["processing_parameters"]["current_result"], 
                    self.patch_dir, 
                    'step6/uw_phaseuw.mat'
                ))
                lonlat = uuw_existing['lonlat']
            except:
                # If uw_phaseuw.mat doesn't exist yet, use ps2 lonlat
                lonlat = ps2['lonlat']
            
            sio.savemat(corrected_filename, {
                'ph_uw': ph_uw_corrected,
                'msd': np.zeros((n_ifg, 1)),
                'lonlat': lonlat,
                'temporal_irls_lambda': temporal_irls_lambda,
                'temporal_irls_applied': True
            })
            # print(f"            -> Saved corrected unwrapped phase to: {corrected_filename}")
        
        return ph_uw_all, np.zeros((n_ifg, 1))

    def _ps_unwrap(self):
        print("   -> Unwrapping...")
        self.parms.load()
        small_baseline_flag = self.parms.get('small_baseline_flag')
        unwrap_patch_phase = self.parms.get('unwrap_patch_phase')
        scla_deramp = self.parms.get('scla_deramp')
        subtr_tropo = self.parms.get('subtr_tropo')
        aps_name = self.parms.get('tropo_method')

        self._update_psver(2, self.patch_dir)

        # Load PS version
        psname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{self.psver}.mat')
        rcname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step5/rc{self.psver}.mat')
        pmname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/pm{self.psver}.mat')
        bpname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/bp{self.psver}.mat')

        sclaname = f'step7/scla_smooth{self.psver}.mat'
        apsname = f'step6/tca{self.psver}.mat'
        phuwname = f'step5/phuw{self.psver}.mat'

        # Load PS data
        ps = sio.loadmat(psname)

        # Get drop_ifg_index and unwrap_ifg_index
        # drop_ifg_index is 1-based (MATLAB convention): IFG columns to exclude from unwrap
        drop_ifg_index = self.parms.get('drop_ifg_index') or []
        n_ifg_ps = int(ps['n_ifg'][0][0])
        if len(list(drop_ifg_index)) > 0:
            drop_ix = np.asarray(drop_ifg_index, dtype=int).ravel() - 1
            unwrap_ifg_index = list(np.setdiff1d(np.arange(n_ifg_ps), drop_ix))
        else:
            unwrap_ifg_index = list(np.arange(n_ifg_ps))

        # Load baseline data
        if os.path.exists(bpname):
            bp = sio.loadmat(bpname)
        else:
            bperp = ps['bperp']
            if small_baseline_flag != 'y':
                bperp = np.delete(bperp, ps['master_ix'][0][0])
            bp['bperp_mat'] = np.tile(bperp.T, (ps['n_ps'][0][0], 1))

        # Handle baseline matrix based on small baseline flag
        if small_baseline_flag != 'y':
            bperp_mat = np.hstack([bp['bperp_mat'][:, :ps['master_ix'][0][0]],
                                 np.zeros((ps['n_ps'][0][0], 1)),
                                 bp['bperp_mat'][:, ps['master_ix'][0][0]:]])
        else:
            bperp_mat = bp['bperp_mat']

        # Handle phase based on unwrap_patch_phase flag
        if unwrap_patch_phase == 'y':
            pm = sio.loadmat(pmname)
            ph_w = np.complex128(pm['ph_patch']) / np.abs(pm['ph_patch'])
            del pm
            if small_baseline_flag != 'y':
                ph_w = np.concatenate([ph_w[:, :ps['master_ix'][0][0]],
                                np.ones((ps['n_ps'][0][0], 1)),
                                ph_w[:, ps['master_ix'][0][0]:]])
        else:
            rc = sio.loadmat(rcname)
            ph_w = rc['ph_rc']
            del rc
            if os.path.exists(pmname):
                pm = sio.loadmat(pmname)
                if 'K_ps' in pm and not np.sum(pm['K_ps']) == 0:
                    ph_w = ph_w * np.exp(1j * (np.tile(pm['K_ps'].T, (1, ps['n_ifg'][0][0])) * bperp_mat))

        # Normalize phase
        ix = ph_w != 0
        ph_w[ix] = ph_w[ix] / np.abs(ph_w[ix])

        # Initialize flags
        self.scla_subtracted_sw = False
        self.ramp_subtracted_sw = False
        self.aps_subtracted_in_unwrap = False  # Track if APS was subtracted during unwrapping

        # Handle good values
        options = {'master_day': ps['master_day'][0][0]}
        unwrap_hold_good_values = self.parms['unwrap_hold_good_values']
        if small_baseline_flag != 'y' or not os.path.exists(phuwname):
            unwrap_hold_good_values = 'n'
            print('      -> Code to hold good values skipped')

        # Handle SCLA and master AOE subtraction (ONLY in step6(y), i.e., when subtr_tropo='y')
        # These subtractions should ONLY happen in step 6(y), not in step 6(n)
        scla_file_path = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, sclaname)
        if small_baseline_flag != 'y' and os.path.exists(scla_file_path) and subtr_tropo == 'y':
            print('      -> Subtracting SCLA and Master AOE...')
            scla = sio.loadmat(scla_file_path)
            if scla['K_ps_uw'].shape[1] == ps['n_ps'][0][0]:
                self.scla_subtracted_sw = True
                with np.errstate(divide='ignore', invalid='ignore'):
                    ph_w = ph_w * np.exp(-1j * (np.tile(scla['K_ps_uw'], (ps['n_ifg'][0][0], 1)).T * bperp_mat))
                    ph_w = ph_w * np.tile(np.exp(-1j * scla['C_ps_uw']), (ps['n_ifg'][0][0], 1)).T
                if scla_deramp == 'y' and 'ph_ramp' in scla and scla['ph_ramp'].shape[0] == ps['n_ps'][0][0]:
                    self.ramp_subtracted_sw = True
                    ph_ramp = scla['ph_ramp']
                    # ph_ramp is computed from unwrapped phase which excludes master (n_ifg-1 columns)
                    # ph_w may or may not include master depending on unwrap_patch_phase flag
                    # If ph_w includes master but ph_ramp doesn't, insert zero column at master position
                    if small_baseline_flag != 'y' and ph_w.shape[1] == ps['n_ifg'][0][0] and ph_ramp.shape[1] == ps['n_ifg'][0][0] - 1:
                        # ph_w includes master, ph_ramp doesn't - insert zero column at master position
                        master_ix = ps['master_ix'][0][0]
                        ph_ramp = np.hstack([ph_ramp[:, :master_ix],
                                            np.zeros((ph_ramp.shape[0], 1)),
                                            ph_ramp[:, master_ix:]])
                    elif ph_w.shape[1] != ph_ramp.shape[1]:
                        # Shape mismatch - use only the columns that match
                        # This handles case where ph_w doesn't include master but ph_ramp does (shouldn't happen normally)
                        min_cols = min(ph_w.shape[1], ph_ramp.shape[1])
                        ph_ramp = ph_ramp[:, :min_cols]
                        ph_w = ph_w[:, :min_cols]
                    ph_w = ph_w * np.exp(-1j * ph_ramp)
            else:
                print('      -> Wrong number of PS in SCLA - subtraction skipped...')
        
        # Handle slave APS subtraction (ONLY in step6(y), i.e., when subtr_tropo='y')
        # Subtract slave APS after SCLA and master AOE have been subtracted
        if os.path.exists(f'{os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, apsname)}') and subtr_tropo == 'y':
            aps = sio.loadmat(f'{os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, apsname)}')
            aps_corr, fig_name_tca, _ = self._ps_plot_tca(aps, aps_name)
            print(f'      -> Subtracting Slave APS{fig_name_tca}...')
            ph_w = ph_w * np.exp(-1j * aps_corr)
            self.aps_subtracted_in_unwrap = True  # Mark that APS was subtracted

        # Set unwrapping options
        options.update({
            'time_win': self.parms['unwrap_time_win'],
            'unwrap_method': self.parms['unwrap_method'],
            'temporal_irls_lambda': self.parms.get('temporal_irls_lambda', 1.0),
            'temporal_irls_max_iter': int(self.parms.get('temporal_irls_max_iter', 20)),
            'temporal_irls_tol': self.parms.get('temporal_irls_tol', 1e-4),
            'grid_size': self.parms['unwrap_grid_size'],
            'prefilt_win': self.parms['unwrap_gold_n_win'],
            'goldfilt_flag': self.parms['unwrap_prefilter_flag'],
            'gold_alpha': self.parms['unwrap_gold_alpha'],
            'la_flag': self.parms['unwrap_la_error_flag'],
            'scf_flag': self.parms['unwrap_spatial_cost_func_flag'],
            'unwrap_parallel': _unwrap_parallel_bool(self.parms.get('unwrap_parallel', True)),
        })

        # Calculate max K
        max_topo_err = self.parms['max_topo_err']
        lambda_val = self.parms['lambda']
        rho = 831000  # mean range - need only be approximately correct

        if 'mean_incidence' in ps:
            inc_mean = ps['mean_incidence']
        else:
            laname = f'la{self.psver}.mat'
            if os.path.exists(laname):
                la = sio.loadmat(laname)
                inc_mean = np.mean(la['la']) + 0.052  # incidence angle approx equals look angle + 3 deg
                del la
            else:
                inc_mean = 21 * np.pi / 180  # guess the incidence angle

        max_K = max_topo_err / (lambda_val * rho * np.sin(inc_mean) / 4 / np.pi)
        bperp_range = np.amax(ps['bperp']) - np.amin(ps['bperp'])
        options['n_trial_wraps'] = bperp_range * max_K / (2 * np.pi)

        # Handle small baseline flag for unwrapping
        options['lowfilt_flag'] = 'n'
        ifgday_ix = np.column_stack([np.ones(ps['n_ifg'][0][0]) * ps['master_ix'][0][0],
                                    np.arange(ps['n_ifg'][0][0])])
        master_ix = np.sum(ps['master_day'] > ps['day'])
        unwrap_ifg_index = np.setdiff1d(unwrap_ifg_index, master_ix)
        day = ps['day'][0] - ps['master_day'][0][0]

        if unwrap_hold_good_values == 'y':
            options['ph_uw_predef'] = options['ph_uw_predef'][:, unwrap_ifg_index]

        # Calculate grid dimensions to determine if auto-select IRLS
        grid_size = options['grid_size']
        if grid_size == 0:
            # Direct mapping - use max coordinates
            n_rows = int(ps['xy'][:, 2].max()) + 1
            n_cols = int(ps['xy'][:, 1].max()) + 1
        else:
            # Grid-based mapping
            min_x, min_y = ps['xy'][:, 1].min(), ps['xy'][:, 2].min()
            n_rows = int(np.ceil((ps['xy'][:, 2].max() - min_y + 1e-3) / grid_size))
            n_cols = int(np.ceil((ps['xy'][:, 1].max() - min_x + 1e-3) / grid_size))
        
        # Handle user's unwrap_method setting - prioritize user's choice first
        um = options.get('unwrap_method', '3D')
        user_method = str(um).upper() if um is not None else '3D'
        allow_grid_auto = _unwrap_grid_auto_enabled(self.parms)

        # Priority 1: If user explicitly set a method, use it (ignore grid size)
        if user_method == 'IRLS':
            # User explicitly chose IRLS - respect their choice regardless of grid size
            options['unwrap_method'] = 'IRLS'
            print(f"      -> Using IRLS unwrapping as specified by user (grid size: {n_rows} x {n_cols})")
        elif user_method == 'IRLS_REFINED':
            # User explicitly chose Refined IRLS
            options['unwrap_method'] = 'IRLS_REFINED'
            print(f"      -> Using Refined IRLS unwrapping as specified by user (grid size: {n_rows} x {n_cols})")
        elif user_method == 'SNAPHU':
            # User explicitly chose SNAPHU - map it to appropriate method and respect their choice
            if small_baseline_flag != 'y':
                options['unwrap_method'] = '3D_FULL'
            else:
                options['unwrap_method'] = '3D'
            print(f"      -> Using SNAPHU unwrapping as specified by user (grid size: {n_rows} x {n_cols})")
        elif not allow_grid_auto:
            # unwrap_snaphu=false: keep parms unwrap_method (IRLS vs IRLS_REFINED vs 3D/3D_QUICK, etc.)
            options['unwrap_method'] = self.parms.get('unwrap_method', um)
            print(
                f"      -> unwrap_snaphu=false: using unwrap_method={options['unwrap_method']} "
                f"(grid {n_rows} x {n_cols}; no grid-based IRLS/SNAPHU auto-select)"
            )
        else:
            # Priority 2: unwrap_snaphu=true — auto-select based on grid size when method is generic
            auto_select_irls = (n_rows >= 1000) and (n_cols >= 1000)

            if auto_select_irls:
                print(f"      -> Auto-selecting IRLS unwrapping (grid size: {n_rows} x {n_cols} >= 1000)")
                options['unwrap_method'] = 'IRLS'
            else:
                print(f"      -> Auto-selecting SNAPHU unwrapping (grid size: {n_rows} x {n_cols} < 1000)")
                if small_baseline_flag != 'y':
                    options['unwrap_method'] = '3D_FULL'
                else:
                    options['unwrap_method'] = '3D'

        ph_w_in = ph_w[:, unwrap_ifg_index]

        # Perform unwrapping (IRLS/SNAPHU selection is handled in _uw_3d)
        ph_uw_some, msd_some = self._uw_3d(ph_w_in, ps['xy'], day,
                                            ifgday_ix[unwrap_ifg_index, :],
                                            ps['bperp'][:, unwrap_ifg_index][0], options)

        # Initialize output arrays
        ph_uw = np.zeros((ps['n_ps'][0][0], ps['n_ifg'][0][0]), dtype=np.float32)
        msd = np.zeros((ps['n_ifg'][0][0], 1), dtype=np.float32)
        ph_uw[:, unwrap_ifg_index] = ph_uw_some
        if 'msd_some' in locals():
            msd[unwrap_ifg_index] = msd_some

        # Add back SCLA and master AOE if subtracted
        if self.scla_subtracted_sw and small_baseline_flag != 'y':
            print('      -> Adding back SCLA and master AOE...')
            scla = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'{sclaname}'))
            with np.errstate(divide='ignore', invalid='ignore'):
                ph_uw = ph_uw + (np.tile(scla['K_ps_uw'], (ps['n_ifg'][0][0], 1)).T * bperp_mat)
                ph_uw = ph_uw + np.tile(scla['C_ps_uw'], (ps['n_ifg'][0][0], 1)).T
            if self.ramp_subtracted_sw:
                ph_ramp = scla['ph_ramp']
                # ph_ramp is computed from unwrapped phase which excludes master (n_ifg-1 columns)
                # ph_uw has n_ifg columns (includes master), so insert zero column at master position
                if ph_ramp.shape[1] == ps['n_ifg'][0][0] - 1:
                    # Insert zero column at master position
                    master_ix = ps['master_ix'][0][0]
                    ph_ramp = np.hstack([ph_ramp[:, :master_ix],
                                        np.zeros((ph_ramp.shape[0], 1)),
                                        ph_ramp[:, master_ix:]])
                elif ph_ramp.shape[1] != ph_uw.shape[1]:
                    # Shape mismatch - use only the columns that match
                    min_cols = min(ph_uw.shape[1], ph_ramp.shape[1])
                    ph_ramp = ph_ramp[:, :min_cols]
                    ph_uw = ph_uw[:, :min_cols]
                ph_uw = ph_uw + ph_ramp

        # Add back APS if subtracted
        # Note: Step 6 subtracts APS before unwrapping (if subtr_tropo='y'), then adds it back after unwrapping
        # This ensures the saved unwrapped phase doesn't have APS correction
        # Step 7 will then subtract APS from the unwrapped phase
        # This prevents double subtraction: step 6 always adds it back, so step 7 subtracts once
        if os.path.exists(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'{apsname}')) and subtr_tropo == 'y':
            print('      -> Adding back slave APS...')
            aps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'{apsname}'))
            aps_corr = self._ps_plot_tca(aps, aps_name)[0]
            ph_uw = ph_uw + aps_corr

        # Handle patch phase
        if unwrap_patch_phase == 'y':
            pm = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'{pmname}'))
            ph_w = pm['ph_patch'] / np.abs(pm['ph_patch'])
            del pm
            if small_baseline_flag != 'y':
                ph_w = np.hstack([ph_w[:, :ps['master_ix'][0][0]],
                                np.zeros((ps['n_ps'][0][0], 1)),
                                ph_w[:, ps['master_ix'][0][0]:]])
            rc = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'{rcname}'))
            ph_uw = ph_uw + np.angle(rc['ph_rc'] * np.conj(ph_w))

        # Set non-unwrapped interferograms to zero
        ph_uw[:, np.setdiff1d(np.arange(ps['n_ifg'][0][0]), unwrap_ifg_index)] = 0
        ph_uw = np.delete(ph_uw, ps['master_ix'][0][0], axis=1)

        # Save results
        uuw = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/uw_phaseuw.mat'))
        # Save flag indicating if APS was subtracted during unwrapping (even though it was added back)
        aps_handled_flag = self.aps_subtracted_in_unwrap if hasattr(self, 'aps_subtracted_in_unwrap') else False
        sio.savemat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, phuwname.replace('step5', 'step6')), 
                   {'ph_uw': ph_uw, 'msd': msd, 'lonlat': uuw['lonlat'], 'aps_subtracted_in_unwrap': aps_handled_flag})

    def _aps_parms(self):
        """Set APS parameters to default values if not already set"""
        self.aps_parmfile = os.path.join(self.config["processing_parameters"]["current_result"], "parms_aps.json")
        
        # Load existing parameters if file exists
        if os.path.exists(self.aps_parmfile):
            with open(self.aps_parmfile, 'r') as f:
                self.aps_parms = json.load(f)
        else:
            self.aps_parms = {}
            
        # Set default parameters if not already set
        defaults = {
            # Basic flags
            'stamps_processed': 'y',  # Assuming we're in StaMPS environment
            'small_baseline_flag': 'n',
            
            # Sounding data parameters
            'sounding_data': 'n',
            'sounding_dir': os.path.join(os.getcwd(), 'sounding_data'),
            'sounding_time_stamp': ['00', '12'],
            'sounding_start_date': None,
            'sounding_end_date': None,
            'sounding_h0': 0,
            'sounding_error_promp': 'n',
            'sounding_h_alpha_thres': 4,
            'sounding_months': 1,
            'sounding_ifg_dates': 'n',
            'sounding_sensitivity': 'n',
            
            # Region specific parameters
            'region_res': 0.008333,
            'region_lon_range': None,
            'region_lat_range': None,
            'demfile': os.path.join(os.getcwd(), 'dummy.dem'),
            'dem_null': -32768,
            
            # Spectrometer parameters
            'spectrometer_scaleheight': 8340,
            'spectrometer_PIconversion': 6.2,
            
            # MERIS parameters
            'meris_perc_coverage': 80,
            'meris_datapath': None,
            
            # MODIS parameters
            'modis_datapath': None,
            'modis_calibration': 0.95,
            'modis_recalibrated': 'n',
            
            # ERA parameters
            'era_datapath': None,
            'era_data_type': 'ECMWF',
            # ERA5 via Copernicus CDS (see stamps.aps_ecmwf in in.json; merged into this file)
            'UTC_sat': '06:00:00',
            'region_buffer_deg': 2.0,
            'cds_auto_download': False,
            'cds_dataset': 'reanalysis-era5-pressure-levels',
            'cds_pressure_levels': None,
            
            # GACOS parameters
            'gacos_datapath': None,
            
            # MERRA parameters
            'merra_datapath': None,
            
            # NARR parameters
            'narr_datapath': None,
            
            # WRF parameters
            'wrf_datapath': None,
            
            # Powerlaw correction parameters
            'powerlaw_DEM_corr': 'n',
            'powerlaw_h0': 10,
            'powerlaw_n_patches': 50,
            'powerlaw_alpha': 1.6,
            'powerlaw_xy_res': [30, 30],
            'powerlaw_patch_overlap': 50,
            'powerlaw_all_bands': 'y',
            'powerlaw_spatial_bands': [[2000, 4000],
                                     [4000, 8000],
                                     [8000, 16000],
                                     [16000, 32000],
                                     [32000, 64000],
                                     [64000, 128000]],
            'powerlaw_ridge_constraint': 'n',
            'powerlaw_kept': 0,
            'powerlaw_plane_mode': 'y',
            
            # IFG specific parameters
            'crop_flag': 'n',
            'non_defo_flag': 'n',
            'save_folder_name': 'aps_estimation',
            'drop_ifg_index': [],
            
            # File paths
            'phuw_matfile': os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/phuw{self.psver+1}.mat'),
            'hgt_matfile': os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/hgt{self.psver+1}.mat'),
            'll_matfile': os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{self.psver+1}.mat'),
            'bperp_matfile': os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{self.psver+1}.mat'),
        }
        
        # Update parameters with defaults if not already set
        for key, value in defaults.items():
            if key not in self.aps_parms:
                self.aps_parms[key] = value
                
        # Save parameters
        with open(self.aps_parmfile, 'w') as f:
            json.dump(self.aps_parms, f, indent=4)
    
    def _aps_linear(self):
        """
        Compute the tropospheric delay map from a linear relation between phase and topography.
        The computed tropospheric delay is in the same units as the input interferogram phases.
        """
        self._aps_parms()
        
        # Get parameters
        small_baseline_flag = self.aps_parms.get('small_baseline_flag')
        non_defo_flag = self.aps_parms.get('non_defo_flag', 'n')
        powerlaw_DEM_corr = self.aps_parms.get('powerlaw_DEM_corr', 'n')
        
        # Load required data
        psver = 2
        save_path = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir)
        
        # Load phase data
        phuw_file = os.path.join(save_path, f'step6/phuw{psver}.mat' if small_baseline_flag != 'y' else f'step6/phuw_sb{psver}.mat')
        phuw = sio.loadmat(phuw_file)['ph_uw']
        
        # Initialize variables that depend on phuw
        n_points = phuw.shape[0]
        n_dates = phuw.shape[1]

        # Load lonlat data
        ll_file = os.path.join(save_path, f'step4/ps{psver}.mat')
        ps_data = sio.loadmat(ll_file)
        master_ix = ps_data['master_ix'][0][0]
        lonlat = ps_data['lonlat'] if 'lonlat' in ps_data else None

        # Load weights (NEW)
        if 'coh_ps' in ps_data:
            weights = ps_data['coh_ps'].flatten()
        else:
            weights = np.ones(n_points)
        
        # Load height data
        hgt_file = os.path.join(save_path, f'step4/hgt{psver}.mat')
        hgt = sio.loadmat(hgt_file)['hgt']
            
        # Handle non-deforming area if specified
        if non_defo_flag == 'y':
            non_defo_file = os.path.join(save_path, 'step6/non_defo.mat')
            if os.path.exists(non_defo_file):
                non_defo = sio.loadmat(non_defo_file)
                poly = non_defo['poly']
                # Find points within non-deforming polygon
                from matplotlib.path import Path
                polygon = Path(poly)
                ix_points = polygon.contains_points(lonlat)
                ix_points = np.where(ix_points)[0]
            else:
                print("Warning: non_defo.mat not found, using all points")
                ix_points = np.arange(n_points)
        else:
            ix_points = np.arange(n_points)
            
        # Correct for DEM error if specified
        if powerlaw_DEM_corr == 'y' and n_dates > 5:
            # Load perpendicular baseline information
            bperp_file = os.path.join(save_path, f'step4/bp{psver}.mat')
            bperp = sio.loadmat(bperp_file)['bperp']
            if bperp.shape[1] > 1:
                bperp = bperp.T
            if bperp.shape[1] > 1:
                raise ValueError('bperp is not a vector')
                
            # Estimate and remove DEM correlated errors
            DEM_corr_e = np.linalg.lstsq(bperp, phuw.T, rcond=None)[0]
            phuw = phuw - np.tile(bperp.T, (n_points, 1)) * np.tile(DEM_corr_e, (1, n_dates))
        else:
            if powerlaw_DEM_corr == 'y' and n_dates <= 5:
                print('Not enough interferograms to make a reliable estimate for the DEM error')
            DEM_corr_e = np.zeros((n_points, 1))
            
        # Compute linear relation between phase and topography
        ph_tropo_linear = np.zeros((n_points, n_dates))

        xy = self._llh2local(lonlat.T, np.mean(lonlat, axis=0)).T
        xy = np.column_stack((np.arange(xy.shape[0])+1, xy))

        ps = {}
        ps['xy'] = xy
        ps['n_ps'] = n_points
        ps['n_ifg'] = n_dates
        
        for k in range(n_dates):
            # Remove NaN phases from consideration
            valid_points = ix_points[~np.isnan(phuw[ix_points, k])]
            
            # Set up design matrix
            A = np.column_stack((hgt.T[valid_points], np.ones_like(hgt.T[valid_points])))
            
            # Weighted Least Squares
            w = weights[valid_points]
            w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
            w_sqrt = np.sqrt(w)

            A_w = A * w_sqrt[:, None]
            b_w = phuw[valid_points, k] * w_sqrt

            # Remove rows with non-finite values before solving
            finite_rows = np.isfinite(A_w).all(axis=1) & np.isfinite(b_w)
            A_w = A_w[finite_rows]
            b_w = b_w[finite_rows]

            # Compute linear relation
            try:
                coeff = np.linalg.lstsq(A_w, b_w, rcond=None)[0]
            except np.linalg.LinAlgError:
                coeff = np.zeros(A_w.shape[1])
            
            # Compute delay for all points
            ph_tropo_linear[:, k] = np.column_stack([hgt.T, np.ones_like(hgt).T]) @ coeff
            
            # Set NaN phases back to NaN
            ph_tropo_linear[np.isnan(phuw[:, k]), k] = np.nan
        
        ph_tropo_linear = np.hstack((ph_tropo_linear[:, :master_ix], np.zeros((n_points, 1)), ph_tropo_linear[:, master_ix:]))
            
        # Save the results
        save_name = os.path.join(save_path, f'step6/tca{psver}.mat' if small_baseline_flag != 'y' else f'step6/tca_sb{psver}.mat')
        sio.savemat(save_name, {'ph_tropo_linear': ph_tropo_linear})

    def _ensure_tca_for_tropo_method(self, apsname):
        """Ensure ``tca*.mat`` exists: linear APS, or ERA5+linear when ``tropo_method`` requests ERA5 (PS mode only)."""
        self.parms.load()
        small_baseline_flag = self.parms.get('small_baseline_flag', 'n')
        if small_baseline_flag == 'y':
            if not os.path.exists(apsname):
                print(f"         -> TCA ({apsname}) not found, computing linear APS...")
                self._aps_linear()
            return

        tropo_method = self.parms.get('tropo_method', 'a_l')
        need_era5 = _tropo_method_uses_era5(tropo_method)
        has_file = os.path.exists(apsname)
        era5_ok = False
        if has_file and need_era5:
            try:
                _a = sio.loadmat(apsname)
                era5_ok = 'ph_tropo_era5' in _a
            except Exception:
                era5_ok = False

        if has_file and need_era5 and era5_ok:
            return
        if has_file and not need_era5:
            return

        if need_era5:
            print(f"         -> ERA5 TCA ({apsname}) missing or incomplete; computing (linear + ERA5)...")
            self._aps_linear()
            try:
                from modules.meteo.aps_era5.pipeline import compute_era5_tca_from_step
                compute_era5_tca_from_step(self)
                if os.path.exists(apsname):
                    print(f"         -> ERA5 TCA written to {apsname}")
            except Exception as _e:
                print(f"         -> ERA5 APS failed ({_e}); using linear APS only.")
                self._aps_linear()
        else:
            if not has_file:
                print(f"         -> APS linear correction file ({apsname}) not found, computing it now...")
                self._aps_linear()
                if os.path.exists(apsname):
                    print(f"         -> APS linear correction file created successfully")
                else:
                    print(f"         -> Warning: APS linear correction file was not created at {apsname}")
            
    def _ps_deramp(self, ps, ph_all, degree=1):
        """
        Deramps the inputted data and returns deramped data and ramp. Needs ps struct information.
        
        Parameters
        ----------
        ps : dict
            Dictionary containing PS information including xy coordinates
        ph_all : ndarray
            Phase data to deramp
        degree : float, optional
            Degree of polynomial to use for deramping (default=1)
            
        Returns
        -------
        ph_all : ndarray
            Deramped phase data
        ph_ramp : ndarray 
            Estimated ramp that was removed
        """
        print("   -> Deramping computed on the fly...")
        
        # Handle case where ph_all dimensions don't match ps.n_ifg
        if ps['n_ifg'][0][0] != ph_all.shape[1]:
            ps['n_ifg'][0][0] = ph_all.shape[1]
            
        # Set up design matrix based on degree
        if degree == 1:
            # z = ax + by + c
            A = np.column_stack((ps['xy'][:,1:3]/1000, np.ones((ps['n_ps'][0][0], 1))))
            print("      **** z = ax + by + c")
            
        elif degree == 1.5:
            # z = ax + by + cxy + d
            A = np.column_stack((ps['xy'][:,1:3]/1000, 
                               (ps['xy'][:,1]/1000 * ps['xy'][:,2]/1000).reshape(-1,1),
                               np.ones((ps['n_ps'][0][0], 1))))
            print("      **** z = ax + by + cxy + d")
            
        elif degree == 2:
            # z = ax^2 + by^2 + cxy + d
            A = np.column_stack(((ps['xy'][:,1:3]/1000)**2,
                               (ps['xy'][:,1]/1000 * ps['xy'][:,2]/1000).reshape(-1,1),
                               np.ones((ps['n_ps'][0][0], 1))))
            print("      **** z = ax^2 + by^2 + cxy + d")
            
        elif degree == 3:
            # z = ax^3 + by^3 + cx^2y + dy^2x + ex^2 + fy^2 + gxy + h
            A = np.column_stack(((ps['xy'][:,1:3]/1000)**3,
                               (ps['xy'][:,1]/1000)**2 * ps['xy'][:,2]/1000,
                               (ps['xy'][:,2]/1000)**2 * ps['xy'][:,1]/1000,
                               (ps['xy'][:,1:3]/1000)**2,
                               (ps['xy'][:,1]/1000 * ps['xy'][:,2]/1000).reshape(-1,1),
                               np.ones((ps['n_ps'][0][0], 1))))
            print("      **** z = ax^3 + by^3 + cx^2y + dy^2x + ex^2 + fy^2 + gxy + h")

        # Check for weights
        if 'coh_ps' in ps:
            weights = ps['coh_ps'].flatten()
        else:
            weights = np.ones(ph_all.shape[0])

        ph_ramp = np.full_like(ph_all, np.nan)  # equivalent of NaN(size(ph_all))

        for k in range(ps['n_ifg'][0][0]):
            ix = np.isnan(ph_all[:, k])
            if ps['n_ps'][0][0] - np.sum(ix) > 5:
                # Select only rows where ph_all is not NaN
                valid_ix = ~ix
                
                # Weighted Least Squares
                w = weights[valid_ix]
                w_sqrt = np.sqrt(w)
                
                A_w = A[valid_ix, :] * w_sqrt[:, None]
                b_w = ph_all[valid_ix, k] * w_sqrt
                
                coeff = np.linalg.lstsq(A_w, b_w, rcond=None)[0]
                ph_ramp[:, k] = A @ coeff
                ph_all[:, k] = ph_all[:, k] - ph_ramp[:, k]
            else:
                print(f"Ifg {k} is not deramped")
                
        return ph_all, ph_ramp
    
    def _ps_calc_scla(self, use_small_baselines = False, coest_mean_vel=False):
        small_baseline_flag = self.parms['small_baseline_flag']
        scla_method = self.parms['scla_method']
        subtr_tropo = self.parms['subtr_tropo']
        tropo_method = self.parms['tropo_method']
        drop_ifg_index = self.parms['drop_ifg_index']
        
        if use_small_baselines:
            if small_baseline_flag != 'y':
                return
        if not use_small_baselines:
            scla_drop_index = self.parms['scla_drop_index']
        else:
            scla_drop_index = self.parms['sb_scla_drop_index']
            
        self.psver = 2
        psname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{self.psver}.mat')
        bpname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/bp{self.psver}.mat')
        meanvname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/mv{self.psver}.mat')
        ifgstdname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step5/ifgstd{self.psver}.mat')
        
        if not use_small_baselines:
            phuwname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/phuw{self.psver}.mat')
            sclaname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla{self.psver}.mat')
            apsname_old = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/aps{self.psver}.mat')
            apsname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/tca{self.psver}.mat')
        else:
            phuwname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/phuw_sb{self.psver}.mat')
            sclaname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla_sb{self.psver}.mat')
            apsname_old = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/aps_sb{self.psver}.mat')
            apsname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/tca_sb{self.psver}.mat')
        
        # Check if tca2.mat exists, if not, trigger _aps_linear() to compute it
        # This is useful for step7(n), step6(y), and step7(y)
        if not os.path.exists(apsname):
            print(f"         -> APS linear correction file ({apsname}) not found, computing it now...")
            self._aps_linear()
            # Verify file was created
            if os.path.exists(apsname):
                print(f"         -> APS linear correction file created successfully")
            else:
                print(f"         -> Warning: APS linear correction file was not created at {apsname}")
        
        if not use_small_baselines:
            if os.path.exists(meanvname):
                os.unlink(meanvname)

        ps = sio.loadmat(psname)
        if os.path.exists(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/bp{self.psver}.mat')):
            bp = sio.loadmat(bpname)
        else:
            bperp = ps['bperp']
            if small_baseline_flag != 'y':
                bperp = bperp[:ps['master_ix'], ps['master_ix']+1:]
            bp["bperp_mat"] = np.tile(bperp, (ps['n_ps'][0][0], 1))

        # Check if corrected version exists (with lambda=1.0 temporal smoothing)
        corrected_phuwname = os.path.join(
            self.config["processing_parameters"]["current_result"], 
            self.patch_dir, 
            'step6/uw_phaseuw_corrected.mat'
        )
        
        use_corrected = os.path.exists(corrected_phuwname)
        if use_corrected:
            print('         -> Using corrected unwrapped phase (lambda=1.0 temporal smoothing)...')
            uw = sio.loadmat(corrected_phuwname)
        else:
            uw = sio.loadmat(phuwname)
        
        # Handle APS subtraction
        # Note: Step 6 subtracts APS before unwrapping (if subtr_tropo='y'), then adds it back after unwrapping
        # So the saved unwrapped phase file doesn't have APS correction, and step 7 should subtract it
        # This ensures APS is subtracted exactly once (in step 7), avoiding double subtraction
        # However, the corrected version (uw_phaseuw_corrected.mat) should NOT have APS corrections
        # So we skip APS subtraction for the corrected version
        if subtr_tropo == 'y' and not use_corrected:
            if os.path.exists(apsname):
                if os.path.exists(apsname_old):
                    print(
                        f"         -> Note: legacy APS file ({apsname_old}) also present; "
                        f"using TCA ({apsname}) only — not applying both (avoids double subtraction)."
                    )

                aps = sio.loadmat(apsname)
                aps_corr, fig_name_tca, tropo_method = self._ps_plot_tca(aps, tropo_method)

                # Align master column between uw["ph_uw"] and aps_corr
                # IRLS removes master column before saving, SNAPHU keeps it
                # aps_corr typically has n_ifg columns (includes master)
                n_ifg_total = ps['n_ifg'][0][0]
                master_ix = ps['master_ix'][0][0]

                # Check if uw["ph_uw"] has master column
                uw_has_master = uw["ph_uw"].shape[1] == n_ifg_total
                aps_has_master = aps_corr.shape[1] == n_ifg_total

                if uw_has_master and not aps_has_master:
                    # uw has master but aps doesn't - add zero column to aps at master position
                    aps_corr = np.hstack([aps_corr[:, :master_ix],
                                         np.zeros((aps_corr.shape[0], 1)),
                                         aps_corr[:, master_ix:]])
                elif not uw_has_master and aps_has_master:
                    # uw doesn't have master but aps does - remove master column from aps
                    aps_corr = np.delete(aps_corr, master_ix, axis=1)
                elif uw["ph_uw"].shape[1] != aps_corr.shape[1]:
                    # Shape mismatch that we can't resolve
                    raise ValueError(f"Cannot align APS correction: uw['ph_uw'] has {uw['ph_uw'].shape[1]} columns, aps_corr has {aps_corr.shape[1]} columns")

                uw["ph_uw"] = uw["ph_uw"] - aps_corr
            elif os.path.exists(apsname_old):
                # Legacy aps*.mat only (no tca)
                print(f"         -> TCA not found; using legacy APS file ({apsname_old}) for subtraction.")
                aps = sio.loadmat(apsname_old)
                uw["ph_uw"] = uw["ph_uw"] - aps["ph_aps_slave"]
            else:
                print('         -> Warning: APS file not found (no tca or legacy aps), skipping APS subtraction')
        else:
            ph_ramp = np.array([])

        # Apply deramping (must-have for both normal and corrected versions)
        if self.parms['scla_deramp'] == 'y':
            ph_all, ph_ramp = self._ps_deramp(ps, uw["ph_uw"])
            uw["ph_uw"] = ph_all
        else:
            ph_ramp = np.array([])

        unwrap_ifg_index = np.setdiff1d(np.arange(ps['n_ifg'][0][0]), drop_ifg_index)
        unwrap_ifg_index = np.setdiff1d(unwrap_ifg_index, scla_drop_index)

        # Legacy aps*.mat was handled above with tca (prefer one source only). Reference mean on PS.
        if not use_corrected:
            ref_ps = self._ps_setref()
            uw["ph_uw"] = uw["ph_uw"] - np.tile(np.nanmean(uw["ph_uw"][ref_ps,:], axis=0), (ps["n_ps"][0][0], 1))

        if not use_small_baselines:
            master_ix = ps["master_ix"][0][0]
            bperp_mat = bp["bperp_mat"]
            
            # unwrap_ifg_index maps to IFG indices (0 to n_ifg-1), which correspond to slave images
            # In non-small-baseline mode, IFG i maps to:
            #   - image i if i < master_ix (slaves before master)
            #   - image i+1 if i >= master_ix (slaves after master, because master is at master_ix)
            # So we need to map IFG indices to image indices
            image_indices = np.zeros(len(unwrap_ifg_index), dtype=int)
            for j, ifg_idx in enumerate(unwrap_ifg_index):
                if ifg_idx < master_ix:
                    image_indices[j] = ifg_idx
                else:
                    image_indices[j] = ifg_idx + 1  # Skip master at master_ix
            
            master_day = ps["day"][0][master_ix]
            day = ps["day"][0][image_indices] - master_day
            ph = uw["ph_uw"][:, unwrap_ifg_index]
            bperp = bperp_mat[:, unwrap_ifg_index]
        else:
            unwrap_ifg_index = np.setdiff1d(np.arange(ps['n_ifg'][0][0]), drop_ifg_index)
            unwrap_ifg_index = np.setdiff1d(unwrap_ifg_index, scla_drop_index)
            bperp_mat = bp["bperp_mat"]
            bperp = bperp_mat[:,unwrap_ifg_index]
            day = ps["ifgday"][unwrap_ifg_index,1] - ps["ifgday"][unwrap_ifg_index,0]
            ph = uw["ph_uw"][:,unwrap_ifg_index].astype('float64')
        del bp

        bprint = np.mean(bperp, axis=0)
        print(f"      -> {ph.shape[1]} ifgs used in estimation:")

        for i in range(ph.shape[1]):
            if use_small_baselines:
                print(f"         {ps['ifgday'][unwrap_ifg_index[i],0]} to {ps['ifgday'][unwrap_ifg_index[i],1]} {day[i]:5d} days {round(bprint[i]):5d} m")
            else:
                # Use image_indices to access ps['day'] correctly
                ifg_date_ordinal = float(ps["day"][0][image_indices[i]])
                master_date_ordinal = float(ps["day"][0][master_ix])
                
                # Ensure ordinal is valid (>= 1) and not NaN before converting
                if not np.isnan(ifg_date_ordinal) and ifg_date_ordinal >= 1:
                    ifg_date = datetime.fromordinal(int(ifg_date_ordinal)).strftime('%Y/%m/%d')
                else:
                    ifg_date = f"Invalid({ifg_date_ordinal})"
                
                if not np.isnan(master_date_ordinal) and master_date_ordinal >= 1:
                    master_date = datetime.fromordinal(int(master_date_ordinal)).strftime('%Y/%m/%d')
                else:
                    master_date = f"Invalid({master_date_ordinal})"
                
                print(f"         {ifg_date} (from master {master_date}) {day[i]:5d} days {round(bprint[i]):5d} m")

        K_ps_uw = np.zeros((ps["n_ps"][0][0], 1))

        if not coest_mean_vel or len(unwrap_ifg_index) < 4:
            G = np.column_stack((np.ones(ph.shape[1]), bprint))
        else:
            G = np.column_stack((np.ones(ph.shape[1]), bprint, day))

        if os.path.exists(ifgstdname):
            ifgstd = sio.loadmat(ifgstdname)["ifg_std"].ravel()
            ifg_vcm = np.diag(1 / (ifgstd * np.pi/180) ** 2).astype('float64')
        else:
            ifg_vcm = np.eye(ps["n_ifg"][0][0])
        
        # Save original unwrap_ifg_index before modifying it for C_ps_uw
        unwrap_ifg_index_original = unwrap_ifg_index.copy()
        W = ifg_vcm[np.ix_(unwrap_ifg_index_original, unwrap_ifg_index_original)]

        # Normal matrix
        GTWG = G.T @ W @ G        # (3, 3)

        # Right-hand side for all PS
        GTWd = G.T @ W @ ph.T     # (3, 100578)

        # Solve
        m = np.linalg.solve(GTWG, GTWd).T  # (100578, 3)
        K_ps_uw = m[:, 1]

        if scla_method == 'L1':
            from scipy.optimize import fmin
            for i in tqdm(range(ps["n_ps"][0][0]), desc="      -> L1-norm SCLA estimation"):
                d = ph[i,:].reshape(-1,1)
                m2 = m[:,i].reshape(-1,1)
                m2 = fmin(lambda x: np.sum(np.abs(d - G @ x.reshape(-1,1))), m2, disp=False)
                K_ps_uw[i] = m2[1]

        ph_scla = np.tile(K_ps_uw.reshape(-1,1), (1,bperp_mat.shape[1])) * bperp_mat

        if not use_small_baselines:
            # Exclude master IFG from unwrap_ifg_index for C_ps_uw calculation
            # Note: ph was computed using ph_uw directly (all 7 IFGs including master)
            # but for C_ps_uw we need to exclude the master IFG
            
            # Recompute W for C_ps_uw calculation (without master)
            W_c = ifg_vcm[np.ix_(unwrap_ifg_index, unwrap_ifg_index)]
            
            if not coest_mean_vel:
                C_ps_uw = np.mean(uw["ph_uw"][:,unwrap_ifg_index] - ph_scla[:,unwrap_ifg_index], axis=1)
            else:
                G_c = np.column_stack((np.ones(len(unwrap_ifg_index)), 
                                ps["day"][0][unwrap_ifg_index] - ps["day"][0][ps["master_ix"][0][0]]))
                
                # Weighted Least Squares for C_ps_uw
                d_w = G_c.T @ W_c @ (uw["ph_uw"][:,unwrap_ifg_index] - ph_scla[:,unwrap_ifg_index]).T
                G_w = G_c.T @ W_c @ G_c
                m = np.linalg.solve(G_w, d_w)
                C_ps_uw = m[1,:]
        else:
            C_ps_uw = np.zeros(ps["n_ps"][0][0])

        oldscla = glob.glob(f"{self.config['processing_parameters']['current_result']}/{self.patch_dir}/step5/{sclaname}.mat")
        if oldscla:
            oldscla = oldscla[0]
            olddatenum = os.path.getmtime(oldscla)
            olddate = datetime.fromtimestamp(olddatenum).strftime('%Y%m%d_%H%M%S')
            os.rename(sclaname.replace('step5', 'step7'), f'tmp_{os.path.basename(sclaname)[3:]}_{olddate}.mat')

        sio.savemat(sclaname.replace('step5', 'step7'), {'ph_scla': ph_scla, 'K_ps_uw': K_ps_uw, 
                            'C_ps_uw': C_ps_uw, 'ph_ramp': ph_ramp, 
                            'ifg_vcm': ifg_vcm})

    def _ps_smooth_scla(self, use_small_baselines=False):
        print("   -> Smoothing SCLA...")
        psver = 2
        psname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{psver}.mat')
        bpname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/bp{psver}.mat')
        
        if not use_small_baselines:
            sclaname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla{psver}.mat')
            sclasmoothname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla_smooth{psver}.mat')
        else:
            sclaname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla_sb{psver}.mat')
            sclasmoothname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla_smooth_sb{psver}.mat')

        ps = sio.loadmat(psname)
        scla = sio.loadmat(sclaname)
        K_ps_uw = scla['K_ps_uw'][0]
        C_ps_uw = scla['C_ps_uw'][0]
        ph_ramp = scla['ph_ramp']
        
        n_ps = ps['n_ps'][0][0]

        print(f"      -> Number of points per ifg: {n_ps}")

        try:
            base_dir = self.config["processing_parameters"]["current_result"]
            if not 'process' in base_dir:
                base_dir += '/process'
            nodename = os.path.join(base_dir, self.patch_dir, 'step7', 'scla.1.node')
            with open(nodename, 'w') as fid:
                fid.write(f"{n_ps} 2 0 0\n")
                xy = ps['xy']
                xy[:, 0] = np.arange(n_ps)
                for row in xy:
                    fid.write(f"{int(row[0])} {row[1]:.7f} {row[2]:.7f}\n")

            # Call triangle to generate edges
            _tri_scla_log = os.path.join(base_dir, self.patch_dir, 'step7', 'triangle_scla.log')
            ret = _triangle_run_exe(self.triangle_path, nodename, _tri_scla_log)
            if ret != 0:
                raise RuntimeError("triangle command failed (SCLA)")

            # Read edges back
            with open(os.path.join(base_dir, self.patch_dir, 'step7', 'scla.2.edge'), 'r') as fid:
                header = [int(x) for x in fid.readline().split()]
                N = header[0]
                edgs = []
                for _ in range(N):
                    # Each edge line: edge-idx, from, to, boundary
                    parts = fid.readline().split()
                    if len(parts) >= 4:
                        edgs.append([int(parts[1]), int(parts[2])])  # zero-based indexing
            edgs = np.array(edgs)
            n_edge = edgs.shape[0]
            if n_edge != N:
                raise RuntimeError('missing lines in scla.2.edge')
        except:
            xy = ps['xy'].astype('float64')
            tri = Delaunay(xy[:,1:3]).simplices
            edgs = np.unique(np.sort(np.vstack((tri[:,[0,1]], 
                                                tri[:,[1,2]], 
                                                tri[:,[2,0]])), axis=1), axis=0)
            n_edge = edgs.shape[0]

        print(f"      -> Number of arcs per ifg: {n_edge}")

        Kneigh_min = np.full(n_ps, np.inf, dtype='float32')
        Kneigh_max = np.full(n_ps, -np.inf, dtype='float32')
        Cneigh_min = np.full(n_ps, np.inf, dtype='float32')
        Cneigh_max = np.full(n_ps, -np.inf, dtype='float32')

        for i in tqdm(range(n_edge), desc="      -> Processing arcs"):
            ix = edgs[i,:2]
            ix1, ix2 = ix[0], ix[1]
            Kneigh_min[ix1] = min(Kneigh_min[ix1], K_ps_uw[ix2])
            Kneigh_min[ix2] = min(Kneigh_min[ix2], K_ps_uw[ix1])
            Kneigh_max[ix1] = max(Kneigh_max[ix1], K_ps_uw[ix2]) 
            Kneigh_max[ix2] = max(Kneigh_max[ix2], K_ps_uw[ix1])
            Cneigh_min[ix1] = min(Cneigh_min[ix1], C_ps_uw[ix2])
            Cneigh_min[ix2] = min(Cneigh_min[ix2], C_ps_uw[ix1])
            Cneigh_max[ix1] = max(Cneigh_max[ix1], C_ps_uw[ix2])
            Cneigh_max[ix2] = max(Cneigh_max[ix2], C_ps_uw[ix1])

        # Reduce outliers
        ix1 = K_ps_uw > Kneigh_max
        ix2 = K_ps_uw < Kneigh_min
        K_ps_uw[ix1] = Kneigh_max[ix1.flatten()]
        K_ps_uw[ix2] = Kneigh_min[ix2.flatten()]

        ix1 = C_ps_uw > Cneigh_max
        ix2 = C_ps_uw < Cneigh_min
        C_ps_uw[ix1] = Cneigh_max[ix1]
        C_ps_uw[ix2] = Cneigh_min[ix2]

        bp = sio.loadmat(bpname)
        bperp_mat = bp['bperp_mat']

        with np.errstate(invalid='ignore'):
            ph_scla = np.multiply(bperp_mat.T, K_ps_uw).T
        ph_scla = np.nan_to_num(ph_scla, nan=0.0)

        sio.savemat(sclasmoothname, {'K_ps_uw': K_ps_uw, 'C_ps_uw': C_ps_uw,
                                    'ph_scla': ph_scla, 'ph_ramp': ph_ramp})

    def _ps_scn_filt(self):
        # Get parameters
        psver = 2
        time_win = self.parms['scn_time_win']
        deramp_ifg = self.parms['scn_deramp_ifg']
        scn_wavelength = self.parms['scn_wavelength']
        drop_ifg_index = self.parms['drop_ifg_index']
        small_baseline_flag = self.parms['small_baseline_flag']

        # Load data files
        ps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{psver}.mat'))
        uw = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/phuw{psver}.mat'))

        if small_baseline_flag == 'y':
            unwrap_ifg_index = np.arange(ps['n_image'][0][0])
        else:
            unwrap_ifg_index = np.setdiff1d(np.arange(ps['n_ifg'][0][0]), drop_ifg_index)

        day = ps['day'][0][unwrap_ifg_index]
        master_ix = np.sum(ps['master_day'][0][0] > ps['day'][0]) 
        n_ifg = len(unwrap_ifg_index)
        n_ps = ps['n_ps'][0][0]

        ph_all = uw['ph_uw'][:,unwrap_ifg_index].astype('float32')
    
        # Load weights
        if 'coh_ps' in ps:
            weights = ps['coh_ps'].flatten()
        else:
            weights = np.ones(n_ps)
        
        sclaname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla{psver}.mat')
        if os.path.exists(sclaname):
            scla = sio.loadmat(sclaname)
            ph_all = ph_all - scla['ph_scla'][:,unwrap_ifg_index].astype('float32')
            ph_all = ph_all - np.tile(scla['C_ps_uw'].astype('float32'), (ph_all.shape[1], 1)).T
            if scla['ph_ramp'].shape[1] > 0:
                ph_all = ph_all - scla['ph_ramp'][:,unwrap_ifg_index].astype('float32')

        ph_all[np.isnan(ph_all)] = 0

        print(f"      -> Number of points per ifg: {n_ps}")

        # Use Delaunay triangulation
        points = ps['xy'][:,1:3]  # Get x,y coordinates
        tri = Delaunay(points)
        
        # Get edges from triangulation
        edges = set()
        for simplex in tri.simplices:
            edges.add(tuple(sorted([simplex[0], simplex[1]])))
            edges.add(tuple(sorted([simplex[1], simplex[2]])))
            edges.add(tuple(sorted([simplex[2], simplex[0]])))
            
        # Convert edges to array format
        edges_nz = np.array([[i+1, e[0]+1, e[1]+1, 0] for i,e in enumerate(edges)])

        # Deramp interferograms
        if isinstance(deramp_ifg, str) and deramp_ifg.lower() == 'all':
            deramp_ifg = np.arange(ps['n_ifg'][0][0])
        deramp_ifg = np.intersect1d(deramp_ifg, unwrap_ifg_index)
        deramp_ix = np.zeros(deramp_ifg.shape)
        ph_ramp = np.zeros((n_ps, len(deramp_ifg)))

        if len(deramp_ifg) > 0:
            print('      -> Deramping selected ifgs...')
            G = np.column_stack((np.ones(n_ps), ps['xy'][:,1:3]))

            for i in range(len(deramp_ifg)):
                i3 = np.where(unwrap_ifg_index == deramp_ifg[i])[0][0]
                deramp_ix[i] = i3
                d = ph_all[:,i3]
                
                # LS
                m = np.linalg.lstsq(G, d, rcond=None)[0]
                ph_this_ramp = G @ m
                ph_all[:,i3] = ph_all[:,i3] - ph_this_ramp
                ph_ramp[:,i] = ph_this_ramp

            scnname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step8/scn{psver}.mat')
            sio.savemat(scnname, {'ph_ramp': ph_ramp})

        # Smooth in time using gaussian moving window
        isnanix = np.isnan(uw['ph_uw'])
        uw['ph_uw'][isnanix] = 0
        dph = ph_all[edges_nz[:,2].astype(int)-1,:] - ph_all[edges_nz[:,1].astype(int)-1,:]
        dph_lpt = np.zeros(dph.shape)
        n_edges = dph.shape[0]

        print('      -> Low-pass filtering pixel-pairs in time...')

        for i1 in range(n_ifg):
            time_diff_sq = (day[i1] - day)**2
            weight_factor = np.exp(-time_diff_sq/(2*time_win**2))
            weight_factor[master_ix] = 0  # leave out master
            weight_factor = weight_factor/np.sum(weight_factor)
            dph_lpt[:,i1] = np.sum(dph * np.tile(weight_factor, (n_edges,1)), axis=1)

        dph_hpt = dph - dph_lpt

        ph_hpt = np.zeros((n_ps-1, n_ifg))
        ref_ix = 0

        # Build weighted sparse matrix A
        rows = np.concatenate([np.arange(n_edges), np.arange(n_edges)])
        cols = np.concatenate([edges_nz[:,1].astype(int)-1, edges_nz[:,2].astype(int)-1])
        data = np.concatenate([-np.ones(n_edges), np.ones(n_edges)])
        
        # Apply edge weights
        p1_ix = edges_nz[:,1].astype(int)-1
        p2_ix = edges_nz[:,2].astype(int)-1
        edge_weights = np.sqrt(weights[p1_ix] * weights[p2_ix])
        sqrt_w = np.sqrt(edge_weights)
        
        data[:n_edges] *= sqrt_w
        data[n_edges:] *= sqrt_w
        
        A = sparse.csr_matrix((data, (rows, cols)))
        A = A[:,np.concatenate([np.arange(ref_ix), np.arange(ref_ix+1,n_ps)])]

        for i in tqdm(range(n_ifg), desc="         Processing ifgs"):
            # Solve weighted system
            b_w = dph_hpt[:,i] * sqrt_w
            ph_hpt[:,i] = sparse.linalg.spsolve(A.T @ A, A.T @ b_w)

        ph_hpt = np.vstack((ph_hpt[:ref_ix,:], np.zeros((1,n_ifg)), ph_hpt[ref_ix:,:]))

        ph_hpt[:,deramp_ix.astype(int)] = ph_hpt[:,deramp_ix.astype(int)] + ph_ramp
        ph_hpt = ph_hpt.astype('float32')

        sigma_sq_times_2 = 2 * scn_wavelength**2
        ph_scn = np.full((n_ps, n_ifg), np.nan)
        patch_dist = scn_wavelength * 4
        patch_dist_sq = patch_dist**2
        ix_range = int(np.ceil(n_ps/(np.max(ps['xy'][:,2]) - np.min(ps['xy'][:,2])) * patch_dist * 0.2))
        ix1 = 0
        ix2 = ix_range
        ps['xy'] = np.column_stack((np.arange(n_ps), ps['xy']))

        print('      -> Low-pass filtering in space...')

        for i in tqdm(range(n_ps), desc="         Processing pixels"):
            x_min = ps['xy'][i,1] - patch_dist
            x_max = ps['xy'][i,1] + patch_dist
            y_min = ps['xy'][i,2] - patch_dist
            y_max = ps['xy'][i,2] + patch_dist

            ix1 = min(ix1 + ix_range, n_ps-1)
            while ix1 > 0 and ps['xy'][ix1-1,2] >= y_min:
                ix1 = max(ix1 - ix_range, 0)

            ix2 = max(ix2 - ix_range, 0)
            while ix2 < n_ps-1 and ps['xy'][ix2+1,2] <= y_max:
                ix2 = min(ix2 + ix_range, n_ps-1)

            xy_near = ps['xy'][ix1:ix2+1,:]
            mask = ((xy_near[:,1] >= x_min) & (xy_near[:,1] <= x_max) & 
                   (xy_near[:,2] >= y_min) & (xy_near[:,2] <= y_max))
            xy_near = xy_near[mask]

            dist_sq = (xy_near[:,1] - ps['xy'][i,1])**2 + (xy_near[:,2] - ps['xy'][i,2])**2
            in_range_ix = dist_sq < patch_dist_sq
            xy_near = xy_near[in_range_ix]
            dist_sq = dist_sq[in_range_ix]

            weight_factor = np.exp(-dist_sq/sigma_sq_times_2)
            weight_factor = weight_factor/np.sum(weight_factor)

            ph_scn[i,:] = weight_factor @ ph_hpt[xy_near[:,0].astype(int),:]

        # Re-reference to first PS
        ph_scn = ph_scn - np.tile(ph_scn[0,:], (n_ps,1))
        ph_scn_slave = np.zeros(uw['ph_uw'].shape)
        ph_scn_slave[:,unwrap_ifg_index] = ph_scn
        ph_scn_slave[:,master_ix] = 0

        scnname = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step8/scn{psver}.mat')
        sio.savemat(scnname, {'ph_scn_slave': ph_scn_slave, 'ph_hpt': ph_hpt, 'ph_ramp': ph_ramp})

    def _ps_setref(self, ps2=None):
        """Find reference PS.
        
        Parameters
        ----------
        ps2 : dict, optional
            Dictionary containing PS information. If not provided, loads from ps{psver}.mat
            
        Returns
        -------
        ref_ps : ndarray
            Array of reference PS indices
        """
        if ps2 is None:
            psver = 2
            psname = os.path.join(self.config["processing_parameters"]["current_result"], 
                                self.patch_dir, f'step4/ps{psver}.mat')
            ps2 = sio.loadmat(psname)
        else:
            psver = 2
            psname = os.path.join(self.config["processing_parameters"]["current_result"], 
                                self.patch_dir, f'step4/ps{psver}.mat')
            ps_temp = sio.loadmat(psname)
            ps2['ll0'] = ps_temp['ll0']
            ps2['n_ps'] = ps2['lonlat'].shape[0]

        ref_lon = self.parms['ref_lon']
        ref_lat = self.parms['ref_lat']
        ref_centre_lonlat = self.parms['ref_centre_lonlat']
        ref_radius = self.parms['ref_radius']

        if ref_radius == -np.inf:
            ref_ps = 0
        else:
            ref_ps = np.where((ps2['lonlat'][:,0] > ref_lon[0]) &
                            (ps2['lonlat'][:,0] < ref_lon[1]) &
                            (ps2['lonlat'][:,1] > ref_lat[0]) &
                            (ps2['lonlat'][:,1] < ref_lat[1]))[0]
            
            if ref_radius < np.inf:
                ref_xy = self._llh2local(ref_centre_lonlat.T, ps2['ll0']) * 1000
                xy = self._llh2local(ps2['lonlat'][ref_ps,:].T, ps2['ll0']) * 1000
                dist_sq = (xy[0,:] - ref_xy[0])**2 + (xy[1,:] - ref_xy[1])**2
                ref_ps = ref_ps[dist_sq <= ref_radius**2]

        if len(ref_ps) == 0:
            if ps2 is not None:
                print('None of your external data points have a reference, all are set as reference.')
                ref_ps = np.arange(ps2['n_ps'][0][0])
        
        if ps2 is None:
            if ref_ps == 0:
                print('No reference set')
            else:
                print(f'{len(ref_ps)} ref PS selected')

        return ref_ps

    def _ps_plot_v_dao(self, ph_uw, ts_flag=False):
        """Process v-dao case for phase plotting.
        
        Args:
            ph_uw: Unwrapped phase data
            
        Returns:
            Processed phase data and figure name
        """
        psver = 2
        scla = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step7/scla{psver}.mat'))
        aps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/tca{psver}.mat'))
        ps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{psver}.mat'))
        
        # Get APS correction and figure name
        aps_corr, fig_name_tca, aps_flag = self._ps_plot_tca(aps, self.parms["tropo_method"])
        
        fig_name = f'v-dao{fig_name_tca}'
        
        # Apply corrections
        master_ix = ps['master_ix'][0][0]
        aps_corr = np.delete(aps_corr, master_ix, axis=1)
        ph_uw = ph_uw - scla['ph_scla'] - aps_corr
        
        # Deramp interferograms
        ph_uw, _ = self._ps_deramp(ps, ph_uw)

        if ts_flag:
            ph_uw = ph_uw - np.tile(scla['C_ps_uw'].astype('float32'), (ph_uw.shape[1], 1)).T
        
        v_dao = np.zeros((ps['n_ps'][0][0], 1))
        ref_ps = self._ps_setref(ps)
        ph_uw = ph_uw - np.tile(np.nanmean(ph_uw[ref_ps,:], axis=0), (ph_uw.shape[0], 1))

        if not os.path.exists(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step5/ifg_std{self.psver}.mat')):
            sm_cov = np.eye(ph_uw.shape[1])
        else:
            ifg_std_mat = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step5/ifg_std{self.psver}.mat'))
            if 'ifg_std' in ifg_std_mat:
                ifg_std = ifg_std_mat['ifg_std'].ravel()
                # Ensure ifg_std matches ph_uw shape
                if len(ifg_std) > ph_uw.shape[1]:
                    ifg_std = np.delete(ifg_std, master_ix)
                W = 1 / (ifg_std * np.pi/180)**2
                sm_cov = np.diag(W)
            else:
                sm_cov = np.eye(ph_uw.shape[1])

        # Calculation of Velocity (v_dao) using Periodic Inversion Model (Linear + Periodic)
        image_indices = np.setdiff1d(np.arange(ps['n_image'][0][0]), master_ix)
        days_relative = ps['day'][0][image_indices] - ps['day'][0][master_ix]
        
        # Decide on model: Linear or Seasonal
        t_years = days_relative / 365.25
        t_span = np.max(t_years) - np.min(t_years)
        
        # Use seasonal only if more than ~10 months and enough images
        if len(image_indices) >= 15 and t_span >= 0.8:
            f = 1.0 # Annual frequency (1/year)
            G = np.column_stack((
                t_years, 
                np.cos(2 * np.pi * f * t_years), 
                np.sin(2 * np.pi * f * t_years),
                np.ones(len(image_indices))
            ))
            print(f"      -> Using seasonal model (n_ifg={len(image_indices)}, span={t_span:.2f} yr)")
        else:
            # Fallback to simple linear model
            G = np.column_stack((
                t_years, 
                np.ones(len(image_indices))
            ))
            print(f"      -> Using linear model (n_ifg={len(image_indices)}, span={t_span:.2f} yr)")
        
        disp = -ph_uw.astype('float64') # (n_ps, n_ifg)
        GTWG = G.T @ sm_cov @ G
        GTWd = G.T @ sm_cov @ disp.T
        m = np.linalg.solve(GTWG, GTWd).T # (n_ps, num_params)
        
        # Velocity (K1) is the coefficient of t_years (always index 0)
        v_dao = m[:, 0] * (self.lambda_ / (4 * np.pi)) * 1000 # mm/yr
        
        # Original Linear LS (Commented out as requested)
        # G_lin = np.column_stack((days_relative, np.ones(len(image_indices))))
        # GTWG_lin = G_lin.T @ sm_cov @ G_lin
        # GTWd_lin = G_lin.T @ sm_cov @ disp.T
        # m_lin = np.linalg.solve(GTWG_lin, GTWd_lin).T
        # v_dao = m_lin[:, 0] * 365.25 * (self.lambda_ / (4 * np.pi)) * 1000 # mm/yr
        
        # Reconstruct full time series in mm (including master at 0)
        n_image = ps['n_image'][0][0]
        full_ts_mm = np.zeros((ph_uw.shape[0], n_image), dtype=np.float32)
        # Convert phase to mm
        ph_mm = disp * (self.lambda_ / (4 * np.pi)) * 1000
        full_ts_mm[:, image_indices] = ph_mm
        full_ts_mm[:, master_ix] = 0
        
        # Save results
        step7_path = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, 'step7')
        os.makedirs(step7_path, exist_ok=True)
        
        sio.savemat(os.path.join(step7_path, 'ps_plot_v-dao.mat'), {'ph_disp': v_dao})
        sio.savemat(os.path.join(step7_path, 'ps_plot_ts_v-dao.mat'), {
            'ph_mm': full_ts_mm,
            'day': ps['day'][0]
        })
        
        return v_dao, fig_name

    ##################### STEPS #####################    
    def _stamps_1(self):
        self.parms.load()
        self.small_baseline_flag = self.parms.get('small_baseline_flag')
        if self.start_step >= 1 and self.end_step < 2:
            if self.small_baseline_flag == "y":
                # stamps.m: sb_load_initial_gamma;
                None
            else:
                self._ps_load_initial_gamma()
            self.stamps_step_no_ps[0:] = 0
            self._save_ps_info()
        elif self.start_step <= 4:
            self._update_psver(1, self.patch_dir)
        
    def _stamps_2(self, est_gamma_flag=None):
        self.parms.load()
        self.quick_est_gamma_flag = self.parms.get('quick_est_gamma_flag')
        if self.start_step <= 2 and self.end_step >= 2:
            self.stamps_step_no_ps[1:] = 0
            self._save_ps_info()
            if self.stamps_step_no_ps[0] == 0:
                if self.quick_est_gamma_flag == 'y':
                    self._ps_est_gamma_quick(est_gamma_flag)
            else:
                self.stamps_step_no_ps[1] = 1
                print("-> No PS left in step 1, so will skip step 2")
        self._save_ps_info()

    def _stamps_3(self):
        self.parms.load()
        self.quick_est_gamma_flag = self.parms.get('quick_est_gamma_flag')
        self.reest_gamma_flag = self.parms.get('reest_gamma_flag')
        if self.start_step <= 3 and self.end_step >= 3:
            self.stamps_step_no_ps[2:] = 0
            self._save_ps_info()
            if self.stamps_step_no_ps[1] == 0:
                if self.quick_est_gamma_flag == 'y' and self.reest_gamma_flag == 'y':
                    self._ps_select()
                else:
                    self._ps_select(reselect=1)
            else:
                self.stamps_step_no_ps[2] = 1
                print("-> No PS left in step 2, so will skip step 3")
        self._save_ps_info()

    def _stamps_4(self):
        self.parms.load()
        self.small_baseline_flag = self.parms.get('small_baseline_flag')
        if self.start_step <= 4 and self.end_step >= 4:
            self.stamps_step_no_ps[3:] = 0
            self._save_ps_info()
            if self.stamps_step_no_ps[2] == 0:
                if self.small_baseline_flag == 'y':
                    self._ps_weed(True, False)
                else:
                        self._ps_weed()
            else:
                self.stamps_step_no_ps[3] = 1
                print("-> No PS left in step 3, so will skip step 4")
        self._save_ps_info()

    def _stamps_5(self):
        if self.stamps_PART1_flag == True and self.stamps_PART2_flag == False:
            self.parms.load()
            if self.start_step <= 5 and self.end_step >= 5:
                self.stamps_step_no_ps[4:] = 0
                self._save_ps_info()
                if self.stamps_step_no_ps[3] == 0:
                    self._ps_correct_phase()
                else:
                    self.stamps_step_no_ps[4] = 1
                    print("-> No PS left in step 4, so will skip step 5")
            self._save_ps_info()
        elif self.stamps_PART1_flag == False and self.stamps_PART2_flag == True:
            self.parms.load()
            abord_flag = False
            self._ps_merge_patches()
            if self.n_ps == 0:
                abord_flag = True
            if abord_flag == False:
                self._ps_calc_ifg_std()
            else:
                print("No PS left in step 4, so will skip step 5")
        self._ps_calc_ifg_std()

    def _stamps_6(self, aps_flag=False):
        if self.start_step <= 6 and self.end_step >= 6:
            # Check subtr_tropo from parms to determine if APS should be handled
            self.parms.load()
            subtr_tropo = self.parms.get('subtr_tropo', 'n')

            # Do NOT remove scla_smooth2.mat here - it's needed for step6(y) to subtract SCLA
            # The smoothed SCLA file from step7(n) should be kept for step6(y) to use

            # Before unwrap with APS subtraction, ensure tca*.mat matches tropo_method (a_l vs a_era5, etc.).
            # Must run before _ps_unwrap — unwrap loads tca and calls _ps_plot_tca (needs ph_tropo_era5 when a_era5).
            if subtr_tropo == 'y':
                small_baseline_flag = self.parms.get('small_baseline_flag', 'n')
                self.psver = 2
                if small_baseline_flag != 'y':
                    tca_file = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/tca{self.psver}.mat')
                else:
                    tca_file = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/tca_sb{self.psver}.mat')
                self._ensure_tca_for_tropo_method(tca_file)

            self._ps_unwrap()

    def _stamps_7(self):
        if self.start_step <= 7 and self.end_step >= 7:
            # Check subtr_tropo from parms
            self.parms.load()

            if self.small_baseline_flag == 'y':
                self._ps_calc_scla(True, True)
                self._ps_smooth_scla(True)
                self._ps_calc_scla(False, True)
            else:
                self._ps_calc_scla(False, True)
                self._ps_smooth_scla()

        # Ensure tca*.mat contains the fields required by tropo_method before _ps_plot_v_dao.
        # This is needed when step6 ran without APS subtraction (subtr_tropo=n) but
        # tropo_method is a_era5 — tca2.mat exists but lacks ph_tropo_era5.
        self.parms.load()
        psver = 2
        small_baseline_flag = self.parms.get('small_baseline_flag', 'n')
        if small_baseline_flag != 'y':
            _tca7 = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/tca{psver}.mat')
        else:
            _tca7 = os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/tca_sb{psver}.mat')
        self._ensure_tca_for_tropo_method(_tca7)

        uw = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step6/phuw{psver}.mat'))
        ps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], self.patch_dir, f'step4/ps{psver}.mat'))
        if 'forced_tag' in ps:
            ft = np.asarray(ps['forced_tag']).reshape(-1)
            n_forced = int(np.sum(ft != 0))
            if n_forced:
                n_ps_ll = int(ps['lonlat'].shape[0]) if 'lonlat' in ps else 0
                print(f"   [QA] step7: {n_forced} forced PS in step4/ps{psver}.mat (n_ps={n_ps_ll}); v_dao & GIS CSV align to this stack")

        v_dao, fig_name = self._ps_plot_v_dao(uw['ph_uw'])

        # Mandatory: plot velocity map (loads v_dao saved by _ps_plot_v_dao above)
        try:
            from modules.python.s1.stamps.plot_stamps import plot_step7
            plot_step7(self.config["processing_parameters"]["current_result"], [self.patch_dir])
        except Exception as _e:
            print(f"   -> Warning: step 7 plot failed: {_e}")

    def _stamps_8(self):
        if self.start_step <= 8 and self.end_step >= 8:
            self._ps_scn_filt()

    def _get_left_off_file_path(self, patch_dir=None):
        """Get the path to left-off.txt file."""
        if patch_dir:
            return os.path.join(self.current_result, patch_dir, 'left-off.txt')
        else:
            return os.path.join(self.current_result, 'left-off.txt')
    
    def _save_left_off(self, patch_dir, step, subtr_tropo=None):
        """Save current processing state to left-off.txt."""
        try:
            left_off_file = self._get_left_off_file_path(patch_dir)
            data = {
                'patch_dir': patch_dir,
                'step': step,
                'timestamp': datetime.now().isoformat()
            }
            # Save subtr_tropo for steps 6 and 7 to distinguish between passes
            if step in [6, 7] and subtr_tropo is not None:
                data['subtr_tropo'] = subtr_tropo
            with open(left_off_file, 'w') as f:
                json.dump(data, f, indent=2)
            self.left_off_file = left_off_file
        except Exception as e:
            print(f"   -> Warning: Could not save left-off.txt: {e}")
    
    def _load_left_off(self, patch_dir):
        """Load processing state from left-off.txt. Returns (patch_dir, step, subtr_tropo) or (None, 0, None) if not found."""
        try:
            left_off_file = self._get_left_off_file_path(patch_dir)
            if os.path.exists(left_off_file):
                with open(left_off_file, 'r') as f:
                    data = json.load(f)
                    saved_patch_dir = data.get('patch_dir', patch_dir)
                    saved_step = data.get('step', 0)
                    saved_subtr_tropo = data.get('subtr_tropo', None)
                    return (saved_patch_dir, saved_step, saved_subtr_tropo)
        except Exception as e:
            print(f"   -> Warning: Could not load left-off.txt: {e}")
        return (None, 0, None)
    
    def _clear_left_off(self, patch_dir):
        """Remove left-off.txt file when processing completes."""
        try:
            left_off_file = self._get_left_off_file_path(patch_dir)
            if os.path.exists(left_off_file):
                os.remove(left_off_file)
        except Exception as e:
            print(f"   -> Warning: Could not remove left-off.txt: {e}")
    
    def _setup_signal_handlers(self):
        """Set up signal handlers to save left-off.txt on interruption."""
        def signal_handler(signum, frame):
            if self.current_patch_dir and self.current_step:
                print(f"\n-> Interrupted! Saving progress to left-off.txt...")
                # Get subtr_tropo for steps 6 and 7
                subtr_tropo = None
                if self.current_step in [6, 7]:
                    self.parms.load()
                    subtr_tropo = self.parms.get('subtr_tropo', 'n')
                self._save_left_off(self.current_patch_dir, self.current_step, subtr_tropo=subtr_tropo)
                print(f"-> Progress saved. Resume from step {self.current_step} in {self.current_patch_dir}")
            sys.exit(0)
        
        # Register signal handlers for common termination signals
        if platform.system() != 'Windows':
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
        else:
            # Windows doesn't support SIGTERM, use SIGINT only
            signal.signal(signal.SIGINT, signal_handler)

    def _ensure_console_tee(self):
        """Mirror stdout/stderr to ``<orbit>/logs/stamps_console.log`` (sibling of ``process/``); pointer under each patch ``step6/logs``."""
        orbit_root = os.path.dirname(self.current_result)
        log_root = os.path.join(orbit_root, "logs")
        os.makedirs(log_root, exist_ok=True)
        main_log = os.path.join(log_root, "stamps_console.log")
        install_stamps_console_tee(main_log)
        for pd in getattr(self, "patch_dirs", None) or []:
            if pd == self.current_result:
                continue
            s6_logs = os.path.join(self.current_result, pd, "step6", "logs")
            try:
                os.makedirs(s6_logs, exist_ok=True)
                with open(os.path.join(s6_logs, "console_log.txt"), "w", encoding="utf-8") as f:
                    f.write(os.path.abspath(main_log) + "\n")
            except OSError:
                pass

    ##################### RUN #####################    
    def run(self, start_step=None, end_step=None, patches_flag=False, plot_flag=False, aps_flag=False):
        if start_step is None:
            start_step = self.start_step
        else:
            self.start_step = start_step
        if end_step is None:
            end_step = self.end_step
        else:
            self.end_step = end_step
        if patches_flag == False:
            self.stamps_PART1_flag = True
            self.stamps_PART2_flag = False
        else:
            self.stamps_PART1_flag = False
            self.stamps_PART2_flag = True

        # Get patch directories
        self.patch_dirs, patches_flag = self._handle_patches(patches_flag)
        self._ensure_console_tee()

        # Process each patch
        if self.stamps_PART1_flag:
            for patch_dir in self.patch_dirs:
                if patch_dir != self.current_result:
                    self.patch_dir = patch_dir
                for key in self.control_flow.keys():
                    os.makedirs(os.path.join(self.current_result, patch_dir, f'step{key}'), exist_ok=True)
                
                os.makedirs(os.path.join(self.current_result, patch_dir, 'img_results'), exist_ok=True)
                
                # Initialize or load no_ps_info.mat
                self._initialize_ps_info()

                # Auto-detect last completed step if start_step is None or 0
                # Only check left-off.txt if we're auto-detecting (start_step is None or 0)
                # If explicit start_step was provided, use it directly
                check_left_off = (start_step is None or start_step == 0) and (self.start_step == 0 or self.start_step == 1)
                
                if check_left_off:
                    saved_patch_dir, saved_step, saved_subtr_tropo = self._load_left_off(patch_dir)
                    if saved_step > 0:
                        # Resume from the saved step, but cap it at end_step
                        self.start_step = min(saved_step, self.end_step)
                        if saved_step > self.end_step:

                            # Don't clear left-off.txt - it will be used for next end_step
                            continue  # Skip this patch for this end_step
                        else:
                            # If resuming from step 6 or 7, restore subtr_tropo to match the saved pass
                            if saved_step in [6, 7] and saved_subtr_tropo is not None:
                                self.parms.load()
                                current_subtr_tropo = self.parms.get('subtr_tropo', 'n')
                                if current_subtr_tropo != saved_subtr_tropo:
                                    self.parms.set('subtr_tropo', saved_subtr_tropo)
                                    self.parms.save()

                    else:
                        self.start_step = 1
                    
                    if self.start_step > self.end_step:

                        # Don't clear left-off.txt here - it might be needed for next end_step
                        continue  # Skip this patch for this end_step
                elif start_step is not None and start_step > 0:
                    # Explicit start_step provided, use it directly
                    self.start_step = start_step
                    if self.start_step > self.end_step:
                        continue

                # Set up signal handlers for this patch
                self._setup_signal_handlers()
                
                for step in range(self.start_step, self.end_step + 1):
                    # Update current processing state
                    self.current_patch_dir = patch_dir
                    self.current_step = step
                    
                    # Get subtr_tropo for steps 6 and 7 to save in left-off.txt
                    subtr_tropo = None
                    if step in [6, 7]:
                        self.parms.load()
                        subtr_tropo = self.parms.get('subtr_tropo', 'n')
                    
                    # Save progress before each step
                    self._save_left_off(patch_dir, step, subtr_tropo=subtr_tropo)
                    
                    self.control_flow[step]()
                
                # Clear left-off.txt only if both passes are complete
                # After step7(n), left-off.txt should NOT be cleared (need to continue with step6(y)+step7(y))
                # Only clear after step7(y) completes (both passes done)
                should_clear_left_off = True
                if self.end_step == 7:
                    # Check if this is step7(n) (first pass) or step7(y) (second pass)
                    # Get the subtr_tropo value that was used for step 7
                    self.parms.load()
                    current_subtr_tropo = self.parms.get('subtr_tropo', 'n')
                    # Normalize to string and lowercase for comparison
                    if isinstance(current_subtr_tropo, np.ndarray):
                        current_subtr_tropo = current_subtr_tropo.item()
                    current_subtr_tropo = str(current_subtr_tropo).lower()
                    
                    if current_subtr_tropo == 'n':
                        self.parms.load()
                        u2 = self.parms.get('unwrap_needs_aps_pass2', 'n')
                        if isinstance(u2, np.ndarray):
                            u2 = u2.item()
                        if _subtr_tropo_yes(u2):
                            # step7(n) with a planned APS pass — keep left-off for pass 2
                            should_clear_left_off = False
                
                if should_clear_left_off:
                    # Clear left-off.txt when patch completes successfully (both passes done)
                    self._clear_left_off(patch_dir)
                self.current_patch_dir = None
                self.current_step = None

        if self.stamps_PART2_flag:
            if len(self.patch_dirs) > 1:
                for patch_dir in self.patch_dirs:
                    self.patch_dir = patch_dir
                    for key in self.control_flow.keys():
                        os.makedirs(os.path.join(self.current_result, patch_dir, f'step{key}'), exist_ok=True)
                    if patches_flag:
                        # Create new patch list file
                        with open(f'{self.current_result.replace("process", "input")}/patch.list_new', 'w') as f:
                            # Process patches in reverse order
                            for patch_dir in reversed(self.patch_dirs):
                                # Check PS information file
                                ps_info_file = os.path.join(self.current_result, patch_dir, 'no_ps_info.mat')
                                
                                # Assume to keep patch by default for backward compatibility
                                keep_patch = True
                                if os.path.exists(ps_info_file):
                                    ps_info = sio.loadmat(ps_info_file)
                                    if np.sum(ps_info['stamps_step_no_ps']) >= 1:
                                        keep_patch = False
                                
                                # Update patch list
                                if keep_patch:
                                    f.write(f"{patch_dir}\n")
                        
                        # Update patch list files
                        if os.path.exists(os.path.join(self.current_result.replace("process", "input"), 'patch.list')):
                            if os.path.exists(os.path.join(self.current_result.replace("process", "input"), 'patch.list_old')):
                                os.remove(os.path.join(self.current_result.replace("process", "input"), 'patch.list_old'))
                            time.sleep(1)
                            os.rename(os.path.join(self.current_result.replace("process", "input"), 'patch.list'), os.path.join(self.current_result.replace("process", "input"), 'patch.list_old'))
                        time.sleep(1)
                        os.rename(os.path.join(self.current_result.replace("process", "input"), 'patch.list_new'), os.path.join(self.current_result.replace("process", "input"), 'patch.list'))

                    # Set up signal handlers
                    self._setup_signal_handlers()
                    
                    for step in range(5, self.end_step + 1):
                        # Update current processing state
                        self.current_patch_dir = patch_dir
                        self.current_step = step
                        
                        # Get subtr_tropo for steps 6 and 7 to save in left-off.txt
                        subtr_tropo = None
                        if step in [6, 7]:
                            self.parms.load()
                            subtr_tropo = self.parms.get('subtr_tropo', 'n')
                        
                        # Save progress before each step
                        self._save_left_off(patch_dir, step, subtr_tropo=subtr_tropo)
                        
                        if step == 6:
                            self.control_flow[step](aps_flag)
                        else:
                            self.control_flow[step]()
                    
                    # Clear left-off.txt only if both passes are complete
                    # After step7(n), left-off.txt should NOT be cleared (need to continue with step6(y)+step7(y))
                    # Only clear after step7(y) completes (both passes done)
                    should_clear_left_off = True
                    if self.end_step == 7:
                        # Check if this is step7(n) (first pass) or step7(y) (second pass)
                        # Get the subtr_tropo value that was used for step 7
                        self.parms.load()
                        current_subtr_tropo = self.parms.get('subtr_tropo', 'n')
                        # Normalize to string and lowercase for comparison
                        if isinstance(current_subtr_tropo, np.ndarray):
                            current_subtr_tropo = current_subtr_tropo.item()
                        current_subtr_tropo = str(current_subtr_tropo).lower()
                        
                        if current_subtr_tropo == 'n':
                            self.parms.load()
                            u2 = self.parms.get('unwrap_needs_aps_pass2', 'n')
                            if isinstance(u2, np.ndarray):
                                u2 = u2.item()
                            if _subtr_tropo_yes(u2):
                                should_clear_left_off = False
                    
                    if should_clear_left_off:
                        # Clear left-off.txt when patch completes successfully (both passes done)
                        self._clear_left_off(patch_dir)
                    self.current_patch_dir = None
                    self.current_step = None
            else:
                self.patch_dir = "PATCH_1"
                # Create new patch list file
                with open(f'{self.current_result.replace("process", "input")}/patch.list_new', 'w') as f:
                    ps_info_file = os.path.join(self.current_result, self.patch_dir, 'no_ps_info.mat')
                    keep_patch = True
                    if os.path.exists(ps_info_file):
                        ps_info = sio.loadmat(ps_info_file)
                        if np.sum(ps_info['stamps_step_no_ps']) >= 1:
                            keep_patch = False
                    
                    # Update patch list
                    if keep_patch:
                        f.write(f"{self.patch_dir}\n")
                    
                # Update patch list files
                if os.path.exists(os.path.join(self.current_result.replace("process", "input"), 'patch.list')):
                    if os.path.exists(os.path.join(self.current_result.replace("process", "input"), 'patch.list_old')):
                        os.remove(os.path.join(self.current_result.replace("process", "input"), 'patch.list_old'))
                    time.sleep(1)
                    os.rename(os.path.join(self.current_result.replace("process", "input"), 'patch.list'), os.path.join(self.current_result.replace("process", "input"), 'patch.list_old'))
                time.sleep(1)
                os.rename(os.path.join(self.current_result.replace("process", "input"), 'patch.list_new'), os.path.join(self.current_result.replace("process", "input"), 'patch.list'))

                # Check for left-off.txt only if start_step was not explicitly provided
                # If explicit start_step was provided, use it directly (don't check left-off.txt)
                if start_step is None or start_step == 0:
                    # Auto-detect: check left-off.txt
                    saved_patch_dir, saved_step, saved_subtr_tropo = self._load_left_off(self.patch_dir)
                    if saved_step > 0:
                        self.start_step = saved_step
                        # If resuming from step 6 or 7, restore subtr_tropo to match the saved pass
                        if saved_step in [6, 7] and saved_subtr_tropo is not None:
                            self.parms.load()
                            current_subtr_tropo = self.parms.get('subtr_tropo', 'n')
                            if current_subtr_tropo != saved_subtr_tropo:
                                self.parms.set('subtr_tropo', saved_subtr_tropo)
                                self.parms.save()

                else:
                    # Explicit start_step provided, use it directly (ignore left-off.txt)
                    self.start_step = start_step
                    if self.start_step > self.end_step:
                        return
                
                # Set up signal handlers
                self._setup_signal_handlers()
                
                for step in range(self.start_step, self.end_step + 1):
                    # Update current processing state
                    self.current_patch_dir = self.patch_dir
                    self.current_step = step
                    
                    # Get subtr_tropo value for steps 6 and 7
                    subtr_tropo = None
                    if step in [6, 7]:
                        self.parms.load()
                        subtr_tropo = self.parms.get("subtr_tropo", "n")
                    
                    # Save progress before each step
                    self._save_left_off(self.patch_dir, step, subtr_tropo=subtr_tropo)
                    
                    if step == 6:
                        self.control_flow[step](aps_flag)
                    else:
                        self.control_flow[step]()
                
                # Clear left-off.txt only if both passes are complete
                # After step7(n), left-off.txt should NOT be cleared (need to continue with step6(y)+step7(y))
                # Only clear after step7(y) completes (both passes done)
                should_clear_left_off = True
                if self.end_step == 7:
                    # Check if this is step7(n) (first pass) or step7(y) (second pass)
                    # Get the subtr_tropo value that was used for step 7
                    self.parms.load()
                    current_subtr_tropo = self.parms.get('subtr_tropo', 'n')
                    # Normalize to string and lowercase for comparison
                    if isinstance(current_subtr_tropo, np.ndarray):
                        current_subtr_tropo = current_subtr_tropo.item()
                    current_subtr_tropo = str(current_subtr_tropo).lower()
                    
                    if current_subtr_tropo == 'n':
                        self.parms.load()
                        u2 = self.parms.get('unwrap_needs_aps_pass2', 'n')
                        if isinstance(u2, np.ndarray):
                            u2 = u2.item()
                        if _subtr_tropo_yes(u2):
                            should_clear_left_off = False

                
                if should_clear_left_off:
                    # Clear left-off.txt when processing completes successfully (both passes done)
                    self._clear_left_off(self.patch_dir)
                self.current_patch_dir = None
                self.current_step = None

def run_normal(project_name=None):
    """
    Run StaMPS workflow.
    If project_name is None, determines it from the config file by finding which project
    has the current_result that matches the updated config from stamps_py.py.
    """
    # Read in.json for parameters (keep raw for nested stamps.aps_ecmwf)
    in_json_path = os.path.join(project_path, 'in.json')
    with open(in_json_path, "r", encoding="utf-8") as f:
        _raw_in_json = json.load(f)
    in_json = _flatten_in_json(_raw_in_json)

    # Determine project_name from config if not provided
    if project_name is None:
        default_project_name = in_json.get('PROJECT_NAME', 'default')
        
        # Try to find the correct project_name by checking which config has the current_result
        # that was updated by stamps_py.py
        config_parser = ConfigParser(os.path.join(project_path, 'config', 'config.json'))
        try:
            # Load all projects from config
            all_projects = config_parser.config.get('projects', {})
            
            # Try default project first
            if default_project_name in all_projects:
                default_config = all_projects[default_project_name]
                default_current_result = default_config.get("processing_parameters", {}).get("current_result", "")
                if default_current_result:
                    project_name = default_project_name
                else:
                    # Search all projects for one with a matching current_result
                    for proj_name, proj_config in all_projects.items():
                        if isinstance(proj_config, dict):
                            proj_current_result = proj_config.get("processing_parameters", {}).get("current_result", "")
                            if proj_current_result:
                                project_name = proj_name
                                break
            else:
                # Search all projects for one with a current_result
                for proj_name, proj_config in all_projects.items():
                    if isinstance(proj_config, dict):
                        proj_current_result = proj_config.get("processing_parameters", {}).get("current_result", "")
                        if proj_current_result:
                            project_name = proj_name
                            break
            
            # If still not found, use default
            if project_name is None:
                project_name = default_project_name
        except Exception as e:
            # Fallback to in.json PROJECT_NAME
            project_name = default_project_name
    
    # Get project config to access processing_parameters
    config_parser = ConfigParser(os.path.join(project_path, 'config', 'config.json'))
    project_config = config_parser.get_project_config(project_name)
    
    # Get current_result from config to ensure parms.json is saved to the correct result folder
    current_result = project_config.get('processing_parameters', {}).get('current_result')
    if not current_result:
        # Fallback to project_path if current_result is not set
        current_result = project_path
    else:
        # Remove '/process' suffix if present (Parms.save() will add it back)
        if current_result.endswith('/process') or current_result.endswith('\\process'):
            current_result = os.path.dirname(current_result)
    
    # Debug: Print current_result to verify it's pointing to the correct orbit folder
    print(f"-> run_normal: Processing orbit folder: {current_result}")
    
    # Create Parms with the result folder (not project_path) so parms.json is saved correctly
    parms = Parms(project_name, current_result)
    parms.initialize()
    parms.load()
    
    # Transfer all parameters from in.json to parms.json
    # Core processing parameters
    # max_topo_err comes from project config processing_parameters, fallback to in.json
    max_topo_err = project_config.get('processing_parameters', {}).get('max_topo_err')
    if max_topo_err is None:
        max_topo_err = in_json.get('max_topo_err', 20.0)  # Default fallback
    parms.set('max_topo_err', max_topo_err)
    parms.set('gamma_change_convergence', in_json['gamma_change_convergence'])
    parms.set('filter_grid_size', in_json['filter_grid_size'])
    parms.set('select_method', in_json['select_method'])
    parms.set('percent_rand', in_json['percent_rand'])
    parms.set('quick_est_gamma_flag', in_json['quick_est_gamma_flag'])
    
    # Reestimation parameters
    if 'reest_gamma_flag' in in_json:
        parms.set('reest_gamma_flag', in_json['reest_gamma_flag'])
    if 'reest_smoothing_flag' in in_json:
        parms.set('reest_smoothing_flag', in_json['reest_smoothing_flag'])
    
    # Weeding parameters
    parms.set('weed_zero_elevation', in_json['weed_zero_elevation'])
    parms.set('weed_neighbours', in_json['weed_neighbours'])
    
    # Merge parameters
    parms.set('merge_resample_size', in_json['merge_resample_size'])
    
    # CLAP parameters
    if 'clap_win' in in_json:
        parms.set('clap_win', in_json['clap_win'])
    if 'clap_low_pass_wavelength' in in_json:
        parms.set('clap_low_pass_wavelength', in_json['clap_low_pass_wavelength'])
    if 'clap_alpha' in in_json:
        parms.set('clap_alpha', in_json['clap_alpha'])
    if 'clap_beta' in in_json:
        parms.set('clap_beta', in_json['clap_beta'])
    
    # Unwrapping parameters
    parms.set('unwrap_method', in_json['unwrap_method'])
    has_gf = 'goldfilt_flag' in in_json
    has_up = 'unwrap_prefilter_flag' in in_json
    if has_gf and has_up:
        g_yn = _unwrap_prefilter_yn(in_json['goldfilt_flag'])
        u_yn = _unwrap_prefilter_yn(in_json['unwrap_prefilter_flag'])
        if g_yn != u_yn:
            print(
                '   -> Warning: stamps.ps_parms defines both goldfilt_flag and unwrap_prefilter_flag '
                f'({g_yn} vs {u_yn}); goldfilt_flag is ignored. Use unwrap_prefilter_flag only.'
            )
        parms.set('unwrap_prefilter_flag', u_yn)
    elif has_up:
        parms.set('unwrap_prefilter_flag', _unwrap_prefilter_yn(in_json['unwrap_prefilter_flag']))
    elif has_gf:
        print(
            '   -> Warning: goldfilt_flag in stamps.ps_parms is deprecated; use unwrap_prefilter_flag instead.'
        )
        parms.set('unwrap_prefilter_flag', _unwrap_prefilter_yn(in_json['goldfilt_flag']))
    if 'unwrap_lowfilt_flag' in in_json:
        parms.set('unwrap_lowfilt_flag', in_json['unwrap_lowfilt_flag'])
    parms.set('unwrap_grid_size', in_json['unwrap_grid_size'])
    parms.set('unwrap_time_win', in_json['unwrap_time_win'])
    parms.set('unwrap_gold_n_win', in_json['unwrap_gold_n_win'])
    parms.set('unwrap_parallel', bool(in_json.get('unwrap_parallel', True)))
    parms.set('unwrap_spatial_cost_func_flag', "n")
    if 'unwrap_patch_phase' in in_json:
        parms.set('unwrap_patch_phase', in_json['unwrap_patch_phase'])
    if 'unwrap_strategy' in in_json:
        parms.set('unwrap_strategy', in_json['unwrap_strategy'])
    if 'unwrap_snaphu' in in_json:
        # Convert boolean to 'y'/'n' format
        parms.set('unwrap_snaphu', 'y' if in_json['unwrap_snaphu'] else 'n')
    
    # Temporal IRLS smoothing options (mandatory for IRLS unwrapping)
    parms.set('temporal_irls_lambda', in_json.get('temporal_irls_lambda', 1.0))
    parms.set('temporal_irls_max_iter', int(in_json.get('temporal_irls_max_iter', 10)))
    parms.set('temporal_irls_tol', in_json.get('temporal_irls_tol', 0.001))

    if 'ts_smooth_yearly' in in_json:
        _tsy = in_json['ts_smooth_yearly']
        _yn = (
            'y'
            if (
                _tsy is True
                or (isinstance(_tsy, str) and _tsy.strip().lower() in ('y', 'yes', '1', 'true'))
            )
            else 'n'
        )
        parms.set('ts_smooth_yearly', _yn)
    if 'ts_smooth_sigma_days' in in_json:
        parms.set('ts_smooth_sigma_days', float(in_json['ts_smooth_sigma_days']))
    if 'ts_smooth_mode' in in_json:
        parms.set('ts_smooth_mode', str(in_json['ts_smooth_mode']).strip().lower())
    if 'ts_smooth_residual_sigma_days' in in_json:
        parms.set('ts_smooth_residual_sigma_days', float(in_json['ts_smooth_residual_sigma_days']))
    if 'ts_smooth_auto_target_mm_yr' in in_json:
        parms.set('ts_smooth_auto_target_mm_yr', float(in_json['ts_smooth_auto_target_mm_yr']))
    if 'ts_smooth_auto_max_rows' in in_json:
        parms.set('ts_smooth_auto_max_rows', int(in_json['ts_smooth_auto_max_rows']))
    
    # SCLA parameters
    parms.set('scla_deramp', in_json['scla_deramp'])
    
    # APS/Tropospheric parameters
    if 'subtr_tropo' in in_json:
        parms.set('subtr_tropo', in_json['subtr_tropo'])
    # Second unwrap pass (step6/7 with subtr_tropo y) only if in.json requests APS subtraction
    _st_pass2 = in_json.get('subtr_tropo', parms.get('subtr_tropo', 'n'))
    parms.set('unwrap_needs_aps_pass2', 'y' if _subtr_tropo_yes(_st_pass2) else 'n')
    
    # Troposphere / APS method (StaMPS tropo_method; aps_method is an alias)
    _tm = in_json.get('aps_method') or in_json.get('tropo_method')
    if _tm is not None:
        parms.set('tropo_method', str(_tm).strip())

    # Merge stamps.aps_ecmwf into process/parms_aps.json for ERA5/CDS + TRAIN-compatible keys
    _aps_ecmwf = (_raw_in_json.get('stamps') or {}).get('aps_ecmwf') or {}
    if _aps_ecmwf:
        _aps_updates = {}
        for _k, _v in _aps_ecmwf.items():
            if _v is not None and _v != "":
                _aps_updates[_k] = _v
        _merge_parms_aps_json(current_result, _aps_updates)

    # SCN parameters
    parms.set('scn_time_win', in_json['scn_time_win'])
    
    # Save parms.json with all updated values from in.json and config
    parms.save()
    parms.load()
    
    # Create StaMPSStep - this may modify current_result, so update parms.work_dir if needed
    stamps_step = StaMPSStep(parms)
    
    # Ensure parms.work_dir matches the actual current_result used by StaMPSStep
    # Remove '/process' suffix from current_result for parms.work_dir (Parms.save() adds it back)
    actual_result = stamps_step.config["processing_parameters"]["current_result"]
    if actual_result.endswith('/process') or actual_result.endswith('\\process'):
        actual_result = os.path.dirname(actual_result)
    
    # Update parms.work_dir if it changed, and save again to ensure parms.json is in the correct location
    if parms.work_dir != actual_result:
        parms.work_dir = actual_result
        parms.save()

    # ---------------------------------------------------------------
    # VSAR step 0: Hybrid PS+DS preprocessing
    # Runs before StaMPS steps 1-8.  Augments pscands.1.* with DS
    # candidates carrying phase-linked phases.  Skipped when
    # VSAR_ENABLED is false (default) – zero behaviour change.
    # ---------------------------------------------------------------
    _vsar_cfg = project_config.get("processing_parameters", {}).get("vsar", {})
    if _vsar_cfg.get("enabled", False):
        try:
            from modules.python.s1.vsar.vsar_step import VSARStep
            _vsar = VSARStep(
                parms=parms,
                project_config=project_config,
                current_result=stamps_step.current_result,
                gpu_device=stamps_step._gpu_device,
            )
            _vsar.run()
        except Exception as _vsar_err:
            print(f"-> VSAR step 0 failed: {_vsar_err}. Continuing without DS candidates.")

    # Load left-off.txt once at the beginning to determine where to resume
    # Check all patch directories for left-off.txt
    config = stamps_step.config
    current_result = config["processing_parameters"]["current_result"]
    patch_dirs = []
    if os.path.exists(os.path.join(current_result, "PATCH_1")):
        # Check for patch directories
        for item in os.listdir(current_result):
            if item.startswith("PATCH_") and os.path.isdir(os.path.join(current_result, item)):
                patch_dirs.append(item)
    
    resume_step = None
    resume_subtr_tropo = None
    if patch_dirs:
        # Check first patch directory for left-off.txt
        first_patch = patch_dirs[0]
        saved_patch_dir, saved_step, saved_subtr_tropo = stamps_step._load_left_off(first_patch)
        if saved_step > 0:
            resume_step = saved_step
            resume_subtr_tropo = saved_subtr_tropo
            tropo_info = f" (subtr_tropo={resume_subtr_tropo})" if resume_subtr_tropo else ""
            # If resuming from step 6 or 7, restore subtr_tropo to match the saved pass
            if resume_step in [6, 7] and resume_subtr_tropo is not None:
                current_subtr_tropo = parms.get('subtr_tropo', 'n')
                if current_subtr_tropo != resume_subtr_tropo:
                    parms.set('subtr_tropo', resume_subtr_tropo)
                    parms.save()
                    parms.load()
    
    # Determine the starting step and which pass to resume from
    if resume_step is None:
        start_from_step = 1
        resume_from_first_pass = True
        resume_from_second_pass = False
    else:
        start_from_step = resume_step
        # For steps 6-7, determine which pass to resume from
        if resume_step in [6, 7]:
            # Check if first pass (without tropo) is complete by checking for step 7 output
            first_patch = patch_dirs[0] if patch_dirs else None
            if first_patch:
                # Check if step 7 output exists for first pass (without tropo)
                # This indicates first pass completed
                psver = stamps_step.psver
                step7_scla = os.path.join(current_result, first_patch, f'step7/scla{psver}.mat')
                step7_scla_sb = os.path.join(current_result, first_patch, f'step7/scla_sb{psver}.mat')
                first_pass_complete = os.path.exists(step7_scla) or os.path.exists(step7_scla_sb)
                
                # Determine which pass to resume from
                if resume_subtr_tropo == 'n':
                    # Interrupted during first pass (without tropo)
                    # Resume from first pass, then continue to second pass
                    resume_from_first_pass = True
                    resume_from_second_pass = True  # Also run second pass after first completes
                elif resume_subtr_tropo == 'y':
                    # Interrupted during second pass (with tropo)
                    # Only run second pass
                    resume_from_first_pass = False
                    resume_from_second_pass = True
                elif first_pass_complete:
                    # First pass is complete, resume from second pass
                    resume_from_first_pass = False
                    resume_from_second_pass = True
                else:
                    # First pass not complete, resume from first pass, then run second pass
                    resume_from_first_pass = True
                    resume_from_second_pass = True  # Also run second pass after first completes
            else:
                # Default: resume from first pass
                resume_from_first_pass = True
                resume_from_second_pass = False
        else:
            # For steps 1-5, always start from beginning
            resume_from_first_pass = True
            resume_from_second_pass = False
        
    
    try:
        # Run steps 1-5 (PART1) - run if start_from_step <= target step
        if start_from_step <= 1:
            print("-> Running Step 1...")
            stamps_step.run(1, 1)  # Step 1
        if start_from_step <= 2:
            print("-> Running Step 2...")
            stamps_step.run(2, 2)  # Step 2
        if start_from_step <= 3:
            print("-> Running Step 3...")
            stamps_step.run(3, 3, plot_flag=False)  # Step 3
        if start_from_step <= 4:
            print("-> Running Step 4...")
            stamps_step.run(4, 4)  # Step 4
        if start_from_step <= 5:
            print("-> Running Step 5...")
            stamps_step.run(5, 5, False)  # Step 5
        
        # Check if first pass (without tropo) is already complete
        first_pass_complete = False
        if start_from_step <= 7:
            first_patch = patch_dirs[0] if patch_dirs else None
            if first_patch:
                psver = stamps_step.psver
                step7_scla = os.path.join(current_result, first_patch, f'step7/scla{psver}.mat')
                step7_scla_sb = os.path.join(current_result, first_patch, f'step7/scla_sb{psver}.mat')
                first_pass_complete = os.path.exists(step7_scla) or os.path.exists(step7_scla_sb)
        
        # Run steps 6-7: step6(n) -> step7(n), then step6(y) -> step7(y) only if
        # unwrap_needs_aps_pass2 (from in.json subtr_tropo) is y
        
        if start_from_step <= 7:
            first_patch = patch_dirs[0] if patch_dirs else None
            if first_patch:
                psver = stamps_step.psver
                
                # Check step7 completion to determine which pass is done
                step7_scla = os.path.join(current_result, first_patch, f'step7/scla{psver}.mat')
                step7_scla_sb = os.path.join(current_result, first_patch, f'step7/scla_sb{psver}.mat')
                step7_n_complete = os.path.exists(step7_scla) or os.path.exists(step7_scla_sb)
                
                # Determine starting point from resume state
                # Left-off.txt only tells us WHERE to resume, not WHERE to stop
                # After resuming, continue running the full workflow: step6(n) -> step7(n) -> step6(y) -> step7(y)
                need_step6_n = False
                need_step7_n = False
                need_step6_y = False
                need_step7_y = False
                
                if resume_step == 6:
                    if resume_subtr_tropo == 'n':
                        # Resume from step6(n), then continue with step7(n) -> step6(y) -> step7(y)
                        need_step6_n = True
                    elif resume_subtr_tropo == 'y':
                        # Resume from step6(y), then continue with step7(y)
                        need_step6_y = True
                elif resume_step == 7:
                    if resume_subtr_tropo == 'n':
                        # Resume from step7(n), then continue with step6(y) -> step7(y)
                        need_step7_n = True
                    elif resume_subtr_tropo == 'y':
                        # Resume from step7(y), this is the last step
                        need_step7_y = True
                else:
                    # Not resuming from step 6/7, determine what needs to run
                    # Only set the FIRST step needed, others will be set sequentially
                    if not step7_n_complete:
                        # First pass not complete, start with step6(n) only
                        need_step6_n = True
                    else:
                        parms.load()
                        if _subtr_tropo_yes(parms.get('unwrap_needs_aps_pass2', 'n')):
                            need_step6_y = True
                
                # Track if we've completed the resume step (so we can continue with remaining steps)
                resume_step_completed = False
                
                # Run steps sequentially: step6(n) -> step7(n) -> step6(y) -> step7(y)
                # Continue running until no more steps are needed
                while True:
                    step_ran = False
                    
                    # Step 6 (first pass, without tropo)
                    if need_step6_n:
                        print("-> Running Step 6 (first pass, without tropo)...")
                        parms.set('subtr_tropo', 'n')
                        parms.save()
                        parms.load()
                        for patch_dir in patch_dirs:
                            stamps_step._save_left_off(patch_dir, 6, subtr_tropo='n')
                        stamps_step.run(6, 6, True, aps_flag=True)
                        stamps_step._aps_linear()
                        need_step6_n = False
                        need_step7_n = True  # Next step
                        if resume_step == 6 and resume_subtr_tropo == 'n':
                            resume_step_completed = True
                        step_ran = True
                    
                    # Step 7 (first pass, without tropo)
                    elif need_step7_n:
                        print("-> Running Step 7 (first pass, without tropo)...")
                        parms.set('subtr_tropo', 'n')
                        parms.save()
                        parms.load()
                        for patch_dir in patch_dirs:
                            stamps_step._save_left_off(patch_dir, 7, subtr_tropo='n')
                        stamps_step.run(7, 7, False)
                        need_step7_n = False
                        parms.load()
                        if _subtr_tropo_yes(parms.get('unwrap_needs_aps_pass2', 'n')):
                            need_step6_y = True  # APS second pass
                        if resume_step == 7 and resume_subtr_tropo == 'n':
                            resume_step_completed = True
                        step_ran = True
                    
                    # Step 6 (second pass, with tropo)
                    elif need_step6_y:
                        print("-> Running Step 6 (second pass, with tropo)...")
                        parms.set('subtr_tropo', 'y')
                        parms.save()
                        parms.load()
                        for patch_dir in patch_dirs:
                            stamps_step._save_left_off(patch_dir, 6, subtr_tropo='y')
                        stamps_step.run(6, 6, True)
                        need_step6_y = False
                        need_step7_y = True  # Next step
                        if resume_step == 6 and resume_subtr_tropo == 'y':
                            resume_step_completed = True
                        step_ran = True
                    
                    # Step 7 (second pass, with tropo)
                    elif need_step7_y:
                        print("-> Running Step 7 (second pass, with tropo)...")
                        parms.set('subtr_tropo', 'y')
                        parms.save()
                        parms.load()
                        for patch_dir in patch_dirs:
                            stamps_step._save_left_off(patch_dir, 7, subtr_tropo='y')
                        stamps_step.run(7, 7, True)
                        need_step7_y = False
                        if resume_step == 7 and resume_subtr_tropo == 'y':
                            resume_step_completed = True
                        step_ran = True
                    
                    # If no step ran, break the loop
                    if not step_ran:
                        break
        # stamps_step.run(8, 8, True)  # Step 8 if needed
        
        # Verify both passes are complete before allowing export GIS
        # Check completion status at the end of processing
        # left-off.txt existence indicates whether we're still mid-processing
        both_passes_complete = False
        
        # Check if left-off.txt still exists (indicates processing not fully complete)
        # If it doesn't exist, processing completed and we can check export GIS readiness
        left_off_still_exists = False
        if patch_dirs:
            first_patch = patch_dirs[0]
            saved_patch_dir, saved_step, saved_subtr_tropo = stamps_step._load_left_off(first_patch)
            if saved_step > 0:
                left_off_still_exists = True
        
        # Only verify completion if left-off.txt doesn't exist (processing completed)
        # OR if we've completed all steps in this run (left-off.txt will be cleared)
        # This ensures the check works correctly with resume functionality
        if not left_off_still_exists and patch_dirs:
            first_patch = patch_dirs[0]
            psver = stamps_step.psver
            
            parms.load()
            need_aps_pass2 = _subtr_tropo_yes(parms.get('unwrap_needs_aps_pass2', 'n'))
            step7_scla = os.path.join(current_result, first_patch, f'step7/scla{psver}.mat')
            step7_scla_sb = os.path.join(current_result, first_patch, f'step7/scla_sb{psver}.mat')
            first_pass_completed = os.path.exists(step7_scla) or os.path.exists(step7_scla_sb)
            step7_scla_smooth = os.path.join(current_result, first_patch, f'step7/scla_smooth{psver}.mat')
            step7_scla_smooth_sb = os.path.join(current_result, first_patch, f'step7/scla_smooth_sb{psver}.mat')
            second_pass_completed = (
                os.path.exists(step7_scla_smooth) or os.path.exists(step7_scla_smooth_sb)
            )
            if need_aps_pass2:
                both_passes_complete = (
                    first_pass_completed and second_pass_completed and not left_off_still_exists
                )
            else:
                both_passes_complete = first_pass_completed and not left_off_still_exists
            
            if both_passes_complete:
                print("-> Export GIS can now proceed.")
            else:
                if not first_pass_completed:
                    print("-> Warning: Unwrap (step6+step7) not completed. Export GIS should wait.")
                elif need_aps_pass2 and not second_pass_completed:
                    print("-> Warning: APS second pass (step6(y)+step7(y)) not completed. Export GIS should wait.")
                if need_aps_pass2:
                    print("-> IMPORTANT: With subtr_tropo=y, finish BOTH unwrap passes before export GIS.")
                # single-pass: no extra message
        elif left_off_still_exists:
            # left-off.txt still exists, meaning processing is not fully complete yet
            # This happens when resuming or when processing was interrupted
            pass
        
    except Exception as e:
        import traceback
        print(f"-> ERROR: StaMPS flow failed: {e}")
        print(f"-> Traceback: {traceback.format_exc()}")
        raise  # Re-raise to ensure error is visible

if __name__ == "__main__":
    run_normal()