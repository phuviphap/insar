#!/usr/bin/env python3
"""Standalone plot generator for StaMPS processing results.

Usage:
    python plot_stamps.py plot <step> <project_name> [patch_dir]

    step  : 1  → Step 0/1: mean amplitude at PS candidates
            3  → Step 3 : phase at selected PS after CLAP filtering
            4  → Step 4 : phase at weeded PS
            5  → Step 5 : range-corrected and re-referenced phase
            6  → Step 6 : unwrapped phase per interferogram
            7  → Step 7 : PS velocity map

Examples:
    python plot_stamps.py plot 1 myproject
    python plot_stamps.py plot 3 myproject PATCH_1
    python plot_stamps.py plot 5 myproject
    python plot_stamps.py plot 7 myproject

Notes:
    - Steps 6 and 7 are also called automatically by flow.py after processing.
    - Step 7 requires step 7 to have been run first (reads from step7/ps_plot_v-dao.mat).
"""
import argparse
import glob
import os
import sys
from math import ceil, sqrt

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
sys.path.append(project_path)

from config.parser import ConfigParser


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_work_dir(project_name):
    """Return the process directory for a project from config."""
    config_path = os.path.join(project_path, 'config', 'config.json')
    cp = ConfigParser(config_path)
    config = cp.get_project_config(project_name)
    base = config['processing_parameters']['current_result']
    if not (base.endswith('/process') or base.endswith('\\process')):
        return os.path.join(base, 'process')
    return base


def _get_patch_dirs(work_dir, patch_dir_arg=None):
    """Return list of patch directory names to process."""
    if patch_dir_arg:
        return [patch_dir_arg]
    input_dir = work_dir.replace('\\process', '\\input').replace('/process', '/input')
    patch_list = os.path.join(input_dir, 'patch.list')
    if os.path.exists(patch_list):
        with open(patch_list) as f:
            return [line.strip() for line in f if line.strip()]
    return [os.path.basename(d) for d in sorted(glob.glob(os.path.join(work_dir, 'PATCH_*')))]


def _get_psver(work_dir, patch_dir, default=2):
    """Read psver from psver.mat, fall back to default."""
    psver_file = os.path.join(work_dir, patch_dir, 'psver.mat')
    if os.path.exists(psver_file):
        try:
            return int(sio.loadmat(psver_file)['psver'].flatten()[0])
        except Exception:
            pass
    return default


def _load_forced_mask_ps_mat(ps_mat_path, n_expected):
    """Return boolean (n_expected,) from ps*.mat forced_tag, or None."""
    if not os.path.exists(ps_mat_path):
        return None
    try:
        d = sio.loadmat(ps_mat_path)
        if 'forced_tag' not in d:
            return None
        ft = np.asarray(d['forced_tag'], dtype=np.float64).reshape(-1)
        if ft.size != n_expected:
            return None
        # Align with flow: any non-zero finite value marks a forced PS
        return np.isfinite(ft) & (ft != 0)
    except Exception:
        return None


def _forced_mask_matching_lonlat(work_dir, patch_dir, n_lonlat, context='plot'):
    """Pick step4/ps*.mat whose forced_tag length matches lonlat (try ps2.mat first like flow step 7).

    Returns:
        (mask, path_used) or (None, None) if no usable forced_tag.
    """
    step4 = os.path.join(work_dir, patch_dir, 'step4')
    candidates = []
    p2 = os.path.join(step4, 'ps2.mat')
    if p2 not in candidates:
        candidates.append(p2)
    v = _get_psver(work_dir, patch_dir, default=2)
    pv = os.path.join(step4, f'ps{v}.mat')
    if pv not in candidates:
        candidates.append(pv)
    for path in sorted(glob.glob(os.path.join(step4, 'ps*.mat'))):
        if path not in candidates:
            candidates.append(path)
    last_reason = None
    for p in candidates:
        if not os.path.exists(p):
            continue
        try:
            d = sio.loadmat(p)
        except Exception as e:
            last_reason = f'{os.path.basename(p)}: read error {e}'
            continue
        if 'forced_tag' not in d:
            last_reason = f'{os.path.basename(p)}: no forced_tag field'
            continue
        n_ft = int(np.asarray(d['forced_tag']).size)
        if n_ft != n_lonlat:
            last_reason = (
                f'{os.path.basename(p)}: forced_tag length {n_ft} != plot stack {n_lonlat}'
            )
            continue
        m = _load_forced_mask_ps_mat(p, n_lonlat)
        if m is None:
            continue
        nf = int(np.sum(m))
        print(f"   [{patch_dir}] {context}: forced overlay from {os.path.basename(p)} ({nf} points)")
        return m, p
    if last_reason:
        print(f"   [{patch_dir}] {context}: no forced overlay — {last_reason}")
    else:
        print(
            f"   [{patch_dir}] {context}: no forced overlay — "
            f"no step4/ps*.mat with matching forced_tag"
        )
    return None, None


def _scatter_forced_outline(ax, lonlat, forced_mask, **kwargs):
    """Overlay high-contrast markers on forced (points.csv) PS for QA plots."""
    if forced_mask is None or not np.any(forced_mask):
        return
    flon = lonlat[forced_mask, 0]
    flat = lonlat[forced_mask, 1]
    kw = dict(
        s=70,
        facecolors='#FF00FF',
        edgecolors='yellow',
        linewidths=1.2,
        alpha=0.9,
        zorder=25,
        marker='o',
        label='Forced PS (points.csv)',
        rasterized=False,
    )
    kw.update(kwargs)
    ax.scatter(flon, flat, **kw)


def _phase_subplots(phases, lonlats, titles, out_file, s=1):
    """Save a grid of wrapped-phase scatter subplots."""
    n = len(phases)
    n_rows = int(ceil(sqrt(n)))
    n_cols = int(ceil(n / n_rows))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10 * n_cols, 6 * n_rows))
    axes_flat = np.array(axes).flatten()
    for i, (ph_i, ll_i, title_i) in enumerate(zip(phases, lonlats, titles)):
        sc = axes_flat[i].scatter(ll_i[:, 0], ll_i[:, 1], c=ph_i,
                                  cmap='hsv', vmin=-np.pi, vmax=np.pi, s=s)
        plt.colorbar(sc, ax=axes_flat[i], label='Phase (rad)')
        axes_flat[i].set_xlabel('Longitude')
        axes_flat[i].set_ylabel('Latitude')
        axes_flat[i].set_title(title_i)
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    plt.savefig(out_file)
    plt.close()


# ── Step 0/1 ──────────────────────────────────────────────────────────────────

def plot_step1(work_dir, patch_dirs):
    """Step 0/1: mean amplitude at PS candidate points (scatter on lon/lat)."""
    input_dir = work_dir.replace('\\process', '\\input').replace('/process', '/input')
    len_file = os.path.join(input_dir, 'len.txt')
    width_file = os.path.join(input_dir, 'width.txt')

    if not (os.path.exists(len_file) and os.path.exists(width_file)):
        print(f"   [step1] Missing len.txt or width.txt in {input_dir}")
        return

    img_len = int(open(len_file).read())
    width = int(open(width_file).read())

    for patch_dir in patch_dirs:
        amp_file = os.path.join(work_dir, patch_dir, 'mean_amp.flt')
        ij_file = os.path.join(work_dir, patch_dir, 'pscands.1.ij')
        ll_file = os.path.join(work_dir, patch_dir, 'pscands.1.ll')
        out_file = os.path.join(work_dir, patch_dir, 'img_results', '0_mean_amp.png')

        if not os.path.exists(amp_file):
            print(f"   [{patch_dir}] mean_amp.flt not found, skipping")
            continue

        with open(amp_file, 'rb') as f:
            data = np.frombuffer(f.read(img_len * width * 4), dtype=np.float32).reshape(img_len, width)

        idx = np.atleast_2d(np.loadtxt(ij_file, dtype=int))

        try:
            lonlat = np.loadtxt(ll_file, dtype=np.float32).reshape(-1, 2)
        except Exception:
            lonlat = np.frombuffer(open(ll_file, 'rb').read(), dtype='>f4').reshape(-1, 2)

        with np.errstate(divide='ignore', invalid='ignore'):
            amp_values = np.log(data[idx[:, 1] - 1, idx[:, 2] - 1])

        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.scatter(lonlat[:, 0], lonlat[:, 1], c=amp_values, cmap='gray', s=1)
        plt.colorbar(label='Log Amplitude')
        plt.title('Mean Amplitude at PS Candidate Points')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.savefig(out_file)
        plt.close()
        print(f"   [{patch_dir}] Saved: {out_file}")


# ── Step 1b: all-IFG phase (optional, heavy) ─────────────────────────────────

def plot_step1_ifgs(work_dir, patch_dirs):
    """Step 1: phase of ALL interferograms at PS candidates (optional, slow for many IFGs)."""
    for patch_dir in patch_dirs:
        psver = _get_psver(work_dir, patch_dir, default=1)
        ps_file = os.path.join(work_dir, patch_dir, f'step1/ps{psver}.mat')
        ph_file = os.path.join(work_dir, patch_dir, f'step1/ph{psver}.mat')
        out_file = os.path.join(work_dir, patch_dir, 'img_results', '1_phase_all_ifgs.png')

        if not os.path.exists(ps_file) or not os.path.exists(ph_file):
            print(f"   [{patch_dir}] step1 mat files not found, skipping")
            continue

        lonlat = sio.loadmat(ps_file)['lonlat']
        ph = sio.loadmat(ph_file)['ph']
        n_ifg = ph.shape[1]

        phases = [np.angle(ph[:, i]) for i in range(n_ifg)]
        lonlats = [lonlat] * n_ifg
        titles = [f'Interferogram {i + 1}' for i in range(n_ifg)]

        _phase_subplots(phases, lonlats, titles, out_file, s=1)
        print(f"   [{patch_dir}] Saved: {out_file}")


# ── Step 3 ────────────────────────────────────────────────────────────────────

def plot_step3(work_dir, patch_dirs):
    """Step 3: wrapped phase at selected PS after CLAP filtering."""
    for patch_dir in patch_dirs:
        psver = _get_psver(work_dir, patch_dir, default=1)
        select_file = os.path.join(work_dir, patch_dir, f'step3/select{psver}.mat')
        ps_file = os.path.join(work_dir, patch_dir, f'step1/ps{psver}.mat')

        if not os.path.exists(select_file):
            print(f"   [{patch_dir}] {select_file} not found, skipping")
            continue

        selected = sio.loadmat(select_file)
        ix = selected['ix'][0]
        ph_patch2 = selected['ph_patch2']
        lonlat = sio.loadmat(ps_file)['lonlat']

        n_ifg = ph_patch2.shape[1]
        phases, lonlats, titles = [], [], []
        for i in range(n_ifg):
            valid = ~np.isnan(ph_patch2[:, i]) & (ph_patch2[:, i] != 0)
            phases.append(np.angle(ph_patch2[valid, i]))
            lonlats.append(lonlat[ix[valid]])
            titles.append(f'Interferogram {i + 1}')

        out_file = os.path.join(work_dir, patch_dir, f'img_results/3_ps_select_{psver}.png')
        _phase_subplots(phases, lonlats, titles, out_file, s=10)
        print(f"   [{patch_dir}] Saved: {out_file}")


# ── Step 4 ────────────────────────────────────────────────────────────────────

def plot_step4(work_dir, patch_dirs):
    """Step 4: wrapped phase at weeded PS."""
    for patch_dir in patch_dirs:
        psver = _get_psver(work_dir, patch_dir, default=2)
        ph_file = os.path.join(work_dir, patch_dir, f'step4/ph{psver}.mat')
        ps_file = os.path.join(work_dir, patch_dir, f'step4/ps{psver}.mat')

        if not os.path.exists(ph_file):
            print(f"   [{patch_dir}] {ph_file} not found, skipping")
            continue

        ph = sio.loadmat(ph_file)['ph']
        lonlat = sio.loadmat(ps_file)['lonlat']

        n_ifg = ph.shape[1]
        phases = [np.angle(ph[:, i]) for i in range(n_ifg)]
        lonlats = [lonlat] * n_ifg
        titles = [f'Interferogram {i + 1}' for i in range(n_ifg)]

        out_file = os.path.join(work_dir, patch_dir, f'img_results/4_ps_ph_{psver}.png')
        _phase_subplots(phases, lonlats, titles, out_file)
        print(f"   [{patch_dir}] Saved: {out_file}")


# ── Step 5 ────────────────────────────────────────────────────────────────────

def plot_step5(work_dir, patch_dirs):
    """Step 5: phase merge (step4 output) + range-corrected and re-referenced phase."""
    for patch_dir in patch_dirs:
        psver = _get_psver(work_dir, patch_dir, default=2)

        # --- 5_ps_ph_merge: wrapped phase from step4 output (input to step5) ---
        ph_file = os.path.join(work_dir, patch_dir, f'step4/ph{psver}.mat')
        ps_file = os.path.join(work_dir, patch_dir, f'step4/ps{psver}.mat')
        if os.path.exists(ph_file) and os.path.exists(ps_file):
            ph = sio.loadmat(ph_file)['ph']
            lonlat = sio.loadmat(ps_file)['lonlat']
            n_ifg = ph.shape[1]
            phases = [np.angle(ph[:, i]) for i in range(n_ifg)]
            lonlats = [lonlat] * n_ifg
            titles = [f'Interferogram {i + 1}' for i in range(n_ifg)]
            out_file = os.path.join(work_dir, patch_dir, f'img_results/5_ps_ph_merge_{psver}.png')
            _phase_subplots(phases, lonlats, titles, out_file)
            print(f"   [{patch_dir}] Saved: {out_file}")

        rc_file = os.path.join(work_dir, patch_dir, f'step5/rc{psver}.mat')

        if not os.path.exists(rc_file):
            print(f"   [{patch_dir}] {rc_file} not found, skipping")
            continue

        rc = sio.loadmat(rc_file)
        lonlat = sio.loadmat(ps_file)['lonlat']

        for key, prefix in [('ph_rc', '5_ps_ph_rc'), ('ph_reref', '5_ps_ph_reref')]:
            if key not in rc:
                continue
            ph = rc[key]
            n_ifg = ph.shape[1]
            phases = [np.angle(ph[:, i]) for i in range(n_ifg)]
            lonlats = [lonlat] * n_ifg
            titles = [f'Interferogram {i + 1}' for i in range(n_ifg)]
            out_file = os.path.join(work_dir, patch_dir, f'img_results/{prefix}_{psver}.png')
            _phase_subplots(phases, lonlats, titles, out_file)
            print(f"   [{patch_dir}] Saved: {out_file}")


# ── Step 6 (mandatory) ────────────────────────────────────────────────────────

def plot_step6(work_dir, patch_dirs):
    """Step 6: unwrapped phase per interferogram."""
    for patch_dir in patch_dirs:
        psver = _get_psver(work_dir, patch_dir, default=2)
        uw_file = os.path.join(work_dir, patch_dir, f'step6/phuw{psver}.mat')
        uuw_file = os.path.join(work_dir, patch_dir, 'step6/uw_phaseuw.mat')
        ps_file = os.path.join(work_dir, patch_dir, f'step4/ps{psver}.mat')
        out_file = os.path.join(work_dir, patch_dir, f'img_results/6_ps_ph_uw_{psver}.png')

        if not os.path.exists(uw_file):
            print(f"   [{patch_dir}] {uw_file} not found, skipping")
            continue

        ph_uw = sio.loadmat(uw_file)['ph_uw']
        if os.path.exists(uuw_file):
            lonlat = sio.loadmat(uuw_file)['lonlat']
        else:
            lonlat = sio.loadmat(ps_file)['lonlat']

        n_ifg = ph_uw.shape[1]
        n_rows = int(ceil(sqrt(n_ifg)))
        n_cols = int(ceil(n_ifg / n_rows))

        print(f"   [{patch_dir}] Generating step 6 overview plot ({n_ifg} IFGs)...")
        forced_full, _ = _forced_mask_matching_lonlat(
            work_dir, patch_dir, lonlat.shape[0], context='step6'
        )
        # Use smaller per-subplot size to avoid multi-hundred-megapixel images for large datasets
        subplot_w, subplot_h = 3, 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(subplot_w * n_cols, subplot_h * n_rows))
        axes_flat = np.array(axes).flatten()
        # Subsample points if dataset is large to keep render time manageable
        n_pts = lonlat.shape[0]
        max_pts = 20000
        if n_pts > max_pts:
            step_pts = n_pts // max_pts
            subs_mask = np.zeros(n_pts, dtype=bool)
            subs_mask[::step_pts] = True
            if forced_full is not None:
                subs_mask |= forced_full
            lon_plot = lonlat[subs_mask, 0]
            lat_plot = lonlat[subs_mask, 1]
            ph_plot = ph_uw[subs_mask, :]
            forced_plot = forced_full[subs_mask] if forced_full is not None else None
        else:
            lon_plot, lat_plot, ph_plot = lonlat[:, 0], lonlat[:, 1], ph_uw
            forced_plot = forced_full
        for i in range(n_ifg):
            sc = axes_flat[i].scatter(lon_plot, lat_plot, c=ph_plot[:, i],
                                      cmap='jet', s=0.5, rasterized=True)
            if forced_plot is not None and np.any(forced_plot):
                _scatter_forced_outline(
                    axes_flat[i],
                    np.column_stack((lon_plot, lat_plot)),
                    forced_plot,
                    s=18,
                    linewidths=0.7,
                )
            axes_flat[i].set_title(f'IFG {i + 1}', fontsize=6)
            axes_flat[i].tick_params(labelsize=4)
            axes_flat[i].set_aspect('equal', adjustable='box')
        for j in range(n_ifg, len(axes_flat)):
            axes_flat[j].set_visible(False)
        plt.tight_layout()
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        plt.savefig(out_file, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"   [{patch_dir}] Saved: {out_file}")


# ── Step 7 (mandatory) ────────────────────────────────────────────────────────

def plot_step7(work_dir, patch_dirs):
    """Step 7: PS velocity map.

    Loads pre-computed v_dao from step7/ps_plot_v-dao.mat (written by _ps_plot_v_dao in flow.py).
    Magenta markers: forced PS from points.csv (forced_tag in step4/ps*.mat). Tries ps2.mat first
    to match flow._stamps_7 / _ps_plot_v_dao, then other step4/ps*.mat if lengths match lonlat.
    """
    for patch_dir in patch_dirs:
        v_file = os.path.join(work_dir, patch_dir, 'step7/ps_plot_v-dao.mat')
        uuw_file = os.path.join(work_dir, patch_dir, 'step6/uw_phaseuw.mat')
        out_file = os.path.join(work_dir, patch_dir, 'img_results/7_v_dao.png')

        if not os.path.exists(v_file):
            print(f"   [{patch_dir}] step7/ps_plot_v-dao.mat not found — run step 7 first")
            continue
        if not os.path.exists(uuw_file):
            print(f"   [{patch_dir}] step6/uw_phaseuw.mat not found, skipping")
            continue

        v_dao = sio.loadmat(v_file)['ph_disp'].ravel()
        lonlat = sio.loadmat(uuw_file)['lonlat']
        n = lonlat.shape[0]
        if v_dao.size != n:
            print(f"   [{patch_dir}] step7: v_dao length {v_dao.size} != lonlat rows {n}, skipping forced overlay")
            forced_mask = None
        else:
            forced_mask, _ = _forced_mask_matching_lonlat(work_dir, patch_dir, n, context='step7')

        fig, ax = plt.subplots(figsize=(24, 12))
        sc = ax.scatter(
            lonlat[:, 0], lonlat[:, 1], c=v_dao, cmap='jet_r', s=1, rasterized=True, zorder=1,
        )
        if forced_mask is not None and np.any(forced_mask):
            # Forced markers: use step4/ps2 lon/lat (survey from points.csv when forced_survey.ll was used)
            ll_mark = np.asarray(lonlat, dtype=float).copy()
            try:
                p2p = os.path.join(work_dir, patch_dir, 'step4/ps2.mat')
                if os.path.exists(p2p):
                    ps2x = sio.loadmat(p2p)
                    if 'lonlat' in ps2x:
                        ll2 = np.asarray(ps2x['lonlat'], dtype=float)
                        if ll2.shape[0] == n and ll2.shape[1] >= 2:
                            ll_mark[forced_mask] = ll2[forced_mask, :2]
            except Exception:
                pass
            _scatter_forced_outline(ax, ll_mark, forced_mask)
        plt.colorbar(sc, ax=ax, label='Velocity (mm/yr)')
        if forced_mask is not None and np.any(forced_mask):
            h, lab = ax.get_legend_handles_labels()
            by = dict(zip(lab, h))
            ax.legend(by.values(), by.keys(), loc='upper right', fontsize=10)
        ax.set_title('PS Velocity Map')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.grid(True)
        fig.tight_layout()
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        fig.savefig(out_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"   [{patch_dir}] Saved: {out_file}")


# ── Dispatch ──────────────────────────────────────────────────────────────────

PLOT_FUNCS = {
    1:  plot_step1,        # mean amplitude (fast)
    11: plot_step1_ifgs,   # all-IFG phase (slow, use when needed)
    3:  plot_step3,
    4:  plot_step4,
    5:  plot_step5,
    6:  plot_step6,
    7:  plot_step7,
}


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='StaMPS result plotter',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('action', choices=['plot'], help='Action (currently only "plot")')
    parser.add_argument(
        'step', type=int, choices=[1, 11, 3, 4, 5, 6, 7],
        help='Step to plot: 1=mean_amp, 11=all-IFG phase (slow), 3=ps_select, '
             '4=ps_weed, 5=correct_phase, 6=unwrap, 7=velocity',
    )
    parser.add_argument('project_name', help='Project name as defined in config.json')
    parser.add_argument(
        'patch_dir', nargs='?', default=None,
        help='Optional: specific patch directory (e.g. PATCH_1). Default: all patches.',
    )
    args = parser.parse_args()

    work_dir = _get_work_dir(args.project_name)
    patch_dirs = _get_patch_dirs(work_dir, args.patch_dir)

    if not patch_dirs:
        print(f"No patch directories found in {work_dir}")
        sys.exit(1)

    print(f"-> Plotting step {args.step} for project '{args.project_name}'")
    print(f"   work_dir : {work_dir}")
    print(f"   patches  : {patch_dirs}")

    PLOT_FUNCS[args.step](work_dir, patch_dirs)
