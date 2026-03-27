#!/usr/bin/env python3
"""
Compare **one IFG** of Step 6 unwrapped phase with **APS layers** from ``tca*.mat`` on lon/lat.

- ``step6/phuw{psver}.mat`` → ``ph_uw`` is the actual unwrap output from the last Step 6 run
  with ``subtr_tropo=y`` (APS path). It reflects **one** ``tropo_method`` chosen at run time.
- ``step6/tca{psver}.mat`` may contain several ``ph_tropo_*`` fields (linear, ERA5, …). This
  script plots **the same IFG column** for ``ph_uw`` and for every ``ph_tropo*`` layer present,
  so you can **see spatial patterns** side by side.

To obtain **different** ``ph_uw`` for each APS method you must re-run Step 6 after changing
``tropo_method`` / ``aps_method`` in parms and rebuilding TCA as needed — then compare
outputs from separate result folders with this script.

Usage (repo root)::

  python -m modules.meteo.compare_ifg results/.../process/PATCH_1 --ifg 0

``--ifg`` is **0-based** (IFG 1 in plots = ``--ifg 0``).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

from modules.meteo.paths import repo_root

_REPO = str(repo_root())
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import scipy.io as sio  # noqa: E402


def _find_default_patch() -> str | None:
    pattern = os.path.join(_REPO, "results", "**", "process", "PATCH_*")
    found = sorted(glob.glob(pattern))
    return found[0] if found else None


def _load_lonlat(patch_dir: str, psver: int) -> tuple[np.ndarray, np.ndarray]:
    uuw = os.path.join(patch_dir, "step6", "uw_phaseuw.mat")
    psf = os.path.join(patch_dir, "step4", f"ps{psver}.mat")
    if os.path.isfile(uuw):
        ll = sio.loadmat(uuw).get("lonlat")
    else:
        ll = sio.loadmat(psf)["lonlat"]
    ll = np.asarray(ll, dtype=np.float64)
    return np.squeeze(ll[:, 0]), np.squeeze(ll[:, 1])


def _subsample_mask(n: int, scatter_max: int | None, seed: int = 0) -> np.ndarray:
    if scatter_max is None or n <= scatter_max:
        return np.ones(n, dtype=bool)
    rng = np.random.default_rng(seed)
    ix = rng.choice(n, size=scatter_max, replace=False)
    m = np.zeros(n, dtype=bool)
    m[ix] = True
    return m


def _scatter_ax(
    ax,
    lon: np.ndarray,
    lat: np.ndarray,
    z: np.ndarray,
    title: str,
) -> None:
    z = np.asarray(z, dtype=np.float64).ravel()
    finite = z[np.isfinite(z)]
    vmax = np.nanpercentile(np.abs(finite), 99) if finite.size else 1.0
    vmax = float(max(vmax, 1e-12))
    sc = ax.scatter(
        lon,
        lat,
        c=z,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=0.5,
        alpha=0.9,
        linewidths=0,
    )
    plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    ax.set_xlabel("Lon")
    ax.set_ylabel("Lat")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9)


def compare_step6_ifg(
    patch_dir: str,
    *,
    ifg: int,
    psver: int = 2,
    scatter_max: int | None = None,
    out_png: str | None = None,
) -> str:
    patch_dir = os.path.abspath(patch_dir)
    phuw_path = os.path.join(patch_dir, "step6", f"phuw{psver}.mat")
    tca_path = os.path.join(patch_dir, "step6", f"tca{psver}.mat")

    if not os.path.isfile(phuw_path):
        raise FileNotFoundError(phuw_path)
    if not os.path.isfile(tca_path):
        raise FileNotFoundError(tca_path)

    ph_uw = np.asarray(sio.loadmat(phuw_path)["ph_uw"], dtype=np.float64)
    tca = sio.loadmat(tca_path)
    lon_full, lat_full = _load_lonlat(patch_dir, psver)
    n_ps = lon_full.size
    if ph_uw.shape[0] != n_ps:
        raise ValueError(f"ph_uw rows {ph_uw.shape[0]} != n_ps from lonlat {n_ps}")

    n_ifg = ph_uw.shape[1]
    if ifg < 0:
        ifg = n_ifg + ifg
    if ifg < 0 or ifg >= n_ifg:
        raise ValueError(f"ifg {ifg} out of range [0, {n_ifg - 1}]")

    mask = _subsample_mask(n_ps, scatter_max)
    lon = lon_full[mask]
    lat = lat_full[mask]

    aps_keys = [
        k
        for k in sorted(tca.keys())
        if not k.startswith("__")
        and k.startswith("ph_tropo")
        and isinstance(tca[k], np.ndarray)
    ]
    valid_aps: list[str] = []
    for key in aps_keys:
        arr = np.asarray(tca[key], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != n_ps or ifg >= arr.shape[1]:
            continue
        valid_aps.append(key)

    n_panels = 1 + len(valid_aps)
    n_cols = min(3, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.8 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    # Panel 0: unwrapped phase (step 6)
    _scatter_ax(
        axes_flat[0],
        lon,
        lat,
        ph_uw[mask, ifg],
        f"ph_uw Step6 (IFG {ifg + 1})  [runtime APS pass]",
    )

    for j, key in enumerate(valid_aps):
        arr = np.asarray(tca[key], dtype=np.float64)
        _scatter_ax(
            axes_flat[j + 1],
            lon,
            lat,
            arr[mask, ifg],
            f"tca {key}  (IFG col {ifg})",
        )

    for k in range(n_panels, len(axes_flat)):
        axes_flat[k].set_visible(False)

    fig.suptitle(
        f"{patch_dir}\nIFG index {ifg} (1-based IFG {ifg + 1})  |  ph_uw vs APS layers in tca",
        fontsize=10,
        y=1.02,
    )
    fig.tight_layout()
    if out_png is None:
        out_png = os.path.join(
            patch_dir,
            "img_results",
            f"step6_ifg{ifg + 1:03d}_phuw_vs_aps_ps{psver}.png",
        )
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step 6 ph_uw vs tca APS layers for one IFG (lon/lat scatter)"
    )
    ap.add_argument(
        "patch_dir",
        nargs="?",
        default=None,
        help="Path to .../process/PATCH_1 (default: first under results/**/process/PATCH_*)",
    )
    ap.add_argument("--ifg", type=int, default=0, help="IFG column index (0-based)")
    ap.add_argument("--psver", type=int, default=2)
    ap.add_argument(
        "--scatter-max",
        type=int,
        default=None,
        metavar="N",
        help="Random subsample N PS for plotting",
    )
    ap.add_argument("-o", "--out", default=None, help="Output PNG path")
    args = ap.parse_args()

    pd = args.patch_dir or _find_default_patch()
    if not pd or not os.path.isdir(pd):
        raise SystemExit("Give patch_dir or ensure results/**/process/PATCH_* exists")
    compare_step6_ifg(
        pd,
        ifg=args.ifg,
        psver=args.psver,
        scatter_max=args.scatter_max,
        out_png=args.out,
    )


if __name__ == "__main__":
    main()
