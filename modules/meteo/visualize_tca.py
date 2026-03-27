#!/usr/bin/env python3
"""
Visualize APS phase layers from a real ``tca*.mat`` using the same ``_ps_plot_tca``
mapping as StaMPS. Writes PNGs you can open in an image viewer.

Usage (repo root)::

  python -m modules.meteo.visualize_tca
  python -m modules.meteo.visualize_tca results/.../step6/tca2.mat --out D:/aps_out
  python -m modules.meteo.visualize_tca --raw-only --ifg 0,mean

Default output (no ``--out``): ``<patch>/img_results/aps_tca_viz`` (not under ``step6/``;
``aps_sweep_*`` dirs are reserved for :mod:`modules.meteo.sweep`).

Lon/lat maps: reads ``step4/ps{N}.mat`` (same ``N`` as ``tca{N}.mat`` in the patch) and
writes extra ``*_ll_ifg*.png`` scatter plots (colour = phase). Override with ``--ps``.
Use ``--no-lonlat`` to skip.

With full project deps, uses ``StaMPSStep._ps_plot_tca`` (same as unwrap). If ``flow`` cannot
be imported (minimal venv), falls back to plotting every ``ph_tropo*`` / ``K_tropo*`` array
in the file so you still get PNGs.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from typing import Any, List, Optional, Type, Union

import numpy as np

from modules.meteo.paths import repo_root

_REPO = str(repo_root())
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import scipy.io as sio  # noqa: E402

DEFAULT_METHODS = ("a_l", "a_era5", "a_era5-h", "a_era5-w", "a_e", "a_eh", "a_ew")


def _try_stamps_step() -> Optional[Type[Any]]:
    try:
        from modules.python.s1.stamps.flow import StaMPSStep

        return StaMPSStep
    except ImportError as e:
        print(f"  (StaMPS flow not importable — raw MAT layers only: {e})")
        return None


def _default_mat_path() -> str | None:
    pattern = os.path.join(_REPO, "results", "**", "step6", "tca*.mat")
    found = sorted(glob.glob(pattern, recursive=True))
    return found[0] if found else None


def _find_mat(path: str | None) -> str:
    if path and os.path.isfile(path):
        return os.path.abspath(path)
    d = _default_mat_path()
    if d:
        return d
    raise FileNotFoundError(
        "No tca*.mat given and none found under results/**/step6/. "
        "Pass --mat path/to/step6/tca2.mat"
    )


def infer_ps_mat_from_tca(tca_path: str) -> str | None:
    """``.../step6/tca{N}.mat`` → ``.../step4/ps{N}.mat`` if that file exists."""
    base = os.path.basename(tca_path)
    m = re.match(r"tca(\d+)\.mat$", base, re.I)
    if not m:
        return None
    ver = m.group(1)
    patch_dir = os.path.dirname(os.path.dirname(os.path.abspath(tca_path)))
    p = os.path.join(patch_dir, "step4", f"ps{ver}.mat")
    return p if os.path.isfile(p) else None


def load_lonlat_ps(ps_path: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(lon, lat)`` each shape ``(n_ps,)`` from ``ps*.mat``."""
    d = sio.loadmat(ps_path)
    if "lonlat" not in d:
        return None
    ll = np.asarray(d["lonlat"], dtype=np.float64)
    if ll.ndim != 2 or ll.shape[1] < 2:
        return None
    lon = np.squeeze(ll[:, 0])
    lat = np.squeeze(ll[:, 1])
    return lon, lat


IfgCol = Union[int, str]


def parse_ifg_spec(spec: str, n_ifg: int) -> List[IfgCol]:
    """e.g. ``0,-1,mean`` → column indices + optional temporal mean."""
    out: List[IfgCol] = []
    for part in spec.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part == "mean":
            out.append("mean")
            continue
        idx = int(part)
        if idx < 0:
            idx = n_ifg + idx
        out.append(idx)
    return out if out else [0]


def _save_lonlat_scatter(
    out_png: str,
    lon: np.ndarray,
    lat: np.ndarray,
    z: np.ndarray,
    *,
    title: str,
    vmin: float,
    vmax: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sc = ax.scatter(
        lon,
        lat,
        c=z,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        s=0.7,
        alpha=0.9,
        linewidths=0,
    )
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="phase (rad)")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def write_lonlat_maps(
    out_dir: str,
    base: str,
    stem: str,
    arr: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    ifg_spec: str,
    *,
    scatter_max: int | None = None,
) -> list[str]:
    """Scatter lon–lat coloured by phase for selected IFG columns or temporal mean."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        return []
    n_ps, n_ifg = arr.shape
    if lon.size != n_ps or lat.size != n_ps:
        print(
            f"  skip lon-lat for {stem}: len(lon,lat)={lon.size} != n_ps={n_ps}"
        )
        return []
    if n_ifg < 1:
        return []
    if scatter_max is not None and n_ps > scatter_max:
        rng = np.random.default_rng(0)
        ix = rng.choice(n_ps, size=scatter_max, replace=False)
        lon = lon[ix]
        lat = lat[ix]
        arr = arr[ix, :]
        n_ps = scatter_max
    cols = parse_ifg_spec(ifg_spec, n_ifg)
    written: list[str] = []
    for c in cols:
        if c == "mean":
            z = np.nanmean(arr, axis=1)
            tag = "mean"
        else:
            ci = int(c)
            if ci < 0 or ci >= n_ifg:
                print(f"  skip ifg {ci} (valid 0..{n_ifg - 1})")
                continue
            z = arr[:, ci]
            tag = f"ifg{ci}"
        finite = z[np.isfinite(z)]
        vmax = np.nanpercentile(np.abs(finite), 99) if finite.size else 1.0
        vmax = float(max(vmax, 1e-12))
        fn = os.path.join(out_dir, f"{base}_{stem}_ll_{tag}.png")
        _save_lonlat_scatter(
            fn,
            lon,
            lat,
            z,
            title=f"{stem} lon/lat ({tag})",
            vmin=-vmax,
            vmax=vmax,
        )
        written.append(fn)
        print(f"  wrote {fn}")
    return written


def _save_array_figure(
    out_png: str,
    arr: np.ndarray,
    title: str,
) -> None:
    arr = np.asarray(arr, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(11, 4))
    if arr.ndim == 2:
        vmax = np.nanpercentile(np.abs(arr), 99) if np.any(np.isfinite(arr)) else 1.0
        vmax = float(max(vmax, 1e-12))
        im = ax.imshow(
            arr.T,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xlabel("PS index")
        ax.set_ylabel("IFG / date index")
    else:
        ax.plot(arr.ravel(), lw=0.6)
        ax.set_xlabel("index")
        ax.set_ylabel("phase (rad)")

    finite = arr[np.isfinite(arr)]
    st = ""
    if finite.size:
        st = f" mean={np.nanmean(finite):.4g} std={np.nanstd(finite):.4g}"
    ax.set_title(f"{title} shape={arr.shape}{st}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def visualize_tca_mat_raw(
    mat_path: str,
    out_dir: str,
    *,
    lon: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    ifg_spec: str = "0,mean",
    scatter_max: int | None = None,
) -> list[str]:
    """Plot every ``ph_tropo*`` / ``K_tropo*`` variable (no StaMPS import)."""
    os.makedirs(out_dir, exist_ok=True)
    aps = sio.loadmat(mat_path)
    base = os.path.splitext(os.path.basename(mat_path))[0]
    written: list[str] = []
    keys = [k for k in sorted(aps.keys()) if not k.startswith("__")]
    for k in keys:
        if not (k.startswith("ph_tropo") or k.startswith("K_tropo")):
            continue
        try:
            arr = np.asarray(aps[k], dtype=np.float64)
        except Exception:
            continue
        if arr.size == 0:
            continue
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in k)
        out_png = os.path.join(out_dir, f"{base}_raw_{safe}.png")
        _save_array_figure(out_png, arr, title=f"RAW {k}")
        written.append(out_png)
        print(f"  wrote {out_png}")
        if lon is not None and lat is not None:
            written.extend(
                write_lonlat_maps(
                    out_dir,
                    base,
                    f"raw_{safe}",
                    arr,
                    lon,
                    lat,
                    ifg_spec,
                    scatter_max=scatter_max,
                )
            )
    return written


def visualize_tca_mat(
    mat_path: str,
    out_dir: str,
    methods: tuple[str, ...] = DEFAULT_METHODS,
    *,
    raw_only: bool = False,
    lon: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    ifg_spec: str = "0,mean",
    scatter_max: int | None = None,
) -> list[str]:
    """
    Load ``tca`` MAT: prefer ``_ps_plot_tca`` per method; else or additionally raw layers.

    Returns list of written PNG paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    aps = sio.loadmat(mat_path)
    written: list[str] = []
    base = os.path.splitext(os.path.basename(mat_path))[0]

    StaMPSStep = None if raw_only else _try_stamps_step()

    if StaMPSStep is not None:
        for method in methods:
            try:
                corr, label, flg = StaMPSStep._ps_plot_tca(None, aps, method)
            except (KeyError, ValueError) as e:
                print(f"  skip {method!r}: {e}")
                continue
            arr = np.asarray(corr, dtype=np.float64)
            safe = (
                method.replace("/", "_")
                .replace("\\", "_")
                .replace(" ", "_")
                .replace("+", "_")
            )
            out_png = os.path.join(out_dir, f"{base}_{safe}.png")
            title = f"{method}{label} flag={flg}"
            _save_array_figure(out_png, arr, title=title)
            written.append(out_png)
            print(f"  wrote {out_png}")
            if lon is not None and lat is not None:
                written.extend(
                    write_lonlat_maps(
                        out_dir,
                        base,
                        safe,
                        arr,
                        lon,
                        lat,
                        ifg_spec,
                        scatter_max=scatter_max,
                    )
                )
    else:
        written.extend(
            visualize_tca_mat_raw(
                mat_path,
                out_dir,
                lon=lon,
                lat=lat,
                ifg_spec=ifg_spec,
                scatter_max=scatter_max,
            )
        )

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot APS layers from tca*.mat (real data)")
    ap.add_argument(
        "mat",
        nargs="?",
        default=None,
        help="Path to step6/tca*.mat (default: first under results/**/step6/)",
    )
    ap.add_argument(
        "--out",
        "-o",
        default=None,
        help="Output folder for PNGs (default: <mat_dir>/aps_visual/)",
    )
    ap.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated tropo_method strings (default: ERA5 + linear set)",
    )
    ap.add_argument(
        "--raw-only",
        action="store_true",
        help="Only plot ph_tropo*/K_tropo* arrays (no flow import)",
    )
    ap.add_argument(
        "--also-raw",
        action="store_true",
        help="After StaMPS methods, also write raw layer PNGs",
    )
    ap.add_argument(
        "--ps",
        default=None,
        help="Path to step4/ps{N}.mat (default: infer from tca path)",
    )
    ap.add_argument(
        "--no-lonlat",
        action="store_true",
        help="Do not plot lon/lat scatter maps",
    )
    ap.add_argument(
        "--ifg",
        default="0,mean",
        help="IFG columns for lon/lat maps: indices and/or mean (e.g. 0,-1,mean)",
    )
    ap.add_argument(
        "--scatter-max",
        type=int,
        default=None,
        metavar="N",
        help="Subsample at most N PS for lon/lat scatter (faster for huge patches)",
    )
    args = ap.parse_args()

    mat_path = _find_mat(args.mat)
    mat_dir = os.path.dirname(mat_path)
    patch_root = os.path.dirname(mat_dir)
    out_dir = args.out or os.path.join(patch_root, "img_results", "aps_tca_viz")
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())

    lon: np.ndarray | None = None
    lat: np.ndarray | None = None
    if not args.no_lonlat:
        ps_path = args.ps or infer_ps_mat_from_tca(mat_path)
        if ps_path and os.path.isfile(ps_path):
            ll = load_lonlat_ps(ps_path)
            if ll is not None:
                lon, lat = ll
                print(f"PS (lon/lat): {ps_path}  n_ps={lon.size}")
            else:
                print(f"  (no lonlat in {ps_path})")
        elif args.ps:
            print(f"  (PS file not found: {args.ps})")

    print(f"MAT: {mat_path}")
    print(f"OUT: {out_dir}")
    written = visualize_tca_mat(
        mat_path,
        out_dir,
        methods=methods,
        raw_only=args.raw_only,
        lon=lon,
        lat=lat,
        ifg_spec=args.ifg,
        scatter_max=args.scatter_max,
    )
    if args.also_raw and not args.raw_only:
        sub = os.path.join(out_dir, "raw_layers")
        written.extend(
            visualize_tca_mat_raw(
                mat_path,
                sub,
                lon=lon,
                lat=lat,
                ifg_spec=args.ifg,
                scatter_max=args.scatter_max,
            )
        )
    print(f"Done. {len(written)} figure(s). Open the folder above in Explorer / viewer.")


if __name__ == "__main__":
    main()
