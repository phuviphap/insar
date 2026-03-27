#!/usr/bin/env python3
"""
Compare statistics of APS phase layers in ``tca*.mat`` for different methods.

Usage (from repo root)::

  python -m modules.meteo.compare_tca_stats path/to/step6/tca2.mat

Optionally pass multiple ``.mat`` files to compare side-by-side.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import scipy.io as sio

from modules.meteo.paths import repo_root

_REPO = str(repo_root())
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from modules.python.s1.stamps.flow import StaMPSStep  # noqa: E402


def _stats(name: str, arr: np.ndarray) -> str:
    a = np.asarray(arr, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return f"{name}: empty"
    return f"{name}: n={a.size} mean={np.mean(a):.6g} std={np.std(a):.6g} min={np.min(a):.6g} max={np.max(a):.6g}"


def _report_tca(path: str) -> None:
    print(f"\n=== {path} ===")
    if not os.path.isfile(path):
        print("  (missing)")
        return
    aps = sio.loadmat(path)
    keys = [k for k in sorted(aps.keys()) if not k.startswith("__")]
    for k in keys:
        if k.startswith("ph_tropo") or k.startswith("K_tropo"):
            print(" ", _stats(k, aps[k]))
    # Optional: show selected method via same mapping as StaMPS
    for method in ("a_l", "a_era5", "a_era5-h", "a_era5-w"):
        try:
            corr, label, _ = StaMPSStep._ps_plot_tca(None, aps, method)
            print(f"  -> _ps_plot_tca({method!r}) => {label} shape={corr.shape}")
        except Exception as e:
            print(f"  -> _ps_plot_tca({method!r}) failed: {e}")


def main():
    p = argparse.ArgumentParser(description="Compare APS layers in tca*.mat")
    p.add_argument("mat_files", nargs="+", help="One or more tca*.mat paths")
    args = p.parse_args()
    for f in args.mat_files:
        _report_tca(f)


if __name__ == "__main__":
    main()
