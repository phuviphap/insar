"""
Step 6 APS sweep: multiple ``tropo_method`` runs with optional IFG export.

Creates only when this module runs:
  ``step6/aps_sweep_backup/``, ``step6/aps_sweep_exports/`` (if ``--export-ifg``).

Usage (repo root)::

  python -m modules.meteo.sweep --project-name NAME --orbit-root PATH/TO/INSAR_* [...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

from modules.meteo.paths import repo_root

_REPO = str(repo_root())


def _slug(m: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", m.strip())


def _load_step4_n_ifg_master(process_dir: Path, patch_dir: str) -> tuple[int, int, int]:
    """Return (psver, n_ifg, master_ix) from patch step4/ps{psver}.mat."""
    import numpy as np
    import scipy.io as sio

    patch = process_dir / patch_dir
    pv = patch / "psver.mat"
    if pv.is_file():
        psver = int(np.asarray(sio.loadmat(str(pv), squeeze_me=True)["psver"]).reshape(-1)[0])
    else:
        psver = 2
    ps_path = patch / f"step4/ps{psver}.mat"
    if not ps_path.is_file():
        raise SystemExit(f"Không thấy {ps_path} (cần để biết n_ifg / master_ix)")
    ps = sio.loadmat(str(ps_path), squeeze_me=True)
    n_ifg = int(np.asarray(ps["n_ifg"]).reshape(-1)[0])
    master_ix = int(np.asarray(ps["master_ix"]).reshape(-1)[0])
    return psver, n_ifg, master_ix


def _copy_step6_artifacts(patch_step6: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in (
        "phuw2.mat",
        "phuw_sb2.mat",
        "tca2.mat",
        "tca_sb2.mat",
        "uw_phaseuw.mat",
        "uw_ifg_checkpoint.mat",
    ):
        p = patch_step6 / name
        if p.is_file():
            shutil.copy2(p, dest / name)
    for pattern in ("uw_*.mat", "snaphu.*", "irls_*.mat"):
        for p in patch_step6.glob(pattern):
            if p.is_file():
                shutil.copy2(p, dest / p.name)


def _merge_in_json_aps_ecmwf(orbit_root: Path) -> None:
    """Merge ``stamps.aps_ecmwf`` from ``in.json`` into ``<orbit>/process/parms_aps.json``."""
    inj = Path(_REPO) / "in.json"
    if not inj.is_file():
        return
    with open(inj, encoding="utf-8") as f:
        cfg = json.load(f)
    aps = (cfg.get("stamps") or {}).get("aps_ecmwf") or {}
    if not aps:
        return
    from modules.python.s1.stamps.flow import _merge_parms_aps_json

    updates = {k: v for k, v in aps.items() if v is not None and v != ""}
    if updates:
        _merge_parms_aps_json(str(orbit_root), updates)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Re-run Step 6 (APS pass) for multiple tropo_method values; optional IFG column export"
    )
    ap.add_argument(
        "--project-name",
        required=True,
        help="Tên project trong config.json (vd. hnmetroline5)",
    )
    ap.add_argument(
        "--orbit-root",
        required=True,
        help="Thư mục orbit INSAR_* (chứa process/parms.json), không kết thúc bằng process",
    )
    ap.add_argument(
        "--methods",
        "--method",
        default="a_l,a_era5,a_era5-h,a_era5-w",
        help="Danh sách tropo_method, cách nhau bởi dấu phẩy (--method là alias)",
    )
    ap.add_argument(
        "--unwrap-only-ifg",
        type=int,
        default=None,
        metavar="K",
        help="Chỉ unwrap một cột IFG K (0-based): set drop_ifg_index cho các IFG còn lại; nhanh để thử APS",
    )
    ap.add_argument(
        "--export-ifg",
        type=int,
        default=None,
        metavar="K",
        help="Sau mỗi lần unwrap, lưu cột IFG K (0-based) vào npz trong --export-dir",
    )
    ap.add_argument(
        "--export-dir",
        default=None,
        help="Thư mục xuất npz (mặc định: <patch>/step6/aps_sweep_exports)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in các bước, không gọi StaMPS",
    )
    args = ap.parse_args()

    orbit_root = Path(os.path.abspath(args.orbit_root))
    process_dir = orbit_root / "process"
    if not (process_dir / "parms.json").is_file():
        raise SystemExit(f"Không thấy {process_dir / 'parms.json'}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods:
        raise SystemExit("Không có phương pháp nào trong --methods")

    print(f"Repo: {_REPO}")
    print(f"Orbit: {orbit_root}")
    print(f"Methods: {methods}")
    if args.export_ifg is not None:
        print(f"Export IFG column (0-based): {args.export_ifg}")
    if args.unwrap_only_ifg is not None:
        print(f"Unwrap-only IFG (0-based): {args.unwrap_only_ifg}")

    if args.dry_run:
        print("Dry-run: không load StaMPS.")
        return

    from modules.python.prestamps.ps_parms import Parms
    from modules.python.s1.stamps.flow import StaMPSStep

    _merge_in_json_aps_ecmwf(orbit_root)

    parms = Parms(project_name=args.project_name, data_dir=str(orbit_root))
    parms.load()
    saved_drop = list(parms.get("drop_ifg_index") or [])

    parms.set("subtr_tropo", "y")
    parms.set("unwrap_needs_aps_pass2", "y")
    parms.save()

    stamps_step = StaMPSStep(parms)
    cr = Path(stamps_step.current_result).resolve()
    orbit_cfg = cr.parent
    if orbit_cfg != orbit_root.resolve():
        raise SystemExit(
            f"--orbit-root ({orbit_root.resolve()}) phải trùng thư mục orbit trong config "
            f"(đang trỏ tới {orbit_cfg}). Sửa config.json hoặc truyền đúng --orbit-root."
        )
    patch_dir = "PATCH_1"
    patch_step6 = Path(stamps_step.current_result) / patch_dir / "step6"
    export_root = (
        Path(args.export_dir)
        if args.export_dir
        else patch_step6 / "aps_sweep_exports"
    )
    backup_root = patch_step6 / "aps_sweep_backup"
    if args.export_ifg is not None:
        export_root.mkdir(parents=True, exist_ok=True)

    drop_list_single: list[int] | None = None
    if args.unwrap_only_ifg is not None:
        _, n_ifg, master_ix = _load_step4_n_ifg_master(process_dir, patch_dir)
        k = args.unwrap_only_ifg
        if k < 0:
            k = n_ifg + k
        if not (0 <= k < n_ifg):
            raise SystemExit(f"--unwrap-only-ifg {args.unwrap_only_ifg} ngoài [0, {n_ifg - 1}]")
        if k == master_ix:
            raise SystemExit(
                f"Cột IFG {k} là master — chọn slave khác (master_ix={master_ix})."
            )
        drop_list_single = [i + 1 for i in range(n_ifg) if i != k]
        print(
            f"  drop_ifg_index: giữ 1 IFG (0-based)={k}, loại {len(drop_list_single)} IFG khác (1-based list)"
        )
        for ck in ("uw_ifg_checkpoint.mat", "uw_phaseuw.mat"):
            p = patch_step6 / ck
            if p.is_file():
                p.unlink()
                print(f"  Removed {ck} (unwrap subset — tránh resume/checkpoint sai kích thước)")

    try:
        import numpy as np
    except ImportError:
        np = None

    try:
        for method in methods:
            slug = _slug(method)
            print(f"\n========== tropo_method = {method!r} ==========")

            parms.load()
            parms.set("tropo_method", method)
            parms.set("subtr_tropo", "y")
            if drop_list_single is not None:
                parms.set("drop_ifg_index", drop_list_single)
            parms.save()

            dest_bak = backup_root / slug
            if patch_step6.is_dir():
                _copy_step6_artifacts(patch_step6, dest_bak)
                print(f"  Backup step6 -> {dest_bak}")

            stamps_step = StaMPSStep(parms)
            if Path(stamps_step.current_result).resolve() != cr:
                raise SystemExit("current_result StaMPSStep thay đổi sau reload parms — kiểm tra config.")
            stamps_step.run(
                start_step=6,
                end_step=6,
                patches_flag=True,
                plot_flag=False,
                aps_flag=True,
            )

            phuw = patch_step6 / "phuw2.mat"
            if not phuw.is_file():
                print(f"  WARNING: không thấy {phuw} sau step 6")
                continue

            out_mat = patch_step6 / f"phuw2_sweep_{slug}.mat"
            shutil.copy2(phuw, out_mat)
            print(f"  Saved snapshot: {out_mat}")

            if args.export_ifg is not None and np is not None:
                import scipy.io as sio

                d = sio.loadmat(str(phuw))
                ph_uw = np.asarray(d["ph_uw"], dtype=np.float64)
                k = args.export_ifg
                if k < 0:
                    k = ph_uw.shape[1] + k
                if not (0 <= k < ph_uw.shape[1]):
                    print(f"  WARNING: export-ifg {args.export_ifg} ngoài [0, {ph_uw.shape[1] - 1}]")
                else:
                    col = ph_uw[:, k]
                    export_root.mkdir(parents=True, exist_ok=True)
                    npz_path = export_root / f"ifg{k + 1:04d}_phuw_{slug}.npz"
                    np.savez_compressed(
                        str(npz_path),
                        ph_uw_col=col.astype(np.float32),
                        ifg_index=k,
                        tropo_method=method,
                        source_mat=str(phuw),
                    )
                    print(f"  Exported: {npz_path}")
    finally:
        parms.load()
        parms.set("drop_ifg_index", saved_drop)
        parms.save()

    print("\nDone. So sánh nhanh: python -m modules.meteo.compare_ifg <patch_process_dir> --ifg 0")


if __name__ == "__main__":
    main()
