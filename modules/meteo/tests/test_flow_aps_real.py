"""
Real ``tca*.mat`` → PNG (xem bằng Explorer / ảnh).

- ``test_real_tca_exports_raw_pngs``: luôn chạy nếu có ``results/**/step6/tca*.mat``
  (chỉ cần numpy, scipy, matplotlib; vẽ từng layer ``ph_tropo*`` / ``K_tropo*``).
- ``test_real_tca_stamps_methods``: cần ``INSAR_VIS_TCA=1`` + đủ dependency để import
  ``flow`` — dùng ``StaMPSStep._ps_plot_tca`` giống unwrap.

Chạy có in đường dẫn file::

  python -m pytest modules/meteo/tests/test_flow_aps_real.py -v -s

Ảnh mặc định: ``<patch>/img_results/aps_tca_viz`` (xem ``modules.meteo.visualize_tca``).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

import pytest

from modules.meteo.paths import repo_root

project_root = str(repo_root())


def _resolve_tca_mat() -> str | None:
    env = os.environ.get("INSAR_TCA_MAT")
    if env and os.path.isfile(env):
        return os.path.abspath(env)
    pattern = os.path.join(project_root, "results", "**", "step6", "tca*.mat")
    found = sorted(glob.glob(pattern, recursive=True))
    return os.path.abspath(found[0]) if found else None


def _load_visualize_module():
    import modules.meteo.visualize_tca as mod

    return mod


def test_real_tca_exports_raw_pngs(tmp_path):
    """Dữ liệu thật: xuất PNG từng layer trong MAT (không cần import flow)."""
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    mat = _resolve_tca_mat()
    if not mat:
        pytest.skip("No tca*.mat under results/**/step6/ — chạy StaMPS tới bước 6 trước.")

    vis = _load_visualize_module()
    out = tmp_path / "aps_raw"
    out.mkdir()
    ps = vis.infer_ps_mat_from_tca(mat)
    lon = lat = None
    if ps:
        ll = vis.load_lonlat_ps(ps)
        if ll is not None:
            lon, lat = ll
            print(f"\n[PS/lonlat] {ps} n={lon.size}")
    written = vis.visualize_tca_mat_raw(
        mat,
        str(out),
        lon=lon,
        lat=lat,
        ifg_spec="0",
        scatter_max=50_000,
    )
    assert written, f"no ph_tropo*/K_tropo* in {mat}"
    for p in written:
        assert os.path.isfile(p) and os.path.getsize(p) > 0
        print(f"\n[PNG] {p}")
    ll_pngs = [p for p in written if "_ll_" in os.path.basename(p)]
    if lon is not None:
        assert ll_pngs, "expected *_ll_*.png when ps2.mat has lonlat"


@pytest.mark.skipif(
    os.environ.get("INSAR_VIS_TCA") != "1",
    reason="set INSAR_VIS_TCA=1 to run StaMPS _ps_plot_tca on real MAT (full deps)",
)
def test_real_tca_stamps_methods(tmp_path):
    """Giống unwrap: ``StaMPSStep._ps_plot_tca`` — cần ``pip install -r requirements.txt``."""
    mat = _resolve_tca_mat()
    if not mat:
        pytest.skip("No tca*.mat")

    out = tmp_path / "aps_stamps"
    out.mkdir()
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "modules.meteo.visualize_tca",
            mat,
            "--out",
            str(out),
            "--methods",
            "a_l,a_era5,a_era5-h,a_era5-w",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        pytest.fail(f"modules.meteo.visualize_tca failed:\n{r.stderr}\n{r.stdout}")

    pngs = list(out.glob("*.png"))
    assert pngs, f"no PNG written; stdout:\n{r.stdout}\n{r.stderr}"
    for p in sorted(pngs):
        print(f"\n[PNG] {p}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
