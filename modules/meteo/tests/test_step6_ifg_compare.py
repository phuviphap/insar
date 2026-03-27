"""Integration: ``compare_ifg`` on real patch (optional)."""

from __future__ import annotations

import glob
import os

import pytest

from modules.meteo.paths import repo_root

project_root = str(repo_root())


def _load_compare_module():
    import modules.meteo.compare_ifg as mod

    return mod


def _first_patch_with_phuw() -> str | None:
    pattern = os.path.join(project_root, "results", "**", "process", "PATCH_*", "step6", "phuw*.mat")
    mats = sorted(glob.glob(pattern, recursive=True))
    if not mats:
        return None
    return os.path.dirname(os.path.dirname(mats[0]))


def test_compare_step6_ifg_exports_png(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    pd = _first_patch_with_phuw()
    if not pd:
        pytest.skip("No results/**/step6/phuw*.mat")

    mod = _load_compare_module()

    out = tmp_path / "cmp.png"
    mod.compare_step6_ifg(pd, ifg=0, psver=2, scatter_max=8000, out_png=str(out))
    assert out.is_file() and out.stat().st_size > 0
    print(f"\n[PNG] {out}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
