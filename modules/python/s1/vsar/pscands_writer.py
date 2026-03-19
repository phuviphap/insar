# type: ignore
"""
PscandsWriter – append DS candidates to existing pscands.1.* files.

Protocol
--------
* On first call, back up each pscands.1.* file to pscands.1.*.ps_orig.
* On subsequent calls (resume), restore from .ps_orig before re-augmenting
  (idempotent: running VSAR twice yields the same result).
* New files created:
    pscands.1.type   – int8,   0=PS / 1=DS,  length = n_ps + n_ds
    pscands.1.coh_pl – float32, phase-linking coherence, length = n_ps + n_ds
    pscands.1.bronum – float32, SHP count proxy,          length = n_ps + n_ds
"""

import os
import shutil

import numpy as np


# Files that must be backed up / augmented
_PSCANDS_BINARY = {
    "da":     np.float32,     # amplitude dispersion
    "hgt":    np.float32,     # height
}
_PSCANDS_PH = "ph"            # complex phases (float32 per element, real valued)


class PscandsWriter:
    """Append DS candidates to pscands files in *patch_dir*.

    Parameters
    ----------
    patch_dir : str
        Path to the PATCH_N directory.
    psver : int
        Version suffix of the pscands files (default 1 → pscands.1.*).
    calwin : tuple[int, int]
        SHP window size, used to compute the DA proxy for DS pixels.
    """

    def __init__(self, patch_dir: str, psver: int = 1,
                 calwin: tuple = (15, 15)):
        self.patch_dir = patch_dir
        self.psver = psver
        self.calwin = calwin
        self._prefix = os.path.join(patch_dir, f"pscands.{psver}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def append_ds(self, ds_ij_global: np.ndarray,
                  ds_ph: np.ndarray,
                  ds_ll: np.ndarray,
                  ds_hgt: np.ndarray,
                  ds_bronum: np.ndarray,
                  ds_coh_pl: np.ndarray) -> int:
        """Append DS candidates to pscands files.

        Parameters
        ----------
        ds_ij_global : (N_ds, 2) int  – (row, col) 0-based scene coordinates
        ds_ph        : (N_ds, n_ifg) float32 – phase-linked phases (radians)
        ds_ll        : (N_ds, 2) float64 – (lon, lat) per DS pixel
        ds_hgt       : (N_ds,) float32 – height per DS pixel
        ds_bronum    : (N_ds,) float32 – SHP count
        ds_coh_pl    : (N_ds,) float32 – phase-linking coherence

        Returns
        -------
        int : number of DS candidates written.
        """
        if len(ds_ij_global) == 0:
            return 0

        self._restore_from_backup_if_needed()

        n_ps = self._count_ps()
        n_ds = len(ds_ij_global)
        n_ifg = ds_ph.shape[1]

        # DA proxy for DS: BroNum / window_area  (value in [0, 1])
        win_area = float(self.calwin[0] * self.calwin[1])
        ds_da = (ds_bronum / win_area).astype(np.float32)

        # 1. pscands.1.ij  (text: "ID Y X\n", 1-based)
        self._append_ij(ds_ij_global, n_ps)

        # 2. pscands.1.da  (binary float32)
        self._append_binary(self._path("da"), ds_da, np.float32)

        # 3. pscands.1.ph  (binary float32, real-valued phases, row-major)
        self._append_ph(ds_ph, n_ifg)

        # 4. pscands.1.ll  (lon/lat)
        self._append_ll(ds_ll)

        # 5. pscands.1.hgt (binary float32)
        self._append_binary(self._path("hgt"), ds_hgt.astype(np.float32), np.float32)

        # 6. pscands.1.type  (int8: 0=PS, 1=DS)
        self._write_type_file(n_ps, n_ds)

        # 7. pscands.1.coh_pl (float32)
        self._write_extra_float(self._path("coh_pl"), n_ps, ds_coh_pl.astype(np.float32))

        # 8. pscands.1.bronum (float32)
        self._write_extra_float(self._path("bronum"), n_ps, ds_bronum.astype(np.float32))

        return n_ds

    # ------------------------------------------------------------------
    # Backup / restore
    # ------------------------------------------------------------------

    def _restore_from_backup_if_needed(self):
        """If .ps_orig backups exist, restore them before augmenting."""
        for ext in list(_PSCANDS_BINARY.keys()) + [_PSCANDS_PH, "ij", "ll", "hgt"]:
            src = self._path(ext) + ".ps_orig"
            dst = self._path(ext)
            if os.path.exists(src):
                shutil.copy2(src, dst)
        # Also remove any previously written VSAR-only files
        for ext in ("type", "coh_pl", "bronum"):
            p = self._path(ext)
            if os.path.exists(p):
                os.remove(p)

    def _backup_originals(self):
        """Back up existing pscands files (once only)."""
        for ext in list(_PSCANDS_BINARY.keys()) + [_PSCANDS_PH, "ij", "ll", "hgt"]:
            src = self._path(ext)
            dst = src + ".ps_orig"
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)

    def _restore_from_backup_if_needed(self):
        backup_exists = os.path.exists(self._path("ij") + ".ps_orig")
        if backup_exists:
            for ext in list(_PSCANDS_BINARY.keys()) + [_PSCANDS_PH, "ij", "ll", "hgt"]:
                src = self._path(ext) + ".ps_orig"
                dst = self._path(ext)
                if os.path.exists(src):
                    shutil.copy2(src, dst)
            for ext in ("type", "coh_pl", "bronum"):
                p = self._path(ext)
                if os.path.exists(p):
                    os.remove(p)
        else:
            self._backup_originals()

    # ------------------------------------------------------------------
    # Individual file writers
    # ------------------------------------------------------------------

    def _append_ij(self, ds_ij_global: np.ndarray, n_ps: int):
        """Append rows to pscands.1.ij (text, 1-based ID/row/col)."""
        path = self._path("ij")
        with open(path, "a") as fh:
            for k, (r, c) in enumerate(ds_ij_global):
                fid = n_ps + k + 1          # 1-based
                row1 = int(r) + 1           # convert 0-based → 1-based
                col1 = int(c) + 1
                fh.write(f"{fid} {row1} {col1}\n")

    def _append_binary(self, path: str, data: np.ndarray, dtype):
        """Append a 1-D numpy array to a flat binary file."""
        with open(path, "ab") as fh:
            fh.write(data.astype(dtype).tobytes())

    def _append_ph(self, ds_ph: np.ndarray, n_ifg: int):
        """Append phase rows to pscands.1.ph (float32, n_ds × n_ifg)."""
        path = self._path("ph")
        # Verify existing n_ifg consistency
        if os.path.exists(path):
            ps_count = self._count_ps()
            fsize = os.path.getsize(path)
            if ps_count > 0:
                inferred_ifg = fsize // (ps_count * 4)
                if inferred_ifg != n_ifg:
                    raise ValueError(
                        f"pscands.1.ph has {inferred_ifg} IFGs per pixel "
                        f"but DS phase has {n_ifg}.  Stack mismatch.")
        with open(path, "ab") as fh:
            fh.write(ds_ph.astype(np.float32).tobytes())

    def _append_ll(self, ds_ll: np.ndarray):
        """Append lon/lat to pscands.1.ll, auto-detecting format."""
        path = self._path("ll")
        fmt = self._detect_ll_format(path)
        if fmt == "text":
            with open(path, "a") as fh:
                for lon, lat in ds_ll:
                    fh.write(f"{lon:.8f} {lat:.8f}\n")
        else:
            # Binary float32: lon then lat, native endian
            data = ds_ll.astype(np.float32).flatten()
            with open(path, "ab") as fh:
                fh.write(data.tobytes())

    def _write_type_file(self, n_ps: int, n_ds: int):
        """Write pscands.1.type: 0 for each PS, 1 for each DS (int8)."""
        path = self._path("type")
        types = np.zeros(n_ps + n_ds, dtype=np.int8)
        types[n_ps:] = 1
        with open(path, "wb") as fh:
            fh.write(types.tobytes())

    def _write_extra_float(self, path: str, n_ps: int, ds_values: np.ndarray):
        """Write a float32 file with n_ps zeros followed by DS values."""
        ps_zeros = np.zeros(n_ps, dtype=np.float32)
        with open(path, "wb") as fh:
            fh.write(ps_zeros.tobytes())
            fh.write(ds_values.tobytes())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _path(self, ext: str) -> str:
        return f"{self._prefix}.{ext}"

    def _count_ps(self) -> int:
        """Count existing PS candidates from pscands.1.ij line count."""
        path = self._path("ij")
        if not os.path.exists(path):
            return 0
        with open(path, "r") as fh:
            return sum(1 for line in fh if line.strip())

    @staticmethod
    def _detect_ll_format(path: str) -> str:
        """Detect whether pscands.1.ll is text or binary float32."""
        if not os.path.exists(path):
            return "text"
        try:
            sample = np.loadtxt(path, max_rows=3)
            if sample.ndim >= 1:
                return "text"
        except Exception:
            pass
        return "binary"
