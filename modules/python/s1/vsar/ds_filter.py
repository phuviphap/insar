# type: ignore
"""
DSFilter – classify DS candidates from SHP + coherence output.

A pixel is accepted as a DS candidate when:
  - BroNum >= bronum_min  (enough statistically homogeneous neighbours)
  - coh_cal  >= coh_min   (phase-linking coherence is sufficient, if provided)
  - it is NOT already present in the PS candidate set (optional)
"""

import numpy as np


class DSFilter:
    """Filter DS candidates from BroNum / coherence arrays.

    Parameters
    ----------
    bronum : ndarray, shape (nlines, nwidths), float32
        Number of statistically homogeneous pixels (SHP count) per pixel.
    coh_cal : ndarray, shape (nlines, nwidths), float32 or None
        Phase-linking calibrated coherence.  Pass None to skip coherence filter.
    ps_ij : ndarray, shape (N_ps, 3), int  or  shape (N_ps, 2), int
        Existing PS candidate indices.  Columns are (ID, row, col) 1-based
        (pscands.1.ij format) or (row, col) 0-based.  Pass None to skip exclusion.
    bronum_min : int
        Minimum SHP count to qualify as DS.
    coh_min : float
        Minimum phase-linking coherence.  Set to 0 to disable.
    exclude_ps : bool
        When True, pixels already in ps_ij are excluded from DS output.
    row_offset : int
        Row offset of the (nlines×nwidths) array within the full scene
        (needed to map tile-local indices to scene-global indices).
    col_offset : int
        Column offset of the (nlines×nwidths) array within the full scene.
    """

    def __init__(self, bronum: np.ndarray, coh_cal,
                 ps_ij, bronum_min: int = 5,
                 coh_min: float = 0.4, exclude_ps: bool = True,
                 row_offset: int = 0, col_offset: int = 0):
        self.bronum = bronum
        self.coh_cal = coh_cal
        self.bronum_min = bronum_min
        self.coh_min = coh_min
        self.exclude_ps = exclude_ps
        self.row_offset = row_offset
        self.col_offset = col_offset

        # Build a fast lookup set of PS positions (scene-global, 0-based)
        self._ps_set = set()
        if exclude_ps and ps_ij is not None and len(ps_ij) > 0:
            ps_ij = np.asarray(ps_ij)
            if ps_ij.shape[1] == 3:
                # pscands.1.ij format: (ID, row, col) with 1-based indices
                rows = ps_ij[:, 1].astype(int) - 1
                cols = ps_ij[:, 2].astype(int) - 1
            else:
                # Already 0-based (row, col)
                rows = ps_ij[:, 0].astype(int)
                cols = ps_ij[:, 1].astype(int)
            self._ps_set = set(zip(rows.tolist(), cols.tolist()))

    # ------------------------------------------------------------------
    def filter(self):
        """Apply all filters and return DS candidate positions.

        Returns
        -------
        mask : ndarray bool, shape (nlines, nwidths)
            True for accepted DS pixels (tile-local coordinates).
        ds_ij_local : ndarray int, shape (N_ds, 2)
            (row, col) in tile-local coordinates (0-based).
        ds_ij_global : ndarray int, shape (N_ds, 2)
            (row, col) in scene-global coordinates (0-based).
        """
        mask = self.bronum >= self.bronum_min

        if self.coh_cal is not None and self.coh_min > 0:
            mask &= (self.coh_cal >= self.coh_min)

        if self.exclude_ps and self._ps_set:
            mask = self._exclude_ps_pixels(mask)

        rows_local, cols_local = np.where(mask)
        ds_ij_local = np.stack([rows_local, cols_local], axis=1).astype(np.int32)

        rows_global = rows_local + self.row_offset
        cols_global = cols_local + self.col_offset
        ds_ij_global = np.stack([rows_global, cols_global], axis=1).astype(np.int32)

        return mask, ds_ij_local, ds_ij_global

    # ------------------------------------------------------------------
    def _exclude_ps_pixels(self, mask: np.ndarray) -> np.ndarray:
        """Remove pixels that are already PS candidates."""
        rows, cols = np.where(mask)
        for r, c in zip((rows + self.row_offset).tolist(),
                        (cols + self.col_offset).tolist()):
            if (r, c) in self._ps_set:
                mask[r - self.row_offset, c - self.col_offset] = False
        return mask
