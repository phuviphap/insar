# type: ignore
"""
IFGLoader – tile-based interferogram stack reader.

Reads big-endian complex float32 .diff files from raw/diff0/ and returns
amplitude + complex arrays for a specified rectangular tile, with optional
border padding for SHP window overlap.
"""

import glob
import os
import re

import numpy as np


class IFGLoader:
    """Load interferogram stack from raw/diff0/*.diff files.

    Parameters
    ----------
    diff_folder : str
        Path to the raw/diff0/ directory.
    rslc_par_path : str
        Path to a *.rslc.par file for reading image dimensions.
    calwin : tuple[int, int]
        SHP search window (rows, cols).  Used to compute the border pad.
    """

    def __init__(self, diff_folder: str, rslc_par_path: str,
                 calwin: tuple = (15, 15)):
        self.diff_folder = diff_folder
        self.calwin = calwin
        self._pad_r = calwin[0] // 2
        self._pad_c = calwin[1] // 2

        self.nlines, self.nwidths = self._read_dims(rslc_par_path)
        self.diff_files = sorted(glob.glob(os.path.join(diff_folder, "*.diff")))
        if not self.diff_files:
            raise FileNotFoundError(f"No .diff files found in {diff_folder}")
        self.n_ifg = len(self.diff_files)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_tile(self, row0: int, col0: int, row1: int, col1: int):
        """Load a spatial tile of the IFG stack.

        The tile is padded by calwin//2 on each side (clamped to image
        borders) so that SHP windows at tile edges have full support.
        Results are returned WITHOUT the padding — only the interior
        [row0:row1, col0:col1] pixels are returned.

        Parameters
        ----------
        row0, col0, row1, col1 : int
            Interior tile bounds (end-exclusive, 0-based).

        Returns
        -------
        amplitude : ndarray, shape (nlines_tile, nwidths_tile, n_ifg), float32
        interfstack : ndarray, shape (nlines_tile, nwidths_tile, n_ifg), complex64
        pad_used : dict  with keys 'r0','r1','c0','c1' (actual padding applied)
        """
        pr, pc = self._pad_r, self._pad_c

        # Padded bounds (clamped to image)
        pr0 = max(0, row0 - pr)
        pr1 = min(self.nlines, row1 + pr)
        pc0 = max(0, col0 - pc)
        pc1 = min(self.nwidths, col1 + pc)

        nrows_pad = pr1 - pr0
        ncols_pad = pc1 - pc0

        interfstack_pad = np.empty((nrows_pad, ncols_pad, self.n_ifg),
                                   dtype=np.complex64)

        for k, fpath in enumerate(self.diff_files):
            mm = np.memmap(fpath, dtype='>c8', mode='r',
                           shape=(self.nlines, self.nwidths))
            interfstack_pad[:, :, k] = mm[pr0:pr1, pc0:pc1].astype(np.complex64)
            del mm

        # Interior slice offsets within the padded array
        ir0 = row0 - pr0
        ir1 = ir0 + (row1 - row0)
        ic0 = col0 - pc0
        ic1 = ic0 + (col1 - col0)

        interfstack = interfstack_pad[ir0:ir1, ic0:ic1, :]
        amplitude = np.abs(interfstack_pad).astype(np.float32)

        pad_used = dict(r0=pr0, r1=pr1, c0=pc0, c1=pc1,
                        ir0=ir0, ir1=ir1, ic0=ic0, ic1=ic1)
        return amplitude, interfstack, interfstack_pad, amplitude, pad_used

    def load_tile_padded(self, row0: int, col0: int, row1: int, col1: int):
        """Return the padded tile (for SHP), plus crop info to recover interior.

        Returns
        -------
        amplitude_pad : (nrows_pad, ncols_pad, n_ifg) float32
        interfstack_pad : (nrows_pad, ncols_pad, n_ifg) complex64
        interior_slice : tuple  (slice_rows, slice_cols) into the padded array
        """
        pr, pc = self._pad_r, self._pad_c

        pr0 = max(0, row0 - pr)
        pr1 = min(self.nlines, row1 + pr)
        pc0 = max(0, col0 - pc)
        pc1 = min(self.nwidths, col1 + pc)

        nrows_pad = pr1 - pr0
        ncols_pad = pc1 - pc0

        interfstack_pad = np.empty((nrows_pad, ncols_pad, self.n_ifg),
                                   dtype=np.complex64)

        for k, fpath in enumerate(self.diff_files):
            mm = np.memmap(fpath, dtype='>c8', mode='r',
                           shape=(self.nlines, self.nwidths))
            interfstack_pad[:, :, k] = mm[pr0:pr1, pc0:pc1].astype(np.complex64)
            del mm

        amplitude_pad = np.abs(interfstack_pad).astype(np.float32)

        ir0 = row0 - pr0
        ir1 = ir0 + (row1 - row0)
        ic0 = col0 - pc0
        ic1 = ic0 + (col1 - col0)
        interior_slice = (slice(ir0, ir1), slice(ic0, ic1))

        return amplitude_pad, interfstack_pad, interior_slice

    def iter_tiles(self, tile_size: int = 512):
        """Yield (row0, col0, row1, col1) for non-overlapping tiles."""
        for r0 in range(0, self.nlines, tile_size):
            r1 = min(r0 + tile_size, self.nlines)
            for c0 in range(0, self.nwidths, tile_size):
                c1 = min(c0 + tile_size, self.nwidths)
                yield r0, c0, r1, c1

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_dims(rslc_par_path: str):
        """Parse nlines and nwidths from a *.rslc.par file."""
        if not os.path.exists(rslc_par_path):
            raise FileNotFoundError(f"rslc.par not found: {rslc_par_path}")

        nlines = nwidths = None
        with open(rslc_par_path, 'r') as fh:
            for line in fh:
                m = re.match(r'azimuth_lines\s*:\s*(\d+)', line)
                if m:
                    nlines = int(m.group(1))
                m = re.match(r'range_samples\s*:\s*(\d+)', line)
                if m:
                    nwidths = int(m.group(1))
                if nlines and nwidths:
                    break

        if nlines is None or nwidths is None:
            raise ValueError(
                f"Could not parse azimuth_lines / range_samples from {rslc_par_path}")
        return nlines, nwidths

    @staticmethod
    def find_rslc_par(rslc_folder: str) -> str:
        """Return path of the first *.rslc.par found in rslc_folder."""
        pars = glob.glob(os.path.join(rslc_folder, "*.rslc.par"))
        if not pars:
            raise FileNotFoundError(
                f"No *.rslc.par found in {rslc_folder}")
        return sorted(pars)[0]
