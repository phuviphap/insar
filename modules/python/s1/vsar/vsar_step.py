# type: ignore
"""
VSARStep – Hybrid PS+DS preprocessing (step 0) for flow.py.

Called from flow.py::run_normal() before StaMPS step 1.  For each
PATCH_N directory it:
  1. Loads the interferogram stack tile-by-tile.
  2. Detects Distributed Scatterer (DS) pixels via SHP analysis.
  3. Builds coherence matrices and runs phase linking (EMI/MLE/PTA/adaptive).
  4. Filters DS candidates by BroNum + coherence threshold.
  5. Augments pscands.1.* files with optimised DS phases.

Reuses:
  - modules.python.s1.tomo.shp.SHP          (SHP detection)
  - modules.python.s1.tomo.psds_estimator.PSDS  (CPU phase linking fallback)
  - modules.python.s1.vsar.ifg_loader.IFGLoader
  - modules.python.s1.vsar.ds_filter.DSFilter
  - modules.python.s1.vsar.gpu_phase_linking (GPU EMI)
  - modules.python.s1.vsar.pscands_writer.PscandsWriter
"""

import gc
import glob
import json
import os

import numpy as np

from modules.python.s1.vsar.ifg_loader import IFGLoader
from modules.python.s1.vsar.ds_filter import DSFilter
from modules.python.s1.vsar.pscands_writer import PscandsWriter
from modules.python.s1.vsar import gpu_phase_linking as gpl


class VSARStep:
    """Hybrid PS+DS preprocessing.

    Parameters
    ----------
    parms : Parms
        StaMPS parameter object (provides project_name, work_dir).
    project_config : dict
        Full project config from ConfigParser.get_project_config().
    current_result : str
        Path to the INSAR_*_*/process directory (set by StaMPSStep.__init__).
    gpu_device : torch.device or None
        GPU device detected by flow.py.  None → CPU-only.
    """

    def __init__(self, parms, project_config: dict,
                 current_result: str, gpu_device=None):
        self.parms = parms
        self.project_config = project_config
        self.gpu_device = gpu_device

        # current_result ends with /process
        self.process_dir = current_result.replace("\\", "/")
        if self.process_dir.endswith("/process"):
            self.result_root = self.process_dir[:-len("/process")]
        else:
            self.result_root = self.process_dir

        self.raw_dir = os.path.join(self.result_root, "raw")
        self.diff_folder = os.path.join(self.raw_dir, "diff0")
        self.rslc_folder = os.path.join(self.raw_dir, "rslc")

        # VSAR config
        vsar_cfg = project_config.get("processing_parameters", {}).get("vsar", {})
        self.enabled = vsar_cfg.get("enabled", False)
        self.phase_linking_method = vsar_cfg.get("phase_linking_method", "emi")
        self.shp_test = vsar_cfg.get("shp_test", "bws")
        self.calwin = tuple(vsar_cfg.get("calwin", [15, 15]))
        self.alpha = float(vsar_cfg.get("alpha", 0.05))
        self.bronum_min = int(vsar_cfg.get("bronum_min", 5))
        self.coh_min = float(vsar_cfg.get("coh_min", 0.4))
        self.tile_size = int(vsar_cfg.get("tile_size", 512))
        self.reference_idx = int(vsar_cfg.get("reference_idx", 0))
        self.exclude_ps = bool(vsar_cfg.get("exclude_ps", True))

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self):
        if not self.enabled:
            return

        print("=" * 70)
        print("-> VSAR: Hybrid PS+DS preprocessing (step 0)")
        print(f"   SHP test={self.shp_test}, calwin={self.calwin}, "
              f"BroNum_min={self.bronum_min}, coh_min={self.coh_min}")
        print(f"   Phase linking: {self.phase_linking_method}, "
              f"GPU: {self.gpu_device if self.gpu_device else 'CPU'}")

        patch_dirs = self._discover_patches()
        if not patch_dirs:
            print("   [VSAR] No PATCH_* directories found. Skipping.")
            return

        # Locate rslc.par once (shared by all patches)
        try:
            rslc_par = IFGLoader.find_rslc_par(self.rslc_folder)
        except FileNotFoundError as e:
            print(f"   [VSAR] Cannot find rslc.par: {e}. Skipping.")
            return

        total_ds = 0
        for pd in patch_dirs:
            patch_path = os.path.join(self.process_dir, pd)
            if self._is_done(patch_path):
                print(f"   [VSAR] {pd}: already done, skipping.")
                continue
            print(f"   [VSAR] Processing {pd} ...")
            n_ds = self._run_patch(patch_path, rslc_par)
            total_ds += n_ds
            self._mark_done(patch_path, {"n_ds": n_ds})
            print(f"   [VSAR] {pd}: {n_ds} DS candidates added.")

        print(f"-> VSAR complete: {total_ds} DS candidates added across "
              f"{len(patch_dirs)} patch(es).")
        print("=" * 70)

    # ------------------------------------------------------------------
    # Per-patch processing
    # ------------------------------------------------------------------

    def _run_patch(self, patch_path: str, rslc_par: str) -> int:
        """Process one patch.  Returns number of DS candidates added."""

        # Read existing PS candidates for exclusion
        ps_ij = self._load_ps_ij(patch_path)

        loader = IFGLoader(self.diff_folder, rslc_par, calwin=self.calwin)

        all_ds_ij_global = []
        all_ds_ph = []
        all_ds_ll = []
        all_ds_hgt = []
        all_ds_bronum = []
        all_ds_coh_pl = []

        seen_global = set()   # de-duplicate pixels at tile borders

        for r0, c0, r1, c1 in loader.iter_tiles(self.tile_size):
            try:
                amp_pad, ifg_pad, interior_sl = loader.load_tile_padded(r0, c0, r1, c1)
            except Exception as e:
                print(f"      [VSAR] Tile ({r0},{c0})-({r1},{c1}) load error: {e}")
                continue

            # --- SHP ---
            bronum_int, = self._run_shp(amp_pad, interior_sl)

            # --- Coherence matrix + phase linking ---
            phi_pl, coh_cal = self._run_phase_linking(
                ifg_pad, bronum_int, interior_sl)

            # --- DS filter ---
            flt = DSFilter(bronum_int, coh_cal, ps_ij,
                           bronum_min=self.bronum_min, coh_min=self.coh_min,
                           exclude_ps=self.exclude_ps,
                           row_offset=r0, col_offset=c0)
            _, ds_ij_local, ds_ij_global = flt.filter()

            if len(ds_ij_global) == 0:
                continue

            # De-duplicate
            new_mask = np.array([
                (rg, cg) not in seen_global
                for rg, cg in ds_ij_global.tolist()
            ])
            if not np.any(new_mask):
                continue

            ds_ij_global = ds_ij_global[new_mask]
            ds_ij_local  = ds_ij_local[new_mask]
            for rc in ds_ij_global.tolist():
                seen_global.add(tuple(rc))

            nrows_int = r1 - r0
            ncols_int = c1 - c0
            n_ifg = phi_pl.shape[1] if phi_pl.ndim == 2 else ifg_pad.shape[2]

            # Extract per-DS-pixel arrays
            flat_idx = ds_ij_local[:, 0] * ncols_int + ds_ij_local[:, 1]
            ph_ds     = phi_pl.reshape(-1, n_ifg)[flat_idx]       # (N_ds, n_ifg)
            bronum_ds = bronum_int.ravel()[flat_idx]               # (N_ds,)
            coh_ds    = coh_cal.ravel()[flat_idx]                  # (N_ds,)

            ll_ds, hgt_ds = self._lookup_ll_hgt(ds_ij_global, patch_path)

            all_ds_ij_global.append(ds_ij_global)
            all_ds_ph.append(ph_ds)
            all_ds_ll.append(ll_ds)
            all_ds_hgt.append(hgt_ds)
            all_ds_bronum.append(bronum_ds)
            all_ds_coh_pl.append(coh_ds)

            del amp_pad, ifg_pad, phi_pl, coh_cal
            gc.collect()

        if not all_ds_ij_global:
            return 0

        # Concatenate across tiles
        ds_ij    = np.concatenate(all_ds_ij_global, axis=0)
        ds_ph    = np.concatenate(all_ds_ph,        axis=0)
        ds_ll    = np.concatenate(all_ds_ll,        axis=0)
        ds_hgt   = np.concatenate(all_ds_hgt,       axis=0)
        ds_bro   = np.concatenate(all_ds_bronum,    axis=0)
        ds_coh   = np.concatenate(all_ds_coh_pl,    axis=0)

        writer = PscandsWriter(patch_path, psver=1, calwin=self.calwin)
        return writer.append_ds(ds_ij, ds_ph, ds_ll, ds_hgt, ds_bro, ds_coh)

    # ------------------------------------------------------------------
    # SHP wrapper
    # ------------------------------------------------------------------

    def _run_shp(self, amp_pad: np.ndarray, interior_sl: tuple):
        """Run SHP on the padded tile, return BroNum for interior pixels."""
        try:
            from modules.python.s1.tomo.shp import SHP
            # SHP expects (nlines, nwidths, npages) float amplitude
            shp_obj = SHP(
                slcstack=amp_pad,
                calwin=list(self.calwin),
                alpha=self.alpha,
                project_name=self.parms.project_name,
                result_folder=self.result_root,
                shp_test=self.shp_test,
            )
            result = shp_obj.run_optimized()
            bronum_pad = result["BroNum"]                       # (nlines_pad, nwidths_pad)
            bronum_int = bronum_pad[interior_sl].copy()         # interior only
        except Exception as e:
            print(f"      [VSAR] SHP failed: {e}. Using zero BroNum.")
            nrows_int = interior_sl[0].stop - interior_sl[0].start
            ncols_int = interior_sl[1].stop - interior_sl[1].start
            bronum_int = np.zeros((nrows_int, ncols_int), dtype=np.float32)

        return (bronum_int,)

    # ------------------------------------------------------------------
    # Phase linking wrapper
    # ------------------------------------------------------------------

    def _run_phase_linking(self, ifg_pad: np.ndarray,
                           bronum_int: np.ndarray,
                           interior_sl: tuple):
        """Build coherence matrices and run phase linking.

        Returns phi_PL (nrows_int, ncols_int, n_ifg) float32
            and coh_cal (nrows_int, ncols_int) float32.
        """
        nrows_int = interior_sl[0].stop - interior_sl[0].start
        ncols_int = interior_sl[1].stop - interior_sl[1].start
        n_ifg = ifg_pad.shape[2]
        N_pix = nrows_int * ncols_int

        # Build coherence matrix batch from IFG stack
        W_batch = gpl.build_coh_matrix_from_ifg(
            ifg_pad, bronum_int, interior_sl, self.reference_idx)

        try:
            if self.phase_linking_method in ("emi", "adaptive"):
                phi_flat, coh_flat = gpl.emi_batch_gpu(
                    W_batch, self.reference_idx, self.gpu_device)
            else:
                # Delegate to PSDS for other methods (mle / pta)
                phi_flat, coh_flat = self._psds_linking(
                    W_batch, ifg_pad, interior_sl)
        except Exception as e:
            print(f"      [VSAR] Phase linking failed: {e}. Using raw phases.")
            ifg_int = ifg_pad[interior_sl[0], interior_sl[1], :]
            phi_flat = np.angle(ifg_int).reshape(N_pix, n_ifg).astype(np.float32)
            coh_flat = np.zeros(N_pix, dtype=np.float32)

        phi_pl  = phi_flat.reshape(nrows_int, ncols_int, n_ifg)
        coh_cal = coh_flat.reshape(nrows_int, ncols_int)
        return phi_pl, coh_cal

    def _psds_linking(self, W_batch: np.ndarray,
                      ifg_pad: np.ndarray, interior_sl: tuple):
        """CPU phase linking via PSDS.interf_linking() for mle/pta methods."""
        try:
            from modules.python.s1.tomo.psds_estimator import PSDS
            nrows_int = interior_sl[0].stop - interior_sl[0].start
            ncols_int = interior_sl[1].stop - interior_sl[1].start
            n_ifg = ifg_pad.shape[2]

            # PSDS expects coh_matrix of shape (n_slc, n_slc, nlines, nwidths)
            coh_matrix = W_batch.reshape(nrows_int, ncols_int,
                                         n_ifg, n_ifg).transpose(2, 3, 0, 1)

            psds = PSDS(
                coh_matrix=coh_matrix,
                slcstack=None,
                interfstack=ifg_pad[interior_sl[0], interior_sl[1], :],
                slc_filename=None,
                interf_filename=None,
                shp=None,
                reference_idx=self.reference_idx,
                InSAR_path=self.raw_dir,
                bronumthre=self.bronum_min,
                cohthre=self.coh_min,
                cohthre_slc_filt=0.3,
                InSAR_processor="snap",
                phase_linking_method=self.phase_linking_method,
            )
            psds.interf_linking(method=self.phase_linking_method)
            phi_flat = psds.phi_PL.reshape(-1, n_ifg).astype(np.float32)
            coh_flat = psds.Coh_cal.ravel().astype(np.float32)
            return phi_flat, coh_flat
        except Exception as e:
            raise RuntimeError(f"PSDS phase linking failed: {e}")

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    def _discover_patches(self) -> list:
        """Return sorted list of PATCH_N directory names under process_dir."""
        patch_list = os.path.join(
            self.process_dir.replace("process", "input"), "patch.list")
        if os.path.exists(patch_list):
            with open(patch_list) as fh:
                dirs = [l.strip() for l in fh if l.strip()]
            return sorted(dirs)
        found = sorted([
            os.path.basename(d)
            for d in glob.glob(os.path.join(self.process_dir, "PATCH_*"))
            if os.path.isdir(d)
        ])
        return found

    def _load_ps_ij(self, patch_path: str) -> np.ndarray:
        """Load pscands.1.ij as (N_ps, 3) int array.  Returns empty on error."""
        path = os.path.join(patch_path, "pscands.1.ij")
        if not os.path.exists(path):
            return np.empty((0, 3), dtype=np.int32)
        try:
            data = np.loadtxt(path, dtype=np.int32)
            if data.ndim == 1:
                data = data[np.newaxis, :]
            return data
        except Exception:
            return np.empty((0, 3), dtype=np.int32)

    def _lookup_ll_hgt(self, ds_ij_global: np.ndarray, patch_path: str):
        """Return (lon/lat, height) arrays for DS pixels.

        Uses nearest-neighbour lookup from the geo/ lon/lat grids when
        available.  Falls back to zeros on any error.
        """
        n_ds = len(ds_ij_global)
        ll_out  = np.zeros((n_ds, 2), dtype=np.float64)
        hgt_out = np.zeros(n_ds, dtype=np.float32)

        try:
            lon_files = glob.glob(os.path.join(self.raw_dir, "geo", "*.lon"))
            lat_files = glob.glob(os.path.join(self.raw_dir, "geo", "*.lat"))
            if not lon_files or not lat_files:
                return ll_out, hgt_out

            lon_file = sorted(lon_files)[0]
            lat_file = sorted(lat_files)[0]

            # Derive nwidths from rslc.par; infer nlines from actual file size.
            # This avoids WinError 8 when the geo grid dimensions differ from
            # the rslc dimensions stored in the .par file.
            try:
                rslc_par = IFGLoader.find_rslc_par(self.rslc_folder)
                _, nwidths = IFGLoader._read_dims(rslc_par)
            except Exception:
                # Last resort: treat file as square
                n_total = os.path.getsize(lon_file) // 4
                nwidths = int(n_total ** 0.5)

            n_total = os.path.getsize(lon_file) // 4   # float32 = 4 bytes
            nlines = max(1, n_total // nwidths)

            lon_flat = np.memmap(lon_file, dtype='>f4', mode='r',
                                 shape=(nlines * nwidths,))
            lat_flat = np.memmap(lat_file, dtype='>f4', mode='r',
                                 shape=(nlines * nwidths,))

            rows = ds_ij_global[:, 0].clip(0, nlines - 1)
            cols = ds_ij_global[:, 1].clip(0, nwidths - 1)
            flat_idx = (rows * nwidths + cols).astype(np.int64).clip(0, nlines * nwidths - 1)
            ll_out[:, 0] = lon_flat[flat_idx].astype(np.float64)
            ll_out[:, 1] = lat_flat[flat_idx].astype(np.float64)

            # Height from geo DEM if available
            dem_files = glob.glob(os.path.join(self.raw_dir, "dem", "*.rslc"))
            if dem_files:
                dem_file = sorted(dem_files)[0]
                dem_n_total = os.path.getsize(dem_file) // 4
                dem_nlines = max(1, dem_n_total // nwidths)
                dem_flat = np.memmap(dem_file, dtype='>f4', mode='r',
                                     shape=(dem_nlines * nwidths,))
                dem_rows = ds_ij_global[:, 0].clip(0, dem_nlines - 1)
                dem_idx = (dem_rows * nwidths + cols).astype(np.int64).clip(0, dem_nlines * nwidths - 1)
                hgt_out = dem_flat[dem_idx].astype(np.float32)
        except Exception as e:
            print(f"      [VSAR] ll/hgt lookup failed: {e}. Using zeros.")

        return ll_out, hgt_out

    # ------------------------------------------------------------------
    # Resume state
    # ------------------------------------------------------------------

    def _state_path(self, patch_path: str) -> str:
        return os.path.join(patch_path, "vsar_state.json")

    def _is_done(self, patch_path: str) -> bool:
        sp = self._state_path(patch_path)
        if not os.path.exists(sp):
            return False
        try:
            with open(sp) as fh:
                return json.load(fh).get("done", False)
        except Exception:
            return False

    def _mark_done(self, patch_path: str, info: dict):
        info["done"] = True
        with open(self._state_path(patch_path), "w") as fh:
            json.dump(info, fh, indent=2)

    # ------------------------------------------------------------------
    # GPU device detection (mirrors flow.py)
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_gpu_device():
        try:
            import torch
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
        except ImportError:
            pass
        return None
