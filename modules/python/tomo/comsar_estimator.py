import os
import time
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

class ComSAR:
    def __init__(self, slcstack, interfstack, shp,
                 InSAR_path, bronumthre, cohthre,
                 ministacksize, cohthre_slc_filt, unified_flag, InSAR_processor,
                 phase_linking_method='emi'):

        self.slcstack = slcstack
        self.interfstack = interfstack
        self.shp = shp
        self.InSAR_path = InSAR_path
        self.BroNumthre = bronumthre
        self.Cohthre = cohthre
        self.miniStackSize = ministacksize
        self.Cohthre_slc_filt = cohthre_slc_filt
        self.Unified_flag = unified_flag
        if not self.Unified_flag:
            self.Unified_flag = False
        self.InSAR_processor = InSAR_processor
        self.reference_idx = 0
        self.phase_linking_method = phase_linking_method  # 'emi', 'mle', 'pta'
      
    def interf_linking(self, coh, idx=None, method='emi'):
        """
        Batched phase linking across all pixels simultaneously.
        Replaces pixel-by-pixel loop with NumPy batched eig/inv.

        Parameters
        ----------
        coh    : np.ndarray, shape (n_slc, n_slc, nlines, nwidths)
        idx    : reference SLC index (default: self.reference_idx)
        method : 'emi' (default) — fast eigenvalue minimisation.
                 'pta'           — Phase Triangulation Algorithm (R = W*|W|).
                 'mle'           — MLE iterative (R = W*|W_inv|).

        Returns
        -------
        phi_PL  : (nlines, nwidths, n_slc) float32
        Coh_cal : (nlines, nwidths)         float32
        v_PL    : (nlines, nwidths, n_slc) float32
        """
        if idx is None:
            idx = self.reference_idx

        n_slc, _, nlines, nwidths = coh.shape
        N_pix = nlines * nwidths

        # (n_slc, n_slc, nlines, nwidths) → (N_pix, n_slc, n_slc)
        W_batch = np.transpose(coh, (2, 3, 0, 1)).reshape(N_pix, n_slc, n_slc).astype(np.complex64)

        phi_flat = np.zeros((N_pix, n_slc), dtype=np.float32)
        v_flat   = np.zeros((N_pix, n_slc), dtype=np.float32)
        coh_flat = np.zeros(N_pix, dtype=np.float32)

        finite_mask = np.all(np.isfinite(W_batch.reshape(N_pix, -1)), axis=1)
        if not np.any(finite_mask):
            return (phi_flat.reshape(nlines, nwidths, n_slc),
                    coh_flat.reshape(nlines, nwidths),
                    v_flat.reshape(nlines, nwidths, n_slc))

        W_valid = W_batch[finite_mask]           # (M, n_slc, n_slc)

        # Spectral regularization
        beta = 0.5
        I    = np.eye(n_slc, dtype=np.float32)
        W_valid = (1.0 - beta) * W_valid + beta * I

        # Batched inverse + R = W * |W_inv|  (used by EMI and MLE)
        W_inv   = np.linalg.inv(W_valid + 1e-14 * I)   # (M, n_slc, n_slc)
        R_batch = W_valid * np.abs(W_inv)
        R_batch = np.where(np.isfinite(R_batch), R_batch, 1e-14)

        # ------------------------------------------------------------------ #
        # Dispatch by method                                                   #
        # ------------------------------------------------------------------ #
        def _iter_batch(R_sub, W_sub, n_iter=10):
            """Shared batched iterative update for MLE and PTA."""
            M_sub = R_sub.shape[0]
            U, _, _ = np.linalg.svd(W_sub + 1e-14 * I)
            ref_col = U[:, idx, 0:1]
            phi     = np.angle(U[:, :, 0] / ref_col).astype(np.float32)
            diag_R  = np.diagonal(R_sub, axis1=1, axis2=2)
            for _ in range(n_iter):
                exp_phi = np.exp(-1j * phi)
                S_all   = (np.einsum('kji,kj->ki', R_sub, exp_phi)
                           - diag_R * exp_phi)
                phi     = -np.angle(S_all).astype(np.float32)
            phi -= phi[:, [idx]]
            return np.angle(np.exp(1j * phi)).astype(np.float32)

        M = W_valid.shape[0]
        if method == 'pta':
            # PTA: R = W * |W| — no inversion required
            R_pta   = W_valid * np.abs(W_valid)
            R_pta   = np.where(np.isfinite(R_pta), R_pta, 1e-14)
            phi_all = _iter_batch(R_pta, W_valid)

        elif method == 'mle':
            # MLE: R = W * |W_inv| (unified with EMI)
            phi_all = _iter_batch(R_batch, W_valid)

        else:  # 'emi' (default)
            # Batched EMI: eigendecomposition on all valid pixels at once
            eigvals, eigvecs = np.linalg.eig(R_batch)
            min_idx_arr = np.argmin(np.real(eigvals), axis=1)
            best_vecs   = eigvecs[np.arange(M), :, min_idx_arr]
            phi_all     = np.angle(best_vecs) - np.angle(best_vecs[:, [idx]])
            phi_all     = np.angle(np.exp(1j * phi_all)).astype(np.float32)

        # Normalised amplitude vector
        v_ml   = np.exp(1j * phi_all)
        norms  = np.linalg.norm(v_ml, axis=1, keepdims=True)
        v_ml   = (v_ml / np.where(norms > 0, norms, 1.0)).real.astype(np.float32)

        # Coh_cal: mean off-diagonal |W_cal|
        # W_cal[i,j,k] = conj(O[i,j]) * O[i,k] * W_valid[i,j,k]
        O       = np.exp(1j * phi_all)                                 # (M, n_slc)
        O_outer = np.conj(O[:, :, np.newaxis]) * O[:, np.newaxis, :]  # (M, n_slc, n_slc)
        W_cal   = O_outer * W_valid
        coh_vals = ((np.sum(np.abs(W_cal), axis=(1, 2)) - n_slc)
                    / (n_slc ** 2 - n_slc)).astype(np.float32)

        phi_flat[finite_mask] = phi_all
        v_flat[finite_mask]   = v_ml
        coh_flat[finite_mask] = coh_vals

        return (phi_flat.reshape(nlines, nwidths, n_slc),
                coh_flat.reshape(nlines, nwidths),
                v_flat.reshape(nlines, nwidths, n_slc))

    def _linking(self, idx=None, method=1):
        """
        Python version of MATLAB phase_linking function.
        
        Parameters:
        - W: np.ndarray, complex coherence matrix (N x N)
        - N_iter: int, number of iterations for MLE method
        - reference: int, reference index (0-based)
        - method: int, 1 for EMI, 2 for MLE
        
        Returns:
        - phi: np.ndarray, phase vector (N,)
        - W_cal: np.ndarray, calibrated coherence matrix
        - v_ml: np.ndarray, normalized complex amplitude vector
        """
        if idx is None:
            idx = self.reference_idx
        
        N = self.W.shape[0]

        # Spectral regularization - match MATLAB exactly
        beta = 0.5
        self.W = (1 - beta) * self.W + beta * np.eye(N, dtype=np.float32)
        
        # Match MATLAB's matrix operations
        W_inv = np.linalg.inv(self.W + 1e-14 * np.eye(N, dtype=np.float32))
        R = self.W * np.abs(W_inv)  # Element-wise multiplication (MATLAB's .*)

        # Avoid NaN or Inf - match MATLAB's handling
        R[np.isinf(R)] = 1e-14
        R[np.isnan(R)] = 1e-14

        if method == 1:
            # EMI method
            eigvals, eigvecs = np.linalg.eig(R)
            min_idx = np.argmin(np.real(eigvals))
            phi_emi = np.angle(eigvecs[:, min_idx])
            phi = phi_emi - phi_emi[idx]

        elif method == 2:
            # MLE method — uses unified R = W * |W_inv| (same as EMI)
            U, _, _ = np.linalg.svd(self.W + 1e-14 * np.eye(N, dtype=np.float32))
            phi_mle = np.angle(U[:, 0] / U[idx, 0])
            diag_R  = np.diag(R)
            for _ in range(10):
                # sum_{k≠p} R[k,p]*exp(-j*phi[k])  =  R^T @ exp_phi − diag(R)*exp_phi
                exp_phi = np.exp(-1j * phi_mle)
                S_all   = R.T @ exp_phi - diag_R * exp_phi
                phi_mle = -np.angle(S_all)
            phi = phi_mle - phi_mle[idx]

        elif method == 3:
            # PTA: Phase Triangulation Algorithm (Samiei-Esfahany 2016)
            # R_pta = W * |W| — no matrix inversion required.
            R_pta = self.W * np.abs(self.W)
            R_pta[~np.isfinite(R_pta)] = 1e-14
            U, _, _ = np.linalg.svd(self.W + 1e-14 * np.eye(N, dtype=np.float32))
            phi_mle = np.angle(U[:, 0] / U[idx, 0])
            diag_R_pta = np.diag(R_pta)
            for _ in range(10):
                exp_phi = np.exp(-1j * phi_mle)
                S_all   = R_pta.T @ exp_phi - diag_R_pta * exp_phi
                phi_mle = -np.angle(S_all)
            phi = phi_mle - phi_mle[idx]

        else:
            raise ValueError("Unknown method. Use 1=EMI, 2=MLE, 3=PTA.")

        # Normalize phase - match MATLAB exactly
        phi = np.angle(np.exp(1j * phi))

        # Normalize estimated phases for compression - match MATLAB
        v_ml = np.exp(1j * phi)
        v_ml = v_ml / np.linalg.norm(v_ml)

        # Calibrated coherence matrix - match MATLAB
        O = np.diag(np.exp(1j * phi))
        W_cal = O.conj().T @ self.W @ O  # Matrix multiplication (MATLAB's *)

        return phi, W_cal, v_ml

    @staticmethod
    def compute_slc_coherence_chunk(args):
        """
        Process a chunk of pixels for SLC coherence computation.
        Matches MATLAB's SLC_cov.m implementation exactly.
        
        Parameters:
        - args: tuple containing:
            - ii, ss: pair indices
            - chunk_start, chunk_end: chunk boundaries
            - nlines, nwidths: dimensions
            - RadiusRow, RadiusCol: window parameters
            - m1_initial, m2_initial: master and slave amplitudes
            - data: complex SLC data
            - shp_pixelind: pixel indices for SHP
        
        Returns:
        - tuple: (ii, ss, chunk_start, chunk_end, result)
        """
        ii, ss, chunk_start, chunk_end, nlines, nwidths, RadiusRow, RadiusCol, m1_initial, m2_initial, data, shp_pixelind = args
        
        # Extract chunk data
        chunk_width = chunk_end - chunk_start
        m1_chunk = m1_initial[:, chunk_start:chunk_end]
        m2_chunk = m2_initial[:, chunk_start:chunk_end]
        data_ii = data[:, chunk_start:chunk_end, ii]
        data_ss = data[:, chunk_start:chunk_end, ss]
        
        # Calculate phase difference and interferogram - match MATLAB
        Dphi = np.exp(1j * np.angle(data_ii * np.conj(data_ss)))  # Element-wise multiplication
        Intf = np.sqrt(m1_chunk * m2_chunk) * Dphi  # Element-wise multiplication
        
        # Pad once for window operations
        wh = 2 * RadiusRow + 1
        ww = 2 * RadiusCol + 1
        m1p = np.pad(m1_chunk, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
        m2p = np.pad(m2_chunk, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
        Ip  = np.pad(Intf,     ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')

        # Extract all sliding windows at once via stride_tricks → (nlines, chunk_width, wh, ww)
        def _sliding(arr):
            s = arr.strides
            return np.lib.stride_tricks.as_strided(
                arr,
                shape=(nlines, chunk_width, wh, ww),
                strides=(s[0], s[1], s[0], s[1])
            )

        # Transpose to column-major flat order (jj*nlines+kk) to match shp_pixelind columns
        m1_wins = _sliding(m1p).transpose(1, 0, 2, 3).reshape(nlines * chunk_width, wh * ww)
        m2_wins = _sliding(m2p).transpose(1, 0, 2, 3).reshape(nlines * chunk_width, wh * ww)
        I_wins  = _sliding(Ip).transpose(1, 0, 2, 3).reshape(nlines * chunk_width, wh * ww)

        # Gather SHP masks for all pixels in this chunk (column-major: jj*nlines+kk)
        col_range  = np.arange(chunk_start, chunk_end)              # (chunk_width,)
        row_range  = np.arange(nlines)                              # (nlines,)
        global_idx = (col_range[:, np.newaxis] * nlines
                      + row_range[np.newaxis, :]).reshape(-1)       # (N_pix,)
        chunk_shp  = shp_pixelind[:, global_idx]                    # (wh*ww, N_pix)

        # Vectorised coherence: no Python loops over pixels
        shp_T  = chunk_shp.T.astype(np.float32)                    # (N_pix, wh*ww)
        nu_all  = (I_wins  * shp_T).sum(axis=1)                    # complex (N_pix,)
        de1_all = (m1_wins * shp_T).sum(axis=1)                    # real
        de2_all = (m2_wins * shp_T).sum(axis=1)                    # real
        denom   = np.sqrt(de1_all * de2_all)
        safe    = np.where(denom > 0, denom, 1.0)
        result_flat = (nu_all / safe).real.astype(np.float32)       # preserve original real-part behaviour

        # Reshape back to (nlines, chunk_width): flat index = jj*nlines + kk
        result = result_flat.reshape(chunk_width, nlines).T

        return ii, ss, chunk_start, chunk_end, result

    def slc_cov(self, data, shp):
        """
        Estimate coherence matrix from SLC stack and SHP struct using parallel processing.
        
        Parameters:
        - data: 3D numpy array (nlines, nwidths, n_slc)
        - shp: dict with keys 'CalWin' and 'PixelInd'
        
        Returns:
        - Coh: 4D numpy array (n_slc, n_slc, nlines, nwidths), dtype complex64
        """
        
        nlines, nwidths, n_slc = data.shape
        
        # Normalize non-zero values
        mask_nonzero = data != 0
        data[mask_nonzero] = data[mask_nonzero] / np.abs(data[mask_nonzero])
        
        CalWin = shp["CalWin"]
        RadiusRow = (CalWin[0] - 1) // 2
        RadiusCol = (CalWin[1] - 1) // 2
        
        mlistack = np.abs(data)
        Coh = np.zeros((n_slc, n_slc, nlines, nwidths), dtype=np.float32)
        
        # Set diagonal elements to 1
        for ii in range(n_slc):
            Coh[ii, ii, :, :] = 1.0
        
        # Define chunk size
        chunk_width_multiplier = max(1, 4)  # Adjust based on memory considerations
        chunk_width = chunk_width_multiplier * (2 * RadiusCol + 1)
        num_chunks = (nwidths + chunk_width - 1) // chunk_width
        
        # Process pairs in parallel
        for ii in range(n_slc):
            m1_initial = mlistack[:, :, ii]
            
            for ss in range(ii + 1, n_slc):
                m2_initial = mlistack[:, :, ss]
                
                # Prepare arguments for parallel processing
                args_list = []
                for c in range(num_chunks):
                    chunk_start = c * chunk_width
                    chunk_end = min((c + 1) * chunk_width, nwidths)
                    
                    args_list.append((
                        ii, ss, chunk_start, chunk_end, nlines, nwidths,
                        RadiusRow, RadiusCol, m1_initial, m2_initial, data,
                        shp["PixelInd"]
                    ))
                
                # Process chunks based on their number
                if num_chunks <= 10:
                    for args in tqdm(
                        args_list,
                        desc="   ",
                        ncols=120,
                        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} chunks [{elapsed}<{remaining}]'
                    ):
                        ii_res, ss_res, start, end, result = self.compute_slc_coherence_chunk(args)
                        Coh[ii_res, ss_res, :, start:end] = np.abs(result)
                        Coh[ss_res, ii_res, :, start:end] = np.abs(result).conjugate()
                else:
                    # print(f"   -> Parallel processing for pair ({ii}, {ss}) with {num_chunks} chunks...")
                    
                    with ProcessPoolExecutor(max_workers=min(8, int(os.cpu_count()))) as executor:
                        futures = [executor.submit(self.compute_slc_coherence_chunk, args) for args in args_list]
                        
                        for future in tqdm(
                            as_completed(futures),
                            total=len(futures),
                            desc="   ",
                            ncols=120,
                            bar_format='   {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} chunks [{elapsed}<{remaining}]'
                        ):
                            ii_res, ss_res, start, end, result = future.result()
                            Coh[ii_res, ss_res, :, start:end] = np.abs(result)
                            Coh[ss_res, ii_res, :, start:end] = np.abs(result).conjugate()
        
        return Coh
    
    def slc_despeckle(self, data):
        print("-> Reducing speckle noise on SLC stack...")
        nlines, nwidths, npages = data.shape
        self.slcImg_despeckle = np.abs(data)

        CalWin    = self.shp["CalWin"]
        RadiusRow = (CalWin[0] - 1) // 2
        RadiusCol = (CalWin[1] - 1) // 2
        wh = 2 * RadiusRow + 1
        ww = 2 * RadiusCol + 1
        N_pix = nlines * nwidths

        # SHP masks: (wh*ww, nlines*nwidths), column-major (jj*nlines+kk)
        shp_pix = self.shp["PixelInd"]                              # (wh*ww, N_pix)
        counts  = np.maximum(shp_pix.sum(axis=0), 1).astype(np.float32)  # (N_pix,)

        for ii in tqdm(range(npages), total=npages, desc="   -> ADP. DESPECKLING: ", unit="pair"):
            band   = self.slcImg_despeckle[:, :, ii].astype(np.float32)
            padded = np.pad(band, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')

            # All sliding windows at once → (nlines, nwidths, wh, ww)
            s = padded.strides
            windows = np.lib.stride_tricks.as_strided(
                padded,
                shape=(nlines, nwidths, wh, ww),
                strides=(s[0], s[1], s[0], s[1])
            )
            # Column-major flatten: (N_pix=nwidths*nlines, wh*ww) via transpose(1,0,2,3)
            wins_flat = windows.transpose(1, 0, 2, 3).reshape(N_pix, wh * ww)

            # Vectorised SHP mean: sum of selected values / count
            means = (wins_flat * shp_pix.T).sum(axis=1) / counts   # (N_pix,)

            # Reshape column-major back to (nlines, nwidths)
            self.slcImg_despeckle[:, :, ii] = means.reshape(nwidths, nlines).T
        
    def interf_export(self, path, extension):
        """
        Export interferogram stack to binary files compatible with SAR processors.

        Parameters:
        - infstack: np.ndarray, shape (nlines, nwidths, n_interf), complex64
        - inflist: np.ndarray, shape (n_interf, 2), each row contains [master_id, slave_id]
        - path: str, output directory
        - extension: str, file extension (e.g., '.bin', '.int')
        - InSAR_processor: str, either 'snap' or 'isce'
        """
        print("-> Exporting interferogram...")
        nlines, nwidths, n_interf = self.interfstack_ComSAR.shape

        real_index = np.arange(0, nwidths * 2, 2)
        imag_index = np.arange(1, nwidths * 2, 2)
        line_cpx = np.zeros(nwidths * 2, dtype=np.float32)

        if self.Unified_flag:
            master_id = self.slcstack_ComSAR_filename[self.reference_UnifiedSAR_ind]
        else:
            master_id = self.slcstack_ComSAR_filename[self.reference_ComSAR_ind]
        for i in range(n_interf):
            slave_id = self.interfstack_ComSAR_filename[i]
        if self.InSAR_processor == 'snap':
            filename = os.path.join(path, f"{master_id}_{slave_id}{extension}")
            fid = open(filename, 'wb')
        elif self.InSAR_processor == 'isce':
            isce_dir = os.path.join(path, str(slave_id))
            os.makedirs(isce_dir, exist_ok=True)
            filename = os.path.join(isce_dir, f"isce_minrefdem.int{extension}")
            fid = open(filename, 'wb')
        else:
            raise ValueError("InSAR_processor not supported. Use 'snap' or 'isce'.")

        data = np.squeeze(self.interfstack_ComSAR[:, :, i])
        for k in range(nlines):
            line_cpx[real_index] = np.real(data[k, :])
            line_cpx[imag_index] = np.imag(data[k, :])
            fid.write(line_cpx.tobytes())
        fid.close()
        
    def slc_export(self, path, extension):
        print("-> Exporting SLC stack...")
        """
        Export SLC stack to binary files compatible with SAR processors.

        Parameters:
        - slcstack: np.ndarray, shape (nlines, nwidths, n_slc), dtype=complex64
        - slclist: list or np.ndarray of SLC identifiers (length = n_slc)
        - path: str, output directory
        - extension: str, file extension (e.g., '.slc', '.bin')
        - InSAR_processor: str, either 'snap' or 'isce'
        - reference_index: int, index of reference SLC (0-based)
        """
        nlines, nwidths, n_slc = self.slcstack_ComSAR.shape
        real_index = np.arange(0, nwidths * 2, 2)
        imag_index = np.arange(1, nwidths * 2, 2)
        line_cpx = np.zeros(nwidths * 2, dtype=np.float32)

        for i in range(n_slc):
            if self.InSAR_processor == 'snap':
                filename = os.path.join(path, f"{self.slcstack_ComSAR_filename[i]}{extension}")
                fid = open(filename, 'wb')
            elif self.InSAR_processor == 'isce':
                if i == self.reference_ComSAR_ind:
                    out_dir = os.path.join(path, "reference")
                    os.makedirs(out_dir, exist_ok=True)
                    filename = os.path.join(out_dir, f"reference.slc{extension}")
                else:
                    out_dir = os.path.join(path, str(self.slcstack_ComSAR_filename[i]))
                    os.makedirs(out_dir, exist_ok=True)
                    filename = os.path.join(out_dir, f"secondary.slc{extension}")
                fid = open(filename, 'wb')
            else:
                raise ValueError("Unsupported InSAR_processor. Use 'snap' or 'isce'.")

            data = np.squeeze(self.slcstack_ComSAR[:, :, i])
            for k in range(nlines):
                line_cpx[real_index] = np.real(data[k, :])
                line_cpx[imag_index] = np.imag(data[k, :])
                fid.write(line_cpx.tobytes())
            fid.close()

    def run(self):
        nlines, nwidths, n_interf = self.interfstack["datastack"].shape
        n_slc = n_interf + 1

        # Normalize the interferogram stack
        non_zero_mask = self.interfstack["datastack"] != 0
        self.interfstack["datastack"][non_zero_mask] = self.interfstack["datastack"][non_zero_mask] / np.abs(self.interfstack["datastack"][non_zero_mask])
        reference_ind = list(set(self.slcstack["filename"]) - set(self.interfstack["filename"]))[0]
        reference_idx = self.slcstack["filename"].index(reference_ind)

        # Build full interferogram stack including reference image
        inf_full = np.zeros((nlines, nwidths, n_slc), dtype=np.complex64)
        if reference_idx > 0:
            inf_full[:, :, :reference_idx] = self.interfstack["datastack"][:, :, :reference_idx]
            inf_full[:, :, reference_idx] = np.abs(self.slcstack["datastack"][:, :, reference_idx - 1])
            inf_full[:, :, reference_idx + 1:] = self.interfstack["datastack"][:, :, reference_idx:]
        else:
            inf_full[:, :, 0] = np.abs(self.slcstack["datastack"][:, :, 0])
            inf_full[:, :, 1:n_slc] = self.interfstack["datastack"]

        self.interfstack["datastack"] = inf_full
        del inf_full

        # Get SLC amplitude
        self.interfstack["datastack"] = np.abs(self.slcstack["datastack"]) * np.exp(1j * np.angle(self.interfstack["datastack"]))

        # Initial mini stack indices (0-based)
        mini_ind = list(range(0, n_slc, self.miniStackSize))

        # Check if reference index is in mini_ind
        self.reference_ComSAR_ind = mini_ind.index(reference_idx) if reference_idx in mini_ind else 0
        if self.reference_ComSAR_ind == 0:
            # Add reference index and sort
            mini_ind.append(reference_idx)
            mini_ind = sorted(mini_ind)

            temp_diff = [self.miniStackSize] + [mini_ind[i] - mini_ind[i-1] for i in range(1, len(mini_ind))]

            one_image_ind = [i for i, diff in enumerate(temp_diff) if diff < 2]

            self.reference_ComSAR_ind = mini_ind.index(reference_idx)

            # Two images needed for interferometric phase
            if one_image_ind:
                for idx in one_image_ind:
                    if self.reference_ComSAR_ind != idx:
                        mini_ind[idx] = mini_ind[idx] + 1
                    elif idx > 1:
                        mini_ind[idx - 1] = mini_ind[idx - 1] - 1
                    else:
                        mini_ind[idx + 1] = mini_ind[idx + 1] + 1

        # Ensure last index is not equal to n_slc (need 2 images per mini-stack)
        if mini_ind[-1] == n_slc - 1:
            mini_ind[-1] = mini_ind[-1] - 1
            
        print("-> Performing coherence estimation and phase linking...")

        # Number of mini stacks
        numMiniStacks = len(mini_ind)

        # Compressed SLCs stack
        self.compressed_SLCs = np.zeros((nlines, nwidths, numMiniStacks), dtype=np.float32)

        if self.Unified_flag:
            self.Unified_ind = np.arange(mini_ind[0], n_slc)
            try:
                self.reference_UnifiedSAR_ind = list(self.Unified_ind).index(reference_idx)
            except ValueError:
                self.reference_UnifiedSAR_ind = -1  # not found

            self.N_unified_SAR = len(self.Unified_ind)
            self.Unified_SAR = np.zeros((nlines, nwidths, self.N_unified_SAR), dtype=np.float32)

        for k in range(numMiniStacks):
            if k == numMiniStacks - 1:
                cal_ind = np.arange(mini_ind[k], n_slc)
            else:
                cal_ind = np.arange(mini_ind[k], mini_ind[k+1])

            # Coherence matrix from selected stack
            Coh_temp = self.slc_cov(self.interfstack["datastack"][:, :, cal_ind], self.shp)

            # Phase linking
            phi_PL, _, v_PL = self.interf_linking(Coh_temp, method=self.phase_linking_method)

            # Compress SLCs via coherent summation
            self.compressed_SLCs[:, :, k] = np.sum(v_PL * self.interfstack["datastack"][:, :, cal_ind], axis=2)
            if self.Unified_flag:
                self.Unified_SAR[:, :, cal_ind - mini_ind[0]] = phi_PL

        # Optional SHP recomputation
        # if compressed_SLCs.shape[2] > 15:
        #     self.shp = SHP_SelPoint(np.abs(compressed_SLCs), self.shp["CalWin"], Alpha)

        # Phase linking on compressed SLCs
        cov_compressed_slc = self.slc_cov(self.compressed_SLCs, self.shp)
        phi_PL_compressed, Coh_cal, _ = self.interf_linking(cov_compressed_slc,
                                                             self.reference_ComSAR_ind,
                                                             method=self.phase_linking_method)

        if self.Unified_flag:
            # Update full time series
            for k in range(numMiniStacks):
                if k == numMiniStacks - 1:
                    cal_ind = np.arange(mini_ind[k], n_slc)
                else:
                    cal_ind = np.arange(mini_ind[k], mini_ind[k+1])
                
                # Equation 3 in [1]
                self.Unified_SAR[:, :, cal_ind - mini_ind[0]] += np.repeat(
                    phi_PL_compressed[:, :, k:k+1], 
                    len(cal_ind), 
                    axis=2
                )

            # Remove reference from unified SAR
            self.Unified_SAR = np.delete(self.Unified_SAR, self.reference_UnifiedSAR_ind, axis=2)

            # Phase filtering
            mask_coh = Coh_cal > self.Cohthre
            mask_PS = self.shp["BroNum"] > self.BroNumthre
            mask = np.logical_and(mask_PS, mask_coh)  # PS keep
            mask = np.repeat(mask[:, :, np.newaxis], self.N_unified_SAR - 1, axis=2)

            # Get indices without reference
            Unified_ind_no_ref = self.Unified_ind
            Unified_ind_no_ref = np.delete(Unified_ind_no_ref, self.reference_UnifiedSAR_ind)
            self.interfstack_ComSAR = self.interfstack["datastack"][:, :, Unified_ind_no_ref]
            self.interfstack_ComSAR[mask] = np.abs(self.interfstack_ComSAR[mask]) * np.exp(1j * self.Unified_SAR[mask])

            # DeSpeckle for unified SLCs
            self.slcstack_ComSAR = self.slcstack["datastack"][:, :, self.Unified_ind]
            self.slc_despeckle(data = self.slcstack_ComSAR)  # Assuming this returns the despeckled image
            mask_coh = Coh_cal > self.Cohthre_slc_filt
            mask = np.logical_and(mask_PS, mask_coh)  # PS keep
            mask = np.repeat(mask[:, :, np.newaxis], self.N_unified_SAR, axis=2)
            self.slcstack_ComSAR[mask] = np.abs(self.slcImg_despeckle[mask]) * np.exp(1j * np.angle(self.slcstack_ComSAR[mask]))

            # Update filenames for unified ComSAR
            self.slcstack_ComSAR_filename = [self.slcstack["filename"][i] for i in self.Unified_ind]
            mask = np.isin(self.interfstack["filename"], self.slcstack_ComSAR_filename)
            self.interfstack_ComSAR_filename = [self.interfstack["filename"][i] for i in np.where(mask)[0]]

        else:
            # Work only with compressed data
            phi_PL_compressed = np.delete(phi_PL_compressed, self.reference_ComSAR_ind, axis=2)

            # Phase filtering
            mask_coh = Coh_cal > self.Cohthre
            mask_PS = self.shp["BroNum"] > self.BroNumthre
            mask = np.logical_and(mask_PS, mask_coh)  # PS keep
            mask = np.repeat(mask[:, :, np.newaxis], numMiniStacks - 1, axis=2)

            # Get indices without reference
            mini_ind_no_ref = mini_ind.copy()
            mini_ind_no_ref = np.delete(mini_ind_no_ref, self.reference_ComSAR_ind)
            self.interfstack_ComSAR = self.interfstack["datastack"][:, :, mini_ind_no_ref]
            self.interfstack_ComSAR[mask] = np.abs(self.interfstack_ComSAR[mask]) * np.exp(1j * phi_PL_compressed[mask])

            # DeSpeckle for Compressed SLCs
            self.slcstack_ComSAR = self.slcstack["datastack"][:, :, mini_ind]
            self.slc_despeckle(data = self.compressed_SLCs)  # Assuming this returns the despeckled image
            mask_coh = Coh_cal > self.Cohthre_slc_filt
            mask = np.logical_and(mask_PS, mask_coh)
            mask = np.repeat(mask[:, :, np.newaxis], numMiniStacks, axis=2)
            self.slcstack_ComSAR[mask] = np.abs(self.slcImg_despeckle[mask]) * np.exp(1j * np.angle(self.compressed_SLCs[mask]))

            # Update filenames for compressed ComSAR
            self.slcstack_ComSAR_filename = [self.slcstack["filename"][i] for i in mini_ind]
            mask = np.isin(self.interfstack["filename"], self.slcstack_ComSAR_filename)
            self.interfstack_ComSAR_filename = [self.interfstack["filename"][i] for i in np.where(mask)[0]]

        # Export results
        self.interf_export(self.InSAR_path + '/diff0', '.comp')
        self.slc_export(self.InSAR_path +'/rslc', '.csar')