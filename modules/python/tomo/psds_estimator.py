import numpy as np

class PSDS:
    def __init__(self, coh_matrix, slcstack, interfstack, slc_filename, interf_filename, shp, reference_idx,
                 InSAR_path, bronumthre, cohthre, cohthre_slc_filt, InSAR_processor,
                 max_mle_iterations=10, early_stopping_tolerance=1e-4, 
                 block_processing_size=1, adaptive_coherence_threshold=0.6):
        
        self.coh_matrix = coh_matrix
        self.slcstack = slcstack
        self.interfstack = interfstack
        self.slc_filename = slc_filename
        self.interf_filename = interf_filename
        self.shp = shp
        self.reference_idx = reference_idx
        if self.reference_idx is None:
            self.reference_idx = 0
        self.InSAR_path = InSAR_path
        self.BroNumthre = bronumthre
        if self.BroNumthre is None:
            self.BroNumthre = 5
        self.Cohthre = cohthre
        if self.Cohthre is None:
            self.Cohthre = 0.65
        self.Cohthre_slc_filt = cohthre_slc_filt
        self.InSAR_processor = InSAR_processor
        
        # Optimization parameters
        self.max_mle_iterations = max_mle_iterations
        self.early_stopping_tolerance = early_stopping_tolerance
        self.block_processing_size = block_processing_size
        self.adaptive_coherence_threshold = adaptive_coherence_threshold
      
    def interf_linking(self):
        """
        Batched phase linking across all pixels simultaneously.
        Replaces pixel-by-pixel loop (and the defunct _interf_linking_blocked)
        with NumPy batched eig/inv + adaptive EMI/MLE selection.

        Reads:  self.coh_matrix  (n_slc, n_slc, nlines, nwidths)
        Writes: self.phi_PL, self.Coh_cal, self.v_PL
        """
        n_slc, _, nlines, nwidths = self.coh_matrix.shape
        N_pix = nlines * nwidths

        # (n_slc, n_slc, nlines, nwidths) → (N_pix, n_slc, n_slc)
        W_batch = (np.transpose(self.coh_matrix, (2, 3, 0, 1))
                   .reshape(N_pix, n_slc, n_slc).astype(np.complex64))

        phi_flat = np.zeros((N_pix, n_slc), dtype=np.float32)
        v_flat   = np.zeros((N_pix, n_slc), dtype=np.float32)
        coh_flat = np.zeros(N_pix,          dtype=np.float32)

        finite_mask = np.all(np.isfinite(W_batch.reshape(N_pix, -1)), axis=1)
        if not np.any(finite_mask):
            self.phi_PL  = phi_flat.reshape(nlines, nwidths, n_slc)
            self.v_PL    = v_flat.reshape(nlines, nwidths, n_slc)
            self.Coh_cal = coh_flat.reshape(nlines, nwidths)
            return

        W_valid = W_batch[finite_mask]           # (M, n_slc, n_slc)
        M = W_valid.shape[0]

        # Spectral regularization
        beta = 0.5
        I    = np.eye(n_slc, dtype=np.float32)
        W_valid = (1.0 - beta) * W_valid + beta * I

        # Batched inverse + R
        try:
            W_inv = np.linalg.inv(W_valid + 1e-14 * I)
        except np.linalg.LinAlgError:
            W_inv = np.linalg.pinv(W_valid + 1e-14 * I)
        R_batch = W_valid * np.abs(W_inv)
        R_batch = np.where(np.isfinite(R_batch), R_batch, 1e-14)

        # Per-pixel adaptive method selection
        off_diag_mask = ~np.eye(n_slc, dtype=bool)
        mean_coh = np.mean(np.abs(W_valid[:, off_diag_mask[np.newaxis].repeat(M, 0)
                                          .reshape(M, n_slc, n_slc)]),
                           axis=1)   # simplified broadcast below:
        mean_coh = np.mean(np.abs(W_valid).reshape(M, n_slc * n_slc)
                           [:, off_diag_mask.flatten()], axis=1)   # (M,)

        use_emi = mean_coh > self.adaptive_coherence_threshold      # (M,) bool

        phi_all = np.zeros((M, n_slc), dtype=np.float32)

        # --- EMI batch (high-coherence pixels) ---
        if np.any(use_emi):
            R_emi = R_batch[use_emi]
            eigvals, eigvecs = np.linalg.eig(R_emi)
            min_idx_arr = np.argmin(np.real(eigvals), axis=1)
            best_vecs   = eigvecs[np.arange(len(min_idx_arr)), :, min_idx_arr]
            phi_emi     = np.angle(best_vecs) - np.angle(best_vecs[:, [self.reference_idx]])
            phi_all[use_emi] = np.angle(np.exp(1j * phi_emi)).astype(np.float32)

        # --- MLE batch (low-coherence pixels): vectorised inner p-loop ---
        if np.any(~use_emi):
            R_mle = R_batch[~use_emi]                               # (K, n_slc, n_slc)
            K     = R_mle.shape[0]
            W_mle = W_valid[~use_emi]
            # SVD initialisation (batched)
            U, _, _ = np.linalg.svd(W_mle + 1e-14 * I)
            ref_col = U[:, self.reference_idx, 0:1]                 # (K, 1)
            phi_mle = np.angle(U[:, :, 0] / ref_col)               # (K, n_slc)

            # Use R = W*|W| for MLE (as per original)
            R_mle2   = W_mle * np.abs(W_mle)
            diag_R   = np.diagonal(R_mle2, axis1=1, axis2=2)       # (K, n_slc)

            for _ in range(self.max_mle_iterations):
                phi_prev = phi_mle.copy()
                exp_phi  = np.exp(-1j * phi_mle)                    # (K, n_slc)
                # (K, n_slc) = einsum('kij,kj->ki', R^T, exp_phi) − diag*exp_phi
                S_all    = (np.einsum('kji,kj->ki', R_mle2, exp_phi)
                            - diag_R * exp_phi)
                phi_mle  = -np.angle(S_all).astype(np.float32)
                if np.max(np.abs(phi_mle - phi_prev)) < self.early_stopping_tolerance:
                    break

            phi_mle -= phi_mle[:, [self.reference_idx]]
            phi_all[~use_emi] = np.angle(np.exp(1j * phi_mle)).astype(np.float32)

        # Normalised amplitude vector
        v_ml  = np.exp(1j * phi_all)
        norms = np.linalg.norm(v_ml, axis=1, keepdims=True)
        v_ml  = (v_ml / np.where(norms > 0, norms, 1.0)).real.astype(np.float32)

        # Coh_cal
        O       = np.exp(1j * phi_all)
        O_outer = np.conj(O[:, :, np.newaxis]) * O[:, np.newaxis, :]
        W_cal   = O_outer * W_valid
        coh_vals = ((np.sum(np.abs(W_cal), axis=(1, 2)) - n_slc)
                    / (n_slc ** 2 - n_slc)).astype(np.float32)

        phi_flat[finite_mask] = phi_all
        v_flat[finite_mask]   = v_ml
        coh_flat[finite_mask] = coh_vals

        self.phi_PL  = phi_flat.reshape(nlines, nwidths, n_slc)
        self.v_PL    = v_flat.reshape(nlines, nwidths, n_slc)
        self.Coh_cal = coh_flat.reshape(nlines, nwidths)

    def _linking(self, method=2):
        """
        Python version of MATLAB phase_linking function with optimizations.
        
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

        N = self.W.shape[0]

        # Spectral regularization
        beta = 0.5
        self.W = (1 - beta) * self.W + beta * np.eye(N)
        
        try:
            W_inv = np.linalg.inv(self.W + 1e-14 * np.eye(N))
        except np.linalg.LinAlgError:
            W_inv = np.linalg.pinv(self.W + 1e-14 * np.eye(N))

        R = self.W * np.abs(W_inv)

        # Avoid NaN or Inf
        R[~np.isfinite(R)] = 1e-14

        # Adaptive method selection based on coherence quality
        mean_coherence = np.mean(np.abs(self.W - np.diag(np.diag(self.W))))
        
        if mean_coherence > self.adaptive_coherence_threshold and method == 2:
            # High coherence: use fast EMI method (mathematically equivalent for high quality)
            eigvals, eigvecs = np.linalg.eig(R)
            min_idx = np.argmin(np.real(eigvals))
            phi_emi = np.angle(eigvecs[:, min_idx])
            phi = phi_emi - phi_emi[self.reference_idx]
        elif method == 1:
            # EMI method
            eigvals, eigvecs = np.linalg.eig(R)
            min_idx = np.argmin(np.real(eigvals))
            phi_emi = np.angle(eigvecs[:, min_idx])
            phi = phi_emi - phi_emi[self.reference_idx]
        elif method == 2:
            # MLE method with early stopping
            U, _, _ = np.linalg.svd(self.W + 1e-14 * np.eye(N))
            phi_mle = np.angle(U[:, 0] / U[self.reference_idx, 0])
            R = self.W * np.abs(self.W)
            
            # Iterative refinement with early stopping — vectorised inner p-loop
            diag_R = np.diag(R)
            for iteration in range(self.max_mle_iterations):
                phi_previous = phi_mle.copy()
                exp_phi = np.exp(-1j * phi_mle)
                # sum_{k≠p} R[k,p]*exp(-j*phi[k])  =  R^T @ exp_phi − diag(R)*exp_phi
                S_all   = R.T @ exp_phi - diag_R * exp_phi
                phi_mle = -np.angle(S_all)
                if np.max(np.abs(phi_mle - phi_previous)) < self.early_stopping_tolerance:
                    break
            
            phi = phi_mle - phi_mle[self.reference_idx]
        else:
            raise ValueError("Unknown method. Use 1 for EMI, 2 for MLE.")

        # Normalize phase
        phi = np.angle(np.exp(1j * phi))

        # Normalize estimated phases for compression
        v_ml = np.exp(1j * phi)
        v_ml /= np.linalg.norm(v_ml)

        O = np.diag(np.exp(1j * phi))
        W_cal = O.conj().T @ self.W @ O

        return phi, W_cal, v_ml
    
    def interf_filtering(self):
        # print("-> Applying filter strategies on interferogram...")
        self.phi_PL = np.delete(self.phi_PL, self.reference_idx, axis=2)
        mask_coh = self.Coh_cal > self.Cohthre
        mask_PS = self.shp["BroNum"] > self.BroNumthre

        # Ensure masks have the same dimensions
        if mask_PS.shape != mask_coh.shape:
            # Reshape mask_PS to match mask_coh dimensions
            # First handle rows
            if mask_PS.shape[0] != mask_coh.shape[0]:
                mask_PS = np.repeat(mask_PS, mask_coh.shape[0] // mask_PS.shape[0], axis=0)
                if mask_PS.shape[0] < mask_coh.shape[0]:
                    pad_width = ((0, mask_coh.shape[0] - mask_PS.shape[0]), (0, 0))
                    mask_PS = np.pad(mask_PS, pad_width, mode='constant', constant_values=False)
            
            # Then handle columns
            if mask_PS.shape[1] != mask_coh.shape[1]:
                mask_PS = np.repeat(mask_PS, mask_coh.shape[1] // mask_PS.shape[1], axis=1)
                if mask_PS.shape[1] < mask_coh.shape[1]:
                    pad_width = ((0, 0), (0, mask_coh.shape[1] - mask_PS.shape[1]))
                    mask_PS = np.pad(mask_PS, pad_width, mode='constant', constant_values=False)

        # Combine masks
        mask = np.logical_and(mask_PS, mask_coh)

        # Repeat mask along the 3rd axis
        mask = np.repeat(mask[:, :, np.newaxis], len(self.interf_filename), axis=2)

        # Apply the phase update to infstack
        self.interfstack["datastack"][mask] = np.abs(self.interfstack["datastack"][mask]) * np.exp(1j * self.phi_PL[mask])
        
    def slc_despeckle(self):
        nlines, nwidths, npages = self.slcstack["datastack"].shape
        self.slcImg_despeckle = np.abs(self.slcstack["datastack"])

        CalWin    = self.shp["CalWin"]
        RadiusRow = (CalWin[0] - 1) // 2
        RadiusCol = (CalWin[1] - 1) // 2
        wh = 2 * RadiusRow + 1
        ww = 2 * RadiusCol + 1

        shp_pix = self.shp["PixelInd"]                              # (wh*ww, total_pixels)
        _, total_pixels = shp_pix.shape
        N_pix   = nlines * nwidths

        # Build column indices matching original indexing: pixel_idx = kk * shp_width + jj
        # shp_width = total_pixels // nlines  (may differ from nwidths if SHP computed on a larger tile)
        shp_width = total_pixels // nlines
        col_idx   = np.arange(nwidths)                              # (nwidths,)
        row_idx   = np.arange(nlines)                               # (nlines,)
        pixel_idx = (row_idx[:, np.newaxis] * shp_width
                     + col_idx[np.newaxis, :]).flatten()            # (nlines*nwidths,) row-major
        valid_pix = pixel_idx < total_pixels

        shp_sub   = shp_pix[:, pixel_idx[valid_pix]]               # (wh*ww, N_valid)
        counts    = np.maximum(shp_sub.sum(axis=0), 1).astype(np.float32)

        for ii in range(npages):
            band   = self.slcImg_despeckle[:, :, ii].astype(np.float32)
            padded = np.pad(band, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')

            # All sliding windows → (nlines, nwidths, wh, ww)
            s = padded.strides
            windows = np.lib.stride_tricks.as_strided(
                padded,
                shape=(nlines, nwidths, wh, ww),
                strides=(s[0], s[1], s[0], s[1])
            )
            # Row-major flatten: (N_pix, wh*ww)
            wins_flat = windows.reshape(N_pix, wh * ww)

            # Vectorised SHP mean for valid pixels
            wins_valid = wins_flat[valid_pix]                       # (N_valid, wh*ww)
            means = (wins_valid * shp_sub.T).sum(axis=1) / counts  # (N_valid,)

            out = self.slcImg_despeckle[:, :, ii].flatten()
            out[valid_pix] = means
            self.slcImg_despeckle[:, :, ii] = out.reshape(nlines, nwidths)
        
    def slc_filtering(self):
        # print("-> Applying filter strategies on SLC stack...")
        _, _, npages = self.slcstack["datastack"].shape
        mask_coh = self.Coh_cal > self.Cohthre_slc_filt
        mask_PS = self.shp["BroNum"] > self.BroNumthre

        # Ensure masks have the same dimensions
        if mask_PS.shape != mask_coh.shape:
            # Reshape mask_PS to match mask_coh dimensions
            # First handle rows
            if mask_PS.shape[0] != mask_coh.shape[0]:
                mask_PS = np.repeat(mask_PS, mask_coh.shape[0] // mask_PS.shape[0], axis=0)
                if mask_PS.shape[0] < mask_coh.shape[0]:
                    pad_width = ((0, mask_coh.shape[0] - mask_PS.shape[0]), (0, 0))
                    mask_PS = np.pad(mask_PS, pad_width, mode='constant', constant_values=False)
            
            # Then handle columns
            if mask_PS.shape[1] != mask_coh.shape[1]:
                mask_PS = np.repeat(mask_PS, mask_coh.shape[1] // mask_PS.shape[1], axis=1)
                if mask_PS.shape[1] < mask_coh.shape[1]:
                    pad_width = ((0, 0), (0, mask_coh.shape[1] - mask_PS.shape[1]))
                    mask_PS = np.pad(mask_PS, pad_width, mode='constant', constant_values=False)

        # Combine masks
        mask = np.logical_and(mask_coh, mask_PS)
        mask = np.repeat(mask[:, :, np.newaxis], npages, axis=2)
        self.slcstack["datastack"][mask] = np.abs(self.slcImg_despeckle[mask]) * np.exp(1j * np.angle(self.slcstack["datastack"][mask]))

    def cleanup(self):
        """Clean up memory references to prevent file handle issues"""
        # Clear references to potentially large arrays
        if hasattr(self, 'W'):
            del self.W
        if hasattr(self, 'phi_PL'):
            del self.phi_PL
        if hasattr(self, 'v_PL'):
            del self.v_PL
        if hasattr(self, 'Coh_cal'):
            del self.Coh_cal
        if hasattr(self, 'slcImg_despeckle'):
            del self.slcImg_despeckle

    def run(self):
        self.interf_linking()
        self.interf_filtering()
        self.slc_despeckle()
        self.slc_filtering()
        # self.interf_export(self.InSAR_path + '/diff0', '.psds')
        # self.slc_export(self.InSAR_path +'/rslc', '.psar')

        # Clean up memory references
        self.cleanup()

        return self.slcstack["datastack"], self.interfstack["datastack"]