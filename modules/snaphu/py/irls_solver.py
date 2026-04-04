import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
from scipy.fft import next_fast_len
import torch
try:
    from torch_dct import dct_2d, idct_2d
except ImportError:
    # Minimal DCT implementation if torch_dct is missing
    def dct_2d(x):
        # This is a placeholder, in real use torch_dct is highly recommended
        return torch.fft.fft2(x).real
    def idct_2d(x):
        return torch.fft.ifft2(x).real

class RefinedIRLSSolver:
    """
    Refined Iteratively Reweighted Least Squares (IRLS) Solver for InSAR Phase Unwrapping.
    Combines Network Flow (MCF) initialization with L1-norm IRLS optimization.
    """
    
    def __init__(self, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

    def solve(self, wrapped_phase, costs=None, weights=None, max_iter=50, target_rms=0.01, epsilon=0.001, mcf_init=True):
        """
        Solve unwrapping problem.
        Args:
            wrapped_phase: 2D numpy array (radians)
            costs: Dictionary with 'row_costs' and 'col_costs' (arc weights)
            weights: 2D numpy array (0 to 1), optional node weights for IRLS
            max_iter: Max IRLS iterations
            target_rms: Target RMS residual (stop early if reached)
            epsilon: Epsilon for IRLS L1 approximation
            mcf_init: Whether to use MCF for initialization (SNAPHU style)
        """
        nrow, ncol = wrapped_phase.shape
        
        # 1. Initialization
        if mcf_init:
            # Use real costs if available, otherwise uniform
            k_init = self._mcf_initialization(wrapped_phase, costs=costs)
            # Integrate to get initial guess
            init_guess = self._integrate_phase(wrapped_phase, k_init)
        else:
            init_guess = None

        # 2. IRLS Refinement
        unwrapped, rms = self._irls_core(
            wrapped_phase,
            weights=weights,
            init_guess=init_guess,
            max_iter=max_iter,
            target_rms=target_rms,
            epsilon=epsilon
        )

        # 3. Fix residual 2π streak artifacts (MCF branch-cut offsets along rows/cols)
        unwrapped = self._fix_streak_artifacts(wrapped_phase, unwrapped)

        return unwrapped, rms

    @staticmethod
    def _fix_streak_artifacts(wrapped_phase, unwrapped, valid_mask=None):
        """
        Detect and correct 2π offset errors between horizontally adjacent connected regions.
        These appear as horizontal bands when MCF branch-cuts are placed along rows.

        Strategy: scan each row boundary — if the median phase difference between two
        adjacent row-bands is close to a non-zero multiple of 2π, shift the lower band.
        """
        TWOPI = 2 * np.pi
        result = unwrapped.copy()
        nrow, ncol = result.shape

        if valid_mask is None:
            valid_mask = ~np.isnan(wrapped_phase)

        # Re-wrap the unwrapped phase and compute per-pixel integer offset
        rewrapped = np.angle(np.exp(1j * result))
        residual_cycles = np.where(
            valid_mask,
            np.round((result - rewrapped) / TWOPI),
            np.nan
        )

        global_ref = np.nanmedian(residual_cycles)
        if np.isnan(global_ref):
            return result

        # --- Pass 1: correct horizontal streaks (row-wise offsets) — vectorized ---
        row_median = np.nanmedian(residual_cycles, axis=1)          # (nrow,)
        row_delta = np.where(np.isnan(row_median), 0.0, np.round(row_median - global_ref))
        result -= (row_delta[:, np.newaxis] * TWOPI)                # broadcast over cols

        # Recompute residuals after row correction
        rewrapped = np.angle(np.exp(1j * result))
        residual_cycles = np.where(valid_mask, np.round((result - rewrapped) / TWOPI), np.nan)
        global_ref = np.nanmedian(residual_cycles)

        # --- Pass 2: correct vertical streaks (col-wise offsets) — vectorized ---
        col_median = np.nanmedian(residual_cycles, axis=0)          # (ncol,)
        col_delta = np.where(np.isnan(col_median), 0.0, np.round(col_median - global_ref))
        result -= (col_delta[np.newaxis, :] * TWOPI)                # broadcast over rows

        return result

    def _mcf_initialization(self, wrapped_phase, costs=None):
        """Full Cost-Aware Dual-MST residue balancing"""
        nrow, ncol = wrapped_phase.shape
        PI = np.pi
        TWOPI = 2 * PI

        # 1. Calculate residues
        d1 = ((wrapped_phase[:-1, 1:] - wrapped_phase[:-1, :-1] + PI) % TWOPI) - PI
        d2 = ((wrapped_phase[1:, 1:] - wrapped_phase[:-1, 1:] + PI) % TWOPI) - PI
        d3 = ((wrapped_phase[1:, :-1] - wrapped_phase[1:, 1:] + PI) % TWOPI) - PI
        d4 = ((wrapped_phase[:-1, :-1] - wrapped_phase[1:, :-1] + PI) % TWOPI) - PI
        residues = np.round((d1 + d2 + d3 + d4) / TWOPI).astype(np.int32)

        if not np.any(residues):
            return np.zeros((nrow-1, ncol), dtype=np.int16), np.zeros((nrow, ncol - 1), dtype=np.int16)

        # 2. Build Dual Graph with Costs (fully vectorized — no Python loops)
        num_loops = (nrow - 1) * (ncol - 1)
        sink_idx = num_loops
        ncol1 = ncol - 1

        if costs is not None:
            # StaMPS costs = variance (sigsq). High variance = noisy = low quality.
            # MST minimizes total edge weight, so it prefers LOW-cost edges.
            # We WANT branch cuts on high-variance (low-coherence) areas → invert so
            # high-variance gets LOW cost and is preferred by the minimum spanning tree.
            eps = np.float64(1e-6)
            row_c = 1.0 / (costs['row_costs'].astype(np.float64) + eps)
            col_c = 1.0 / (costs['col_costs'].astype(np.float64) + eps)
        else:
            row_c = np.ones((nrow-1, ncol))
            col_c = np.ones((nrow, ncol1))

        # Primal vertical edges (row_costs) cross dual horizontal edges
        # For (i,j): u=loop(i,j-1), v=loop(i,j)
        i_r, j_r = np.mgrid[0:nrow-1, 0:ncol]
        u_r = np.where((j_r - 1 >= 0) & (j_r - 1 < ncol1), i_r * ncol1 + (j_r - 1), sink_idx)
        v_r = np.where(j_r < ncol1, i_r * ncol1 + j_r, sink_idx)
        mask_r = u_r != v_r

        # Primal horizontal edges (col_costs) cross dual vertical edges
        # For (i,j): u=loop(i,j), v=loop(i-1,j)
        i_c, j_c = np.mgrid[0:nrow, 0:ncol1]
        u_c = np.where(i_c < nrow - 1, i_c * ncol1 + j_c, sink_idx)
        v_c = np.where(i_c - 1 >= 0, (i_c - 1) * ncol1 + j_c, sink_idx)
        mask_c = u_c != v_c

        dual_u = np.concatenate([u_r[mask_r], u_c[mask_c]])
        dual_v = np.concatenate([v_r[mask_r], v_c[mask_c]])
        dual_w = np.concatenate([row_c[i_r[mask_r], j_r[mask_r]], col_c[i_c[mask_c], j_c[mask_c]]])

        # 3. Solve MST and calculate flows on Tree
        adj = csr_matrix((dual_w, (dual_u, dual_v)), shape=(num_loops + 1, num_loops + 1))
        mst = minimum_spanning_tree(adj)
        tree_adj = mst + mst.T

        order, predecessors = breadth_first_order(tree_adj, sink_idx, directed=False)

        # Vectorized subtree residue init: residues[i,j] → subtree_res[i*(ncol-1)+j]
        subtree_res = np.zeros(num_loops + 1, dtype=np.float64)
        subtree_res[:num_loops] = residues.ravel()

        # Build node_flow array (avoids dict): node_flow[v] = flow from v to parent
        node_flow = np.zeros(num_loops + 1, dtype=np.float64)
        for v in reversed(order[1:]):
            u = predecessors[v]
            k = subtree_res[v]
            node_flow[v] = k
            subtree_res[u] += k

        # 4. Map back to primal jumps (vectorized lookup via predecessors array)
        # row_jumps[i,j] = flow from loop(i,j) → loop(i,j-1)
        a_r = np.where(j_r < ncol1, i_r * ncol1 + j_r, sink_idx)          # loop(i,j)
        b_r = np.where((j_r - 1 >= 0) & (j_r - 1 < ncol1), i_r * ncol1 + (j_r - 1), sink_idx)  # loop(i,j-1)
        cond1_r = predecessors[a_r] == b_r
        cond2_r = predecessors[b_r] == a_r
        row_jumps = np.where(cond1_r, node_flow[a_r],
                             np.where(cond2_r, -node_flow[b_r], 0.0)).astype(np.int16)

        # col_jumps[i,j] = flow from loop(i-1,j) → loop(i,j)
        a_c2 = np.where(i_c - 1 >= 0, (i_c - 1) * ncol1 + j_c, sink_idx)  # loop(i-1,j)
        b_c2 = np.where(i_c < nrow - 1, i_c * ncol1 + j_c, sink_idx)       # loop(i,j)
        cond1_c = predecessors[a_c2] == b_c2
        cond2_c = predecessors[b_c2] == a_c2
        col_jumps = np.where(cond1_c, node_flow[a_c2],
                             np.where(cond2_c, -node_flow[b_c2], 0.0)).astype(np.int16)

        return row_jumps, col_jumps

    def _integrate_phase(self, wrapped_phase, jumps):
        """Robust Poisson integration using DCT solver (prevents integration drift)"""
        row_jumps, col_jumps = jumps
        nrow, ncol = wrapped_phase.shape
        PI = np.pi
        TWOPI = 2 * PI
        
        # 1. Prepare target gradients with integer jumps
        # Mask NaN pixels (background/no-data) so they don't corrupt the integration
        valid = np.isfinite(wrapped_phase)
        wp_safe = np.where(valid, wrapped_phase, 0.0)
        valid_x = valid[:, :-1] & valid[:, 1:]
        valid_y = valid[:-1, :] & valid[1:, :]

        # dx is horizontal, dy is vertical
        dx_target = (((wp_safe[:, 1:] - wp_safe[:, :-1] + PI) % TWOPI) - PI + col_jumps * TWOPI) * valid_x
        dy_target = (((wp_safe[1:, :] - wp_safe[:-1, :] + PI) % TWOPI) - PI + row_jumps * TWOPI) * valid_y

        # 2. Transfer to Torch for DCT solving
        dx = torch.from_numpy(dx_target.astype(np.float32)).to(self.device).view(nrow, ncol-1)
        dy = torch.from_numpy(dy_target.astype(np.float32)).to(self.device).view(nrow-1, ncol)
        
        # 3. Calculate Divergence (Right hand side of Poisson equation)
        # Standard div(G) = (dx[i,j] - dx[i,j-1]) + (dy[i,j] - dy[i-1,j])
        rho = torch.zeros((nrow, ncol), device=self.device)
        rho[:, :-1] += dx
        rho[:, 1:] -= dx
        rho[:-1, :] += dy
        rho[1:, :] -= dy
        
        # 4. Pad rho to next FFT-friendly size (avoids slow Rader's/Bluestein's for prime factors)
        nrow_pad = next_fast_len(nrow)
        ncol_pad = next_fast_len(ncol)
        rho_pad = torch.zeros((nrow_pad, ncol_pad), device=self.device)
        rho_pad[:nrow, :ncol] = rho

        # Eigenvalues of 2D Laplacian for padded dimensions
        i_idx = torch.arange(nrow_pad, device=self.device).view(-1, 1)
        j_idx = torch.arange(ncol_pad, device=self.device).view(1, -1)
        ev = (2 * torch.cos(np.pi * i_idx / nrow_pad) - 2) + (2 * torch.cos(np.pi * j_idx / ncol_pad) - 2)
        ev[0, 0] = 1.0

        # 5. Solve via Inverse DCT, then crop back to original size
        u = idct_2d(dct_2d(rho_pad) / ev)[:nrow, :ncol]

        return u.cpu().numpy()

    def _irls_core(self, phase, weights=None, init_guess=None, max_iter=30, target_rms=0.03, epsilon=0.01):
        """Standard Preconditioned Conjugate Gradient (PCG) IRLS Solver with SNAPHU Cost Integration"""
        h, w = phase.shape
        phi = torch.from_numpy(phase.astype(np.float32)).to(self.device)
        
        # 1. Prepare Edge Weights from Costs
        # If 'weights' is a dict, it contains 'row_costs' and 'col_costs'
        if isinstance(weights, dict):
            wx_init = torch.from_numpy(weights['col_costs'].astype(np.float32)).to(self.device)
            wy_init = torch.from_numpy(weights['row_costs'].astype(np.float32)).to(self.device)
            
            # CRITICAL FIX: StaMPS 'costs' are actually Variance (sigsq).
            # High variance = Low reliability. 
            # We must use inverse weighting for IRLS to ignore noisy edges.
            # Use a robust scaling factor (median of non-zero costs)
            nz_wx = wx_init[wx_init > 0]
            nz_wy = wy_init[wy_init > 0]
            scale_x = torch.median(nz_wx) if nz_wx.numel() > 0 else 1.0
            scale_y = torch.median(nz_wy) if nz_wy.numel() > 0 else 1.0
            
            # W = 1 / (1 + (Var/Scale))
            wx_init = 1.0 / (1.0 + (wx_init / scale_x))
            wy_init = 1.0 / (1.0 + (wy_init / scale_y))
        elif weights is not None:
            W = torch.from_numpy(weights.astype(np.float32)).to(self.device)
            wx_init = W[:, :-1]
            wy_init = W[:-1, :]
        else:
            wx_init = torch.ones((h, w-1), device=self.device)
            wy_init = torch.ones((h-1, w), device=self.device)

        # Mask NaN pixels (background/no-data) — zero out edges where either endpoint is NaN
        # so the solver treats them as "don't care" and interpolates smoothly through gaps
        nan_mask = ~torch.isfinite(phi)
        valid_x = ~(nan_mask[:, :-1] | nan_mask[:, 1:])   # (h, w-1)
        valid_y = ~(nan_mask[:-1, :] | nan_mask[1:, :])   # (h-1, w)
        phi_safe = torch.where(torch.isfinite(phi), phi, torch.zeros_like(phi))

        # Target gradients (wrapped)
        dx_t = torch.atan2(torch.sin(phi_safe[:, 1:] - phi_safe[:, :-1]), torch.cos(phi_safe[:, 1:] - phi_safe[:, :-1]))
        dy_t = torch.atan2(torch.sin(phi_safe[1:, :] - phi_safe[:-1, :]), torch.cos(phi_safe[1:, :] - phi_safe[:-1, :]))
        dx_t = dx_t * valid_x
        dy_t = dy_t * valid_y
        wx_init = wx_init * valid_x
        wy_init = wy_init * valid_y

        # Pad to FFT-friendly size for fast DCT (avoids prime-factor slowdown)
        h_pad = next_fast_len(h)
        w_pad = next_fast_len(w)
        i_idx = torch.arange(h_pad, device=self.device).view(-1, 1)
        j_idx = torch.arange(w_pad, device=self.device).view(1, -1)
        ev_pad = (2 * torch.cos(np.pi * i_idx / h_pad) - 2) + (2 * torch.cos(np.pi * j_idx / w_pad) - 2)
        ev_pad[0, 0] = 1.0
        _pad_buf = torch.zeros((h_pad, w_pad), device=self.device)

        def apply_weighted_laplacian(u, wx, wy):
            lu = torch.zeros_like(u)
            wg_ux = wx * (u[:, 1:] - u[:, :-1])
            wg_uy = wy * (u[1:, :] - u[:-1, :])
            lu[:, :-1] += wg_ux
            lu[:, 1:] -= wg_ux
            lu[:-1, :] += wg_uy
            lu[1:, :] -= wg_uy
            return lu

        def solve_preconditioner(r):
            _pad_buf.zero_()
            _pad_buf[:h, :w] = r
            return idct_2d(dct_2d(_pad_buf) / ev_pad)[:h, :w]

        # Initial solution
        if init_guess is not None:
            u = torch.from_numpy(init_guess.astype(np.float32)).to(self.device).view_as(phi)
            u = torch.nan_to_num(u, nan=0.0)  # sanitize NaN from init_guess (background pixels)
        else:
            u = torch.zeros_like(phi)
        
        # Adaptive PCG iteration cap: scale with grid size.
        # More iterations needed for large grids where the preconditioner is less effective.
        n_pixels = h * w
        if n_pixels > 1_000_000:
            max_pcg = 200
        elif n_pixels > 100_000:
            max_pcg = 300
        else:
            max_pcg = 500

        n_irls = max_iter
        rms = float('inf')

        # External IRLS loop — stop early when PCG residual reaches target_rms
        for irls_step in range(n_irls):
            # 1. Update Weights
            if irls_step == 0:
                wx, wy = wx_init, wy_init
            else:
                rx = (u[:, 1:] - u[:, :-1]) - dx_t
                ry = (u[1:, :] - u[:-1, :]) - dy_t
                wx = wx_init / torch.sqrt(rx**2 + epsilon**2)
                wy = wy_init / torch.sqrt(ry**2 + epsilon**2)

            # 2. Solve Weighted Poisson via PCG
            b = torch.zeros_like(phi)
            b[:, :-1] += wx * dx_t
            b[:, 1:] -= wx * dx_t
            b[:-1, :] += wy * dy_t
            b[1:, :] -= wy * dy_t

            r = b - apply_weighted_laplacian(u, wx, wy)
            z = solve_preconditioner(r)
            p = z.clone()
            rz = torch.sum(r * z)

            for pcg_step in range(max_pcg):
                Ap = apply_weighted_laplacian(p, wx, wy)
                pAp = torch.sum(p * Ap)
                if abs(pAp) < 1e-12: break

                alpha = rz / pAp
                u = u + alpha * p
                r = r - alpha * Ap

                rms = torch.sqrt(torch.mean(r**2)).item()
                if rms < target_rms: break

                z_new = solve_preconditioner(r)
                rz_new = torch.sum(r * z_new)
                p = z_new + (rz_new / rz) * p
                rz = rz_new

            # Stop IRLS early if PCG already converged to target
            if rms < target_rms:
                break

        # Final centering only if no init_guess was provided, otherwise respect the level
        if init_guess is None:
            u -= u.median()
            
        return u.cpu().numpy(), rms
