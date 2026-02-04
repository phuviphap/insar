import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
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
        print(f"RefinedIRLSSolver initialized on {self.device}")

    def solve(self, wrapped_phase, costs=None, weights=None, max_iter=30, target_rms=0.05, mcf_init=True):
        """
        Solve unwrapping problem.
        Args:
            wrapped_phase: 2D numpy array (radians)
            costs: Dictionary with 'row_costs' and 'col_costs' (arc weights)
            weights: 2D numpy array (0 to 1), optional node weights for IRLS
            max_iter: Max IRLS iterations
            target_rms: Target RMS residual (stop early if reached)
            mcf_init: Whether to use MCF for initialization (SNAPHU style)
        """
        nrow, ncol = wrapped_phase.shape
        
        # 1. Initialization
        if mcf_init:
            print("Performing Cost-Aware MCF initialization...")
            # Use real costs if available, otherwise uniform
            k_init = self._mcf_initialization(wrapped_phase, costs=costs)
            # Integrate to get initial guess
            init_guess = self._integrate_phase(wrapped_phase, k_init)
        else:
            init_guess = None

        # 2. IRLS Refinement
        print("Starting IRLS iterations...")
        unwrapped, rms = self._irls_core(
            wrapped_phase, 
            weights=weights, 
            init_guess=init_guess,
            max_iter=max_iter,
            target_rms=target_rms
        )
        
        return unwrapped, rms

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

        # 2. Build Dual Graph with Costs
        num_loops = (nrow - 1) * (ncol - 1)
        sink_idx = num_loops
        
        def get_loop_idx(i, j):
            if 0 <= i < nrow - 1 and 0 <= j < ncol - 1:
                return i * (ncol - 1) + j
            return sink_idx

        dual_u, dual_v, dual_w = [], [], []

        # Primal vertical edges (row_costs) cross dual horizontal edges
        # row_jumps[i, j] is the jump between wrapped[i, j] and wrapped[i+1, j]
        row_c = costs['row_costs'] if costs is not None else np.ones((nrow-1, ncol))
        for i in range(nrow - 1):
            for j in range(ncol):
                u, v = get_loop_idx(i, j-1), get_loop_idx(i, j)
                if u != v:
                    dual_u.append(u); dual_v.append(v)
                    # Use provided cost. High cost = high weight for MST = jump avoided here.
                    dual_w.append(float(row_c[i, j]))

        # Primal horizontal edges (col_costs) cross dual vertical edges
        # col_jumps[i, j] is the jump between wrapped[i, j] and wrapped[i, j+1]
        col_c = costs['col_costs'] if costs is not None else np.ones((nrow, ncol-1))
        for i in range(nrow):
            for j in range(ncol - 1):
                u, v = get_loop_idx(i, j), get_loop_idx(i - 1, j)
                if u != v:
                    dual_u.append(u); dual_v.append(v)
                    dual_w.append(float(col_c[i, j]))

        # 3. Solve MST and calculate flows on Tree
        adj = csr_matrix((dual_w, (dual_u, dual_v)), shape=(num_loops + 1, num_loops + 1))
        mst = minimum_spanning_tree(adj)
        tree_adj = mst + mst.T
        
        order, predecessors = breadth_first_order(tree_adj, sink_idx, directed=False)
        
        subtree_res = np.zeros(num_loops + 1, dtype=np.float64)
        for i in range(nrow - 1):
            for j in range(ncol - 1):
                subtree_res[get_loop_idx(i, j)] = residues[i, j]
                
        edge_flows = {}
        for v in reversed(order[1:]):
            u = predecessors[v]
            k = int(np.round(subtree_res[v]))
            edge_flows[(v, u)] = k
            edge_flows[(u, v)] = -k
            subtree_res[u] += k

        # 4. Map back to primal jumps
        row_jumps = np.zeros((nrow-1, ncol), dtype=np.int16)
        col_jumps = np.zeros((nrow, ncol-1), dtype=np.int16)
        
        for i in range(nrow - 1):
            for j in range(ncol):
                # row_jump crosses dual edge(L_i,j-1, L_i,j)
                k = edge_flows.get((get_loop_idx(i, j), get_loop_idx(i, j-1)), 0)
                row_jumps[i, j] = k
        for i in range(nrow):
            for j in range(ncol - 1):
                # col_jump crosses dual edge(L_i-1,j, L_i,j)
                k = edge_flows.get((get_loop_idx(i - 1, j), get_loop_idx(i, j)), 0)
                col_jumps[i, j] = k
                
        return row_jumps, col_jumps

    def _integrate_phase(self, wrapped_phase, jumps):
        """Robust Poisson integration using DCT solver (prevents integration drift)"""
        row_jumps, col_jumps = jumps
        nrow, ncol = wrapped_phase.shape
        PI = np.pi
        TWOPI = 2 * PI
        
        # 1. Prepare target gradients with integer jumps
        # dx is horizontal, dy is vertical
        dx_target = ((wrapped_phase[:, 1:] - wrapped_phase[:, :-1] + PI) % TWOPI) - PI + col_jumps * TWOPI
        dy_target = ((wrapped_phase[1:, :] - wrapped_phase[:-1, :] + PI) % TWOPI) - PI + row_jumps * TWOPI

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
        
        # 4. Eigenvalues of 2D Laplacian (properly scaled for DCT-II)
        i_idx = torch.arange(nrow, device=self.device).view(-1, 1)
        j_idx = torch.arange(ncol, device=self.device).view(1, -1)
        # Standard DCT-II Laplacian eigenvalues: 2*cos(pi*k/N) - 2
        ev = (2 * torch.cos(np.pi * i_idx / nrow) - 2) + (2 * torch.cos(np.pi * j_idx / ncol) - 2)
        ev[0, 0] = 1.0 # Set DC component manually to avoid NaN
        
        # 5. Solve via Inverse DCT
        u = idct_2d(dct_2d(rho) / ev)
        
        return u.cpu().numpy()

    def _irls_core(self, phase, weights=None, init_guess=None, max_iter=30, target_rms=0.03, epsilon=0.01):
        """Standard Preconditioned Conjugate Gradient (PCG) IRLS Solver with SNAPHU Cost Integration"""
        import torch
        from torch_dct import dct_2d, idct_2d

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

        # Target gradients (wrapped)
        dx_t = torch.atan2(torch.sin(phi[:, 1:] - phi[:, :-1]), torch.cos(phi[:, 1:] - phi[:, :-1]))
        dy_t = torch.atan2(torch.sin(phi[1:, :] - phi[:-1, :]), torch.cos(phi[1:, :] - phi[:-1, :]))

        # Laplacian Eigenvalues for Preconditioner
        i_idx = torch.arange(h, device=self.device).view(-1, 1)
        j_idx = torch.arange(w, device=self.device).view(1, -1)
        ev = (2 * torch.cos(np.pi * i_idx / h) - 2) + (2 * torch.cos(np.pi * j_idx / w) - 2)
        ev[0, 0] = 1.0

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
            return idct_2d(dct_2d(r) / ev)

        # Initial solution
        if init_guess is not None:
            u = torch.from_numpy(init_guess.astype(np.float32)).to(self.device).view_as(phi)
        else:
            u = torch.zeros_like(phi)
        
        # External IRLS loop
        for irls_step in range(max_iter if max_iter < 10 else 10):
            # 1. Update Weights
            if irls_step == 0:
                wx, wy = wx_init, wy_init
            else:
                rx = (u[:, 1:] - u[:, :-1]) - dx_t
                ry = (u[1:, :] - u[:-1, :]) - dy_t
                # L1 IRLS update logic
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
            
            for pcg_step in range(100): # Increased steps for large grids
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

            if irls_step % 2 == 0:
                print(f"   IRLS Step {irls_step}: Residual = {rms:.4f}")

        # Final centering only if no init_guess was provided, otherwise respect the level
        if init_guess is None:
            u -= u.median()
            
        return u.cpu().numpy(), rms
