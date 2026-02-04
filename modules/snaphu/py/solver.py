"""
SNAPHU Network Solver Module

This module implements the network flow algorithms for phase unwrapping,
translating the functions from the original snaphu_solver.c
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from modules.snaphu.py.config import (BOUNDARYCANDIDATE, BOUNDARYLEVEL, BOUNDARYPTR, INBUCKET,
                     INTERIORLEVEL, LARGEFLOAT, LARGEINT, MASKED, MCFINIT,
                     MSTINIT, NOTINBUCKET, ONTREE, PI, PRUNED, TWOPI,
                     SNAPHUConfig)


class NetworkSolver:
    """Implements network flow algorithms for phase unwrapping"""
    
    def __init__(self, config: SNAPHUConfig):
        self.config = config
        self.max_iterations = 2000  # Increased iterations for robust solving
        self.convergence_threshold = 1e-6
    
    def solve_network_flow(self, costs: Dict[str, np.ndarray], 
                          magnitude: np.ndarray, wrapped_phase: np.ndarray) -> np.ndarray:
        """
        Solve the network flow problem for phase unwrapping
        
        Args:
            costs: Dictionary containing cost arrays
            magnitude: Magnitude array
            wrapped_phase: Wrapped phase array
            
        Returns:
            Flow array representing the unwrapping solution
        """
        nrow, ncol = magnitude.shape
        
        # Initialize flow array
        flows = np.zeros((nrow, ncol), dtype=np.int16)
        
        # Choose initialization method
        if self.config.initmethod == MSTINIT:
            flows = self._mst_initialization(costs, magnitude, wrapped_phase, nrow, ncol)
        elif self.config.initmethod == MCFINIT:
            flows = self._mcf_initialization(costs, magnitude, wrapped_phase, nrow, ncol)
        else:
            raise ValueError(f"Unsupported initialization method: {self.config.initmethod}")
        
        # Perform network flow optimization
        # This corresponds to the TreeSolve step in C (optimization phase)
        flows = self._optimize_flows(flows, costs, nrow, ncol)
        
        return flows
    
    def _mst_initialization(self, costs: Dict[str, np.ndarray], 
                           magnitude: np.ndarray, wrapped_phase: np.ndarray,
                           nrow: int, ncol: int) -> np.ndarray:
        """Initialize flows using Minimum Spanning Tree algorithm (Optimized with SciPy)"""
        from scipy.sparse import csr_matrix, coo_matrix
        from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
        
        # Build CSR matrix for the grid graph
        # Node index k = i * ncol + j
        num_nodes = nrow * ncol
        
        # Row edges
        i_indices = []
        j_indices = []
        edge_weights = []
        
        if 'row_costs' in costs:
            r_costs = costs['row_costs']
            rows, cols = np.indices((nrow - 1, ncol))
            u = rows * ncol + cols
            v = (rows + 1) * ncol + cols
            i_indices.extend(u.flatten())
            j_indices.extend(v.flatten())
            edge_weights.extend(r_costs.flatten())
            
        if 'col_costs' in costs:
            c_costs = costs['col_costs']
            rows, cols = np.indices((nrow, ncol - 1))
            u = rows * ncol + cols
            v = rows * ncol + cols + 1
            i_indices.extend(u.flatten())
            j_indices.extend(v.flatten())
            edge_weights.extend(c_costs.flatten())
            
        # Create undirected sparse graph (symmetric matrix)
        # Note: MST in scipy works on directed but returns undirected representation
        adj = coo_matrix((edge_weights, (i_indices, j_indices)), shape=(num_nodes, num_nodes)).tocsr()
        
        # Find MST
        mst_sparse = minimum_spanning_tree(adj)
        
        # Get order for integration (BFS from 0,0)
        # We need a tree-walking integration
        # Convert MST back to an adjacency list for easy traversal
        mst_adj = mst_sparse + mst_sparse.T
        
        # Integration logic (BFS)
        unwrapped_phase = np.zeros((nrow, ncol), dtype=np.float32)
        flows = np.zeros((nrow, ncol), dtype=np.int16)
        
        # BFS order
        order, predecessors = breadth_first_order(mst_adj, 0, directed=False)
        
        # Phase and Potential at 0,0
        unwrapped_phase[0, 0] = wrapped_phase[0, 0]
        flows[0, 0] = 0
        
        # Integration loop
        for v_idx in order[1:]:
            u_idx = predecessors[v_idx]
            
            ru, cu = divmod(u_idx, ncol)
            rv, cv = divmod(v_idx, ncol)
            
            # 1. Integrate Phase: Unw[v] = Unw[u] + wrap(wrp[v] - wrp[u])
            dpsi_wrapped = wrapped_phase[rv, cv] - wrapped_phase[ru, cu]
            dpsi_wrapped = ((dpsi_wrapped + PI) % TWOPI) - PI
            unwrapped_phase[rv, cv] = unwrapped_phase[ru, cu] + dpsi_wrapped
            
            # 2. Extract Potential: P[v] = P[u] - k
            # where k = (Unw_diff - Wrp_diff) / 2pi
            dpsi_unw = unwrapped_phase[rv, cv] - unwrapped_phase[ru, cu]
            dpsi_wrp = wrapped_phase[rv, cv] - wrapped_phase[ru, cu]
            k = int(round((dpsi_unw - dpsi_wrp) / TWOPI))
            flows[rv, cv] = flows[ru, cu] - k
        
        return flows
    
    def _mcf_initialization(self, costs: Dict[str, np.ndarray],
                           magnitude: np.ndarray, wrapped_phase: np.ndarray,
                           nrow: int, ncol: int) -> np.ndarray:
        """Initialize flows using Dual MST algorithm (cancels residues without networkx)"""
        
        # 1. Calculate residues (demands)
        # Residues are indexed by loop centers (i, j)
        res_dict = self._calculate_demands(wrapped_phase, nrow, ncol)
        if not res_dict:
             return np.zeros((nrow, ncol), dtype=np.int16)
             
        # 2. Build Dual Graph
        # Nodes: 0.. (nrow-1)*(ncol-1) - 1 are loop centers.
        # Node (nrow-1)*(ncol-1) is the SINK.
        num_loops = (nrow - 1) * (ncol - 1)
        sink_idx = num_loops
        num_dual_nodes = num_loops + 1
        
        dual_edges_u = []
        dual_edges_v = []
        dual_weights = []
        
        # Loop index: idx = i * (ncol-1) + j
        def get_loop_idx(i, j):
            if 0 <= i < nrow - 1 and 0 <= j < ncol - 1:
                return i * (ncol - 1) + j
            return sink_idx

        # Primal vertical edge [i, j] to [i+1, j] crosses horizontal dual edge
        # row_costs[i, j]
        if 'row_costs' in costs:
            r_costs = costs['row_costs']
            for i in range(nrow - 1):
                for j in range(ncol):
                    u = get_loop_idx(i, j-1)
                    v = get_loop_idx(i, j)
                    if u != v:
                        dual_edges_u.append(u)
                        dual_edges_v.append(v)
                        dual_weights.append(r_costs[i, j])

        # Primal horizontal edge [i, j] to [i, j+1] crosses vertical dual edge
        # col_costs[i, j]
        if 'col_costs' in costs:
            c_costs = costs['col_costs']
            for i in range(nrow):
                for j in range(ncol - 1):
                    u = get_loop_idx(i, j)
                    v = get_loop_idx(i - 1, j)
                    if u != v:
                        dual_edges_u.append(u)
                        dual_edges_v.append(v)
                        dual_weights.append(c_costs[i, j])
        # 3. Solve Dual MST
        adj = coo_matrix((dual_weights, (dual_edges_u, dual_edges_v)), 
                         shape=(num_dual_nodes, num_dual_nodes)).tocsr()
        mst = minimum_spanning_tree(adj)
        
        # Undirected tree for traversal
        tree_adj = mst + mst.T
        
        # 4. Calculate Demand-Satisfying Flows on Tree
        # We need flows k_uv on tree edges such that divergence = residue
        order, predecessors = breadth_first_order(tree_adj, sink_idx, directed=False)
        
        # Subtree demands (total residue in subtree)
        subtree_res = np.zeros(num_dual_nodes, dtype=np.int32)
        for loop_pos, val in res_dict.items():
            subtree_res[get_loop_idx(*loop_pos)] = val
            
        # Cumulative demands from leaves to root (sink)
        edge_flows = {} # (u,v) -> flow
        for v in reversed(order[1:]):
            u = predecessors[v]
            # Flow from v to u cancels v's subtree residue
            k = int(subtree_res[v])
            edge_flows[(v, u)] = k
            edge_flows[(u, v)] = -k
            subtree_res[u] += k
            
        # 5. Extract Primal Potentials from Dual Flows (Vectorized)
        # We map dual edge flows to primal arc jumps
        # row_jumps[i, j] crosses dual loop(i, j) -> loop(i, j-1)
        # col_jumps[i, j] crosses dual loop(i-1, j) -> loop(i, j)
        
        row_jumps = np.zeros((nrow-1, ncol), dtype=np.int16)
        col_jumps = np.zeros((nrow, ncol-1), dtype=np.int16)
        
        # Collect dual tree flows into jump arrays
        for (u, v), k in edge_flows.items():
            # Only need one direction per dual edge
            if u > v: continue 
            
            # Map dual edge (u, v) back to primal coordinate
            # Dual Horizontal: loop(i, j-1) - loop(i, j)
            if abs(u - v) == 1:
                idx_min = min(u, v)
                i, j = divmod(idx_min, ncol - 1)
                # This corresponds to primal vertical edge [i, j] -> [i+1, j]
                # Crosses dual loops [(i, j-1), (i, j)]
                # Wait, if idx is i*(ncol-1)+j, then idx+1 is i*(ncol-1)+j+1.
                # So if they are adjacent in index, they are adjacent in column in the dual grid.
                if u != sink_idx and v != sink_idx:
                    row_jumps[i, j + 1] = k if u < v else -k
                    
            # Dual Vertical: loop(i-1, j) - loop(i, j)
            elif abs(u - v) == (ncol - 1):
                idx_min = min(u, v)
                i, j = divmod(idx_min, ncol - 1)
                # Crosses primal horizontal edge [i, j] -> [i, j+1]
                if u != sink_idx and v != sink_idx:
                    col_jumps[i + 1, j] = k if u < v else -k

        # Boundary dual edges (connected to sink)
        # ... logic for boundaries if needed, but cumulative sums handle them ...
        
        # Finally, perform vectorized integration to get potentials
        potentials = np.zeros((nrow, ncol), dtype=np.int16)
        
        # Top Row
        potentials[0, 1:] = -np.cumsum(col_jumps[0, :])
        # All columns
        potentials[1:, :] = -np.cumsum(row_jumps, axis=0) + potentials[0, :]
        
        return potentials

    def _integrate_flow_field_to_potential(self, flow_dict: Dict, nrow: int, ncol: int) -> np.ndarray:
        """Integrate edge flows to get node potential field"""
        potential = np.zeros((nrow, ncol), dtype=np.int16)
        visited = np.zeros((nrow, ncol), dtype=bool)
        
        queue = [(0, 0)]
        visited[0, 0] = True
        
        while queue:
            i, j = queue.pop(0)
            u = (i, j)
            
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                v = (ni, nj)
                
                if 0 <= ni < nrow and 0 <= nj < ncol and not visited[ni, nj]:
                    # Find flow from u to v
                    flow_uv = 0
                    if u in flow_dict and v in flow_dict[u]:
                        flow_uv = flow_dict[u][v]
                    elif v in flow_dict and u in flow_dict[v]:
                        flow_uv = -flow_dict[v][u]
                    
                    # Update potential: P[v] = P[u] - flow_uv
                    potential[ni, nj] = potential[i, j] - flow_uv
                    visited[ni, nj] = True
                    queue.append((ni, nj))
                    
        return potential

    def _calculate_demands(self, wrapped_phase: np.ndarray, nrow: int, ncol: int) -> Dict[Tuple[int, int], int]:
        """Calculate node demands from phase residues (Vectorized)"""
        # Phase differences on edges
        # d1: (i, j) -> (i, j+1)
        d1 = wrapped_phase[:-1, 1:] - wrapped_phase[:-1, :-1]
        # d2: (i, j+1) -> (i+1, j+1)
        d2 = wrapped_phase[1:, 1:] - wrapped_phase[:-1, 1:]
        # d3: (i+1, j+1) -> (i+1, j)
        d3 = wrapped_phase[1:, :-1] - wrapped_phase[1:, 1:]
        # d4: (i+1, j) -> (i, j)
        d4 = wrapped_phase[:-1, :-1] - wrapped_phase[1:, :-1]
        
        # Wrap all differences to [-pi, pi]
        d1 = ((d1 + PI) % TWOPI) - PI
        d2 = ((d2 + PI) % TWOPI) - PI
        d3 = ((d3 + PI) % TWOPI) - PI
        d4 = ((d4 + PI) % TWOPI) - PI
        
        # Calculate residues: sum / 2pi, rounded
        residues = np.round((d1 + d2 + d3 + d4) / TWOPI).astype(np.int32)
        
        # Find where residues are non-zero
        ii, jj = np.nonzero(residues)
        
        # Return as dict for MCF or just use array logic if we refactor MCF
        # Node (i,j) demand is based on residue in loop (i,j)-(i,j+1)-(i+1,j+1)-(i+1,j)
        # We'll stick to dict for compatibility with existing _mcf_initialization for now.
        demands = {}
        for idx in range(len(ii)):
            demands[(ii[idx], jj[idx])] = int(residues[ii[idx], jj[idx]])
            
        return demands
    
    def _optimize_flows(self, flows: np.ndarray, costs: Dict[str, np.ndarray],
                       nrow: int, ncol: int) -> np.ndarray:
        """
        Optimize flows using vectorized Cycle Canceling / Potential Adjustment.
        """
        current_flows = flows.copy()
        
        # Pre-fetch cost weights for faster access
        row_costs = costs.get('row_costs')
        col_costs = costs.get('col_costs')
        
        if row_costs is None or col_costs is None:
            return current_flows

        # Checkerboard pattern masks
        # Mask 0: (0,0), (0,2), (1,1)...
        y_grid, x_grid = np.mgrid[0:nrow, 0:ncol]
        mask0 = (y_grid + x_grid) % 2 == 0
        mask1 = ~mask0
        
        masks = [mask0, mask1]
        
        for iteration in range(self.max_iterations):
            # We iterate just a few times over masks per global iteration?
            # Or just do one pass of each mask
            
            any_improvement = False
            
            for mask in masks:
                # Calculate flow diffs (current edges)
                # Up neighbors: (i-1, j) -> flow[i-1,j] - flow[i,j]
                # Down neighbors: (i+1, j) -> flow[i,j] - flow[i+1,j]
                
                # Careful with shapes. 
                # Row edges (i,j) connect (i,j) and (i+1,j).
                # row_costs[i,j] is weight for edge between i and i+1.
                
                # Flows from Up (into i,j): (i-1, j) to (i,j)
                # This corresponds to row_edge[i-1, j]
                # Flow value: P[i-1] - P[i]
                
                # Flows to Down (out of i,j): (i, j) to (i+1, j)
                # Corresponds to row_edge[i, j]
                # Flow value: P[i] - P[i+1]
                
                # Calculate 'current' flows on all edges
                
                # Vertical edges (row_costs)
                # Shape (nrow-1, ncol)
                f_vertical = current_flows[:-1, :] - current_flows[1:, :]
                
                # Horizontal edges (col_costs)
                # Shape (nrow, ncol-1)
                f_horizontal = current_flows[:, :-1] - current_flows[:, 1:]
                
                # We want to evaluate cost change if P[i,j] -> P[i,j] + 1
                # If P[i,j] += 1:
                #   Flow Up (i-1->i): P[i-1] - (P[i]+1) = (P[i-1]-P[i]) - 1 = f_vert[i-1] - 1
                #   Flow Down (i->i+1): (P[i]+1) - P[i+1] = (P[i]-P[i+1]) + 1 = f_vert[i] + 1
                #   Flow Left (j-1->j): P[j-1] - P[j] - 1 = f_horiz[j-1] - 1
                #   Flow Right (j->j+1): P[j] - P[j+1] + 1 = f_horiz[j] + 1
                
                # We need padded arrays to handle boundaries efficiently
                # Pad with 0 costs essentially (or handle indices)
                # Let's simple create full-size arrays for flow-deltas
                
                # Delta Cost for +1
                delta_cost_plus = np.zeros((nrow, ncol), dtype=np.float32)
                # Delta Cost for -1 (or -2 relative to +1 attempt, but let's do fresh -1)
                delta_cost_minus = np.zeros((nrow, ncol), dtype=np.float32)
                
                # ---- Contribution from UP edges (row_costs[i-1]) ----
                # Valid for i > 0
                # Old cost: |f_vert[i-1]| * w[i-1]
                # New cost (+1): |f_vert[i-1] - 1| * w[i-1]
                # New cost (-1): |f_vert[i-1] + 1| * w[i-1]
                
                fv_up = f_vertical # shape nrow-1
                w_up = row_costs   # shape nrow-1
                
                # Shifted to align with 'i' (so row 0 of fv corresponds to i=1)
                # Maps to pixels 1..nrow-1
                d_up_plus = (np.abs(fv_up - 1) - np.abs(fv_up)) * w_up
                d_up_minus = (np.abs(fv_up + 1) - np.abs(fv_up)) * w_up
                
                delta_cost_plus[1:, :] += d_up_plus
                delta_cost_minus[1:, :] += d_up_minus
                
                # ---- Contribution from DOWN edges (row_costs[i]) ----
                # Valid for i < nrow-1
                # Old cost: |f_vert[i]| * w[i]
                # New cost (+1): |f_vert[i] + 1| * w[i]
                
                fv_down = f_vertical
                w_down = row_costs
                
                d_down_plus = (np.abs(fv_down + 1) - np.abs(fv_down)) * w_down
                d_down_minus = (np.abs(fv_down - 1) - np.abs(fv_down)) * w_down
                
                delta_cost_plus[:-1, :] += d_down_plus
                delta_cost_minus[:-1, :] += d_down_minus
                
                # ---- Contribution from LEFT edges (col_costs[j-1]) ----
                # Valid for j > 0
                fh_left = f_horizontal
                w_left = col_costs
                
                d_left_plus = (np.abs(fh_left - 1) - np.abs(fh_left)) * w_left
                d_left_minus = (np.abs(fh_left + 1) - np.abs(fh_left)) * w_left
                
                delta_cost_plus[:, 1:] += d_left_plus
                delta_cost_minus[:, 1:] += d_left_minus
                
                # ---- Contribution from RIGHT edges (col_costs[j]) ----
                # Valid for j < ncol-1
                fh_right = f_horizontal
                w_right = col_costs
                
                d_right_plus = (np.abs(fh_right + 1) - np.abs(fh_right)) * w_right
                d_right_minus = (np.abs(fh_right - 1) - np.abs(fh_right)) * w_right
                
                delta_cost_plus[:, :-1] += d_right_plus
                delta_cost_minus[:, :-1] += d_right_minus
                
                
                # Now verify improvements only on masked pixels
                # To prioritize larger improvements or just any?
                # We greedily take +1 if it helps, else -1 if it helps.
                
                # Mask out non-checkerboard
                delta_cost_plus[~mask] = 0
                delta_cost_minus[~mask] = 0
                
                # Check where +1 improves (delta < 0)
                improve_plus = (delta_cost_plus < -1e-9)
                # Check where -1 improves
                improve_minus = (delta_cost_minus < -1e-9)
                
                # If both improve, pick better one?
                # Usually convex, only one direction improves. 
                # If both, pick min.
                
                better_plus = improve_plus & (delta_cost_plus < delta_cost_minus)
                better_minus = improve_minus & (delta_cost_minus <= delta_cost_plus)
                
                # Exclusive +1
                do_plus = better_plus | (improve_plus & ~improve_minus)
                # Exclusive -1
                do_minus = better_minus | (improve_minus & ~improve_plus)
                
                if np.any(do_plus) or np.any(do_minus):
                    any_improvement = True
                    current_flows[do_plus] += 1
                    current_flows[do_minus] -= 1
                    
            if not any_improvement:
                if self.config.verbose:
                    print(f"Optimization converged at iteration {iteration}")
                break
        
        return current_flows

    def _calculate_total_cost(self, flows: np.ndarray, costs: Dict[str, np.ndarray]) -> float:
        """Calculate total cost of flow solution"""
        total_cost = 0.0
        
        if 'row_costs' in costs:
            diff = flows[:-1, :] - flows[1:, :]
            total_cost += np.sum(np.abs(diff) * costs['row_costs'])
        
        if 'col_costs' in costs:
            diff = flows[:, :-1] - flows[:, 1:]
            total_cost += np.sum(np.abs(diff) * costs['col_costs'])
            
        return total_cost
    
    def integrate_phase(self, flows: np.ndarray, wrapped_phase: np.ndarray,
                       nrow: int, ncol: int, costs: Optional[Dict[str, np.ndarray]] = None,
                       tree_edges: Optional[List] = None) -> np.ndarray:
        """Integrate flows to obtain unwrapped phase (Vectorized)"""
        unwrapped = np.zeros((nrow, ncol), dtype=np.float32)
        
        # 1. Integrate Top Row
        dpsi_w_row = wrapped_phase[0, 1:] - wrapped_phase[0, :-1]
        dpsi_w_row = ((dpsi_w_row + PI) % TWOPI) - PI
        k_row = flows[0, :-1] - flows[0, 1:]
        
        unwrapped[0, 1:] = np.cumsum(dpsi_w_row + k_row * TWOPI) + wrapped_phase[0, 0]
        unwrapped[0, 0] = wrapped_phase[0, 0]

        # 2. Integrate all columns vertically
        dpsi_w_col = wrapped_phase[1:, :] - wrapped_phase[:-1, :]
        dpsi_w_col = ((dpsi_w_col + PI) % TWOPI) - PI
        k_col = flows[:-1, :] - flows[1:, :]
        
        unwrapped[1:, :] = np.cumsum(dpsi_w_col + k_col * TWOPI, axis=0) + unwrapped[0, :]
        
        # Ground to zero
        unwrapped -= unwrapped[0, 0]
        return unwrapped
    
    def extract_flows_from_unwrapped(self, unwrapped_phase: np.ndarray,
                                   wrapped_phase: np.ndarray) -> np.ndarray:
        """extract flows (node potentials) from unwrapped phase (Vectorized)"""
        nrow, ncol = unwrapped_phase.shape
        flows = np.zeros((nrow, ncol), dtype=np.int16)
        
        # Integration logic in reverse: P[v] = P[u] - k_uv
        # So k_uv = P[u] - P[v]
        # And k_uv = round((Unw_diff - Wrp_diff) / 2pi)
        
        # 1. Top Row Potentials
        dpsi_unw_row = unwrapped_phase[0, 1:] - unwrapped_phase[0, :-1]
        dpsi_wrp_row = wrapped_phase[0, 1:] - wrapped_phase[0, :-1]
        dpsi_wrp_row = ((dpsi_wrp_row + PI) % TWOPI) - PI
        k_row = np.round((dpsi_unw_row - dpsi_wrp_row) / TWOPI).astype(np.int16)
        
        flows[0, 1:] = -np.cumsum(k_row) # P[j] = P[j-1] - k
        flows[0, 0] = 0

        # 2. All rows vertically
        dpsi_unw_col = unwrapped_phase[1:, :] - unwrapped_phase[:-1, :]
        dpsi_wrp_col = wrapped_phase[1:, :] - wrapped_phase[:-1, :]
        dpsi_wrp_col = ((dpsi_wrp_col + PI) % TWOPI) - PI
        k_col = np.round((dpsi_unw_col - dpsi_wrp_col) / TWOPI).astype(np.int16)
        
        flows[1:, :] = -np.cumsum(k_col, axis=0) + flows[0, :]
        
        return flows
