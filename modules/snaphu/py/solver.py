"""
SNAPHU Network Solver Module

This module implements the network flow algorithms for phase unwrapping,
translating the functions from the original snaphu_solver.c
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from modules.snaphu.py.config import (BOUNDARYCANDIDATE, BOUNDARYLEVEL, BOUNDARYPTR, INBUCKET,
                     INTERIORLEVEL, LARGEFLOAT, LARGEINT, MASKED, MCFINIT,
                     MSTINIT, NOTINBUCKET, ONTREE, PI, PRUNED, TWOPI,
                     SNAPHUConfig)


class NetworkSolver:
    """Implements network flow algorithms for phase unwrapping"""
    
    def __init__(self, config: SNAPHUConfig):
        self.config = config
        self.max_iterations = 1000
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
        flows = self._optimize_flows(flows, costs, nrow, ncol)
        
        return flows
    
    def _mst_initialization(self, costs: Dict[str, np.ndarray], 
                           magnitude: np.ndarray, wrapped_phase: np.ndarray,
                           nrow: int, ncol: int) -> np.ndarray:
        """Initialize flows using Minimum Spanning Tree algorithm"""
        
        # Create graph for MST
        G = nx.Graph()
        
        # Add nodes
        for i in range(nrow):
            for j in range(ncol):
                G.add_node((i, j))
        
        # Add edges with costs
        if 'row_costs' in costs:
            for i in range(nrow - 1):
                for j in range(ncol):
                    cost = costs['row_costs'][i, j]
                    G.add_edge((i, j), (i + 1, j), weight=cost)
        
        if 'col_costs' in costs:
            for i in range(nrow):
                for j in range(ncol - 1):
                    cost = costs['col_costs'][i, j]
                    G.add_edge((i, j), (i, j + 1), weight=cost)
        
        # Find MST
        mst = nx.minimum_spanning_tree(G)
        
        # Initialize flows based on MST
        flows = np.zeros((nrow, ncol), dtype=np.int16)
        
        # Calculate flows from MST edges
        for edge in mst.edges():
            (i1, j1), (i2, j2) = edge
            
            # Calculate phase difference
            if i2 == i1 + 1:  # Row edge
                dpsi = wrapped_phase[i2, j2] - wrapped_phase[i1, j1]
                # Apply offset if available from StaMPS costs
                if 'row_offset' in costs:
                    # StaMPS offset is in cycles, convert to radians and apply
                    offset_cycles = costs['row_offset'][i1, j1]
                    dpsi -= offset_cycles * TWOPI
                # Wrap to [-pi, pi]
                dpsi = ((dpsi + PI) % TWOPI) - PI
                # Convert to flow
                flow = int(round(dpsi / TWOPI))
                flows[i1, j1] += flow
                flows[i2, j2] -= flow
            elif j2 == j1 + 1:  # Column edge
                dpsi = wrapped_phase[i2, j2] - wrapped_phase[i1, j1]
                # Apply offset if available from StaMPS costs
                if 'col_offset' in costs:
                    # StaMPS offset is in cycles, convert to radians and apply
                    offset_cycles = costs['col_offset'][i1, j1]
                    dpsi -= offset_cycles * TWOPI
                # Wrap to [-pi, pi]
                dpsi = ((dpsi + PI) % TWOPI) - PI
                # Convert to flow
                flow = int(round(dpsi / TWOPI))
                flows[i1, j1] += flow
                flows[i2, j2] -= flow
        
        return flows
    
    def _mcf_initialization(self, costs: Dict[str, np.ndarray],
                           magnitude: np.ndarray, wrapped_phase: np.ndarray,
                           nrow: int, ncol: int) -> np.ndarray:
        """Initialize flows using Minimum Cost Flow algorithm"""
        
        # Create directed graph for MCF
        G = nx.DiGraph()
        
        # Add nodes
        for i in range(nrow):
            for j in range(ncol):
                G.add_node((i, j))
        
        # Add edges with costs and capacities
        if 'row_costs' in costs:
            for i in range(nrow - 1):
                for j in range(ncol):
                    cost = costs['row_costs'][i, j]
                    # Add bidirectional edges
                    G.add_edge((i, j), (i + 1, j), weight=cost, capacity=self.config.maxflow)
                    G.add_edge((i + 1, j), (i, j), weight=cost, capacity=self.config.maxflow)
        
        if 'col_costs' in costs:
            for i in range(nrow):
                for j in range(ncol - 1):
                    cost = costs['col_costs'][i, j]
                    # Add bidirectional edges
                    G.add_edge((i, j), (i, j + 1), weight=cost, capacity=self.config.maxflow)
                    G.add_edge((i, j + 1), (i, j), weight=cost, capacity=self.config.maxflow)
        
        # Calculate demands based on wrapped phase gradients
        demands = self._calculate_demands(wrapped_phase, nrow, ncol)
        
        # Solve minimum cost flow
        try:
            flow_dict = nx.min_cost_flow(G, demand=demands)
        except nx.NetworkXUnfeasible:
            # Fall back to MST if MCF is infeasible
            return self._mst_initialization(costs, magnitude, wrapped_phase, nrow, ncol)
        
        # Convert flow dict to flow array
        flows = np.zeros((nrow, ncol), dtype=np.int16)
        
        for (i1, j1), flow_dict_node in flow_dict.items():
            for (i2, j2), flow in flow_dict_node.items():
                if flow > 0:
                    flows[i1, j1] += flow
                    flows[i2, j2] -= flow
        
        return flows
    
    def _calculate_demands(self, wrapped_phase: np.ndarray, nrow: int, ncol: int) -> Dict:
        """Calculate node demands for minimum cost flow"""
        demands = {}
        
        # Calculate residue at each node
        for i in range(nrow):
            for j in range(ncol):
                residue = 0
                
                # Check 2x2 cycle around node
                if i < nrow - 1 and j < ncol - 1:
                    # Calculate wrapped phase differences around cycle
                    d1 = wrapped_phase[i, j+1] - wrapped_phase[i, j]
                    d2 = wrapped_phase[i+1, j+1] - wrapped_phase[i, j+1]
                    d3 = wrapped_phase[i+1, j] - wrapped_phase[i+1, j+1]
                    d4 = wrapped_phase[i, j] - wrapped_phase[i+1, j]
                    
                    # Wrap differences to [-pi, pi]
                    d1 = ((d1 + PI) % TWOPI) - PI
                    d2 = ((d2 + PI) % TWOPI) - PI
                    d3 = ((d3 + PI) % TWOPI) - PI
                    d4 = ((d4 + PI) % TWOPI) - PI
                    
                    # Calculate residue
                    residue = (d1 + d2 + d3 + d4) / TWOPI
                
                demands[(i, j)] = int(round(residue))
        
        return demands
    
    def _optimize_flows(self, flows: np.ndarray, costs: Dict[str, np.ndarray],
                       nrow: int, ncol: int) -> np.ndarray:
        """Optimize flows using iterative improvement"""
        
        current_flows = flows.copy()
        best_cost = self._calculate_total_cost(current_flows, costs)
        
        for iteration in range(self.max_iterations):
            improved = False
            
            # Try to improve flows by adjusting individual arcs
            for i in range(nrow - 1):
                for j in range(ncol):
                    if 'row_costs' in costs:
                        # Try adjusting row arc
                        old_flow = current_flows[i, j] - current_flows[i + 1, j]
                        
                        for delta in [-1, 1]:
                            # Try flow change
                            test_flows = current_flows.copy()
                            test_flows[i, j] += delta
                            test_flows[i + 1, j] -= delta
                            
                            test_cost = self._calculate_total_cost(test_flows, costs)
                            
                            if test_cost < best_cost:
                                current_flows = test_flows
                                best_cost = test_cost
                                improved = True
            
            for i in range(nrow):
                for j in range(ncol - 1):
                    if 'col_costs' in costs:
                        # Try adjusting column arc
                        old_flow = current_flows[i, j] - current_flows[i, j + 1]
                        
                        for delta in [-1, 1]:
                            # Try flow change
                            test_flows = current_flows.copy()
                            test_flows[i, j] += delta
                            test_flows[i, j + 1] -= delta
                            
                            test_cost = self._calculate_total_cost(test_flows, costs)
                            
                            if test_cost < best_cost:
                                current_flows = test_flows
                                best_cost = test_cost
                                improved = True
            
            # Check convergence
            if not improved:
                break
        
        return current_flows
    
    def _calculate_total_cost(self, flows: np.ndarray, costs: Dict[str, np.ndarray]) -> float:
        """Calculate total cost of flow solution"""
        total_cost = 0.0
        
        # Calculate cost for row flows
        if 'row_costs' in costs:
            for i in range(flows.shape[0] - 1):
                for j in range(flows.shape[1]):
                    flow = flows[i, j] - flows[i + 1, j]
                    cost = costs['row_costs'][i, j]
                    total_cost += abs(flow) * cost
        
        # Calculate cost for column flows
        if 'col_costs' in costs:
            for i in range(flows.shape[0]):
                for j in range(flows.shape[1] - 1):
                    flow = flows[i, j] - flows[i, j + 1]
                    cost = costs['col_costs'][i, j]
                    total_cost += abs(flow) * cost
        
        return total_cost
    
    def integrate_phase(self, flows: np.ndarray, wrapped_phase: np.ndarray,
                       nrow: int, ncol: int, costs: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        Integrate flows to obtain unwrapped phase
        
        Args:
            flows: Flow array from network solver
            wrapped_phase: Original wrapped phase
            nrow: Number of rows
            ncol: Number of columns
            costs: Cost dictionary (optional, may contain offset info)
            
        Returns:
            Unwrapped phase array
        """
        unwrapped_phase = np.zeros((nrow, ncol), dtype=np.float32)
        
        # Start from a reference point (e.g., center)
        ref_row = nrow // 2
        ref_col = ncol // 2
        unwrapped_phase[ref_row, ref_col] = wrapped_phase[ref_row, ref_col]
        
        # Integrate along paths from reference point
        visited = np.zeros((nrow, ncol), dtype=bool)
        visited[ref_row, ref_col] = True
        
        # Use breadth-first search to integrate
        queue = [(ref_row, ref_col)]
        
        while queue:
            i, j = queue.pop(0)
            
            # Check neighbors
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                
                if (0 <= ni < nrow and 0 <= nj < ncol and 
                    not visited[ni, nj]):
                    
                    # Calculate phase difference
                    if di != 0:  # Row neighbor
                        flow = flows[i, j] - flows[ni, nj]
                        dpsi = wrapped_phase[ni, nj] - wrapped_phase[i, j]
                        # Apply offset if available from StaMPS costs
                        if costs and 'row_offset' in costs:
                            if di == 1:  # Moving down
                                offset_cycles = costs['row_offset'][i, j]
                            else:  # Moving up
                                offset_cycles = -costs['row_offset'][ni, nj]
                            dpsi += offset_cycles * TWOPI
                        # Add flow contribution
                        dpsi += flow * TWOPI
                        # Wrap to [-pi, pi]
                        dpsi = ((dpsi + PI) % TWOPI) - PI
                    else:  # Column neighbor
                        flow = flows[i, j] - flows[ni, nj]
                        dpsi = wrapped_phase[ni, nj] - wrapped_phase[i, j]
                        # Apply offset if available from StaMPS costs
                        if costs and 'col_offset' in costs:
                            if dj == 1:  # Moving right
                                offset_cycles = costs['col_offset'][i, j]
                            else:  # Moving left
                                offset_cycles = -costs['col_offset'][ni, nj]
                            dpsi += offset_cycles * TWOPI
                        # Add flow contribution
                        dpsi += flow * TWOPI
                        # Wrap to [-pi, pi]
                        dpsi = ((dpsi + PI) % TWOPI) - PI
                    
                    # Integrate phase
                    unwrapped_phase[ni, nj] = unwrapped_phase[i, j] + dpsi
                    
                    visited[ni, nj] = True
                    queue.append((ni, nj))
        
        return unwrapped_phase
    
    def extract_flows_from_unwrapped(self, unwrapped_phase: np.ndarray,
                                   wrapped_phase: np.ndarray) -> np.ndarray:
        """
        Extract flows from unwrapped phase solution
        
        Args:
            unwrapped_phase: Unwrapped phase array
            wrapped_phase: Original wrapped phase array
            
        Returns:
            Flow array
        """
        nrow, ncol = unwrapped_phase.shape
        flows = np.zeros((nrow, ncol), dtype=np.int16)
        
        # Calculate flows from phase differences
        for i in range(nrow - 1):
            for j in range(ncol):
                dpsi_unwrapped = unwrapped_phase[i + 1, j] - unwrapped_phase[i, j]
                dpsi_wrapped = wrapped_phase[i + 1, j] - wrapped_phase[i, j]
                
                # Calculate flow
                flow = int(round((dpsi_unwrapped - dpsi_wrapped) / TWOPI))
                flows[i, j] += flow
                flows[i + 1, j] -= flow
        
        for i in range(nrow):
            for j in range(ncol - 1):
                dpsi_unwrapped = unwrapped_phase[i, j + 1] - unwrapped_phase[i, j]
                dpsi_wrapped = wrapped_phase[i, j + 1] - wrapped_phase[i, j]
                
                # Calculate flow
                flow = int(round((dpsi_unwrapped - dpsi_wrapped) / TWOPI))
                flows[i, j] += flow
                flows[i, j + 1] -= flow
        
        return flows
