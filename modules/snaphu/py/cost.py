"""
SNAPHU Cost Calculation Module

This module implements the statistical cost models for phase unwrapping,
translating the functions from the original snaphu_cost.c
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from modules.snaphu.py.config import (DEF_AZDZFACTOR, DEF_CSTD1, DEF_CSTD2, DEF_CSTD3,
                     DEF_DEFAULTCORR, DEF_DRHO, DEF_DZEIFACTOR, DEF_DZEIMIN,
                     DEF_DZEIWEIGHT, DEF_DZLAYFACTOR, DEF_DZLAYPEAK,
                     DEF_DZRCRITFACTOR, DEF_KDS, DEF_LAYCONST,
                     DEF_LAYFALLOFFCONST, DEF_LAYMINEI, DEF_LAYWIDTH,
                     DEF_RHOMINFACTOR, DEF_RHOSCONST1, DEF_RHOSCONST2,
                     DEF_SHADOW, DEF_SIGSQEI, DEF_SIGSQLAYFACTOR,
                     DEF_SIGSQSHORTMIN, DEF_SLOPERATIOFACTOR, DEF_SPECULAREXP,
                     DEFO, LARGEFLOAT, LARGEINT, PI, SMOOTH, TOPO, TWOPI,
                     SNAPHUConfig)


class CostCalculator:
    """Calculates statistical costs for phase unwrapping"""
    
    def __init__(self, config: SNAPHUConfig):
        self.config = config
        self._setup_lookup_tables()
    
    def _setup_lookup_tables(self):
        """Initialize lookup tables for cost calculations"""
        # Initialize correlation-slope lookup table
        self.rhomin = 0.0
        self.rhomax = 1.0
        self.nrho = int((self.rhomax - self.rhomin) / self.config.drho) + 1
        self.rho_table = np.linspace(self.rhomin, self.rhomax, self.nrho)
        
        # Initialize incidence angle lookup table
        self.nominc0 = 0.0
        self.nomincmax = PI / 2.0
        self.nominctablesize = int((self.nomincmax - self.nominc0) / self.config.dnomincangle) + 1
        self.nominc_table = np.linspace(self.nominc0, self.nomincmax, self.nominctablesize)
        
        # Build lookup tables
        self._build_dzrcrit_lookup_table()
        self._build_dzrhomax_lookup_table()
    
    def _build_dzrcrit_lookup_table(self):
        """Build lookup table for dzrcrit calculations"""
        self.dzrcrit_table = np.zeros(self.nominctablesize)
        
        for i, nominc in enumerate(self.nominc_table):
            self.dzrcrit_table[i] = self._solve_dzrcrit(
                np.sin(nominc), np.cos(nominc)
            )
    
    def _build_dzrhomax_lookup_table(self):
        """Build lookup table for dzrhomax calculations"""
        self.dzrhomax_table = np.zeros((self.nrho, self.nominctablesize))
        
        for i, rho in enumerate(self.rho_table):
            for j, nominc in enumerate(self.nominc_table):
                self.dzrhomax_table[i, j] = self._calc_dzrhomax(
                    rho, nominc
                )
    
    def _solve_dzrcrit(self, sinnomincangle: float, cosnomincangle: float) -> float:
        """Solve for dzrcrit using numerical methods"""
        # This is a simplified version of the original C implementation
        # In the original, this uses iterative numerical methods
        
        # Simplified calculation based on scattering model
        kds = self.config.kds
        specularexp = self.config.specularexp
        
        # Calculate dzrcrit based on scattering model
        if cosnomincangle > 0:
            dzrcrit = (kds * specularexp) / (cosnomincangle * self.config.dzrcritfactor)
        else:
            dzrcrit = LARGEFLOAT
        
        return dzrcrit
    
    def _calc_dzrhomax(self, rho: float, nominc: float) -> float:
        """Calculate maximum dz for given correlation and incidence angle"""
        # Simplified calculation
        if rho < 0.1:  # Low correlation
            return LARGEFLOAT
        
        # Calculate based on correlation and incidence angle
        sin_inc = np.sin(nominc)
        if sin_inc < 1e-6:
            return LARGEFLOAT
            
        dzrhomax = (1.0 - rho) * self.config.lambda_ / (4.0 * sin_inc)
        
        return max(dzrhomax, 0.1)  # Minimum value
    
    def build_cost_arrays(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                         correlation: Optional[np.ndarray] = None,
                         unwrapped_est: Optional[np.ndarray] = None,
                         weights: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        Build cost arrays for phase unwrapping
        
        Args:
            magnitude: Magnitude/intensity array
            wrapped_phase: Wrapped phase array
            correlation: Correlation array (optional)
            unwrapped_est: Unwrapped phase estimate (optional)
            weights: Weight array (optional)
            
        Returns:
            Dictionary containing cost arrays
        """
        nrow, ncol = magnitude.shape
        
        # Initialize cost arrays
        costs = {}
        
        if self.config.costmode == TOPO:
            costs = self._build_topo_costs(magnitude, wrapped_phase, correlation, 
                                         unwrapped_est, weights, nrow, ncol)
        elif self.config.costmode == DEFO:
            costs = self._build_defo_costs(magnitude, wrapped_phase, correlation,
                                         unwrapped_est, weights, nrow, ncol)
        elif self.config.costmode == SMOOTH:
            costs = self._build_smooth_costs(magnitude, wrapped_phase, correlation,
                                           unwrapped_est, weights, nrow, ncol)
        else:
            raise ValueError(f"Unsupported cost mode: {self.config.costmode}")
        
        return costs
    
    def _build_topo_costs(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                         correlation: Optional[np.ndarray], unwrapped_est: Optional[np.ndarray],
                         weights: Optional[np.ndarray], nrow: int, ncol: int) -> Dict[str, np.ndarray]:
        """Build topography mode cost arrays"""
        
        # Calculate wrapped phase gradients
        dpsi_row = np.diff(wrapped_phase, axis=0)
        dpsi_col = np.diff(wrapped_phase, axis=1)
        
        # Pad gradients to match original dimensions
        dpsi_row = np.pad(dpsi_row, ((0, 1), (0, 0)), mode='edge')
        dpsi_col = np.pad(dpsi_col, ((0, 0), (0, 1)), mode='edge')
        
        # Calculate correlation if not provided
        if correlation is None:
            correlation = np.full_like(magnitude, self.config.defaultcorr)
        
        # Calculate expected intensity (EI) from magnitude
        ei = self._calculate_expected_intensity(magnitude, nrow, ncol)
        
        # Calculate costs for row and column arcs
        row_costs = self._calculate_topo_arc_costs(dpsi_row, ei, correlation, 'row', nrow, ncol)
        col_costs = self._calculate_topo_arc_costs(dpsi_col, ei, correlation, 'col', nrow, ncol)
        
        # Apply weights if provided
        if weights is not None:
            row_costs *= weights[:-1, :]  # Row weights
            col_costs *= weights[:, :-1]  # Column weights
        
        return {
            'row_costs': row_costs,
            'col_costs': col_costs,
            'dpsi_row': dpsi_row,
            'dpsi_col': dpsi_col,
            'ei': ei,
            'correlation': correlation
        }
    
    def _build_defo_costs(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                         correlation: Optional[np.ndarray], unwrapped_est: Optional[np.ndarray],
                         weights: Optional[np.ndarray], nrow: int, ncol: int) -> Dict[str, np.ndarray]:
        """Build deformation mode cost arrays"""
        
        # Calculate wrapped phase gradients
        dpsi_row = np.diff(wrapped_phase, axis=0)
        dpsi_col = np.diff(wrapped_phase, axis=1)
        
        # Pad gradients to match original dimensions
        dpsi_row = np.pad(dpsi_row, ((0, 1), (0, 0)), mode='edge')
        dpsi_col = np.pad(dpsi_col, ((0, 0), (0, 1)), mode='edge')
        
        # Calculate correlation if not provided
        if correlation is None:
            correlation = np.full_like(magnitude, self.config.defaultcorr)
        
        # Calculate costs for deformation mode
        row_costs = self._calculate_defo_arc_costs(dpsi_row, correlation, 'row', nrow, ncol)
        col_costs = self._calculate_defo_arc_costs(dpsi_col, correlation, 'col', nrow, ncol)
        
        # Apply weights if provided
        if weights is not None:
            row_costs *= weights[:-1, :]
            col_costs *= weights[:, :-1]
        
        return {
            'row_costs': row_costs,
            'col_costs': col_costs,
            'dpsi_row': dpsi_row,
            'dpsi_col': dpsi_col,
            'correlation': correlation
        }
    
    def _build_smooth_costs(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                           correlation: Optional[np.ndarray], unwrapped_est: Optional[np.ndarray],
                           weights: Optional[np.ndarray], nrow: int, ncol: int) -> Dict[str, np.ndarray]:
        """Build smooth mode cost arrays"""
        
        # Calculate wrapped phase gradients
        dpsi_row = np.diff(wrapped_phase, axis=0)
        dpsi_col = np.diff(wrapped_phase, axis=1)
        
        # Pad gradients to match original dimensions
        dpsi_row = np.pad(dpsi_row, ((0, 1), (0, 0)), mode='edge')
        dpsi_col = np.pad(dpsi_col, ((0, 0), (0, 1)), mode='edge')
        
        # Calculate correlation if not provided
        if correlation is None:
            correlation = np.full_like(magnitude, self.config.defaultcorr)
        
        # Calculate smooth costs
        row_costs = self._calculate_smooth_arc_costs(dpsi_row, correlation, 'row', nrow, ncol)
        col_costs = self._calculate_smooth_arc_costs(dpsi_col, correlation, 'col', nrow, ncol)
        
        # Apply weights if provided
        if weights is not None:
            row_costs *= weights[:-1, :]
            col_costs *= weights[:, :-1]
        
        return {
            'row_costs': row_costs,
            'col_costs': col_costs,
            'dpsi_row': dpsi_row,
            'dpsi_col': dpsi_col,
            'correlation': correlation
        }
    
    def _calculate_expected_intensity(self, magnitude: np.ndarray, nrow: int, ncol: int) -> np.ndarray:
        """Calculate expected intensity using boxcar averaging"""
        krow = self.config.krowei
        kcol = self.config.kcolei
        
        # Apply boxcar averaging
        kernel = np.ones((krow, kcol)) / (krow * kcol)
        ei = np.real(np.fft.ifft2(np.fft.fft2(magnitude) * np.fft.fft2(kernel, s=magnitude.shape)))
        
        return ei
    
    def _calculate_topo_arc_costs(self, dpsi: np.ndarray, ei: np.ndarray, 
                                 correlation: np.ndarray, direction: str, 
                                 nrow: int, ncol: int) -> np.ndarray:
        """Calculate topography mode arc costs"""
        
        # Initialize cost array
        if direction == 'row':
            costs = np.zeros((nrow-1, ncol))
        else:
            costs = np.zeros((nrow, ncol-1))
        
        # Calculate costs for each arc
        for i in range(costs.shape[0]):
            for j in range(costs.shape[1]):
                if direction == 'row':
                    row, col = i, j
                else:
                    row, col = i, j
                
                # Get local values
                dpsi_val = dpsi[row, col]
                ei_val = ei[row, col]
                corr_val = correlation[row, col]
                
                # Calculate cost based on topography model
                cost = self._calc_topo_cost(dpsi_val, ei_val, corr_val, row, col)
                costs[i, j] = cost
        
        return costs
    
    def _calculate_defo_arc_costs(self, dpsi: np.ndarray, correlation: np.ndarray,
                                 direction: str, nrow: int, ncol: int) -> np.ndarray:
        """Calculate deformation mode arc costs"""
        
        # Initialize cost array
        if direction == 'row':
            costs = np.zeros((nrow-1, ncol))
        else:
            costs = np.zeros((nrow, ncol-1))
        
        # Calculate costs for each arc
        for i in range(costs.shape[0]):
            for j in range(costs.shape[1]):
                if direction == 'row':
                    row, col = i, j
                else:
                    row, col = i, j
                
                # Get local values
                dpsi_val = dpsi[row, col]
                corr_val = correlation[row, col]
                
                # Calculate cost based on deformation model
                cost = self._calc_defo_cost(dpsi_val, corr_val, row, col)
                costs[i, j] = cost
        
        return costs
    
    def _calculate_smooth_arc_costs(self, dpsi: np.ndarray, correlation: np.ndarray,
                                   direction: str, nrow: int, ncol: int) -> np.ndarray:
        """Calculate smooth mode arc costs"""
        
        # Initialize cost array
        if direction == 'row':
            costs = np.zeros((nrow-1, ncol))
        else:
            costs = np.zeros((nrow, ncol-1))
        
        # Calculate costs for each arc
        for i in range(costs.shape[0]):
            for j in range(costs.shape[1]):
                if direction == 'row':
                    row, col = i, j
                else:
                    row, col = i, j
                
                # Get local values
                dpsi_val = dpsi[row, col]
                corr_val = correlation[row, col]
                
                # Calculate cost based on smooth model
                cost = self._calc_smooth_cost(dpsi_val, corr_val, row, col)
                costs[i, j] = cost
        
        return costs
    
    def _calc_topo_cost(self, dpsi: float, ei: float, corr: float, row: int, col: int) -> float:
        """Calculate topography mode cost for a single arc"""
        
        # Calculate incidence angle (simplified)
        nominc = PI / 4.0  # Simplified assumption
        
        # Calculate dzrcrit from lookup table
        nominc_idx = int(nominc / self.config.dnomincangle)
        nominc_idx = min(nominc_idx, self.nominctablesize - 1)
        dzrcrit = self.dzrcrit_table[nominc_idx]
        
        # Calculate correlation-based parameters
        if corr < 0.1:
            corr = 0.1
        
        # Calculate cost based on wrapped phase gradient and expected intensity
        if abs(dpsi) > PI:
            # Large gradient - high cost
            cost = self.config.maxcost
        else:
            # Normal cost calculation
            cost = (dpsi ** 2) / (2.0 * (1.0 - corr ** 2))
            
            # Add intensity-based component
            if ei > 0:
                cost += self.config.dzeiweight * (ei ** 2)
        
        return min(cost, self.config.maxcost)
    
    def _calc_defo_cost(self, dpsi: float, corr: float, row: int, col: int) -> float:
        """Calculate deformation mode cost for a single arc"""
        
        # Calculate cost based on deformation model
        if corr < 0.1:
            corr = 0.1
        
        # Deformation cost is simpler than topography
        if abs(dpsi) > self.config.defomax * TWOPI:
            cost = self.config.maxcost
        else:
            cost = (dpsi ** 2) / (2.0 * (1.0 - corr ** 2))
        
        return min(cost, self.config.maxcost)
    
    def _calc_smooth_cost(self, dpsi: float, corr: float, row: int, col: int) -> float:
        """Calculate smooth mode cost for a single arc"""
        
        # Smooth cost is the simplest
        if corr < 0.1:
            corr = 0.1
        
        # Simple quadratic cost
        cost = (dpsi ** 2) / (2.0 * (1.0 - corr ** 2))
        
        return min(cost, self.config.maxcost)
    
    def calculate_flow_costs(self, flows: np.ndarray, costs: Dict[str, np.ndarray]) -> float:
        """Calculate total cost of a flow solution"""
        
        total_cost = 0.0
        
        # Calculate cost for row flows
        if 'row_costs' in costs and flows.shape[0] > 1:
            row_flows = flows[:-1, :]  # Exclude last row
            total_cost += np.sum(row_flows * costs['row_costs'])
        
        # Calculate cost for column flows
        if 'col_costs' in costs and flows.shape[1] > 1:
            col_flows = flows[:, :-1]  # Exclude last column
            total_cost += np.sum(col_flows * costs['col_costs'])
        
        return total_cost
