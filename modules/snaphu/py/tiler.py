"""
SNAPHU Tiling Module

This module handles tiling and parallel processing for large datasets,
translating the functions from the original snaphu_tile.c
"""

import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from modules.snaphu.py.config import SNAPHUConfig
from modules.snaphu.py.cost import CostCalculator
from modules.snaphu.py.io import SNAPHUIO
from modules.snaphu.py.solver import NetworkSolver


class SNAPHUTiler:
    """Handles tiling and parallel processing for SNAPHU"""
    
    def __init__(self, config: SNAPHUConfig):
        self.config = config
        self.io = SNAPHUIO(config)
        self.cost_calculator = CostCalculator(config)
        self.network_solver = NetworkSolver(config)
        self.temp_dir = None
    
    def setup_tile_processing(self, nlines: int, linelen: int) -> Dict[str, Any]:
        """
        Setup tile processing parameters
        
        Args:
            nlines: Number of lines in input data
            linelen: Number of samples per line
            
        Returns:
            Dictionary containing tile parameters
        """
        ntilerow = self.config.ntilerow
        ntilecol = self.config.ntilecol
        rowovrlp = self.config.rowovrlp
        colovrlp = self.config.colovrlp
        
        # Calculate tile sizes
        tile_height = nlines // ntilerow
        tile_width = linelen // ntilecol
        
        # Ensure minimum tile size
        min_tile_size = 100
        if tile_height < min_tile_size or tile_width < min_tile_size:
            raise ValueError(f"Tile size too small: {tile_height}x{tile_width}")
        
        tile_params = {
            'ntilerow': ntilerow,
            'ntilecol': ntilecol,
            'tile_height': tile_height,
            'tile_width': tile_width,
            'rowovrlp': rowovrlp,
            'colovrlp': colovrlp,
            'nlines': nlines,
            'linelen': linelen
        }
        
        return tile_params
    
    def create_tile_mask(self, magnitude: np.ndarray, tile_params: Dict[str, Any]) -> np.ndarray:
        """
        Create mask indicating which tiles should be processed
        
        Args:
            magnitude: Magnitude array
            tile_params: Tile parameters
            
        Returns:
            Boolean mask array indicating valid tiles
        """
        ntilerow = tile_params['ntilerow']
        ntilecol = tile_params['ntilecol']
        tile_height = tile_params['tile_height']
        tile_width = tile_params['tile_width']
        
        tile_mask = np.zeros((ntilerow, ntilecol), dtype=bool)
        
        for tilerow in range(ntilerow):
            for tilecol in range(ntilecol):
                # Calculate tile boundaries
                start_row = tilerow * tile_height
                end_row = min(start_row + tile_height, magnitude.shape[0])
                start_col = tilecol * tile_width
                end_col = min(start_col + tile_width, magnitude.shape[1])
                
                # Check if tile has sufficient valid data
                tile_mag = magnitude[start_row:end_row, start_col:end_col]
                valid_pixels = np.sum(tile_mag > 0)
                total_pixels = tile_mag.size
                
                if valid_pixels / total_pixels > 0.1:  # At least 10% valid pixels
                    tile_mask[tilerow, tilecol] = True
        
        return tile_mask
    
    def extract_tile(self, data: np.ndarray, tilerow: int, tilecol: int,
                    tile_params: Dict[str, Any]) -> np.ndarray:
        """
        Extract a tile from the input data
        
        Args:
            data: Input data array
            tilerow: Tile row index
            tilecol: Tile column index
            tile_params: Tile parameters
            
        Returns:
            Extracted tile data
        """
        tile_height = tile_params['tile_height']
        tile_width = tile_params['tile_width']
        rowovrlp = tile_params['rowovrlp']
        colovrlp = tile_params['colovrlp']
        
        # Calculate tile boundaries with overlap
        start_row = max(0, tilerow * tile_height - rowovrlp)
        end_row = min(data.shape[0], (tilerow + 1) * tile_height + rowovrlp)
        start_col = max(0, tilecol * tile_width - colovrlp)
        end_col = min(data.shape[1], (tilecol + 1) * tile_width + colovrlp)
        
        return data[start_row:end_row, start_col:end_col]
    
    def process_tile(self, tilerow: int, tilecol: int, magnitude: np.ndarray,
                    wrapped_phase: np.ndarray, correlation: Optional[np.ndarray],
                    weights: Optional[np.ndarray], unwrapped_est: Optional[np.ndarray],
                    tile_params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process a single tile
        
        Args:
            tilerow: Tile row index
            tilecol: Tile column index
            magnitude: Full magnitude array
            wrapped_phase: Full wrapped phase array
            correlation: Full correlation array (optional)
            weights: Full weight array (optional)
            unwrapped_est: Full unwrapped phase estimate (optional)
            tile_params: Tile parameters
            
        Returns:
            Tuple of (unwrapped_phase, flows) for the tile
        """
        # Extract tile data
        tile_mag = self.extract_tile(magnitude, tilerow, tilecol, tile_params)
        tile_phase = self.extract_tile(wrapped_phase, tilerow, tilecol, tile_params)
        
        if correlation is not None:
            tile_corr = self.extract_tile(correlation, tilerow, tilecol, tile_params)
        else:
            tile_corr = None
            
        if weights is not None:
            tile_weights = self.extract_tile(weights, tilerow, tilecol, tile_params)
        else:
            tile_weights = None
            
        if unwrapped_est is not None:
            tile_est = self.extract_tile(unwrapped_est, tilerow, tilecol, tile_params)
        else:
            tile_est = None
        
        # Build cost arrays for tile
        costs = self.cost_calculator.build_cost_arrays(
            tile_mag, tile_phase, tile_corr, tile_est, tile_weights
        )
        
        # Store costs for statistics (for the first tile only)
        if tilerow == 0 and tilecol == 0:
            self.costs = costs
        
        # Solve network flow for tile
        flows = self.network_solver.solve_network_flow(
            costs, tile_mag, tile_phase
        )
        
        # Integrate phase
        unwrapped_phase = self.network_solver.integrate_phase(
            flows, tile_phase, tile_mag.shape[0], tile_mag.shape[1], costs
        )
        
        return unwrapped_phase, flows
    
    def process_tiles_parallel(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                             correlation: Optional[np.ndarray] = None,
                             weights: Optional[np.ndarray] = None,
                             unwrapped_est: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process all tiles in parallel
        
        Args:
            magnitude: Magnitude array
            wrapped_phase: Wrapped phase array
            correlation: Correlation array (optional)
            weights: Weight array (optional)
            unwrapped_est: Unwrapped phase estimate (optional)
            
        Returns:
            Tuple of (unwrapped_phase, flows) for the full dataset
        """
        nlines, linelen = magnitude.shape
        
        # Setup tile processing
        tile_params = self.setup_tile_processing(nlines, linelen)
        
        # Create tile mask
        tile_mask = self.create_tile_mask(magnitude, tile_params)
        
        # Initialize output arrays
        unwrapped_phase = np.zeros_like(wrapped_phase)
        flows = np.zeros_like(wrapped_phase, dtype=np.int16)
        
        # Process tiles
        if self.config.nthreads > 1:
            # Parallel processing
            results = self._process_tiles_parallel_impl(
                magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params, tile_mask
            )
        else:
            # Sequential processing
            results = self._process_tiles_sequential(
                magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params, tile_mask
            )
        
        # Assemble results
        unwrapped_phase, flows = self._assemble_tiles(
            results, tile_params, nlines, linelen
        )
        
        return unwrapped_phase, flows
    
    def _process_tiles_parallel_impl(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                                   correlation: Optional[np.ndarray], weights: Optional[np.ndarray],
                                   unwrapped_est: Optional[np.ndarray], tile_params: Dict[str, Any],
                                   tile_mask: np.ndarray) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
        """Process tiles using parallel processing"""
        
        ntilerow = tile_params['ntilerow']
        ntilecol = tile_params['ntilecol']
        
        results = {}
        
        with ProcessPoolExecutor(max_workers=self.config.nthreads) as executor:
            # Submit tile processing tasks
            future_to_tile = {}
            
            for tilerow in range(ntilerow):
                for tilecol in range(ntilecol):
                    if tile_mask[tilerow, tilecol]:
                        future = executor.submit(
                            self._process_tile_worker,
                            tilerow, tilecol, magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params
                        )
                        future_to_tile[future] = (tilerow, tilecol)
            
            # Collect results
            for future in as_completed(future_to_tile):
                tilerow, tilecol = future_to_tile[future]
                try:
                    unwrapped_phase, flows = future.result()
                    results[(tilerow, tilecol)] = (unwrapped_phase, flows)
                except Exception as e:
                    print(f"Error processing tile ({tilerow}, {tilecol}): {e}")
                    # Use fallback processing
                    unwrapped_phase, flows = self._process_tile_fallback(
                        tilerow, tilecol, magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params
                    )
                    results[(tilerow, tilecol)] = (unwrapped_phase, flows)
        
        return results
    
    def _process_tiles_sequential(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                                correlation: Optional[np.ndarray], weights: Optional[np.ndarray],
                                unwrapped_est: Optional[np.ndarray], tile_params: Dict[str, Any],
                                tile_mask: np.ndarray) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
        """Process tiles sequentially"""
        
        ntilerow = tile_params['ntilerow']
        ntilecol = tile_params['ntilecol']
        
        results = {}
        
        for tilerow in range(ntilerow):
            for tilecol in range(ntilecol):
                if tile_mask[tilerow, tilecol]:
                    try:
                        unwrapped_phase, flows = self.process_tile(
                            tilerow, tilecol, magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params
                        )
                        results[(tilerow, tilecol)] = (unwrapped_phase, flows)
                    except Exception as e:
                        print(f"Error processing tile ({tilerow}, {tilecol}): {e}")
                        # Use fallback processing
                        unwrapped_phase, flows = self._process_tile_fallback(
                            tilerow, tilecol, magnitude, wrapped_phase, correlation, tile_params
                        )
                        results[(tilerow, tilecol)] = (unwrapped_phase, flows)
        
        return results
    
    def _process_tile_worker(self, tilerow: int, tilecol: int, magnitude: np.ndarray,
                           wrapped_phase: np.ndarray, correlation: Optional[np.ndarray],
                           weights: Optional[np.ndarray], unwrapped_est: Optional[np.ndarray],
                           tile_params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Worker function for parallel tile processing"""
        return self.process_tile(tilerow, tilecol, magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params)
    
    def _process_tile_fallback(self, tilerow: int, tilecol: int, magnitude: np.ndarray,
                             wrapped_phase: np.ndarray, correlation: Optional[np.ndarray],
                             weights: Optional[np.ndarray], unwrapped_est: Optional[np.ndarray],
                             tile_params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback processing for failed tiles"""
        # Extract tile data
        tile_mag = self.extract_tile(magnitude, tilerow, tilecol, tile_params)
        tile_phase = self.extract_tile(wrapped_phase, tilerow, tilecol, tile_params)
        
        # Simple unwrapping as fallback
        unwrapped_phase = tile_phase.copy()
        flows = np.zeros_like(tile_phase, dtype=np.int16)
        
        return unwrapped_phase, flows
    
    def _assemble_tiles(self, results: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
                       tile_params: Dict[str, Any], nlines: int, linelen: int) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble tile results into full arrays"""
        
        ntilerow = tile_params['ntilerow']
        ntilecol = tile_params['ntilecol']
        tile_height = tile_params['tile_height']
        tile_width = tile_params['tile_width']
        rowovrlp = tile_params['rowovrlp']
        colovrlp = tile_params['colovrlp']
        
        # Initialize output arrays
        unwrapped_phase = np.zeros((nlines, linelen), dtype=np.float32)
        flows = np.zeros((nlines, linelen), dtype=np.int16)
        
        # Assemble tiles
        for tilerow in range(ntilerow):
            for tilecol in range(ntilecol):
                if (tilerow, tilecol) in results:
                    tile_unwrapped, tile_flows = results[(tilerow, tilecol)]
                    
                    # Calculate tile boundaries
                    start_row = max(0, tilerow * tile_height - rowovrlp)
                    end_row = min(nlines, (tilerow + 1) * tile_height + rowovrlp)
                    start_col = max(0, tilecol * tile_width - colovrlp)
                    end_col = min(linelen, (tilecol + 1) * tile_width + colovrlp)
                    
                    # Calculate tile data boundaries
                    tile_start_row = rowovrlp if tilerow > 0 else 0
                    tile_end_row = tile_unwrapped.shape[0] - rowovrlp if tilerow < ntilerow - 1 else tile_unwrapped.shape[0]
                    tile_start_col = colovrlp if tilecol > 0 else 0
                    tile_end_col = tile_unwrapped.shape[1] - colovrlp if tilecol < ntilecol - 1 else tile_unwrapped.shape[1]
                    
                    # Copy tile data to output arrays
                    unwrapped_phase[start_row:end_row, start_col:end_col] = \
                        tile_unwrapped[tile_start_row:tile_end_row, tile_start_col:tile_end_col]
                    flows[start_row:end_row, start_col:end_col] = \
                        tile_flows[tile_start_row:tile_end_row, tile_start_col:tile_end_col]
        
        return unwrapped_phase, flows
    
    def create_temp_directory(self) -> str:
        """Create temporary directory for tile processing"""
        if self.temp_dir is None:
            self.temp_dir = tempfile.mkdtemp(prefix="snaphu_tiles_")
        return self.temp_dir
    
    def cleanup_temp_directory(self):
        """Clean up temporary directory"""
        if self.temp_dir and os.path.exists(self.temp_dir):
            import shutil
            shutil.rmtree(self.temp_dir)
            self.temp_dir = None
    
    def save_tile_results(self, tilerow: int, tilecol: int, unwrapped_phase: np.ndarray,
                         flows: np.ndarray, temp_dir: str):
        """Save tile results to temporary files"""
        
        # Create tile-specific filenames
        phase_filename = os.path.join(temp_dir, f"tile_{tilerow}_{tilecol}_phase.bin")
        flows_filename = os.path.join(temp_dir, f"tile_{tilerow}_{tilecol}_flows.bin")
        
        # Save arrays
        unwrapped_phase.astype(np.float32).tofile(phase_filename)
        flows.astype(np.int16).tofile(flows_filename)
    
    def load_tile_results(self, tilerow: int, tilecol: int, temp_dir: str,
                         shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Load tile results from temporary files"""
        
        # Create tile-specific filenames
        phase_filename = os.path.join(temp_dir, f"tile_{tilerow}_{tilecol}_phase.bin")
        flows_filename = os.path.join(temp_dir, f"tile_{tilerow}_{tilecol}_flows.bin")
        
        # Load arrays
        unwrapped_phase = np.fromfile(phase_filename, dtype=np.float32).reshape(shape)
        flows = np.fromfile(flows_filename, dtype=np.int16).reshape(shape)
        
        return unwrapped_phase, flows
