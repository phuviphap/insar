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
            'linelen': linelen,
            'tiles': {}
        }
        
        # Calculate individual tile boundaries (with overlap)
        for tr in range(ntilerow):
            for tc in range(ntilecol):
                sr = max(0, tr * tile_height - rowovrlp)
                er = min(nlines, (tr + 1) * tile_height + rowovrlp)
                sc = max(0, tc * tile_width - colovrlp)
                ec = min(linelen, (tc + 1) * tile_width + colovrlp)
                tile_params['tiles'][(tr, tc)] = {
                    'start_row': sr, 'end_row': er,
                    'start_col': sc, 'end_col': ec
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
                    tile_params: Dict[str, Any], costs: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process a single tile
        """
        # Extract tile data
        tile_mag = self.extract_tile(magnitude, tilerow, tilecol, tile_params)
        tile_phase = self.extract_tile(wrapped_phase, tilerow, tilecol, tile_params)
        
        tile_corr = None
        if correlation is not None:
            tile_corr = self.extract_tile(correlation, tilerow, tilecol, tile_params)
            
        tile_weights = None
        if weights is not None:
            tile_weights = self.extract_tile(weights, tilerow, tilecol, tile_params)
            
        tile_est = None
        if unwrapped_est is not None:
            tile_est = self.extract_tile(unwrapped_est, tilerow, tilecol, tile_params)
        
        # Build or slice cost arrays for tile
        tile_costs = None
        if costs is not None:
             tile_costs = self.extract_tile_costs(costs, tilerow, tilecol, tile_params)
        else:
             tile_costs = self.cost_calculator.build_cost_arrays(
                tile_mag, tile_phase, tile_corr, tile_est, tile_weights
             )
        
        # Store costs for statistics (for the first tile only)
        if tilerow == 0 and tilecol == 0:
            self.costs = tile_costs
        
        # Solve network flow for tile
        flows = self.network_solver.solve_network_flow(
            tile_costs, tile_mag, tile_phase
        )
        
        # Integrate phase
        unwrapped_phase = self.network_solver.integrate_phase(
            flows, tile_phase, tile_mag.shape[0], tile_mag.shape[1], tile_costs
        )
        
        return unwrapped_phase, flows

    def extract_tile_costs(self, costs: Dict[str, np.ndarray], tilerow: int, tilecol: int, tile_params: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Extract costs for a specific tile by slicing"""
        tile_height = tile_params['tile_height']
        tile_width = tile_params['tile_width']
        rowovrlp = tile_params['rowovrlp']
        colovrlp = tile_params['colovrlp']
        nlines = tile_params['nlines']
        linelen = tile_params['linelen']

        # Calculate tile boundaries (same as extract_tile)
        start_row = max(0, tilerow * tile_height - rowovrlp)
        end_row = min(nlines, (tilerow + 1) * tile_height + rowovrlp)
        start_col = max(0, tilecol * tile_width - colovrlp)
        end_col = min(linelen, (tilecol + 1) * tile_width + colovrlp)
        
        tile_costs = {}
        
        # Slice Row costs: shape (H-1, W)
        # Full row costs shape: (nlines-1, linelen)
        # We need rows from start_row to end_row-1 (exclusive), cols start_col to end_col
        if 'row_costs' in costs:
             end_row_idx = min(end_row - 1, costs['row_costs'].shape[0])
             # Check if we have valid range
             if start_row < end_row_idx:
                 tile_costs['row_costs'] = costs['row_costs'][start_row:end_row_idx, start_col:end_col]
        
        # Slice Col costs: shape (H, W-1)
        # Full col costs shape: (nlines, linelen-1)
        # We need rows start_row to end_row, cols start_col to end_col-1
        if 'col_costs' in costs:
             end_col_idx = min(end_col - 1, costs['col_costs'].shape[1])
             if start_col < end_col_idx:
                 tile_costs['col_costs'] = costs['col_costs'][start_row:end_row, start_col:end_col_idx]
                 
        # Slice others (stats, offset) if present, using similar logic
        for key in costs:
            if key in ['row_costs', 'col_costs']: continue
            
            # Assume row-based arrays follow row_costs shape logic
            if key.startswith('row_'):
                 end_row_idx = min(end_row - 1, costs[key].shape[0])
                 if start_row < end_row_idx:
                     tile_costs[key] = costs[key][start_row:end_row_idx, start_col:end_col]
            
            # Assume col-based arrays follow col_costs shape logic
            elif key.startswith('col_'):
                 end_col_idx = min(end_col - 1, costs[key].shape[1])
                 if start_col < end_col_idx:
                     tile_costs[key] = costs[key][start_row:end_row, start_col:end_col_idx]
                     
        return tile_costs
    
    def process_tiles_parallel(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                             correlation: Optional[np.ndarray] = None,
                             weights: Optional[np.ndarray] = None,
                             unwrapped_est: Optional[np.ndarray] = None,
                             costs: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process all tiles in parallel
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
                magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params, tile_mask, costs
            )
        else:
            # Sequential processing
            results = self._process_tiles_sequential(
                magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params, tile_mask, costs
            )
        
        # Stitch tiles (adjust phase offsets)
        if self.config.nthreads > 1 or (self.config.ntilerow * self.config.ntilecol > 1):
             self._stitch_tiles(results, tile_params)
        
        # Assemble results
        unwrapped_phase, flows = self._assemble_tiles(
            results, tile_params, nlines, linelen
        )
        
        return unwrapped_phase, flows
    
    def _process_tiles_parallel_impl(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                                   correlation: Optional[np.ndarray], weights: Optional[np.ndarray],
                                   unwrapped_est: Optional[np.ndarray], tile_params: Dict[str, Any],
                                   tile_mask: np.ndarray, costs: Optional[Dict]) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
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
                        # Extract data here in main process to avoid pickling huge arrays
                        tile_mag = self.extract_tile(magnitude, tilerow, tilecol, tile_params)
                        tile_phase = self.extract_tile(wrapped_phase, tilerow, tilecol, tile_params)
                        
                        tile_corr = None
                        if correlation is not None:
                             tile_corr = self.extract_tile(correlation, tilerow, tilecol, tile_params)
                        
                        tile_weights = None
                        if weights is not None:
                             tile_weights = self.extract_tile(weights, tilerow, tilecol, tile_params)
                             
                        tile_est = None
                        if unwrapped_est is not None:
                             tile_est = self.extract_tile(unwrapped_est, tilerow, tilecol, tile_params)
                        
                        # Extract tile costs
                        tile_costs = None
                        if costs is not None:
                            tile_costs = self.extract_tile_costs(costs, tilerow, tilecol, tile_params)
                        
                        future = executor.submit(
                            self._process_tile_worker_sliced,
                            tilerow, tilecol, tile_mag, tile_phase, tile_corr, tile_weights, tile_est, tile_params, tile_costs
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
                    import traceback
                    traceback.print_exc()
                    unwrapped_phase, flows = self._process_tile_fallback(
                        tilerow, tilecol, magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params
                    )
                    results[(tilerow, tilecol)] = (unwrapped_phase, flows)
        
        return results

    def _process_tile_worker_sliced(self, tilerow: int, tilecol: int, tile_mag: np.ndarray,
                           tile_phase: np.ndarray, tile_corr: Optional[np.ndarray],
                           tile_weights: Optional[np.ndarray], tile_est: Optional[np.ndarray],
                           tile_params: Dict[str, Any], tile_costs: Optional[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Worker function that accepts already-sliced arrays"""
        
        if tile_costs is None:
             tile_costs = self.cost_calculator.build_cost_arrays(
                tile_mag, tile_phase, tile_corr, tile_est, tile_weights
             )
        
        flows = self.network_solver.solve_network_flow(
            tile_costs, tile_mag, tile_phase
        )
        
        unwrapped_phase = self.network_solver.integrate_phase(
            flows, tile_phase, tile_mag.shape[0], tile_mag.shape[1], tile_costs
        )
        
        return unwrapped_phase, flows
    
    def _process_tiles_sequential(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                                correlation: Optional[np.ndarray], weights: Optional[np.ndarray],
                                unwrapped_est: Optional[np.ndarray], tile_params: Dict[str, Any],
                                tile_mask: np.ndarray, costs: Optional[Dict]) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
        """Process tiles sequentially"""
        
        ntilerow = tile_params['ntilerow']
        ntilecol = tile_params['ntilecol']
        
        results = {}
        
        for tilerow in range(ntilerow):
            for tilecol in range(ntilecol):
                if tile_mask[tilerow, tilecol]:
                    try:
                        unwrapped_phase, flows = self.process_tile(
                            tilerow, tilecol, magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params, costs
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
                           tile_params: Dict[str, Any], costs: Optional[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Worker function for parallel tile processing"""
        return self.process_tile(tilerow, tilecol, magnitude, wrapped_phase, correlation, weights, unwrapped_est, tile_params, costs)
    
    def _stitch_tiles(self, results: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]], 
                     tile_params: Dict[str, Any]) -> None:
        """
        Stitch tiles together by adjusting their phase offsets to align with neighbors.
        """
        from modules.snaphu.py.config import TWOPI, PI
        
        ntilerow = tile_params['ntilerow']
        ntilecol = tile_params['ntilecol']
        
        # Track visited tiles
        visited = set()
        queue = [(0, 0)]
        visited.add((0, 0))
        
        while queue:
            curr_row, curr_col = queue.pop(0)
            if (curr_row, curr_col) not in results:
                continue
                
            curr_phase, _ = results[(curr_row, curr_col)]
            
            # Tile boundaries in global coordinates from metadata
            m_curr = tile_params['tiles'][(curr_row, curr_col)]
            c_s_r, c_e_r = m_curr['start_row'], m_curr['end_row']
            c_s_c, c_e_c = m_curr['start_col'], m_curr['end_col']

            # Check neighbors iteratively for propagation
            for next_row, next_col in [(curr_row, curr_col + 1), (curr_row + 1, curr_col), 
                                      (curr_row, curr_col - 1), (curr_row - 1, curr_col)]:
                if (0 <= next_row < ntilerow and 0 <= next_col < ntilecol and 
                    (next_row, next_col) not in visited and (next_row, next_col) in results):
                    
                    next_phase, next_flows = results[(next_row, next_col)]
                    m_next = tile_params['tiles'][(next_row, next_col)]
                    n_s_r, n_e_r = m_next['start_row'], m_next['end_row']
                    n_s_c, n_e_c = m_next['start_col'], m_next['end_col']

                    # Intersection of tiles in global coordinates
                    o_s_r = max(c_s_r, n_s_r)
                    o_e_r = min(c_e_r, n_e_r)
                    o_s_c = max(c_s_c, n_s_c)
                    o_e_c = min(c_e_c, n_e_c)

                    if o_s_r < o_e_r and o_s_c < o_e_c:
                        # Extract overlap from curr and next using relative local indices
                        slice_curr = curr_phase[o_s_r - c_s_r : o_e_r - c_s_r, 
                                                o_s_c - c_s_c : o_e_c - c_s_c]
                        slice_next = next_phase[o_s_r - n_s_r : o_e_r - n_s_r, 
                                                o_s_c - n_s_c : o_e_c - n_s_c]
                        
                        diff = slice_curr - slice_next
                        mask = ~np.isnan(diff)
                        if np.any(mask):
                            # Calculate integer cycle offset based on median difference
                            k = round(np.median(diff[mask]) / TWOPI)
                            offset = k * TWOPI
                            next_phase += offset
                    
                    results[(next_row, next_col)] = (next_phase, next_flows)
                    visited.add((next_row, next_col))
                    queue.append((next_row, next_col))

    def _assemble_tiles(self, results: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]], 
                        tile_params: Dict[str, Any], nlines: int, linelen: int) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble core regions of tiles into the full grid."""
        unwrapped_phase = np.zeros((nlines, linelen), dtype=np.float32)
        flows = np.zeros((2 * nlines - 1, linelen), dtype=np.int16)
        
        row_ov = tile_params['rowovrlp']
        col_ov = tile_params['colovrlp']
        
        for (t_r, t_c), (tile_phase, tile_flows) in results.items():
            meta = tile_params['tiles'][(t_r, t_c)]
            Sr, Er = meta['start_row'], meta['end_row']
            Sc, Ec = meta['start_col'], meta['end_col']
            
            # Output boundaries (split the overlap equally)
            out_s_r = Sr + (row_ov // 2 if t_r > 0 else 0)
            out_e_r = Er - (row_ov // 2 if t_r < tile_params['ntilerow'] - 1 else 0)
            out_s_c = Sc + (col_ov // 2 if t_c > 0 else 0)
            out_e_c = Ec - (col_ov // 2 if t_c < tile_params['ntilecol'] - 1 else 0)
            
            # Map global output region back to local tile coordinates and copy
            unwrapped_phase[out_s_r:out_e_r, out_s_c:out_e_c] = \
                tile_phase[out_s_r - Sr : out_e_r - Sr, out_s_c - Sc : out_e_c - Sc]
        
        # Ground to zero
        unwrapped_phase -= unwrapped_phase[0, 0]
        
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
