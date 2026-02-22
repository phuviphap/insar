"""
SNAPHU Main Module

This is the main module that orchestrates all SNAPHU components and provides
the primary interface for phase unwrapping, translating the main program from snaphu.c
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from modules.snaphu.py.config import (ALT_LINE_DATA, ALT_SAMPLE_DATA, COMPLEX_DATA,
                                      DEFO, FLOAT_DATA, PROGRAMNAME, SMOOTH, TOPO, 
                                      VERSION, SNAPHUConfig, MSTINIT, MCFINIT, IRLSINIT)
from modules.snaphu.py.cost import CostCalculator
from modules.snaphu.py.io import SNAPHUIO
from modules.snaphu.py.solver import NetworkSolver
from modules.snaphu.py.tiler import SNAPHUTiler
from modules.snaphu.py.irls_solver import RefinedIRLSSolver


class SNAPHU:
    """
    Main SNAPHU class for phase unwrapping
    
    This class provides the primary interface for performing phase unwrapping
    using the Statistical-Cost, Network-Flow Algorithm.
    """
    
    def __init__(self, config: Optional[SNAPHUConfig] = None):
        """
        Initialize SNAPHU with configuration
        
        Args:
            config: SNAPHU configuration object. If None, uses default configuration.
        """
        if config is None:
            config = SNAPHUConfig()
        
        self.config = config
        self.io = SNAPHUIO(config)
        self.cost_calculator = CostCalculator(config)
        self.network_solver = NetworkSolver(config)
        self.tiler = SNAPHUTiler(config)
        
        # Initialize timing
        self.start_time = None
        self.cpu_start_time = None
    
    def unwrap(self, infile: str, outfile: str, linelen: int, 
               magnitude_file: Optional[str] = None,
               correlation_file: Optional[str] = None,
               weight_file: Optional[str] = None,
               estimate_file: Optional[str] = None,
               costinfile: Optional[str] = None,
               costoutfile: Optional[str] = None) -> Dict[str, Any]:
        """
        Perform phase unwrapping on input interferogram
        
        Args:
            infile: Input interferogram file path
            outfile: Output unwrapped phase file path
            linelen: Number of samples per line
            magnitude_file: Optional magnitude/intensity file path
            correlation_file: Optional correlation file path
            weight_file: Optional weight file path
            estimate_file: Optional unwrapped phase estimate file path
            
        Returns:
            Dictionary containing results and metadata
        """
        # Start timing
        self._start_timing()
        
        # Print greeting
        if self.config.verbose:
            print(f"\n{PROGRAMNAME} v{VERSION}")
            print("Python implementation")
        
        # Update configuration with file paths
        self.config.infile = infile
        self.config.outfile = outfile
        self.config.magfile = magnitude_file or ""
        self.config.corrfile = correlation_file or ""
        self.config.weightfile = weight_file or ""
        self.config.estfile = estimate_file or ""
        if costinfile is not None:
            self.config.costinfile = costinfile
        if costoutfile is not None:
            self.config.costoutfile = costoutfile
        
        # Validate input files
        self.io.validate_input_files()
        
        # Get raw file size to determining dimensions
        if not os.path.exists(infile):
             raise FileNotFoundError(f"Input file not found: {infile}")
        file_size = os.path.getsize(infile)
        
        # Determine bytes per pixel logic (matching io.py)
        bytes_per_pixel = 4
        if self.config.infileformat in [COMPLEX_DATA, ALT_LINE_DATA, ALT_SAMPLE_DATA]:
            bytes_per_pixel = 8
            
        total_pixels = file_size // bytes_per_pixel
        
        # Determine dimensions
        if linelen is not None and linelen > 0:
            if total_pixels % linelen == 0:
                nlines = total_pixels // linelen
            else:
                 print(f"Warning: File size implies {total_pixels} pixels, which is not divisible by provided linelen {linelen}")
                 # Attempt to use provided linelen anyway, nlines will be int (floor)
                 # This will likely fail in io.py for size mismatch, which is correct behavior for bad input
                 nlines = total_pixels // linelen
        else:
            # Heuristic for square-ish images if no linelen provided
            linelen = int(np.sqrt(total_pixels))
            nlines = total_pixels // linelen
            print(f"Calculated dimensions from file size: {linelen} x {nlines}")
        
        # Check parameters
        self._check_parameters(linelen, nlines)
        
        # Log configuration
        if self.config.logfile:
            self.io.write_log_file(self.config, self.config.logfile)
        
        # Perform unwrapping
        results = self._perform_unwrapping(linelen, nlines)
        
        # Finish timing
        elapsed_time = self._finish_timing()
        
        # Add timing to results
        results['elapsed_time'] = elapsed_time
        
        if self.config.verbose:
            print(f"Program {PROGRAMNAME} done")
            print(f"Elapsed time: {elapsed_time:.2f} seconds")
        
        return results
    
    def _start_timing(self):
        """Start timing measurements"""
        self.start_time = time.time()
        self.cpu_start_time = time.process_time()
    
    def _finish_timing(self) -> float:
        """Finish timing and return elapsed time"""
        if self.start_time is None:
            return 0.0
        
        elapsed_time = time.time() - self.start_time
        return elapsed_time
    
    def _check_parameters(self, linelen: int, nlines: int):
        """Check validity of parameters"""
        if linelen <= 0 or nlines <= 0:
            raise ValueError(f"Invalid dimensions: linelen={linelen}, nlines={nlines}")
        
        if self.config.costmode not in [TOPO, DEFO, SMOOTH]:
            raise ValueError(f"Invalid cost mode: {self.config.costmode}")
        
        if self.config.ntilerow <= 0 or self.config.ntilecol <= 0:
            raise ValueError(f"Invalid tile dimensions: {self.config.ntilerow}x{self.config.ntilecol}")
        
        if self.config.initmethod not in [MSTINIT, MCFINIT, IRLSINIT]:
            raise ValueError(f"Invalid init method: {self.config.initmethod}")
            
        if self.config.nthreads <= 0:
            raise ValueError(f"Invalid number of threads: {self.config.nthreads}")
    
    def _perform_unwrapping(self, linelen: int, nlines: int) -> Dict[str, Any]:
        """Perform the actual unwrapping process"""
        
        # Read input data
        if self.config.verbose:
            print("Reading input data...")
        
        magnitude, wrapped_phase = self.io.read_interferogram(
            self.config.infile, linelen, nlines
        )
        
        # Read additional data files
        correlation = None
        if self.config.corrfile:
            correlation = self.io.read_correlation_file(
                self.config.corrfile, linelen, nlines
            )
        
        weights = None
        if self.config.weightfile:
            weights = self.io.read_weight_file(
                self.config.weightfile, linelen, nlines
            )
        
        unwrapped_est = None
        if self.config.estfile:
            unwrapped_est = self.io.read_unwrapped_estimate(
                self.config.estfile, linelen, nlines
            )
        
        # Use magnitude file if provided, otherwise use from interferogram
        if self.config.magfile:
            magnitude = self.io.read_magnitude_file(
                self.config.magfile, linelen, nlines
            )
        
        # Prepare cost arrays
        # If precomputed costs are provided, read them now so they can be passed to tiler or single processor
        costs = None
        if self.config.costinfile or (self.config.rowcostfile and self.config.colcostfile):
             if self.config.verbose:
                print("Reading precomputed cost arrays...")
             costs = self.io.read_costs(linelen, nlines)
             if costs is None:
                 raise ValueError("Configured to use precomputed costs, but none were read")
        
        # Check if we need to do tiling
        if self.config.ntilerow > 1 or self.config.ntilecol > 1:
            if self.config.verbose:
                print("Processing with tiling...")
            
            unwrapped_phase, flows = self.tiler.process_tiles_parallel(
                magnitude, wrapped_phase, correlation, weights, unwrapped_est, costs=costs
            )
        else:
            if self.config.verbose:
                print("Processing without tiling...")
            
            unwrapped_phase, flows = self._process_single_tile(
                magnitude, wrapped_phase, correlation, weights, unwrapped_est, costs=costs
            )
        
        # Write output
        if self.config.verbose:
            print("Writing output...")
        
        self.io.write_output_file(magnitude, unwrapped_phase, self.config.outfile)
        
        # Write additional output files if requested
        if self.config.dumpall:
            self._write_dump_files(magnitude, wrapped_phase, unwrapped_phase, flows)
        
        # Calculate statistics
        stats = self._calculate_statistics(wrapped_phase, unwrapped_phase, flows)
        
        return {
            'unwrapped_phase': unwrapped_phase,
            'flows': flows,
            'magnitude': magnitude,
            'wrapped_phase': wrapped_phase,
            'statistics': stats
        }
    
    def _process_single_tile(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                           correlation: Optional[np.ndarray], weights: Optional[np.ndarray],
                           unwrapped_est: Optional[np.ndarray], costs: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Process data as a single tile"""
        
        nlines, linelen = magnitude.shape
        
        # Build costs if not provided
        if costs is None:
            if self.config.verbose:
                print("Building cost arrays...")
            costs = self.cost_calculator.build_cost_arrays(
                magnitude, wrapped_phase, correlation, unwrapped_est, weights
            )
        
        # Store costs for later use in statistics
        self.costs = costs

        # Handle IRLS Refined Unwrapping
        if self.config.initmethod == IRLSINIT:
             if self.config.verbose:
                 print("Solving using Refined IRLS algorithm...")
             
             # Initialize solver
             irls_solver = RefinedIRLSSolver()
             
             # Support dynamic iterations and target from config if available
             max_iter = getattr(self.config, 'irls_iter', 50)
             target_rms = getattr(self.config, 'irls_target_rms', 0.01)
             epsilon = getattr(self.config, 'irls_epsilon', 0.001)
             
             unwrapped_phase, rms = irls_solver.solve(
                 wrapped_phase, 
                 costs=costs, 
                 weights=costs, # Pass the costs dict directly as weights
                 max_iter=max_iter, 
                 target_rms=target_rms,
                 epsilon=epsilon,
                 mcf_init=True
             )
             
             # IRLS doesn't naturally return MCF flows, but we can return an empty one or a placeholder
             flows = np.zeros_like(wrapped_phase)
             return unwrapped_phase, flows

        # Standard Network Flow Solver (MST/MCF)
        # Solve network flow
        if self.config.verbose:
            print("Solving network flow...")
        
        flows = self.network_solver.solve_network_flow(
            costs, magnitude, wrapped_phase
        )
        
        # Integrate phase
        if self.config.verbose:
            print("Integrating phase...")
        
        unwrapped_phase = self.network_solver.integrate_phase(
            flows, wrapped_phase, magnitude.shape[0], magnitude.shape[1], costs
        )
        
        return unwrapped_phase, flows
    
    def _write_dump_files(self, magnitude: np.ndarray, wrapped_phase: np.ndarray,
                         unwrapped_phase: np.ndarray, flows: np.ndarray):
        """Write dump files for debugging"""
        
        # Write flow file
        if self.config.flowfile:
            self.io.write_2d_array(flows, self.config.flowfile)
        
        # Write magnitude file
        if self.config.magfile and not os.path.exists(self.config.magfile):
            self.io.write_2d_array(magnitude, self.config.magfile)
        
        # Write correlation dump if available
        if hasattr(self, 'correlation') and self.correlation is not None:
            if self.config.corrdumpfile:
                self.io.write_2d_array(self.correlation, self.config.corrdumpfile)
    
    def _calculate_statistics(self, wrapped_phase: np.ndarray, 
                            unwrapped_phase: np.ndarray, 
                            flows: np.ndarray) -> Dict[str, float]:
        """Calculate statistics of the unwrapping result"""
        
        # Calculate phase differences
        phase_diff = unwrapped_phase - wrapped_phase
        
        # Calculate flow statistics
        flow_stats = {
            'mean_flow': np.mean(flows),
            'std_flow': np.std(flows),
            'max_flow': np.max(flows),
            'min_flow': np.min(flows),
            'total_flow': np.sum(np.abs(flows))
        }
        
        # Calculate phase statistics
        phase_stats = {
            'mean_phase_diff': np.mean(phase_diff),
            'std_phase_diff': np.std(phase_diff),
            'max_phase_diff': np.max(phase_diff),
            'min_phase_diff': np.min(phase_diff)
        }
        
        # Calculate cost if costs are available
        cost_stats = {}
        if hasattr(self, 'costs') and self.costs is not None:
            total_cost = self.cost_calculator.calculate_flow_costs(flows, self.costs)
            cost_stats['total_cost'] = total_cost
        elif hasattr(self, 'tiler') and hasattr(self.tiler, 'costs') and self.tiler.costs is not None:
            # For tiled processing, costs might be stored in the tiler
            total_cost = self.cost_calculator.calculate_flow_costs(flows, self.tiler.costs)
            cost_stats['total_cost'] = total_cost
        
        return {**flow_stats, **phase_stats, **cost_stats}
    
    def set_cost_mode(self, mode: str):
        """
        Set the cost mode for unwrapping
        
        Args:
            mode: Cost mode ('topo', 'defo', or 'smooth')
        """
        mode_map = {
            'topo': TOPO,
            'defo': DEFO,
            'smooth': SMOOTH
        }
        
        if mode.lower() not in mode_map:
            raise ValueError(f"Invalid cost mode: {mode}. Must be one of: {list(mode_map.keys())}")
        
        self.config.costmode = mode_map[mode.lower()]
    
    def set_tiling(self, ntilerow: int, ntilecol: int, rowovrlp: int = 0, colovrlp: int = 0):
        """
        Set tiling parameters
        
        Args:
            ntilerow: Number of tiles in row direction
            ntilecol: Number of tiles in column direction
            rowovrlp: Row overlap in pixels
            colovrlp: Column overlap in pixels
        """
        self.config.ntilerow = ntilerow
        self.config.ntilecol = ntilecol
        self.config.rowovrlp = rowovrlp
        self.config.colovrlp = colovrlp
    
    def set_parallel_processing(self, nthreads: int):
        """
        Set number of threads for parallel processing
        
        Args:
            nthreads: Number of threads to use
        """
        self.config.nthreads = nthreads
    
    def set_verbose(self, verbose: bool):
        """
        Set verbose output
        
        Args:
            verbose: Whether to print verbose output
        """
        self.config.verbose = verbose
    
    def get_config(self) -> SNAPHUConfig:
        """Get current configuration"""
        return self.config
    
    def set_config(self, config: SNAPHUConfig):
        """Set configuration"""
        self.config = config
        # Update component configurations
        self.io.config = config
        self.cost_calculator.config = config
        self.network_solver.config = config
        self.tiler.config = config


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description=f"{PROGRAMNAME} v{VERSION} - Phase unwrapping")
    parser.add_argument('infile', help='Input interferogram file')
    parser.add_argument('linelen', type=int, help='Number of samples per line')
    parser.add_argument('-o', '--outfile', default='snaphu.out', help='Output file')
    parser.add_argument('-t', '--topo', action='store_true', help='Use topography mode (default)')
    parser.add_argument('-d', '--defo', action='store_true', help='Use deformation mode')
    parser.add_argument('-s', '--smooth', action='store_true', help='Use smooth mode')
    parser.add_argument('-m', '--magnitude', help='Magnitude file')
    parser.add_argument('-c', '--correlation', help='Correlation file')
    parser.add_argument('-w', '--weights', help='Weight file')
    parser.add_argument('-e', '--estimate', help='Unwrapped phase estimate file')
    parser.add_argument('--costinfile', help='Precomputed costs (.npz with row_costs/col_costs)')
    parser.add_argument('--costoutfile', help='Write computed costs to .npz file')
    parser.add_argument('--tile', nargs=4, type=int, metavar=('NROW', 'NCOL', 'ROVRLP', 'COVRLP'),
                       help='Use tiling: NROW NCOL ROVRLP COVRLP')
    parser.add_argument('--nproc', type=int, default=1, help='Number of processors')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
    parser.add_argument('-l', '--logfile', help='Log file')
    
    args = parser.parse_args()
    
    # Create configuration
    config = SNAPHUConfig()
    config.verbose = args.verbose
    config.nthreads = args.nproc
    
    if args.logfile:
        config.logfile = args.logfile
    
    # Set cost mode
    if args.defo:
        config.costmode = DEFO
    elif args.smooth:
        config.costmode = SMOOTH
    else:
        config.costmode = TOPO
    
    # Set tiling
    if args.tile:
        config.ntilerow, config.ntilecol, config.rowovrlp, config.colovrlp = args.tile
    
    # Create SNAPHU instance
    snaphu = SNAPHU(config)
    
    # Perform unwrapping
    try:
        results = snaphu.unwrap(
            infile=args.infile,
            outfile=args.outfile,
            linelen=args.linelen,
            magnitude_file=args.magnitude,
            correlation_file=args.correlation,
            weight_file=args.weights,
            estimate_file=args.estimate,
            costinfile=args.costinfile,
            costoutfile=args.costoutfile
        )
        
        print(f"Unwrapping completed successfully in {results['elapsed_time']:.2f} seconds")
        
    except Exception as e:
        print(f"Error during unwrapping: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
