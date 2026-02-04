"""
SNAPHU I/O Module

This module handles all file input/output operations for SNAPHU,
translating the functions from the original snaphu_io.c
"""

import os
import sys
from typing import List, Optional, Tuple, Union

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from modules.snaphu.py.config import (ALT_LINE_DATA, ALT_SAMPLE_DATA, COMPLEX_DATA, DEF_AMPFILE,
                     DEF_BYTEMASKFILE, DEF_CORRFILE, DEF_ESTFILE, DEF_MAGFILE,
                     DEF_OUTFILE, DEF_WEIGHTFILE, FLOAT_DATA, MAXSTRLEN,
                     SNAPHUConfig)


class SNAPHUIO:
    """Handles all I/O operations for SNAPHU"""
    
    def __init__(self, config: SNAPHUConfig):
        self.config = config
        
    def read_interferogram(self, filename: str, linelen: int, nlines: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read interferogram data from file
        
        Args:
            filename: Input file path
            linelen: Number of samples per line
            nlines: Number of lines in file
            
        Returns:
            Tuple of (magnitude, wrapped_phase) arrays
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Input file not found: {filename}")
            
        file_format = self.config.infileformat
        
        if file_format == COMPLEX_DATA:
            return self._read_complex_file(filename, linelen, nlines)
        elif file_format == FLOAT_DATA:
            return self._read_float_file(filename, linelen, nlines)
        elif file_format == ALT_LINE_DATA:
            return self._read_alt_line_file(filename, linelen, nlines)
        elif file_format == ALT_SAMPLE_DATA:
            return self._read_alt_sample_file(filename, linelen, nlines)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
    
    def _read_complex_file(self, filename: str, linelen: int, nlines: int) -> Tuple[np.ndarray, np.ndarray]:
        """Read complex data file (real, imaginary pairs)"""
        # Read as complex numbers
        data = np.fromfile(filename, dtype=np.complex64)
        
        # Reshape to 2D array
        if data.size != linelen * nlines:
            raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
        
        data = data.reshape(nlines, linelen)
        
        # Extract magnitude and phase
        magnitude = np.abs(data)
        wrapped_phase = np.angle(data)
        
        return magnitude, wrapped_phase
    
    def _read_float_file(self, filename: str, linelen: int, nlines: int) -> Tuple[np.ndarray, np.ndarray]:
        """Read float data file"""
        data = np.fromfile(filename, dtype=np.float32)
        
        if data.size != linelen * nlines:
            raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
        
        data = data.reshape(nlines, linelen)
        
        # For float format, assume data is already phase
        magnitude = np.ones_like(data)  # Default magnitude
        wrapped_phase = data
        
        return magnitude, wrapped_phase
    
    def _read_alt_line_file(self, filename: str, linelen: int, nlines: int) -> Tuple[np.ndarray, np.ndarray]:
        """Read alternate line format (magnitude, phase alternating lines)"""
        data = np.fromfile(filename, dtype=np.float32)
        
        if data.size != linelen * nlines * 2:
            raise ValueError(f"File size mismatch: expected {linelen * nlines * 2}, got {data.size}")
        
        data = data.reshape(nlines * 2, linelen)
        
        # Extract magnitude and phase from alternating lines
        magnitude = data[::2, :]  # Even lines
        wrapped_phase = data[1::2, :]  # Odd lines
        
        return magnitude, wrapped_phase
    
    def _read_alt_sample_file(self, filename: str, linelen: int, nlines: int) -> Tuple[np.ndarray, np.ndarray]:
        """Read alternate sample format (magnitude, phase alternating samples)"""
        data = np.fromfile(filename, dtype=np.float32)
        
        if data.size != linelen * nlines * 2:
            raise ValueError(f"File size mismatch: expected {linelen * nlines * 2}, got {data.size}")
        
        data = data.reshape(nlines, linelen * 2)
        
        # Extract magnitude and phase from alternating samples
        magnitude = data[:, ::2]  # Even samples
        wrapped_phase = data[:, 1::2]  # Odd samples
        
        return magnitude, wrapped_phase
    
    def read_magnitude_file(self, filename: str, linelen: int, nlines: int) -> np.ndarray:
        """Read magnitude/intensity file"""
        if not filename or not os.path.exists(filename):
            return None
            
        data = np.fromfile(filename, dtype=np.float32)
        
        if data.size != linelen * nlines:
            raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
        
        return data.reshape(nlines, linelen)

    def read_costs(self, linelen: int, nlines: int):
        """Read precomputed cost arrays if configured.

        Supports multiple formats:
        - Single .npz file at `config.costinfile` with arrays 'row_costs' and 'col_costs'.
        - StaMPS-style binary file at `config.costinfile` (int16 with 4 components per arc).
        - Two raw float32 binaries at `config.rowcostfile` and `config.colcostfile`.

        Returns a dict with 'row_costs' and 'col_costs' or None if not configured.
        """
        costinfile = getattr(self.config, 'costinfile', '')
        rowcostfile = getattr(self.config, 'rowcostfile', '')
        colcostfile = getattr(self.config, 'colcostfile', '')

        nrow, ncol = nlines, linelen

        # Handle single costinfile 
        if costinfile:
            if not os.path.exists(costinfile):
                raise FileNotFoundError(f"Configured costinfile not found: {costinfile}")
            
            # NPZ format
            if costinfile.lower().endswith('.npz'):
                data = np.load(costinfile)
                if 'row_costs' not in data or 'col_costs' not in data:
                    raise ValueError("NPZ costinfile must contain 'row_costs' and 'col_costs'")
                row_costs = np.array(data['row_costs'], dtype=np.float32)
                col_costs = np.array(data['col_costs'], dtype=np.float32)
                # Validate shapes
                if row_costs.shape != (nrow - 1, ncol):
                    raise ValueError(f"row_costs shape {row_costs.shape} does not match expected {(nrow-1, ncol)}")
                if col_costs.shape != (nrow, ncol - 1):
                    raise ValueError(f"col_costs shape {col_costs.shape} does not match expected {(nrow, ncol-1)}")
                return {
                    'row_costs': row_costs,
                    'col_costs': col_costs
                }
            
            # StaMPS-style binary format (int16 with 4 components per arc)
            else:
                return self._read_stamps_cost_file(costinfile, nrow, ncol)

        # Separate row/col files (float32 format)
        if rowcostfile and colcostfile:
            if not os.path.exists(rowcostfile):
                raise FileNotFoundError(f"Row cost file not found: {rowcostfile}")
            if not os.path.exists(colcostfile):
                raise FileNotFoundError(f"Col cost file not found: {colcostfile}")
            row_costs = np.fromfile(rowcostfile, dtype=np.float32)
            col_costs = np.fromfile(colcostfile, dtype=np.float32)
            expected_row = (nrow - 1) * ncol
            expected_col = nrow * (ncol - 1)
            if row_costs.size != expected_row:
                raise ValueError(f"Row cost file size mismatch: expected {expected_row} floats, got {row_costs.size}")
            if col_costs.size != expected_col:
                raise ValueError(f"Col cost file size mismatch: expected {expected_col} floats, got {col_costs.size}")
            return {
                'row_costs': row_costs.reshape(nrow - 1, ncol),
                'col_costs': col_costs.reshape(nrow, ncol - 1)
            }

        return None
    
    def _read_stamps_cost_file(self, costinfile: str, nrow: int, ncol: int):
        """Read StaMPS-style cost file (int16 with 4 components per arc).
        
        StaMPS format:
        - rowcost: shape ((nrow-1), ncol * 4), int16
        - colcost: shape (nrow, (ncol-1) * 4), int16
        - Components: [offset, sigsq, maxshort, stats_flag]
        """
        # Calculate expected file size
        expected_row_elements = (nrow - 1) * ncol * 4
        expected_col_elements = nrow * (ncol - 1) * 4
        expected_total_elements = expected_row_elements + expected_col_elements
        expected_bytes = expected_total_elements * 2  # int16 = 2 bytes
        
        # Check file size
        file_size = os.path.getsize(costinfile)
        if file_size != expected_bytes:
            raise ValueError(f"StaMPS cost file size mismatch: expected {expected_bytes} bytes, got {file_size}")
        
        # Read raw data as int16
        raw_data = np.fromfile(costinfile, dtype=np.int16)
        
        # Split into row and column costs
        rowcost_raw = raw_data[:expected_row_elements]
        colcost_raw = raw_data[expected_row_elements:]
        
        # Reshape to StaMPS format
        rowcost_stamps = rowcost_raw.reshape((nrow - 1), ncol * 4)
        colcost_stamps = colcost_raw.reshape(nrow, (ncol - 1) * 4)
        
        # Extract components and convert to our format
        # StaMPS components: [offset, sigsq, maxshort, stats_flag]
        row_offset = rowcost_stamps[:, 0::4].astype(np.float32)  # offset
        row_sigsq = rowcost_stamps[:, 1::4].astype(np.float32)   # variance
        row_maxshort = rowcost_stamps[:, 2::4]                   # large cost flag
        row_stats = rowcost_stamps[:, 3::4]                      # validity flag
        
        col_offset = colcost_stamps[:, 0::4].astype(np.float32)  # offset  
        col_sigsq = colcost_stamps[:, 1::4].astype(np.float32)   # variance
        col_maxshort = colcost_stamps[:, 2::4]                   # large cost flag
        col_stats = colcost_stamps[:, 3::4]                      # validity flag
        
        # Convert to cost arrays using sigsq
        # StaMPS sigsq is variance (stable points have small sigsq)
        # In SNAPHU, cost should be high for stable points to prevent jumps.
        # Cost C proportional to 1/variance.
        
        maxshort_val = 32000
        
        row_raw = row_sigsq.astype(np.float32)
        col_raw = col_sigsq.astype(np.float32)
        
        # Avoid division by zero
        row_raw[row_raw < 0.001] = 0.001
        col_raw[col_raw < 0.001] = 0.001
        
        # Invert: Higher cost for lower variance
        # We scale so that a 'typical' low variance maps to a high cost
        row_costs = (1.0 / row_raw)
        col_costs = (1.0 / col_raw)
        
        # Scale to maxshort
        if np.max(row_costs) > 0:
            row_costs = (row_costs / np.max(row_costs) * (maxshort_val - 100))
        if np.max(col_costs) > 0:
            col_costs = (col_costs / np.max(col_costs) * (maxshort_val - 100))
            
        # Stats Flag Handling (StaMPS: 1 = Valid, else Invalid)
        # However, some files don't use this flag correctly. 
        # We'll treat an arc as invalid ONLY if it's explicitly marked bad.
        # Explicit bad: stats == 0 (if 1s are present elsewhere) or sigsq >= maxshort
        
        row_has_stats = np.any(row_stats == 1)
        col_has_stats = np.any(col_stats == 1)
        
        if row_has_stats:
            row_invalid = (row_stats != 1)
        else:
            # Fallback to sigsq or maxshort flag
            row_invalid = (row_sigsq >= maxshort_val - 1) | (row_maxshort == maxshort_val - 1)

        if col_has_stats:
            col_invalid = (col_stats != 1)
        else:
            col_invalid = (col_sigsq >= maxshort_val - 1) | (col_maxshort == maxshort_val - 1)
        
        row_costs[row_invalid] = maxshort_val
        col_costs[col_invalid] = maxshort_val
        
        # Ensure minimum cost for numerical stability
        row_costs[row_costs < 1] = 1
        col_costs[col_costs < 1] = 1
        
        if self.config.verbose:
            print(f"Read StaMPS costs: {np.sum(~row_invalid)} valid row arcs, {np.sum(~col_invalid)} valid col arcs")
            print(f"Row cost range: [{np.min(row_costs):.1f}, {np.max(row_costs):.1f}]")
            print(f"Col cost range: [{np.min(col_costs):.1f}, {np.max(col_costs):.1f}]")
        
        return {
            'row_costs': row_costs,
            'col_costs': col_costs,
            'row_offset': row_offset,
            'col_offset': col_offset,
            'row_stats': row_stats,
            'col_stats': col_stats
        }

    def write_costs(self, costs, filename: str):
        """Write cost arrays to disk.

        If filename ends with .npz, writes both arrays into a single NPZ file.
        Otherwise, if `config.rowcostfile` and `config.colcostfile` are set,
        writes two raw float32 binaries to those paths.
        """
        if costs is None:
            return
        row_costs = costs.get('row_costs')
        col_costs = costs.get('col_costs')
        if row_costs is None or col_costs is None:
            return

        if filename:
            # Create output directory if needed
            outdir = os.path.dirname(filename)
            if outdir:
                os.makedirs(outdir, exist_ok=True)
            np.savez_compressed(filename, row_costs=row_costs.astype(np.float32), col_costs=col_costs.astype(np.float32))
            return

        # Fallback to separate files if provided
        rowcostfile = getattr(self.config, 'rowcostfile', '')
        colcostfile = getattr(self.config, 'colcostfile', '')
        if rowcostfile and colcostfile:
            if os.path.dirname(rowcostfile):
                os.makedirs(os.path.dirname(rowcostfile), exist_ok=True)
            if os.path.dirname(colcostfile):
                os.makedirs(os.path.dirname(colcostfile), exist_ok=True)
            row_costs.astype(np.float32).tofile(rowcostfile)
            col_costs.astype(np.float32).tofile(colcostfile)
    
    def read_correlation_file(self, filename: str, linelen: int, nlines: int) -> np.ndarray:
        """Read correlation file"""
        if not filename or not os.path.exists(filename):
            return None
            
        data = np.fromfile(filename, dtype=np.float32)
        
        if data.size != linelen * nlines:
            raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
        
        return data.reshape(nlines, linelen)
    
    def read_amplitude_file(self, filename: str, linelen: int, nlines: int) -> np.ndarray:
        """Read amplitude/power file"""
        if not filename or not os.path.exists(filename):
            return None
            
        data = np.fromfile(filename, dtype=np.float32)
        
        if data.size != linelen * nlines:
            raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
        
        return data.reshape(nlines, linelen)
    
    def read_weight_file(self, filename: str, linelen: int, nlines: int) -> np.ndarray:
        """Read weight file"""
        if not filename or not os.path.exists(filename):
            return None
            
        data = np.fromfile(filename, dtype=np.int16)
        
        if data.size != linelen * nlines:
            raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
        
        return data.reshape(nlines, linelen)
    
    def read_byte_mask_file(self, filename: str, linelen: int, nlines: int) -> np.ndarray:
        """Read byte mask file"""
        if not filename or not os.path.exists(filename):
            return None
            
        data = np.fromfile(filename, dtype=np.int8)
        
        if data.size != linelen * nlines:
            raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
        
        return data.reshape(nlines, linelen)
    
    def read_unwrapped_estimate(self, filename: str, linelen: int, nlines: int) -> np.ndarray:
        """Read unwrapped phase estimate file"""
        if not filename or not os.path.exists(filename):
            return None
            
        file_format = self.config.estfileformat
        
        if file_format == ALT_LINE_DATA:
            data = np.fromfile(filename, dtype=np.float32)
            if data.size != linelen * nlines * 2:
                raise ValueError(f"File size mismatch: expected {linelen * nlines * 2}, got {data.size}")
            data = data.reshape(nlines * 2, linelen)
            return data[1::2, :]  # Phase lines
        else:
            data = np.fromfile(filename, dtype=np.float32)
            if data.size != linelen * nlines:
                raise ValueError(f"File size mismatch: expected {linelen * nlines}, got {data.size}")
            return data.reshape(nlines, linelen)
    
    def write_output_file(self, magnitude: np.ndarray, unwrapped_phase: np.ndarray, 
                         filename: str) -> None:
        """
        Write unwrapped output to file
        
        Args:
            magnitude: Magnitude array
            unwrapped_phase: Unwrapped phase array
            filename: Output file path
        """
        file_format = self.config.outfileformat
        
        if file_format == ALT_LINE_DATA:
            # Write magnitude and phase as alternating lines
            output_data = np.zeros((magnitude.shape[0] * 2, magnitude.shape[1]), dtype=np.float32)
            output_data[::2, :] = magnitude
            output_data[1::2, :] = unwrapped_phase
        elif file_format == ALT_SAMPLE_DATA:
            # Write magnitude and phase as alternating samples
            output_data = np.zeros((magnitude.shape[0], magnitude.shape[1] * 2), dtype=np.float32)
            output_data[:, ::2] = magnitude
            output_data[:, 1::2] = unwrapped_phase
        else:
            # Write only phase data
            output_data = unwrapped_phase.astype(np.float32)
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
        
        # Write to file
        output_data.tofile(filename)
    
    def write_2d_array(self, array: np.ndarray, filename: str) -> None:
        """Write 2D array to file"""
        if array is None:
            return
            
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
        
        # Write to file
        array.astype(np.float32).tofile(filename)
    
    def get_file_size(self, filename: str) -> Tuple[int, int]:
        """
        Get file dimensions (nlines, linelen) based on file size and format
        
        Args:
            filename: Input file path
            
        Returns:
            Tuple of (nlines, linelen)
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"File not found: {filename}")
        
        file_size = os.path.getsize(filename)
        file_format = self.config.infileformat
        
        # Calculate bytes per element
        if file_format == COMPLEX_DATA:
            bytes_per_element = 8  # complex64
        else:
            bytes_per_element = 4  # float32
        
        total_elements = file_size // bytes_per_element
        
        # For alternate formats, account for magnitude and phase
        if file_format == ALT_LINE_DATA:
            # Assuming square-ish dimensions
            linelen = int(np.sqrt(total_elements // 2))
            nlines = total_elements // (2 * linelen)
        elif file_format == ALT_SAMPLE_DATA:
            # Assuming square-ish dimensions
            linelen = int(np.sqrt(total_elements // 2))
            nlines = total_elements // (2 * linelen)
        else:
            # Assuming square-ish dimensions
            linelen = int(np.sqrt(total_elements))
            nlines = total_elements // linelen
        
        return nlines, linelen
    
    def write_log_file(self, config: SNAPHUConfig, log_filename: str) -> None:
        """Write configuration parameters to log file"""
        if not log_filename:
            return
            
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(log_filename) if os.path.dirname(log_filename) else '.', exist_ok=True)
        
        with open(log_filename, 'w') as f:
            f.write(f"SNAPHU Configuration Log\n")
            f.write(f"========================\n\n")
            
            # Write all configuration parameters
            for field in config.__dataclass_fields__:
                value = getattr(config, field)
                f.write(f"{field}: {value}\n")
    
    def validate_input_files(self) -> bool:
        """Validate that all required input files exist"""
        required_files = []
        
        if self.config.infile:
            required_files.append(self.config.infile)
        
        if self.config.magfile:
            required_files.append(self.config.magfile)
            
        if self.config.ampfile:
            required_files.append(self.config.ampfile)
            
        if self.config.corrfile:
            required_files.append(self.config.corrfile)
            
        if self.config.estfile:
            required_files.append(self.config.estfile)
            
        if self.config.weightfile:
            required_files.append(self.config.weightfile)
            
        if self.config.bytemaskfile:
            required_files.append(self.config.bytemaskfile)
        
        for filename in required_files:
            if not os.path.exists(filename):
                raise FileNotFoundError(f"Required input file not found: {filename}")
        
        return True
