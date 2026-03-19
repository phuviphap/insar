# type: ignore
import os
import sys
import time
import gc
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import psutil
from scipy.ndimage import label
from tqdm import tqdm

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
sys.path.append(project_path)

from config.parser import ConfigParser
from modules.python.s1.tomo.bwstest import BWS
from modules.python.s1.tomo.adtest import AD


def _run_shp_test(x, y, alpha, method='bws'):
    """Dispatch statistical homogeneity test. method: 'bws' | 'ad'"""
    if method == 'ad':
        return AD(x, y, alpha).run()
    return BWS(x, y, alpha).run()


class SHP:
    def __init__(self, slcstack, calwin=[15, 15], alpha=0.05, project_name="default",
                 result_folder=None, shp_test='bws'):
        """
        Identify statistically homogeneous pixels (SHPs) in a stack.

        Args:
            mlistack (np.ndarray): 3D input matrix (nlines, nwidths, npages)
            CalWin (tuple): Window size (rows, cols), default (15, 15)
            Alpha (float): Significance level for the statistical test, default 0.05

        Returns:
            dict: Contains PixelInd (bool array), BroNum (SHP count), CalWin (tuple)
        """

        self.slcstack = np.array(np.abs(slcstack), dtype=np.float32)
        self.CalWin = calwin
        self.Alpha = alpha
        self.shp_test = shp_test  # 'bws' or 'ad'

        if self.slcstack.ndim != 3:
            raise ValueError("Input must be a 3D matrix.")

        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"), readonly=True)
        self.config = self.config_parser.get_project_config(self.project_name)

        # Use provided result_folder for tiling, otherwise use config
        result_path = result_folder if result_folder else self.config["processing_parameters"]["current_result"]

        # For PART folders, create logs in the tomo directory (same level as raw)
        if result_path and "PART" in result_path:
            self.log_dir = os.path.join(os.path.dirname(result_path), 'tomo', 'logs')
        else:
            self.log_dir = os.path.join(result_path, 'logs')
        
    def _write_to_log(self, message):
        """Write message to log file with timestamp."""
        os.makedirs(self.log_dir, exist_ok=True)
        log_file = os.path.join(self.log_dir, 'shp.log')
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Check if this is the first log entry for this run
        if not hasattr(self, '_log_started'):
            self._log_started = True
            # Create new log file with header
            with open(log_file, 'w') as f:
                f.write("="*50 + "\n")
                f.write(f"New SHP Processing Run Started at {timestamp}\n")
                f.write("="*50 + "\n")
        
        with open(log_file, 'a') as f:
            f.write(f"{timestamp} - {message}\n")

    @staticmethod
    def process_batch_optimized(task_batch):
        """Optimized batch processing for SHP analysis."""
        results = []
        for block, ref, calwin, alpha, init_row, init_col in task_batch:
            npages = block.shape[2]
            matrix_reshaped = block.reshape(-1, npages).T  # (npages, win_pixels)
            ref_reshaped = ref.reshape(-1, 1)  # (npages, 1)
            T = _run_shp_test(ref_reshaped, matrix_reshaped, alpha)
            seed_mask = np.reshape(~T, calwin)
            labeled, _ = label(seed_mask)
            mask = (labeled == labeled[init_row, init_col])
            results.append(mask.flatten())
        return results

    @staticmethod
    def process_window_vectorized(window_data, alpha):
        """Vectorized processing of multiple windows."""
        blocks, refs, calwin = window_data
        n_windows = blocks.shape[0]
        win_size = calwin[0] * calwin[1]
        npages = blocks.shape[3]

        # Reshape for vectorized processing
        blocks_reshaped = blocks.reshape(n_windows, -1, npages)  # (n_windows, win_pixels, npages)
        blocks_transposed = blocks_reshaped.transpose(0, 2, 1)   # (n_windows, npages, win_pixels)

        # Process all windows in parallel
        results = []
        for i in range(n_windows):
            block_data = blocks_transposed[i]  # (npages, win_pixels)
            ref_data = refs[i]  # (npages,)

            # Statistical test
            T = _run_shp_test(ref_data.reshape(-1, 1), block_data, alpha)
            seed_mask = np.reshape(~T, calwin)
            labeled, _ = label(seed_mask)

            # Extract connected component for center pixel
            center_row, center_col = (calwin[0] - 1) // 2, (calwin[1] - 1) // 2
            mask = (labeled == labeled[center_row, center_col])
            results.append(mask.flatten())

        return results

    def run_optimized(self):
        """Optimized SHP computation using vectorized processing."""
        start_time = time.time()
        nlines, nwidths, npages = self.slcstack.shape

        self._write_to_log(f"Starting optimized SHP computation for {nlines}x{nwidths} image")

        # Use vectorized sliding window extraction
        _PixelInd, _BroNum = self._compute_shp_vectorized()

        end_time = time.time()
        processing_time = (end_time - start_time) / 60.0
        self._write_to_log(f"SHP computation completed in {processing_time:.2f} minutes")

        return {
            'PixelInd': _PixelInd,
            'BroNum': _BroNum,
            'CalWin': self.CalWin
        }

    def _compute_shp_vectorized(self):
        """Vectorized SHP computation using efficient window processing."""
        nlines, nwidths, npages = self.slcstack.shape
        calwin = self.CalWin

        # Memory-aware chunk sizing
        available_memory = psutil.virtual_memory().available / (1024**3)  # GB
        chunk_size = self._calculate_optimal_chunk_size(nlines, nwidths, npages, calwin, available_memory)

        self._write_to_log(f"Available memory: {available_memory:.1f}GB, using chunk size: {chunk_size}x{chunk_size}")

        # Calculate window parameters
        radius_row = (calwin[0] - 1) // 2
        radius_col = (calwin[1] - 1) // 2

        # Create windows array with proper shapes
        windows = self._create_windows_array(calwin, radius_row, radius_col, nlines, nwidths)

        # Vectorized processing in chunks to manage memory
        pixel_ind_list = []
        bronum_list = []

        total_chunks = ((nlines + chunk_size - 1) // chunk_size) * ((nwidths + chunk_size - 1) // chunk_size)

        self._write_to_log(f"Processing in {total_chunks} chunks of {chunk_size}x{chunk_size} pixels")

        chunk_idx = 0
        for row_start in range(0, nlines, chunk_size):
            row_end = min(row_start + chunk_size, nlines)
            for col_start in range(0, nwidths, chunk_size):
                col_end = min(col_start + chunk_size, nwidths)

                chunk_idx += 1
                if chunk_idx % 10 == 0 or chunk_idx == total_chunks:
                    memory_usage = psutil.virtual_memory()
                    self._write_to_log(f"Processing chunk {chunk_idx}/{total_chunks} "
                                     f"(Memory: {memory_usage.percent:.1f}%)")

                # Extract chunk windows - windows has shape (nlines, nwidths, calwin[0], calwin[1], npages)
                chunk_windows = windows[row_start:row_end, col_start:col_end]

                self._write_to_log(f"Processing chunk at ({row_start}:{row_end}, {col_start}:{col_end}), "
                                 f"chunk_windows shape: {chunk_windows.shape}, "
                                 f"expected individual window shape: {(calwin[0], calwin[1], chunk_windows.shape[-1])}")

                # Process this chunk
                chunk_pixel_ind, chunk_bronum = self._process_chunk_vectorized(
                    chunk_windows, calwin, self.Alpha, row_start, col_start, self.shp_test)

                pixel_ind_list.append(chunk_pixel_ind)
                bronum_list.append(chunk_bronum)

                # Force garbage collection after processing each chunk
                gc.collect()

        # Combine all chunks
        if pixel_ind_list and bronum_list:
            # Initialize final arrays
            win_pixels = calwin[0] * calwin[1]
            _PixelInd = np.zeros((win_pixels, nlines * nwidths), dtype=bool)
            _BroNum = np.zeros((nlines, nwidths), dtype=np.float32)

            # Build the arrays by placing chunks in correct spatial positions
            rows_per_chunk = chunk_size
            cols_per_chunk = chunk_size

            # Calculate number of chunk rows and columns
            n_chunk_rows = (nlines + rows_per_chunk - 1) // rows_per_chunk
            n_chunk_cols = (nwidths + cols_per_chunk - 1) // cols_per_chunk

            idx = 0
            for row_chunk in range(n_chunk_rows):
                for col_chunk in range(n_chunk_cols):
                    if idx < len(bronum_list):
                        pixel_ind_chunk = pixel_ind_list[idx]
                        bronum_chunk = bronum_list[idx]

                        chunk_rows, chunk_cols = bronum_chunk.shape

                        row_start = row_chunk * rows_per_chunk
                        col_start = col_chunk * cols_per_chunk
                        row_end = min(row_start + chunk_rows, nlines)
                        col_end = min(col_start + chunk_cols, nwidths)

                        # Place chunk data in correct spatial position
                        actual_chunk_rows = row_end - row_start
                        actual_chunk_cols = col_end - col_start

                        # For _BroNum (spatial grid)
                        _BroNum[row_start:row_end, col_start:col_end] = bronum_chunk[:actual_chunk_rows, :actual_chunk_cols]

                        # For _PixelInd (flattened pixel indices) — vectorised
                        local_rows = np.arange(actual_chunk_rows)
                        local_cols = np.arange(actual_chunk_cols)
                        global_pixel_pos = (
                            (local_rows[:, None] + row_start) * nwidths
                            + (local_cols[None, :] + col_start)
                        ).ravel()                                        # (actual_chunk_rows * actual_chunk_cols,)
                        chunk_pixel_pos = (
                            local_rows[:, None] * chunk_cols + local_cols[None, :]
                        ).ravel()
                        _PixelInd[:, global_pixel_pos] = pixel_ind_chunk[:, chunk_pixel_pos]

                        idx += 1
        else:
            # Fallback for empty results
            win_pixels = calwin[0] * calwin[1]
            _PixelInd = np.zeros((win_pixels, nlines * nwidths), dtype=bool)
            _BroNum = np.zeros((nlines, nwidths), dtype=np.float32)

        return _PixelInd, _BroNum

    def _process_chunk_vectorized(self, chunk_windows, calwin, alpha, row_offset, col_offset, shp_test='bws'):
        """Process a chunk of windows vectorized."""
        chunk_rows, chunk_cols = chunk_windows.shape[:2]
        win_pixels = calwin[0] * calwin[1]
        npages = chunk_windows.shape[4]

        # Initialize result arrays for this chunk
        _PixelInd_chunk = np.zeros((win_pixels, chunk_rows * chunk_cols), dtype=bool)
        _BroNum_chunk = np.zeros((chunk_rows, chunk_cols), dtype=np.float32)

        # Process each window in the chunk
        pixel_idx = 0
        for i in range(chunk_rows):
            for j in range(chunk_cols):
                # Extract single window: shape should be (calwin[0], calwin[1], npages)
                window = chunk_windows[i, j]  # This is the actual window data

                # Debug: check window shape
                if i == 0 and j == 0:  # Only log for first window to avoid spam
                    self._write_to_log(f"Window shape: {window.shape}, expected: {(calwin[0], calwin[1], chunk_windows.shape[-1])}")

                # Extract center pixel as reference
                center_row, center_col = (calwin[0] - 1) // 2, (calwin[1] - 1) // 2

                # Ensure window has the right shape
                if window.shape[0] < center_row + 1 or window.shape[1] < center_col + 1:
                    # Window is too small, skip or handle differently
                    pixel_ind = np.ones(calwin[0] * calwin[1], dtype=bool)
                    self._write_to_log(f"Window too small at ({row_offset+i}, {col_offset+j}), using fallback")
                else:
                    ref = window[center_row, center_col, :]  # (npages,)

                    # Perform statistical test
                    try:
                        # ref: (npages,) - center pixel values
                        # window: (calwin[0], calwin[1], npages) -> flatten to (win_pixels, npages)
                        window_flat = window.reshape(-1, window.shape[-1])  # (win_pixels, npages)

                        # For BWS test, we compare center pixel vs each window pixel
                        # BWS expects (n_samples, n_variables) where n_samples is time dimension
                        # Xarray: center pixel (npages, 1) - reference time series
                        # Yarray: all window pixels (npages, win_pixels) - all time series
                        ref_reshaped = ref.reshape(-1, 1)  # (npages, 1)
                        window_transposed = window_flat.T  # (npages, win_pixels)

                        T = _run_shp_test(ref_reshaped, window_transposed, alpha, shp_test)
                        seed_mask = np.reshape(~T, calwin)
                        labeled, _ = label(seed_mask)

                        # Extract connected component for center pixel
                        mask = (labeled == labeled[center_row, center_col])
                        pixel_ind = mask.flatten()
                    except Exception as e:
                        # Fallback: mark all pixels as valid if statistical test fails
                        pixel_ind = np.ones(win_pixels, dtype=bool)
                        self._write_to_log(f"Statistical test failed at ({row_offset+i}, {col_offset+j}): {str(e)}, using fallback")

                # Store results
                _PixelInd_chunk[:, pixel_idx] = pixel_ind
                _BroNum_chunk[i, j] = np.sum(pixel_ind) - 1.0
                pixel_idx += 1

        return _PixelInd_chunk, _BroNum_chunk


    def _calculate_optimal_chunk_size(self, nlines, nwidths, npages, calwin, available_memory_gb):
        """Calculate optimal chunk size based on available memory."""
        # Estimate memory per pixel in processing
        win_pixels = calwin[0] * calwin[1]
        bytes_per_pixel = 4 * (win_pixels + 1) * npages  # float32 * windows + refs
        memory_per_chunk_pixel = bytes_per_pixel / (1024**2)  # MB per chunk pixel

        # Target using 70% of available memory for processing
        target_memory_mb = available_memory_gb * 1024 * 0.7
        max_pixels = target_memory_mb / memory_per_chunk_pixel

        # Calculate chunk size that fits in memory
        chunk_size = int(np.sqrt(max_pixels))

        # Constrain to reasonable bounds
        chunk_size = max(256, min(chunk_size, 2048))  # Between 256x256 and 2048x2048

        # Also constrain by image size
        chunk_size = min(chunk_size, nlines, nwidths)

        return chunk_size

    def _create_windows_array(self, calwin, radius_row, radius_col, nlines, nwidths):
        """
        Create windows array using stride_tricks — O(1) memory views, no Python loops.
        Shape: (nlines, nwidths, calwin[0], calwin[1], npages)
        """
        npages = self.slcstack.shape[2]

        # Symmetric padding so every pixel has a full calwin neighbourhood
        padded = np.pad(self.slcstack,
                        ((radius_row, radius_row), (radius_col, radius_col), (0, 0)),
                        mode='symmetric')

        # stride_tricks sliding-window view:
        #   windows[i, j, di, dj, k] = padded[i+di, j+dj, k]
        #   strides: (row_stride, col_stride, row_stride, col_stride, page_stride)
        s = padded.strides                               # (sr, sc, sp)
        windows = np.lib.stride_tricks.as_strided(
            padded,
            shape=(nlines, nwidths, calwin[0], calwin[1], npages),
            strides=(s[0], s[1], s[0], s[1], s[2])
        )

        # .copy() → contiguous, writable array (safe to use after padded goes out of scope)
        windows = windows.copy()

        self._write_to_log(f"Created windows array: shape {windows.shape}")
        self._write_to_log(f"Individual window shape: {windows[0, 0].shape}")
        return windows

    def run(self):
        """Legacy run method - redirects to optimized version."""
        return self.run_optimized()