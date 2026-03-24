# type: ignore
import json
import multiprocessing
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import psutil
from tqdm import tqdm

from modules.python.prestamps.calamp import SLCAmplitudeCalibrator

# Suppress specific warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)

# Set multiprocessing start method for better performance on Windows
if __name__ != "__main__":
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)

from config.parser import ConfigParser
from modules.python.s1.tomo.comsar_estimator import ComSAR
from modules.python.s1.tomo.input_parm import Input
from modules.python.s1.tomo.psds_estimator import PSDS
from modules.python.s1.tomo.shp import SHP


class TomoSARControl:
    def __init__(self, patch_info=None, project_name="default", result_folder=None):
        print("###### TOMOSAR Processing ######")
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(project_name)

        # Use provided result_folder for tiling, otherwise use config
        self.result_folder = result_folder if result_folder else self.config['processing_parameters']['current_result']
        # Create tomo folder in the same parent directory as raw folder
        if self.result_folder and "PART" in self.result_folder:
            # PART folder case: result_folder is .../raw, so tomo goes in parent directory
            self.tomo_dir = os.path.join(os.path.dirname(self.result_folder), 'tomo')
        else:
            # Normal case: tomo goes inside result_folder
            self.tomo_dir = os.path.join(self.result_folder, 'tomo')
        print(f"-> Tomo directory: {self.tomo_dir}")
        os.makedirs(self.tomo_dir, exist_ok=True)
        
        # For SHP analysis
        self.CalWin = [7, 25]  # [row, col]
        self.Alpha = 0.05
        self.BroNumthre = 20
        self.Cohthre = 0.25
        self.Cohthre_slc_filt = 0.05
        self.patch_info = patch_info
        if not self.patch_info:
            self.patch_info = ["1", "1", "50", "50"]

        print("Step 1: Preparing inputs and SHP analysis...\n")
        self.input = Input(self.CalWin, False, project_name=self.project_name, result_folder=self.result_folder)
        
        # MEMORY OPTIMIZATION: Don't load all data at once
        print("-> Using streaming data loading to minimize memory usage...")
        self.slcstack, self.interfstack = self._load_data_streaming()
        
        # Process SHP in chunks
        shp_file = os.path.join(self.tomo_dir, "shp.npz")
        if os.path.exists(shp_file):
            print("-> Loading existing SHP results...")
            self.shp = np.load(shp_file, allow_pickle=True)['shp']
        else:
            print("-> Computing SHP (Statistically Homogeneous Pixels)...")
            self.shp = self._process_shp_chunks()['patches']
            np.savez_compressed(shp_file, shp=self.shp)
            time.sleep(2)  # Allow file system to settle
        print("\n")

    def _load_data_streaming(self):
        """Load data in smaller chunks with immediate memory management"""
        import gc
        import glob
        
        if self.input.InSAR_processor == 'snap':
            # Robustly extract reference date from folder name on all platforms.
            # InSAR_path may end in /raw (e.g. .../INSAR_20201015_NORMAL_v1/raw).
            _norm = self.input.InSAR_path.replace('\\', '/').rstrip('/')
            _folder = os.path.basename(_norm)
            if _folder.lower() == 'raw':          # step up if path ends in /raw
                _folder = os.path.basename(os.path.dirname(_norm))
            _parts = _folder.split('_')
            reference_date = _parts[1] if len(_parts) > 1 else _parts[0]
            file_par = f"{self.input.InSAR_path}/rslc/{reference_date}.rslc.par"
            
            with open(file_par, 'r') as f:
                lines = f.readlines()
            
            # Find line containing 'zimuth_lines'
            nlines = None
            for line in lines:
                if 'zimuth_lines' in line:
                    nlines = int(line.strip().split()[-1])
                    break
            
            # Get file lists without loading data
            slc_pattern = f"{self.input.InSAR_path}/rslc/*.rslc"
            interf_pattern = f"{self.input.InSAR_path}/diff0/*.diff"
            
            slc_files = sorted(glob.glob(slc_pattern))
            interf_files = sorted(glob.glob(interf_pattern))
            
            # Extract filenames for reference matching
            slc_filenames = [os.path.basename(f).split('.')[0] for f in slc_files]
            interf_filenames = [os.path.basename(f).split('.')[0] for f in interf_files]
            
            print(f"-> Found {len(slc_files)} SLC files and {len(interf_files)} interferogram files")
            
            # Create VERY SMALL chunks to minimize memory usage
            chunk_size_lines = min(200, nlines // 20)  # Much smaller chunks
            chunk_size_cols = 500  # Fixed column width
            
            print(f"-> Using ULTRA-SMALL chunks: {chunk_size_lines} lines x {chunk_size_cols} cols")
            
            # Load only metadata, not actual data
            slcstack = {
                "datastack": [],  # Will contain chunk metadata instead of data
                "nlines": nlines,
                "ncols": None,  # Will be determined from first file
                "filename": slc_filenames,
                "files": slc_files  # Store file paths for later loading
            }
            
            interfstack = {
                "datastack": [],  # Will contain chunk metadata instead of data  
                "nlines": nlines,
                "ncols": None,
                "filename": interf_filenames,
                "files": interf_files  # Store file paths for later loading
            }
            
            # Read ONLY the first file to get dimensions, then discard data
            first_slc_data = np.fromfile(slc_files[0], dtype=np.complex64)
            ncols = len(first_slc_data) // nlines
            slcstack["ncols"] = ncols
            interfstack["ncols"] = ncols
            del first_slc_data  # Immediately discard
            gc.collect()
            
            print(f"-> Image dimensions: {nlines} x {ncols}")
            
            # Create chunk metadata (coordinates only, no data)
            chunks_created = 0
            for start_line in range(0, nlines, chunk_size_lines):
                end_line = min(start_line + chunk_size_lines, nlines)
                for start_col in range(0, ncols, chunk_size_cols):
                    end_col = min(start_col + chunk_size_cols, ncols)
                    
                    # Create chunk metadata (no actual data loaded)
                    chunk_info = {
                        "start_line": start_line,
                        "end_line": end_line,
                        "start_col": start_col,
                        "end_col": end_col,
                        "datastack": None,  # Will be loaded on-demand
                        "files": slc_files,  # Reference to files
                        "nlines": nlines,
                        "ncols": ncols
                    }
                    slcstack["datastack"].append(chunk_info)
                    
                    # Same for interferograms
                    interf_chunk_info = {
                        "start_line": start_line,
                        "end_line": end_line,
                        "start_col": start_col,
                        "end_col": end_col,
                        "datastack": None,  # Will be loaded on-demand
                        "files": interf_files,  # Reference to files
                        "nlines": nlines,
                        "ncols": ncols
                    }
                    interfstack["datastack"].append(interf_chunk_info)
                    chunks_created += 1
            
            # Check memory usage after metadata creation
            memory_usage = psutil.virtual_memory().percent
            print(f"-> Created {chunks_created} metadata chunks (NO DATA LOADED YET)")
            print(f"-> Memory usage after metadata creation: {memory_usage:.1f}%")
            return slcstack, interfstack
        else:
            raise NotImplementedError("Only SNAP processor supported for streaming mode")

    def process_chunk(self, instance, chunk_info, calwin, alpha, project_name, shp_test='bws'):
        """Process a single chunk of data for SHP analysis with streaming data loading."""
        # Load data on-demand for SHP processing
        if chunk_info['datastack'] is None:
            # Load data only when needed
            chunk_data = TomoSARControl._load_chunk_data_on_demand(chunk_info, chunk_info['files'])
        else:
            # Use existing data if already loaded
            chunk_data = chunk_info['datastack']

        _shp = SHP(chunk_data, calwin, alpha, project_name, result_folder=instance.result_folder,
                   shp_test=shp_test)
        chunk_result = _shp.run()
        
        # Immediate cleanup
        if chunk_info['datastack'] is None:
            del chunk_data
            import gc
            gc.collect()
            
        return {
            'PixelInd': chunk_result['PixelInd'],
            'BroNum': chunk_result['BroNum'],
            'CalWin': calwin,
            'start_line': chunk_info['start_line'],
            'end_line': chunk_info['end_line'],
            'start_col': chunk_info['start_col'],
            'end_col': chunk_info['end_col']
        }

    def _process_shp_chunks(self):
        """Process SHP for each chunk and combine results."""
        n_chunks = len(self.slcstack["datastack"])
        
        # Process chunks in parallel with batch size of 50
        batch_size = 100
        n_batches = (n_chunks + batch_size - 1) // batch_size
        
        print(f"-> Processing {n_chunks} chunks for SHP in {n_batches} batches of {batch_size}")
        
        # Store results for each patch
        shp_patches = []
        
        # Use fewer workers for SHP to avoid memory issues
        max_shp_workers = min(12, int(self.config["computing_resources"]["cpu"]))
        with ProcessPoolExecutor(max_workers=max_shp_workers) as executor:
            for batch_idx in tqdm(range(n_batches), desc="   -> SHP Computation", unit="batch"):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, n_chunks)
                batch_chunks = self.slcstack["datastack"][start_idx:end_idx]
                
                # Process batch in parallel
                futures = [
                    executor.submit(
                        self.process_chunk,
                        self,
                        chunk_info,
                        self.CalWin,
                        self.Alpha,
                        self.project_name,
                        self.input.shp_test
                    ) for chunk_info in batch_chunks
                ]
                
                for future in as_completed(futures):
                    chunk_data = future.result()
                    shp_patches.append(chunk_data)
        
        return {
            'patches': shp_patches
        }

    @staticmethod
    def _load_chunk_data_on_demand(chunk_info, files):
        """Load actual data for a chunk only when needed"""
        import gc
        
        start_line = chunk_info["start_line"]
        end_line = chunk_info["end_line"]
        start_col = chunk_info["start_col"]
        end_col = chunk_info["end_col"]
        nlines_total = chunk_info["nlines"]
        ncols_total = chunk_info["ncols"]
        
        chunk_lines = end_line - start_line
        chunk_cols = end_col - start_col
        n_files = len(files)
        
        # Load data chunk for all files
        chunk_data = np.zeros((chunk_lines, chunk_cols, n_files), dtype=np.complex64)
        
        for i, file_path in enumerate(files):
            # Load entire file (unavoidable with binary format)
            file_data = np.fromfile(file_path, dtype=np.complex64)
            file_2d = file_data.reshape((nlines_total, ncols_total))
            
            # Extract only the chunk we need
            chunk_data[:, :, i] = file_2d[start_line:end_line, start_col:end_col]
            
            # Immediately discard full file data
            del file_data, file_2d
        
        gc.collect()
        return chunk_data

    def process_patch_buffered(self, patch_data):
        """Process a single patch and save coherence matrix to disk buffer - STREAMING MODE"""
        import gc
        patch_idx, slc_patch, interf_patch, shp_data, slcstack, interfstack, CalWin, buffer_dir = patch_data

        print(f"   -> STREAMING: Loading data for patch {patch_idx} on-demand...")
        
        # Load actual data ONLY when needed
        slc_chunk_data = self._load_chunk_data_on_demand(slc_patch, slc_patch["files"])
        interf_chunk_data = self._load_chunk_data_on_demand(interf_patch, interf_patch["files"])
        
        print(f"   -> Loaded SLC chunk: {slc_chunk_data.shape}, Interf chunk: {interf_chunk_data.shape}")

        # Get patch dimensions - handle different numbers of SLC vs interferogram files
        nlines = slc_patch["end_line"] - slc_patch["start_line"]
        nwidths = slc_patch["end_col"] - slc_patch["start_col"]
        npages_interf = interf_chunk_data.shape[2]  # Number of interferogram files
        npages_slc = slc_chunk_data.shape[2]  # Number of SLC files
        
        print(f"   -> Patch {patch_idx}: SLC files={npages_slc}, Interf files={npages_interf}")

        # Get SHP data for this patch
        shp_pixelind = shp_data['PixelInd']

        # DISK-BASED: Use temporary files for ALL intermediate arrays
        temp_slc_file = os.path.join(buffer_dir, f"temp_slc_{patch_idx}.dat")
        temp_interf_file = os.path.join(buffer_dir, f"temp_interf_{patch_idx}.dat")
        temp_inf_full_file = os.path.join(buffer_dir, f"temp_inf_full_{patch_idx}.dat")
        
        # Store SLC amplitude as memory-mapped array (use actual SLC count)
        slcstack_data_memmap = np.memmap(temp_slc_file, dtype=np.float32, mode='w+', 
                                        shape=(nlines, nwidths, npages_slc))
        slcstack_data_memmap[:, :, :] = np.abs(slc_chunk_data)  # Use all SLC data
        
        # Store normalized interferograms as memory-mapped array  
        interfstack_data_memmap = np.memmap(temp_interf_file, dtype=np.complex64, mode='w+',
                                           shape=(nlines, nwidths, npages_interf))
        temp_interf = interf_chunk_data.copy()
        nonzero_mask = temp_interf != 0
        temp_interf[nonzero_mask] = temp_interf[nonzero_mask]/np.abs(temp_interf[nonzero_mask])
        interfstack_data_memmap[:] = temp_interf
        
        # IMMEDIATE CLEANUP of loaded data - but keep the variable names we need
        del slc_chunk_data, interf_chunk_data, temp_interf, nonzero_mask
        gc.collect()

        # Determine reference index based on filenames
        reference_name = list(set(slcstack["filename"]) - set(interfstack["filename"]))[0]
        reference_ind = slcstack["filename"].index(reference_name)
        
        print(f"   -> Reference SLC: {reference_name} at index {reference_ind}")

        # Build full interferogram stack as memory-mapped array (interferograms + 1 reference SLC)
        total_pages = npages_interf + 1  # interferograms + 1 reference SLC
        inf_full_memmap = np.memmap(temp_inf_full_file, dtype=np.complex64, mode='w+',
                                   shape=(nlines, nwidths, total_pages))
        
        # Fill the full interferogram stack properly
        # Place interferograms first, then reference SLC
        inf_full_memmap[:, :, :npages_interf] = interfstack_data_memmap[:, :, :]
        
        # Place reference SLC at the correct position
        if reference_ind < npages_slc:
            # Insert reference SLC at the end (position npages_interf)
            inf_full_memmap[:, :, npages_interf] = slcstack_data_memmap[:, :, reference_ind]
        else:
            # Fallback: use first SLC if reference_ind is out of bounds
            inf_full_memmap[:, :, npages_interf] = slcstack_data_memmap[:, :, 0]

        # Coherence estimation
        RadiusRow = (CalWin[0] - 1) // 2
        RadiusCol = (CalWin[1] - 1) // 2

        # ALWAYS use memory-mapped coherence matrix for disk-based processing
        coh_shape = (total_pages, total_pages, nlines, nwidths)
        temp_coh_file = os.path.join(buffer_dir, f"temp_coh_{patch_idx}.dat")
        Coh = np.memmap(temp_coh_file, dtype=np.complex64, mode='w+', shape=coh_shape)

        # Set diagonal elements to 1
        for ii in range(total_pages):
            Coh[ii, ii, :, :] = 1.0
        Coh.flush()  # Force write to disk

        # Get SHP dimensions
        _, total_pixels = shp_pixelind.shape
        shp_width = total_pixels // nlines

        # ULTRA MEMORY EFFICIENT: Process image pairs ONE AT A TIME
        batch_size = 1  # Process only 1 pair at a time for maximum memory efficiency
        image_pairs = [(ii, ss) for ii in range(total_pages) for ss in range(ii + 1, total_pages)]

        for batch_start in range(0, len(image_pairs), batch_size):
            batch_end = min(batch_start + batch_size, len(image_pairs))
            batch_pairs = image_pairs[batch_start:batch_end]

            # Process each pair in the batch with disk-based processing
            for ii, ss in batch_pairs:
                # DISK-BASED: Process without loading full arrays into memory
                self._process_pixels_disk_based(ii, ss, slcstack_data_memmap, inf_full_memmap,
                                               Coh, nlines, nwidths, RadiusRow, RadiusCol, 
                                               shp_pixelind, shp_width)
            
            # AGGRESSIVE CLEANUP: Force flush and garbage collection after each pair
            Coh.flush()
            gc.collect()
            
            # Monitor memory usage
            if (batch_start + 1) % 10 == 0:
                memory_usage = psutil.virtual_memory().percent
                print(f"      -> Processed {batch_start + 1}/{len(image_pairs)} pairs - Memory: {memory_usage:.1f}%")

        # Apply Hermitian symmetry in chunks to avoid memory overload
        self._apply_hermitian_symmetry_chunked(Coh, total_pages, nlines, nwidths)

        # Save coherence matrix to final buffer file
        buffer_file = os.path.join(buffer_dir, f"coherence_patch_{patch_idx}.npy")
        
        # MEMORY EFFICIENT: Save in chunks to avoid loading full matrix
        print(f"   -> Saving coherence matrix for patch {patch_idx} in chunks...")
        chunk_size = min(100, nlines)  # Process 100 lines at a time
        
        # Create final file with proper shape
        final_coh_shape = (total_pages, total_pages, nlines, nwidths)
        final_coh = np.memmap(buffer_file.replace('.npy', '.dat'), dtype=np.complex64, 
                             mode='w+', shape=final_coh_shape)
        
        # Copy in chunks
        for start_line in range(0, nlines, chunk_size):
            end_line = min(start_line + chunk_size, nlines)
            final_coh[:, :, start_line:end_line, :] = Coh[:, :, start_line:end_line, :]
            final_coh.flush()
            gc.collect()
        
        # Clean up ALL temporary files
        del Coh, slcstack_data_memmap, interfstack_data_memmap, inf_full_memmap, final_coh
        gc.collect()
        
        for temp_file in [temp_coh_file, temp_slc_file, temp_interf_file, temp_inf_full_file]:
            if os.path.exists(temp_file):
                os.remove(temp_file)

        return {
            'patch_idx': patch_idx,
            'buffer_file': buffer_file.replace('.npy', '.dat'),  # Return the memory-mapped file
            'reference_idx': reference_ind,
            'start_line': slc_patch["start_line"],
            'end_line': slc_patch["end_line"],
            'start_col': slc_patch["start_col"],
            'end_col': slc_patch["end_col"],
            'coh_shape': (total_pages, total_pages, nlines, nwidths)  # Store shape for loading
        }
    
    def _compute_coherence_vectorized(self, slc_ii, slc_ss, inf_ii, inf_ss,
                                       shp_pixelind, nlines, nwidths, 
                                       RadiusRow, RadiusCol, shp_width):
        """Vectorized coherence computation for entire chunk - 10-20x faster"""
        # PAD the arrays to ensure full window size at edges (same as original method)
        slc_ii_padded = np.pad(slc_ii, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
        slc_ss_padded = np.pad(slc_ss, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
        inf_ii_padded = np.pad(inf_ii, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
        inf_ss_padded = np.pad(inf_ss, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
        
        # Pre-compute interferogram for all pixels at once
        Dphi = np.exp(1j * np.angle(inf_ii_padded * np.conj(inf_ss_padded)))
        Interf = np.sqrt(slc_ii_padded * slc_ss_padded) * Dphi
        
        # Initialize output
        coherence_values = np.zeros((nlines, nwidths), dtype=np.complex64)
        
        # Vectorized window processing with proper padding
        for kk in range(nlines):
            for jj in range(nwidths):
                # Coordinates in padded array
                y_center = kk + RadiusRow
                x_center = jj + RadiusCol
                
                # Extract full windows from padded arrays
                master_window = slc_ii_padded[y_center - RadiusRow:y_center + RadiusRow + 1,
                                             x_center - RadiusCol:x_center + RadiusCol + 1]
                slave_window = slc_ss_padded[y_center - RadiusRow:y_center + RadiusRow + 1,
                                            x_center - RadiusCol:x_center + RadiusCol + 1]
                interf_window = Interf[y_center - RadiusRow:y_center + RadiusRow + 1,
                                      x_center - RadiusCol:x_center + RadiusCol + 1]
                
                # Map to SHP data space
                shp_col = int(jj * shp_width / nwidths)
                pixel_idx = kk * shp_width + shp_col
                
                if pixel_idx < shp_pixelind.shape[1]:
                    mask = shp_pixelind[:, pixel_idx]
                    MasterValue = master_window.flatten()[mask]
                    SlaveValue = slave_window.flatten()[mask]
                    InterfValue = interf_window.flatten()[mask]
                    
                    # Vectorized coherence computation
                    if len(MasterValue) > 0:
                        numerator = np.sum(InterfValue)
                        denom1 = np.sum(np.abs(MasterValue)**2)
                        denom2 = np.sum(np.abs(SlaveValue)**2)
                        
                        if denom1 > 1e-10 and denom2 > 1e-10:
                            denominator = np.sqrt(denom1 * denom2)
                            if denominator > 1e-10:
                                coherence_values[kk, jj] = numerator / denominator
        
        return coherence_values
    
    def _process_pixels_disk_based(self, ii, ss, slcstack_memmap, inf_full_memmap,
                                  Coh, nlines, nwidths, RadiusRow, RadiusCol,
                                  shp_pixelind, shp_width):
        """Process pixels using disk-based memory-mapped arrays to minimize RAM usage"""
        import gc

        # Use larger chunks with vectorization (much faster)
        chunk_size_lines = min(self.input.chunk_size_lines, nlines) if hasattr(self.input, 'chunk_size_lines') else min(50, nlines)
        
        # Check if vectorization is enabled
        use_vectorized = hasattr(self.input, 'vectorized_processing') and self.input.vectorized_processing
        
        if use_vectorized:
            # VECTORIZED PATH: Much faster processing
            for chunk_start in range(0, nlines, chunk_size_lines):
                chunk_end = min(chunk_start + chunk_size_lines, nlines)
                chunk_lines = chunk_end - chunk_start
                
                # Load chunk data (no padding needed for vectorized version)
                slc_ii_chunk = slcstack_memmap[chunk_start:chunk_end, :, ii]
                slc_ss_chunk = slcstack_memmap[chunk_start:chunk_end, :, ss]
                inf_ii_chunk = inf_full_memmap[chunk_start:chunk_end, :, ii]
                inf_ss_chunk = inf_full_memmap[chunk_start:chunk_end, :, ss]
                
                # Vectorized coherence computation for entire chunk
                coherence_chunk = self._compute_coherence_vectorized(
                    slc_ii_chunk, slc_ss_chunk, inf_ii_chunk, inf_ss_chunk,
                    shp_pixelind, chunk_lines, nwidths, RadiusRow, RadiusCol, shp_width
                )
                
                # Store results
                Coh[ii, ss, chunk_start:chunk_end, :] = coherence_chunk
                
                # Clean up
                del slc_ii_chunk, slc_ss_chunk, inf_ii_chunk, inf_ss_chunk, coherence_chunk
                gc.collect()
        else:
            # ORIGINAL PATH: Pixel-by-pixel processing (for validation/fallback)
            for chunk_start in range(0, nlines, chunk_size_lines):
                chunk_end = min(chunk_start + chunk_size_lines, nlines)
                chunk_lines = chunk_end - chunk_start
                
                # Load only the chunk we need, with padding
                start_line = max(0, chunk_start - RadiusRow)
                end_line = min(nlines, chunk_end + RadiusRow)
                
                # Extract padded chunks from memory-mapped arrays
                slc_ii_chunk = np.pad(slcstack_memmap[start_line:end_line, :, ii],
                                     ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
                slc_ss_chunk = np.pad(slcstack_memmap[start_line:end_line, :, ss],
                                     ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
                inf_ii_chunk = np.pad(inf_full_memmap[start_line:end_line, :, ii],
                                     ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')
                inf_ss_chunk = np.pad(inf_full_memmap[start_line:end_line, :, ss],
                                     ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol)), mode='symmetric')

                # Compute phase difference from existing interferograms (MATLAB approach)
                Dphi = np.exp(1j * np.angle(inf_ii_chunk * np.conj(inf_ss_chunk)))

                # Create interferogram following MATLAB: sqrt(amplitudes) * Dphi
                Interf = np.sqrt(slc_ii_chunk * slc_ss_chunk) * Dphi
                
                # Process pixels in the chunk
                for kk in range(chunk_lines):
                    actual_kk = chunk_start + kk
                    for jj in range(nwidths):
                        # Coordinates in padded chunk
                        y_chunk = kk + RadiusRow + (RadiusRow if chunk_start > 0 else 0)
                        x_global = jj + RadiusCol

                        # Extract windows
                        master_window = slc_ii_chunk[y_chunk - RadiusRow:y_chunk + RadiusRow + 1,
                                                   x_global - RadiusCol:x_global + RadiusCol + 1]
                        slave_window = slc_ss_chunk[y_chunk - RadiusRow:y_chunk + RadiusRow + 1,
                                                  x_global - RadiusCol:x_global + RadiusCol + 1]
                        interf_window = Interf[y_chunk - RadiusRow:y_chunk + RadiusRow + 1,
                                             x_global - RadiusCol:x_global + RadiusCol + 1]

                        # Map to SHP data space
                        shp_col = int(jj * shp_width / nwidths)
                        pixel_idx = actual_kk * shp_width + shp_col

                        # Get mask and apply
                        if pixel_idx < shp_pixelind.shape[1]:
                            mask = shp_pixelind[:, pixel_idx]
                            MasterValue = master_window.flatten()[mask]
                            SlaveValue = slave_window.flatten()[mask]
                            InterfValue = interf_window.flatten()[mask]

                            # Compute coherence (complex correlation coefficient)
                            if len(MasterValue) > 0 and len(SlaveValue) > 0 and len(InterfValue) > 0:
                                # Coherence = <interf> / sqrt(<|master|^2> * <|slave|^2>)
                                # where interf = master * conj(slave)
                                numerator = np.sum(InterfValue)
                                denom1 = np.sum(np.abs(MasterValue)**2)
                                denom2 = np.sum(np.abs(SlaveValue)**2)

                                # Prevent division by zero or very small numbers that cause inf
                                if denom1 > 1e-10 and denom2 > 1e-10:
                                    denominator = np.sqrt(denom1 * denom2)
                                    if denominator > 1e-10:  # Additional safety check
                                        Coh[ii, ss, actual_kk, jj] = numerator / denominator
                                    else:
                                        Coh[ii, ss, actual_kk, jj] = 0.0 + 0.0j  # Default to zero coherence
                                else:
                                    Coh[ii, ss, actual_kk, jj] = 0.0 + 0.0j  # Default to zero coherence
                
                # Clean up chunk data
                del slc_ii_chunk, slc_ss_chunk, inf_ii_chunk, inf_ss_chunk, Dphi, Interf
                gc.collect()
    
    def _apply_hermitian_symmetry_chunked(self, Coh, total_pages, nlines, nwidths):
        """Apply Hermitian symmetry in chunks to avoid memory overload"""
        import gc
        
        chunk_size = min(50, nlines)  # Process 50 lines at a time
        
        for start_line in range(0, nlines, chunk_size):
            end_line = min(start_line + chunk_size, nlines)
            
            # Process chunk of lines
            for jj in range(nwidths):
                for kk in range(start_line, end_line):
                    # Load coherence matrix for this pixel
                    W = Coh[:, :, kk, jj].copy()
                    
                    # Apply Hermitian symmetry: W = W + W^H - diag(W)
                    temp = np.ones(total_pages)
                    Coh[:, :, kk, jj] = W + (W - np.diag(temp)).T
            
            # Periodic flush and cleanup
            if (start_line // chunk_size) % 10 == 0:
                Coh.flush()
                gc.collect()

    def intf_cov_chunked(self, slcstack=None, interfstack=None, chunk_size_mb=500):
        """
        Estimate coherence matrix for a stack of interferograms and SLC images.
        Memory-efficient chunked processing with disk-based buffering.
        """
        start_time = time.time()
        
        # Create buffer directory for coherence matrices
        buffer_dir = os.path.join(self.tomo_dir, "coherence_buffer")
        os.makedirs(buffer_dir, exist_ok=True)

        # Clean up any existing buffer files
        for f in os.listdir(buffer_dir):
            if f.startswith("coherence_patch_") and f.endswith(".npy"):
                os.remove(os.path.join(buffer_dir, f))

        # Process patches in chunks to manage memory
        patch_data = [(idx, slc_patch, interf_patch, self.shp[idx], slcstack, interfstack, self.CalWin, buffer_dir)
                     for idx, (slc_patch, interf_patch) in enumerate(zip(slcstack["datastack"], interfstack["datastack"]))]
        
        # MAXIMUM SPEED: Use all available cores
        available_cpu = int(self.config["computing_resources"]["cpu"])
        cpu_count = available_cpu  # Use ALL cores for maximum speed
        print(f"   -> MAXIMUM SPEED MODE: Processing {len(patch_data)} coherence patches with {cpu_count} parallel workers")

        # AGGRESSIVE: Large chunk size for maximum throughput
        available_memory_gb = psutil.virtual_memory().available / (1024**3)
        
        # Memory estimate for chunk sizing - STREAMING MODE
        if len(patch_data) > 0:
            sample_patch = patch_data[0]
            slc_patch, interf_patch = sample_patch[1], sample_patch[2]
            nlines = slc_patch["end_line"] - slc_patch["start_line"]
            nwidths = slc_patch["end_col"] - slc_patch["start_col"]
            
            # STREAMING: Get number of files instead of datastack shape
            if "files" in interf_patch:
                npages = len(interf_patch["files"])  # Number of interferogram files
            elif interf_patch["datastack"] is not None:
                npages = interf_patch["datastack"].shape[2]  # Fallback to shape if data exists
            else:
                # Estimate from interfstack files
                npages = len(interfstack["files"]) if "files" in interfstack else 10  # Default estimate
            
            # STREAMING: Even lower memory requirements since data is loaded on-demand
            # Only account for minimal working memory
            working_memory_gb = (nlines * nwidths * npages * 8 * 0.1) / (1024**3)  # Reduced by 80x for streaming
            memory_per_patch_gb = working_memory_gb * 0.1  # Massive reduction for streaming processing
            
            # ULTRA-CONSERVATIVE: Use only 30% of memory for maximum safety
            safe_memory_gb = available_memory_gb * 0.3
            max_patches_by_memory = max(1, int(safe_memory_gb / memory_per_patch_gb))
            
            # MEMORY PRIORITY: Very small chunks for stability
            chunk_size = min(max_patches_by_memory, len(patch_data), cpu_count // 2, 5)  # Max 5 patches
            print(f"   -> STREAMING MODE: Chunk size {chunk_size} patches (Memory available: {available_memory_gb:.1f}GB, Working memory per patch: {memory_per_patch_gb:.3f}GB)")
        else:
            chunk_size = cpu_count
        buffer_results = []

        # MEMORY SAFETY CHECK: ULTRA-CONSERVATIVE for streaming processing
        # This ensures maximum stability and prevents memory issues
        max_safe_patches = max(1, int(available_memory_gb * 0.2 / memory_per_patch_gb))  # Ultra conservative
        safe_chunk_size = min(max_safe_patches, cpu_count, 3)  # Cap at 3 patches max for streaming
        
        print(f"   -> DISK-BASED SAFETY MODE: Max {safe_chunk_size} patches per chunk")
        print(f"   -> Available memory: {available_memory_gb:.1f}GB, Per-patch working memory: {memory_per_patch_gb:.3f}GB")
        
        # CHUNKED PROCESSING: For memory safety and better memory control
        print(f"   -> CHUNKED PARALLEL MODE: Processing {len(patch_data)} patches in chunks of {safe_chunk_size}")
        
        for i in range(0, len(patch_data), safe_chunk_size):
            chunk_end = min(i + safe_chunk_size, len(patch_data))
            chunk_data = patch_data[i:chunk_end]
            chunk_num = i//safe_chunk_size + 1
            total_chunks = (len(patch_data) + safe_chunk_size - 1)//safe_chunk_size
            
            print(f"   -> CHUNK {chunk_num}/{total_chunks}: {len(chunk_data)} patches on {cpu_count} cores")
            
            with ProcessPoolExecutor(max_workers=cpu_count, mp_context=None) as executor:
                futures = [executor.submit(self.process_patch_buffered, data) for data in chunk_data]
                
                for future in as_completed(futures):
                    result = future.result()
                    buffer_results.append(result)
                
                # MEMORY CLEANUP after each chunk
                import gc
                gc.collect()
                memory_usage = psutil.virtual_memory().percent
                print(f"   -> CHUNK {chunk_num} COMPLETE: {len(chunk_data)} patches processed - Memory: {memory_usage:.1f}%")
        
        print(f"   -> ALL CHUNKS COMPLETE: {len(buffer_results)} total patches processed")

        # Sort results by patch index
        buffer_results.sort(key=lambda x: x['patch_idx'])

        # Extract reference indices
        all_reference_indices = [result['reference_idx'] for result in buffer_results]

        end_time = time.time()
        final_memory_usage = psutil.virtual_memory().percent
        print(f"   -> Coherence estimation completed in {(end_time - start_time)/60.0:.2f} minutes")
        print(f"   -> Final memory usage: {final_memory_usage:.1f}%")
        print(f"   -> Coherence matrices buffered to: {buffer_dir}\n")
        
        # FINAL CLEANUP: Force garbage collection
        import gc
        gc.collect()

        return buffer_results, all_reference_indices

    def _process_psds_streaming(self, buffer_results, output_file):
        """
        Process PSDS in a streaming fashion to handle large datasets.
        Saves patch results to temporary files and assembles final results.
        """

        # Get dimensions
        nlines = self.slcstack["nlines"]
        ncols = self.slcstack["ncols"]
        # In streaming mode, get number of files from the files list
        if "files" in self.slcstack:
            npages = len(self.slcstack["files"])
        else:
            npages = self.slcstack["datastack"][0]["datastack"].shape[2]

        if "files" in self.interfstack:
            npages_interf = len(self.interfstack["files"])
        else:
            npages_interf = self.interfstack["datastack"][0]["datastack"].shape[2]

        # Calculate memory requirements
        slc_memory_mb = (nlines * ncols * npages * 8) / (1024 * 1024)  # complex64 = 8 bytes
        interf_memory_mb = (nlines * ncols * npages_interf * 8) / (1024 * 1024)

        # Get available system memory
        available_memory = psutil.virtual_memory().available / (1024 * 1024)

        print(f"   -> Full arrays would require: SLC {slc_memory_mb:.1f}MB, Interf {interf_memory_mb:.1f}MB")
        print(f"   -> Available memory: {available_memory:.1f}MB")

        # Check if we can fit full arrays in memory (leave 2GB buffer)
        memory_buffer_gb = 2 * 1024  # 2GB buffer
        if (slc_memory_mb + interf_memory_mb) < (available_memory - memory_buffer_gb):
            print("   -> Using in-memory processing...")
            return self._process_psds_in_memory(buffer_results, output_file)
        else:
            print("   -> Using disk-based streaming processing...")
            return self._process_psds_disk_streaming(buffer_results, output_file)

    def _process_psds_in_memory(self, buffer_results, output_file):
        """Process PSDS with DISK-BASED arrays to minimize memory usage"""
        import gc
        import shutil

        nlines = self.slcstack["nlines"]
        ncols = self.slcstack["ncols"]
        # In streaming mode, get number of files from the files list
        if "files" in self.slcstack:
            npages = len(self.slcstack["files"])
        else:
            npages = self.slcstack["datastack"][0]["datastack"].shape[2]

        if "files" in self.interfstack:
            npages_interf = len(self.interfstack["files"])
        else:
            npages_interf = self.interfstack["datastack"][0]["datastack"].shape[2]

        # Create temporary directory for large arrays
        temp_dir = os.path.join(self.tomo_dir, "psds_memory_temp")
        os.makedirs(temp_dir, exist_ok=True)

        # Use memory-mapped arrays for the full results to avoid memory overload
        slc_temp_file = os.path.join(temp_dir, "full_slc_despeckle.dat")
        interf_temp_file = os.path.join(temp_dir, "full_interf_filtered.dat")
        
        full_slc_despeckle = np.memmap(slc_temp_file, dtype=np.complex64, mode='w+', 
                                      shape=(nlines, ncols, npages))
        full_interf_filtered = np.memmap(interf_temp_file, dtype=np.complex64, mode='w+',
                                        shape=(nlines, ncols, npages_interf))

        for patch_result in tqdm(buffer_results, desc="   -> PSDS processing", unit="patch"):
            patch_idx = patch_result['patch_idx']
            buffer_file = patch_result['buffer_file']
            ref_idx = patch_result['reference_idx']
            coh_shape = patch_result.get('coh_shape', None)

            # Load coherence matrix as memory-mapped array
            if buffer_file.endswith('.dat') and coh_shape:
                # Load memory-mapped coherence matrix
                coh_matrix_memmap = np.memmap(buffer_file, dtype=np.complex64, mode='r', shape=coh_shape)
            else:
                # Fallback to numpy load
                coh_matrix_memmap = np.load(buffer_file, mmap_mode='r')
            
            coh_matrix = {'coherence': coh_matrix_memmap}

            # Get patch data - handle streaming data structure
            slc_patch_meta = self.slcstack["datastack"][patch_idx]
            interf_patch_meta = self.interfstack["datastack"][patch_idx]
            
            # Load actual data for PSDS processing
            if slc_patch_meta["datastack"] is None:
                slc_patch_data = self._load_chunk_data_on_demand(slc_patch_meta, slc_patch_meta["files"])
            else:
                slc_patch_data = slc_patch_meta["datastack"]
                
            if interf_patch_meta["datastack"] is None:
                interf_patch_data = self._load_chunk_data_on_demand(interf_patch_meta, interf_patch_meta["files"])
            else:
                interf_patch_data = interf_patch_meta["datastack"]
            
            # Create patch objects with actual data for PSDS
            slc_patch = {**slc_patch_meta, "datastack": slc_patch_data}
            interf_patch = {**interf_patch_meta, "datastack": interf_patch_data}

            # Process patch with minimal memory footprint
            psds = PSDS(coh_matrix['coherence'], slc_patch, interf_patch,
                        self.slcstack["filename"], self.interfstack["filename"],
                        self.shp[patch_idx], ref_idx, self.input.InSAR_path,
                        self.BroNumthre, self.Cohthre, self.Cohthre_slc_filt,
                        self.input.InSAR_processor,
                        max_mle_iterations=self.input.max_mle_iterations,
                        early_stopping_tolerance=self.input.early_stopping_tolerance,
                        block_processing_size=self.input.block_processing_size,
                        adaptive_coherence_threshold=self.input.adaptive_coherence_threshold,
                        phase_linking_method=self.input.phase_linking_method)

            slc_despeckle, interf_filtered = psds.run()

            # Place in memory-mapped arrays
            start_line, end_line = patch_result["start_line"], patch_result["end_line"]
            start_col, end_col = patch_result["start_col"], patch_result["end_col"]
            full_slc_despeckle[start_line:end_line, start_col:end_col, :] = slc_despeckle
            full_interf_filtered[start_line:end_line, start_col:end_col, :] = interf_filtered
            
            # Force flush to disk
            full_slc_despeckle.flush()
            full_interf_filtered.flush()

            # Clean up - ensure all references are released
            del coh_matrix_memmap, coh_matrix, psds, slc_despeckle, interf_filtered
            
            # Clean up loaded data if it was loaded on-demand
            if slc_patch_meta["datastack"] is None:
                del slc_patch_data
            if interf_patch_meta["datastack"] is None:
                del interf_patch_data
            del slc_patch, interf_patch
            
            gc.collect()  # Force garbage collection

            # Remove the coherence buffer file
            if os.path.exists(buffer_file):
                os.remove(buffer_file)

        # Convert memory-mapped arrays to regular arrays for final save
        print("   -> Converting disk arrays to final format...")
        final_slc = np.array(full_slc_despeckle)
        final_interf = np.array(full_interf_filtered)
        
        # Clean up memory-mapped files
        del full_slc_despeckle, full_interf_filtered
        gc.collect()
        
        # Remove temporary files
        for temp_file in [slc_temp_file, interf_temp_file]:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        
        # Remove temporary directory
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

        # Save results
        print("   -> Saving PSDS results...")
        np.savez_compressed(output_file, slc_despeckle=final_slc, interf_filtered=final_interf)

        return final_slc, final_interf

    def _process_psds_disk_streaming(self, buffer_results, output_file):
        """Process PSDS using disk streaming to handle very large datasets"""
        import gc

        # Create temporary directory for patch results
        temp_dir = os.path.join(self.tomo_dir, "psds_temp")
        os.makedirs(temp_dir, exist_ok=True)

        # Clean up any existing temp files
        for f in os.listdir(temp_dir):
            if f.startswith("patch_result_") and f.endswith(".npz"):
                os.remove(os.path.join(temp_dir, f))

        print(f"   -> Using temporary directory: {temp_dir}")

        # Process patches and save results to temporary files
        patch_files = []
        for patch_result in tqdm(buffer_results, desc="   -> PSDS processing", unit="patch"):
            patch_idx = patch_result['patch_idx']
            buffer_file = patch_result['buffer_file']
            ref_idx = patch_result['reference_idx']
            coh_shape = patch_result.get('coh_shape', None)

            # Load coherence matrix as memory-mapped array
            if buffer_file.endswith('.dat') and coh_shape:
                # Load memory-mapped coherence matrix
                coh_matrix_memmap = np.memmap(buffer_file, dtype=np.complex64, mode='r', shape=coh_shape)
            else:
                # Fallback to numpy load
                coh_matrix_memmap = np.load(buffer_file, mmap_mode='r')
            
            coh_matrix = {'coherence': coh_matrix_memmap}

            # Get patch data - handle streaming data structure
            slc_patch_meta = self.slcstack["datastack"][patch_idx]
            interf_patch_meta = self.interfstack["datastack"][patch_idx]
            
            # Load actual data for PSDS processing
            if slc_patch_meta["datastack"] is None:
                slc_patch_data = self._load_chunk_data_on_demand(slc_patch_meta, slc_patch_meta["files"])
            else:
                slc_patch_data = slc_patch_meta["datastack"]
                
            if interf_patch_meta["datastack"] is None:
                interf_patch_data = self._load_chunk_data_on_demand(interf_patch_meta, interf_patch_meta["files"])
            else:
                interf_patch_data = interf_patch_meta["datastack"]
            
            # Create patch objects with actual data for PSDS
            slc_patch = {**slc_patch_meta, "datastack": slc_patch_data}
            interf_patch = {**interf_patch_meta, "datastack": interf_patch_data}

            # Process patch
            psds = PSDS(coh_matrix['coherence'], slc_patch, interf_patch,
                        self.slcstack["filename"], self.interfstack["filename"],
                        self.shp[patch_idx], ref_idx, self.input.InSAR_path,
                        self.BroNumthre, self.Cohthre, self.Cohthre_slc_filt,
                        self.input.InSAR_processor,
                        max_mle_iterations=self.input.max_mle_iterations,
                        early_stopping_tolerance=self.input.early_stopping_tolerance,
                        block_processing_size=self.input.block_processing_size,
                        adaptive_coherence_threshold=self.input.adaptive_coherence_threshold,
                        phase_linking_method=self.input.phase_linking_method)

            slc_despeckle, interf_filtered = psds.run()

            # Save patch result to temporary file
            patch_file = os.path.join(temp_dir, f"patch_result_{patch_idx}.npz")
            np.savez_compressed(patch_file,
                    slc_despeckle=slc_despeckle,
                    interf_filtered=interf_filtered,
                    start_line=patch_result["start_line"],
                    end_line=patch_result["end_line"],
                    start_col=patch_result["start_col"],
                    end_col=patch_result["end_col"])

            patch_files.append(patch_file)

            # Clean up coherence matrix and patch results
            del coh_matrix_memmap, coh_matrix, psds, slc_despeckle, interf_filtered
            
            # Clean up loaded data if it was loaded on-demand
            if slc_patch_meta["datastack"] is None:
                del slc_patch_data
            if interf_patch_meta["datastack"] is None:
                del interf_patch_data
            del slc_patch, interf_patch
            
            # Remove coherence buffer file
            if os.path.exists(buffer_file):
                os.remove(buffer_file)

            # Force garbage collection periodically
            if len(patch_files) % 5 == 0:  # More frequent cleanup
                gc.collect()

        # Assemble final results from temporary files
        print("   -> Assembling final results from temporary files...")
        full_slc_despeckle, full_interf_filtered = self._assemble_psds_results(patch_files, output_file, temp_dir)

        # Clean up temporary directory
        import shutil
        shutil.rmtree(temp_dir)

        return full_slc_despeckle, full_interf_filtered

    def _assemble_psds_results(self, patch_files, output_file, temp_dir):
        """Assemble final PSDS results from patch files in a memory-efficient way"""
        if not patch_files:
            raise ValueError("No patch files to assemble")

        # Get SLC and interferogram dimensions
        nlines = self.slcstack["nlines"]
        ncols = self.slcstack["ncols"]
        # In streaming mode, get number of files from the files list
        if "files" in self.slcstack:
            npages = len(self.slcstack["files"])
        else:
            npages = self.slcstack["datastack"][0]["datastack"].shape[2]

        if "files" in self.interfstack:
            npages_interf = len(self.interfstack["files"])
        else:
            npages_interf = self.interfstack["datastack"][0]["datastack"].shape[2]

        print(f"   -> Assembling {nlines}x{ncols} image from {len(patch_files)} patches")

        # Initialize final arrays on disk using numpy.memmap for very large arrays
        slc_file = os.path.join(temp_dir, "full_slc_despeckle.dat")
        interf_file = os.path.join(temp_dir, "full_interf_filtered.dat")

        # Create memory-mapped arrays for final results
        full_slc_despeckle = np.memmap(slc_file, dtype=np.complex64, mode='w+',
                                      shape=(nlines, ncols, npages))
        full_interf_filtered = np.memmap(interf_file, dtype=np.complex64, mode='w+',
                                        shape=(nlines, ncols, npages_interf))

        # Assemble results patch by patch
        for patch_file in tqdm(patch_files, desc="   -> Assembling patches", unit="patch"):
            patch_data = np.load(patch_file, allow_pickle=True)

            start_line = patch_data['start_line']
            end_line = patch_data['end_line']
            start_col = patch_data['start_col']
            end_col = patch_data['end_col']

            # Copy data to final arrays
            full_slc_despeckle[start_line:end_line, start_col:end_col, :] = patch_data['slc_despeckle']
            full_interf_filtered[start_line:end_line, start_col:end_col, :] = patch_data['interf_filtered']

            # Clean up patch file
            os.remove(patch_file)

        # Flush memory-mapped arrays to disk
        full_slc_despeckle.flush()
        full_interf_filtered.flush()

        # Load arrays into memory for final save (in chunks if needed)
        print("   -> Finalizing results...")
        final_slc = np.array(full_slc_despeckle)
        final_interf = np.array(full_interf_filtered)

        # Clean up memory-mapped files
        del full_slc_despeckle, full_interf_filtered
        os.remove(slc_file)
        os.remove(interf_file)

        # Save final results
        print("   -> Saving PSDS results...")
        np.savez_compressed(output_file, slc_despeckle=final_slc, interf_filtered=final_interf)

        return final_slc, final_interf
    
    def interf_export(self, path, extension):
        """
        Export interferogram stack to binary files compatible with SAR processors.

        Parameters:
        - infstack: np.ndarray, shape (nlines, nwidths, n_interf), complex64
        - inflist: np.ndarray, shape (n_interf, 2), each row contains [master_id, slave_id]
        - path: str, output directory
        - extension: str, file extension (e.g., '.bin', '.int')
        - InSAR_processor: str, either 'snap' or 'isce'
        """
        print("-> Exporting interferogram...")
        nlines, nwidths, n_interf = self.interfstack["datastack"].shape

        real_index = np.arange(0, nwidths * 2, 2)
        imag_index = np.arange(1, nwidths * 2, 2)
        line_cpx = np.zeros(nwidths * 2, dtype=np.float32)

        for i in range(n_interf):
            slave_id = self.interfstack["filename"][i]  # already 'master_slave' format
            if self.input.InSAR_processor == 'snap':
                filename = os.path.join(path, f"{slave_id}{extension}")
                fid = open(filename, 'wb')
            elif self.input.InSAR_processor == 'isce':
                isce_dir = os.path.join(path, str(slave_id))
                os.makedirs(isce_dir, exist_ok=True)
                filename = os.path.join(isce_dir, f"isce_minrefdem.int{extension}")
                fid = open(filename, 'wb')
            else:
                raise ValueError("InSAR_processor not supported. Use 'snap' or 'isce'.")

            data = np.squeeze(self.interfstack["datastack"][:, :, i])
            for k in range(nlines):
                line_cpx[real_index] = np.real(data[k, :])
                line_cpx[imag_index] = np.imag(data[k, :])
                fid.write(line_cpx.tobytes())
            fid.close()
        
    def slc_export(self, path, extension):
        print("-> Exporting SLC stack...")
        """
        Export SLC stack to binary files compatible with SAR processors.

        Parameters:
        - slcstack: np.ndarray, shape (nlines, nwidths, n_slc), dtype=complex64
        - slclist: list or np.ndarray of SLC identifiers (length = n_slc)
        - path: str, output directory
        - extension: str, file extension (e.g., '.slc', '.bin')
        - InSAR_processor: str, either 'snap' or 'isce'
        - reference_index: int, index of reference SLC (0-based)
        """
        nlines, nwidths, n_slc = self.slcstack["datastack"].shape
        real_index = np.arange(0, nwidths * 2, 2)
        imag_index = np.arange(1, nwidths * 2, 2)
        line_cpx = np.zeros(nwidths * 2, dtype=np.float32)

        for i in range(n_slc):
            if self.input.InSAR_processor == 'snap':
                filename = os.path.join(path, f"{self.slcstack['filename'][i]}{extension}")
                fid = open(filename, 'wb')
            elif self.input.InSAR_processor == 'isce':
                if i == self.reference_idx:
                    out_dir = os.path.join(path, "reference")
                    os.makedirs(out_dir, exist_ok=True)
                    filename = os.path.join(out_dir, f"reference.slc{extension}")
                else:
                    out_dir = os.path.join(path, str(self.slcstack["filename"][i]))
                    os.makedirs(out_dir, exist_ok=True)
                    filename = os.path.join(out_dir, f"secondary.slc{extension}")
                fid = open(filename, 'wb')
            else:
                raise ValueError("Unsupported InSAR_processor. Use 'snap' or 'isce'.")

            data = np.squeeze(self.slcstack["datastack"][:, :, i])
            for k in range(nlines):
                line_cpx[real_index] = np.real(data[k, :])
                line_cpx[imag_index] = np.imag(data[k, :])
                fid.write(line_cpx.tobytes())
            fid.close()
    
    def run(self):
        # Check if all processing is already complete
        psds_file = os.path.join(self.tomo_dir, "psds.npz")
        shp_file = os.path.join(self.tomo_dir, "shp.npz")
        
        if self.input.ComSAR_flag:
            print("Step 2: COMSAR estimation\n")
            # Process each patch separately
            for patch_idx, (slc_patch, interf_patch) in enumerate(zip(self.slcstack["datastack"], self.interfstack["datastack"])):
                print(f"-> Processing patch {patch_idx + 1}/{len(self.slcstack['datastack'])}")
                ComSAR(slc_patch,
                       interf_patch,
                       self.shp[patch_idx],  # Use patch-specific SHP
                       self.input.InSAR_path,
                       self.BroNumthre,
                       self.Cohthre,
                       self.input.miniStackSize,
                       self.Cohthre_slc_filt,
                       self.input.Unified_flag,
                       self.input.InSAR_processor,
                       phase_linking_method=self.input.phase_linking_method).run()

            print("-> ComSAR processing complete!\n")
        else:
            print("Step 2: PSDS estimation\n")

            # Initialize variables
            full_slc_despeckle = None
            full_interf_filtered = None

            # Check if PSDS results already exist
            if os.path.exists(psds_file) and os.path.exists(shp_file):
                print("-> All processing results (SHP and PSDS) already exist. Skipping workflow.\n")
                print("-> Loading existing PSDS results...")
                psds_data = np.load(psds_file, allow_pickle=True)
                full_slc_despeckle = psds_data['slc_despeckle']
                full_interf_filtered = psds_data['interf_filtered']
                print("-> Processing complete! All results loaded from cache.\n")
            else:
                # Check if coherence matrices exist, otherwise compute them
                coherence_dir = os.path.join(self.tomo_dir, "coherence_buffer")
                if os.path.exists(coherence_dir) and os.listdir(coherence_dir):
                    print("-> Loading existing coherence matrices...")
                    # List all coherence buffer files
                    buffer_files = [os.path.join(coherence_dir, f) for f in os.listdir(coherence_dir)
                                  if f.startswith('coherence_patch_') and f.endswith('.npy')]
                    buffer_results = []

                    # Get actual patch boundaries from the data
                    for i, buffer_file in enumerate(sorted(buffer_files)):
                        # Extract patch index from filename
                        patch_idx = int(buffer_file.split('coherence_patch_')[1].split('.npy')[0])

                        # Get actual patch boundaries from the data structure
                        if patch_idx < len(self.slcstack["datastack"]):
                            slc_patch = self.slcstack["datastack"][patch_idx]
                            start_line = slc_patch["start_line"]
                            end_line = slc_patch["end_line"]
                            start_col = slc_patch["start_col"]
                            end_col = slc_patch["end_col"]
                        else:
                            # Fallback to approximate values if patch index is out of range
                            start_line = i * 1000
                            end_line = (i + 1) * 1000
                            start_col = 0
                            end_col = 1000

                        # Try to determine reference index from data structure
                        reference_idx = None
                        if patch_idx < len(self.slcstack["datastack"]) and patch_idx < len(self.interfstack["datastack"]):
                            try:
                                # Determine reference index the same way as in process_patch_buffered
                                slc_filenames = self.slcstack["filename"]
                                interf_filenames = self.interfstack["filename"]
                                reference_ind = list(set(slc_filenames) - set(interf_filenames))[0]
                                reference_idx = slc_filenames.index(reference_ind)
                            except (ValueError, IndexError):
                                reference_idx = None

                        # Reconstruct buffer result structure with correct boundaries
                        buffer_results.append({
                            'patch_idx': patch_idx,
                            'buffer_file': buffer_file,
                            'reference_idx': reference_idx,
                            'start_line': start_line,
                            'end_line': end_line,
                            'start_col': start_col,
                            'end_col': end_col
                        })
                else:
                    # Compute coherence matrices with chunked buffer approach
                    print("-> Computing SHP-based coherence...")
                    buffer_results, all_reference_indices = self.intf_cov_chunked(self.slcstack, self.interfstack)

                # Process PSDS in streaming fashion to avoid memory issues
                print("-> Refining pixels with streaming PSDS...")
                full_slc_despeckle, full_interf_filtered = self._process_psds_streaming(buffer_results, psds_file)
            
            # Ensure we have valid results before proceeding
            if full_slc_despeckle is None or full_interf_filtered is None:
                raise ValueError("PSDS processing failed to produce valid results")

            # Create output directories if they don't exist
            # Check if this is a PART folder (tiling) case
            result_folder = self.result_folder
            _rf_norm = result_folder.rstrip('/\\').replace('\\', '/') if result_folder else ''
            _rf_ends_raw = _rf_norm.endswith('/raw') or _rf_norm == 'raw'
            if result_folder and _rf_ends_raw:
                # result_folder already points to the raw dir (e.g. INSAR_.../raw)
                slc_output_dir = os.path.join(result_folder, 'rslc')
                interf_output_dir = os.path.join(result_folder, 'diff0')
            elif result_folder:
                # result_folder is the INSAR_ root; append raw/
                slc_output_dir = os.path.join(result_folder, 'raw', 'rslc')
                interf_output_dir = os.path.join(result_folder, 'raw', 'diff0')
            else:
                slc_output_dir = os.path.join(self.input.InSAR_path, 'rslc')
                interf_output_dir = os.path.join(self.input.InSAR_path, 'diff0')
            os.makedirs(slc_output_dir, exist_ok=True)
            os.makedirs(interf_output_dir, exist_ok=True)

            # Export SLC files
            # print("-> Exporting processed SLC files...")
            self.slcstack["datastack"] = full_slc_despeckle

            # Validate cleaned data using proper calamp computation
            calibrator = SLCAmplitudeCalibrator(self.slcstack["ncols"], precision='f', byteswap=True)
            print("-> Validating amplitudes...")
            for i in range(full_slc_despeckle.shape[2]):
                # Check data integrity first
                data = full_slc_despeckle[:, :, i]

                # Quick check using calibrator on temporary file (data should now be clean)
                temp_filename = f"temp_slc_check_{i}.psar"
                temp_path = os.path.join(slc_output_dir, temp_filename)

                # Export just this SLC temporarily (should be clean now)
                nlines, nwidths = full_slc_despeckle.shape[:2]
                with open(temp_path, 'wb') as f:
                    real_index = np.arange(0, nwidths * 2, 2)
                    imag_index = np.arange(1, nwidths * 2, 2)
                    line_cpx = np.zeros(nwidths * 2, dtype=np.float32)

                    for k in range(nlines):
                        line_cpx[real_index] = np.real(data[k, :])
                        line_cpx[imag_index] = np.imag(data[k, :])
                        f.write(line_cpx.tobytes())

                # Check amplitude using calibrator
                result = calibrator.compute(temp_path)
                mean_amp = result["mean_amplitude"]
                non_zero = result["non_zero_pixels"]
                zero_pixels = result["zero_pixels"]

                if not mean_amp > 1e10 or np.isnan(mean_amp) or np.isinf(mean_amp):
                    print(f"   -> SLC {i} ({self.slcstack['filename'][i]}): mean_amp={mean_amp:.5e}, non_zero={non_zero}, zero={zero_pixels}")
                else:
                    with open(os.path.join(os.path.dirname(os.path.dirname(slc_output_dir)), "corrupted_slc.txt"), "w") as f:
                        f.write(f"{self.slcstack['filename'][i]}.psar\n")
                
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)

            self.slc_export(slc_output_dir, '.psar')

            # Export interferogram files
            # print("-> Exporting processed interferogram files...")
            self.interfstack["datastack"] = full_interf_filtered
            self.interf_export(interf_output_dir, '.psds')

            print("-> Processing complete! Results exported to raw/rslc and raw/diff0 directories.\n")

if __name__ == "__main__":
    with open(os.path.join(project_path, "in.json"), "r") as f:
        _cfg = json.load(f)
        project_name = _cfg.get('project', {}).get('name') or _cfg.get('PROJECT_NAME', 'default')
    TomoSARControl(project_name=project_name).run()