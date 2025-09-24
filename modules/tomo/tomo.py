# type: ignore
import json
import multiprocessing
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import psutil
from tqdm import tqdm

# Suppress specific warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)

# Set multiprocessing start method for better performance on Windows
if __name__ != "__main__":
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

project_path = os.path.abspath(os.path.join(__file__, '../../..')).replace("/config", "")
sys.path.append(project_path)

from config.parser import ConfigParser
from modules.tomo.comsar_estimator import ComSAR
from modules.tomo.input_parm import Input
from modules.tomo.psds_estimator import PSDS
from modules.tomo.shp import SHP


class TomoSARControl:
    def __init__(self, patch_info=None, project_name="default"):
        print("###### TOMOSAR Processing ######")
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(project_name)
        os.makedirs(self.config["processing_parameters"]["current_result"]+"/tomo", exist_ok=True)
        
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
        self.input = Input(self.CalWin, False, project_name=self.project_name)
        self.slcstack, self.interfstack = self.input.run()
        
        # Process SHP in chunks
        shp_file = os.path.join(self.config["processing_parameters"]["current_result"], "tomo/shp.npz")
        if os.path.exists(shp_file):
            print("-> Loading existing SHP results...")
            self.shp = np.load(shp_file, allow_pickle=True)['shp']
        else:
            print("-> Computing SHP (Statistically Homogeneous Pixels)...")
            self.shp = self._process_shp_chunks()['patches']
            np.savez(shp_file, shp=self.shp)
            time.sleep(2)  # Allow file system to settle
        print("\n")

    @staticmethod
    def process_chunk(chunk_info, calwin, alpha, project_name):
        """Process a single chunk of data for SHP analysis."""
        _shp = SHP(chunk_info['datastack'], calwin, alpha, project_name)
        chunk_result = _shp.run()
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
        
        with ProcessPoolExecutor(max_workers=int(self.config["computing_resources"]["cpu"])) as executor:
            for batch_idx in tqdm(range(n_batches), desc="   -> SHP Computation", unit="batch"):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, n_chunks)
                batch_chunks = self.slcstack["datastack"][start_idx:end_idx]
                
                # Process batch in parallel
                futures = [
                    executor.submit(
                        self.process_chunk,
                        chunk_info,
                        self.CalWin,
                        self.Alpha,
                        self.project_name
                    ) for chunk_info in batch_chunks
                ]
                
                for future in as_completed(futures):
                    chunk_data = future.result()
                    shp_patches.append(chunk_data)
        
        return {
            'patches': shp_patches
        }

    def process_patch_buffered(self, patch_data):
        """Process a single patch and save coherence matrix to disk buffer - simplified version"""
        patch_idx, slc_patch, interf_patch, shp_data, slcstack, interfstack, CalWin, buffer_dir = patch_data

        # Get patch dimensions
        nlines = slc_patch["end_line"] - slc_patch["start_line"]
        nwidths = slc_patch["end_col"] - slc_patch["start_col"]
        npages = interf_patch["datastack"].shape[2]

        # Get SHP data for this patch
        shp_pixelind = shp_data['PixelInd']

        # Get SLC amplitude and normalize interferograms
        slcstack_data = np.abs(slc_patch["datastack"])
        interfstack_data = interf_patch["datastack"].copy()
        nonzero_mask = interfstack_data != 0
        interfstack_data[nonzero_mask] = interfstack_data[nonzero_mask]/np.abs(interfstack_data[nonzero_mask])

        # Determine reference index
        reference_ind = list(set(slcstack["filename"]) - set(interfstack["filename"]))[0]
        reference_ind = slcstack["filename"].index(reference_ind)

        # Build full interferogram stack including reference image
        inf_full = np.zeros((nlines, nwidths, npages+1), dtype=np.complex64)
        if reference_ind > 0:
            inf_full[:, :, :reference_ind] = interfstack_data[:, :, :reference_ind]
            inf_full[:, :, reference_ind+1:] = interfstack_data[:, :, reference_ind:]
            inf_full[:, :, reference_ind] = np.abs(slcstack_data[:, :, reference_ind])
        else:
            inf_full[:, :, 0] = np.abs(slcstack_data[:, :, 0])
            inf_full[:, :, 1:] = interfstack_data

        # Coherence estimation
        RadiusRow = (CalWin[0] - 1) // 2
        RadiusCol = (CalWin[1] - 1) // 2

        # Pad entire images once to ensure all pixels have full windows
        slcstack_padded = np.pad(slcstack_data, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol), (0, 0)), mode='symmetric')
        inf_full_padded = np.pad(inf_full, ((RadiusRow, RadiusRow), (RadiusCol, RadiusCol), (0, 0)), mode='symmetric')

        # Use memory-mapped array for large coherence matrix
        coh_shape = (npages + 1, npages + 1, nlines, nwidths)
        coh_bytes = np.prod(coh_shape) * 8  # complex64 = 8 bytes
        coh_mb = coh_bytes / (1024**2)

        # If coherence matrix would be > 100MB, use memory mapping
        if coh_mb > 100:
            temp_file = os.path.join(buffer_dir, f"temp_coh_{patch_idx}.dat")
            Coh = np.memmap(temp_file, dtype=np.complex64, mode='w+', shape=coh_shape)
        else:
            Coh = np.zeros(coh_shape, dtype=np.complex64)

        # Set diagonal elements to 1
        for ii in range(npages + 1):
            Coh[ii, ii, :, :] = 1.0

        # Get SHP dimensions
        _, total_pixels = shp_pixelind.shape
        shp_width = total_pixels // nlines

        # SPEED OPTIMIZED: Larger batches for better throughput  
        batch_size = min(20, npages + 1)  # Larger batches for speed
        image_pairs = [(ii, ss) for ii in range(npages + 1) for ss in range(ii + 1, npages + 1)]

        for batch_start in range(0, len(image_pairs), batch_size):
            batch_end = min(batch_start + batch_size, len(image_pairs))
            batch_pairs = image_pairs[batch_start:batch_end]

            # Process each pair in the batch
            for ii, ss in batch_pairs:
                # Get padded image data
                slc_ii_padded = slcstack_padded[:, :, ii]
                slc_ss_padded = slcstack_padded[:, :, ss]
                inf_ii_padded = inf_full_padded[:, :, ii]
                inf_ss_padded = inf_full_padded[:, :, ss]

                # Calculate phase difference
                Dphi = np.exp(1j * np.angle(inf_ii_padded * np.conj(inf_ss_padded)))
                Interf = np.sqrt(slc_ii_padded * slc_ss_padded) * Dphi

                # PARALLEL PIXELS: Process pixels in parallel within patch
                self._process_pixels_parallel(ii, ss, slc_ii_padded, slc_ss_padded, Interf, 
                                            Coh, nlines, nwidths, RadiusRow, RadiusCol, 
                                            shp_pixelind, shp_width)

            # Hermitian symmetry
            temp = np.ones(npages + 1)
            for jj in range(nwidths):
                for kk in range(nlines):
                    W = Coh[:, :, kk, jj]
                    Coh[:, :, kk, jj] = W + (W - np.diag(temp)).T

        # Save coherence matrix to buffer file
        buffer_file = os.path.join(buffer_dir, f"coherence_patch_{patch_idx}.npy")
        np.save(buffer_file, Coh)

        # Clean up memory-mapped temporary files if used
        if coh_mb > 100:
            temp_file = os.path.join(buffer_dir, f"temp_coh_{patch_idx}.dat")
            if os.path.exists(temp_file):
                os.remove(temp_file)

        return {
            'patch_idx': patch_idx,
            'buffer_file': buffer_file,
            'reference_idx': reference_ind,
            'start_line': slc_patch["start_line"],
            'end_line': slc_patch["end_line"],
            'start_col': slc_patch["start_col"],
            'end_col': slc_patch["end_col"]
        }
    
    @staticmethod
    def _process_pixel_row(row_data):
        """Process a row of pixels in parallel"""
        (kk, slc_ii_padded, slc_ss_padded, Interf, nwidths, RadiusRow, RadiusCol, 
         shp_pixelind, shp_width, nlines) = row_data
        
        row_results = []
        for jj in range(nwidths):
            # Coordinates in padded arrays
            x_global = jj + RadiusCol
            y_global = kk + RadiusRow

            # Extract windows from padded arrays
            master_window = slc_ii_padded[y_global - RadiusRow:y_global + RadiusRow + 1,
                                        x_global - RadiusCol:x_global + RadiusCol + 1]
            slave_window = slc_ss_padded[y_global - RadiusRow:y_global + RadiusRow + 1,
                                       x_global - RadiusCol:x_global + RadiusCol + 1]
            interf_window = Interf[y_global - RadiusRow:y_global + RadiusRow + 1,
                                 x_global - RadiusCol:x_global + RadiusCol + 1]

            # Map to SHP data space
            shp_col = int((jj) * shp_width / nwidths)
            pixel_idx = kk * shp_width + shp_col

            # Get mask and apply
            mask = shp_pixelind[:, pixel_idx]
            MasterValue = master_window.flatten()[mask]
            SlaveValue = slave_window.flatten()[mask]
            InterfValue = interf_window.flatten()[mask]

            # Compute coherence
            nu = np.sum(InterfValue)
            de1 = np.sum(MasterValue)
            de2 = np.sum(SlaveValue)

            coherence_value = nu / np.sqrt(de1 * de2)
            row_results.append((kk, jj, coherence_value))
        
        return row_results
    
    def _process_pixels_parallel(self, ii, ss, slc_ii_padded, slc_ss_padded, Interf, 
                               Coh, nlines, nwidths, RadiusRow, RadiusCol, 
                               shp_pixelind, shp_width):
        """Process all pixels in parallel using ThreadPoolExecutor for I/O bound operations"""
        
        # ULTRA FAST: Try vectorized approach first for small patches
        if nlines * nwidths < 10000:  # Small patches - use vectorized
            self._process_pixels_vectorized(ii, ss, slc_ii_padded, slc_ss_padded, Interf,
                                          Coh, nlines, nwidths, RadiusRow, RadiusCol,
                                          shp_pixelind, shp_width)
        else:  # Large patches - use parallel rows
            # Prepare data for each row
            row_data = [(kk, slc_ii_padded, slc_ss_padded, Interf, nwidths, RadiusRow, RadiusCol,
                         shp_pixelind, shp_width, nlines) for kk in range(nlines)]
            
            # Use threads for pixel processing (I/O and memory bound)
            max_threads = min(12, nlines)  # More threads for larger patches
            
            with ThreadPoolExecutor(max_workers=max_threads) as executor:
                futures = [executor.submit(self._process_pixel_row, data) for data in row_data]
                
                # Collect results
                for future in as_completed(futures):
                    row_results = future.result()
                    for kk, jj, coherence_value in row_results:
                        Coh[ii, ss, kk, jj] = coherence_value
    
    def _process_pixels_vectorized(self, ii, ss, slc_ii_padded, slc_ss_padded, Interf,
                                 Coh, nlines, nwidths, RadiusRow, RadiusCol,
                                 shp_pixelind, shp_width):
        """Ultra-fast vectorized pixel processing for small patches"""
        
        # Process all pixels at once using numpy vectorization
        for kk in range(nlines):
            for jj in range(nwidths):
                # Coordinates in padded arrays
                x_global = jj + RadiusCol
                y_global = kk + RadiusRow

                # Extract windows from padded arrays
                master_window = slc_ii_padded[y_global - RadiusRow:y_global + RadiusRow + 1,
                                            x_global - RadiusCol:x_global + RadiusCol + 1]
                slave_window = slc_ss_padded[y_global - RadiusRow:y_global + RadiusRow + 1,
                                           x_global - RadiusCol:x_global + RadiusCol + 1]
                interf_window = Interf[y_global - RadiusRow:y_global + RadiusRow + 1,
                                     x_global - RadiusCol:x_global + RadiusCol + 1]

                # Map to SHP data space
                shp_col = int((jj) * shp_width / nwidths)
                pixel_idx = kk * shp_width + shp_col

                # Get mask and apply - vectorized operations
                mask = shp_pixelind[:, pixel_idx]
                MasterValue = master_window.flatten()[mask]
                SlaveValue = slave_window.flatten()[mask]
                InterfValue = interf_window.flatten()[mask]

                # Compute coherence - vectorized
                nu = np.sum(InterfValue)
                de1 = np.sum(MasterValue)
                de2 = np.sum(SlaveValue)

                Coh[ii, ss, kk, jj] = nu / np.sqrt(de1 * de2)

    def intf_cov_chunked(self, slcstack=None, interfstack=None, chunk_size_mb=500):
        """
        Estimate coherence matrix for a stack of interferograms and SLC images.
        Memory-efficient chunked processing with disk-based buffering.
        """
        start_time = time.time()
        
        # Create buffer directory for coherence matrices
        buffer_dir = os.path.join(self.config["processing_parameters"]["current_result"], "tomo", "coherence_buffer")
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
        
        # Quick memory estimate for chunk sizing
        if len(patch_data) > 0:
            sample_patch = patch_data[0]
            slc_patch, interf_patch = sample_patch[1], sample_patch[2]
            nlines = slc_patch["end_line"] - slc_patch["start_line"]
            nwidths = slc_patch["end_col"] - slc_patch["start_col"]
            npages = interf_patch["datastack"].shape[2]
            
            # Conservative memory estimate (use 85% of available memory for speed)
            coh_memory_gb = ((npages + 1) ** 2 * nlines * nwidths * 8) / (1024**3)
            arrays_memory_gb = (nlines * nwidths * npages * 8 * 4) / (1024**3)
            memory_per_patch_gb = coh_memory_gb + arrays_memory_gb
            
            # AGGRESSIVE: Use 85% of memory for maximum speed
            safe_memory_gb = available_memory_gb * 0.85
            max_patches_by_memory = max(cpu_count, int(safe_memory_gb / memory_per_patch_gb))
            
            # SPEED PRIORITY: Prefer larger chunks
            chunk_size = min(max_patches_by_memory, len(patch_data), cpu_count * 2)
            print(f"   -> SPEED MODE: Chunk size {chunk_size} patches (Memory available: {available_memory_gb:.1f}GB)")
        else:
            chunk_size = cpu_count
        buffer_results = []

        # MEMORY SAFETY CHECK: Ensure we don't overload system
        total_memory_needed_gb = len(patch_data) * memory_per_patch_gb if len(patch_data) > 0 else 0
        if total_memory_needed_gb > available_memory_gb * 0.9:
            print(f"   -> WARNING: Processing ALL patches would need {total_memory_needed_gb:.1f}GB but only {available_memory_gb:.1f}GB available")
            # Fall back to chunked processing for safety
            safe_chunk_size = max(1, int(available_memory_gb * 0.8 / memory_per_patch_gb))
            print(f"   -> Using safer chunk size: {safe_chunk_size} patches at a time")
        else:
            safe_chunk_size = len(patch_data)  # Process all at once
        
        # ULTIMATE SPEED: Process ALL patches at once with ALL cores (if memory allows)
        if safe_chunk_size >= len(patch_data):
            print(f"   -> ULTIMATE PARALLEL MODE: Processing ALL {len(patch_data)} patches simultaneously on {cpu_count} cores")
            
            # Single ProcessPoolExecutor for ALL patches - no chunking!
            with ProcessPoolExecutor(max_workers=cpu_count, mp_context=None) as executor:
                # Submit ALL patches at once
                print(f"   -> Submitting all {len(patch_data)} patches to {cpu_count} parallel workers...")
                futures = [executor.submit(self.process_patch_buffered, data) for data in patch_data]
                
                # Track progress with minimal overhead
                completed = 0
                total = len(patch_data)
                progress_milestones = [total//10, total//4, total//2, total*3//4, total*9//10, total]
                
                print(f"   -> All cores working simultaneously! Waiting for {total} results...")
                
                # Collect results as they complete
                for future in as_completed(futures):
                    result = future.result()
                    buffer_results.append(result)
                    completed += 1
                    
                    # Show progress at key milestones
                    if completed in progress_milestones:
                        progress_pct = (completed / total) * 100
                        print(f"   -> PARALLEL PROGRESS: {completed}/{total} patches ({progress_pct:.0f}%) - All cores active!")
            
            print(f"   -> ALL CORES COMPLETE: {len(buffer_results)} patches processed simultaneously!")
        
        else:
            # CHUNKED PROCESSING: For memory safety when patches are too large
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
                    
                    print(f"   -> CHUNK {chunk_num} COMPLETE: {len(chunk_data)} patches processed")
            
            print(f"   -> ALL CHUNKS COMPLETE: {len(buffer_results)} total patches processed")

        # Sort results by patch index
        buffer_results.sort(key=lambda x: x['patch_idx'])

        # Extract reference indices
        all_reference_indices = [result['reference_idx'] for result in buffer_results]

        end_time = time.time()
        print(f"   -> Coherence estimation completed in {(end_time - start_time)/60.0:.2f} minutes")
        print(f"   -> Coherence matrices buffered to: {buffer_dir}\n")

        return buffer_results, all_reference_indices

    def _process_psds_streaming(self, buffer_results, output_file):
        """
        Process PSDS in a streaming fashion to handle large datasets.
        Saves patch results to temporary files and assembles final results.
        """
        import gc
        import os

        # Get dimensions
        nlines = self.slcstack["nlines"]
        ncols = self.slcstack["ncols"]
        npages = self.slcstack["datastack"][0]["datastack"].shape[2]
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
        """Process PSDS with full arrays in memory (when sufficient memory is available)"""
        nlines = self.slcstack["nlines"]
        ncols = self.slcstack["ncols"]
        npages = self.slcstack["datastack"][0]["datastack"].shape[2]
        npages_interf = self.interfstack["datastack"][0]["datastack"].shape[2]

        full_slc_despeckle = np.zeros((nlines, ncols, npages), dtype=np.complex64)
        full_interf_filtered = np.zeros((nlines, ncols, npages_interf), dtype=np.complex64)

        for patch_result in tqdm(buffer_results, desc="   -> PSDS processing", unit="patch"):
            patch_idx = patch_result['patch_idx']
            buffer_file = patch_result['buffer_file']
            ref_idx = patch_result['reference_idx']

            # Load coherence matrix as memory-mapped array
            coh_matrix_memmap = np.load(buffer_file, mmap_mode='r')
            coh_matrix = {'coherence': coh_matrix_memmap}

            # Get patch data
            slc_patch = self.slcstack["datastack"][patch_idx]
            interf_patch = self.interfstack["datastack"][patch_idx]

            # Process patch
            psds = PSDS(coh_matrix['coherence'], slc_patch, interf_patch,
                        self.slcstack["filename"], self.interfstack["filename"],
                        self.shp[patch_idx], ref_idx, self.input.InSAR_path,
                        self.BroNumthre, self.Cohthre, self.Cohthre_slc_filt,
                        self.input.InSAR_processor)

            slc_despeckle, interf_filtered = psds.run()

            # Place in full arrays
            start_line, end_line = patch_result["start_line"], patch_result["end_line"]
            start_col, end_col = patch_result["start_col"], patch_result["end_col"]
            full_slc_despeckle[start_line:end_line, start_col:end_col, :] = slc_despeckle
            full_interf_filtered[start_line:end_line, start_col:end_col, :] = interf_filtered

            # Clean up - ensure all references to memory-mapped arrays are released
            del coh_matrix_memmap
            del coh_matrix
            del psds
            import gc
            gc.collect()  # Force garbage collection to release file handles

            # Now it's safe to remove the file
            os.remove(buffer_file)

        # Save results
        print("   -> Saving PSDS results...")
        np.savez(output_file, slc_despeckle=full_slc_despeckle, interf_filtered=full_interf_filtered)

        return full_slc_despeckle, full_interf_filtered

    def _process_psds_disk_streaming(self, buffer_results, output_file):
        """Process PSDS using disk streaming to handle very large datasets"""
        import gc

        # Create temporary directory for patch results
        temp_dir = os.path.join(self.config["processing_parameters"]["current_result"], "tomo", "psds_temp")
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

            # Load coherence matrix as memory-mapped array
            coh_matrix_memmap = np.load(buffer_file, mmap_mode='r')
            coh_matrix = {'coherence': coh_matrix_memmap}

            # Get patch data
            slc_patch = self.slcstack["datastack"][patch_idx]
            interf_patch = self.interfstack["datastack"][patch_idx]

            # Process patch
            psds = PSDS(coh_matrix['coherence'], slc_patch, interf_patch,
                        self.slcstack["filename"], self.interfstack["filename"],
                        self.shp[patch_idx], ref_idx, self.input.InSAR_path,
                        self.BroNumthre, self.Cohthre, self.Cohthre_slc_filt,
                        self.input.InSAR_processor)

            slc_despeckle, interf_filtered = psds.run()

            # Save patch result to temporary file
            patch_file = os.path.join(temp_dir, f"patch_result_{patch_idx}.npz")
            np.savez(patch_file,
                    slc_despeckle=slc_despeckle,
                    interf_filtered=interf_filtered,
                    start_line=patch_result["start_line"],
                    end_line=patch_result["end_line"],
                    start_col=patch_result["start_col"],
                    end_col=patch_result["end_col"])

            patch_files.append(patch_file)

            # Clean up coherence matrix
            del coh_matrix_memmap
            os.remove(buffer_file)

            # Force garbage collection periodically
            if len(patch_files) % 10 == 0:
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

        # Get dimensions from first patch
        first_patch = np.load(patch_files[0], allow_pickle=True)
        patch_lines = first_patch['end_line'] - first_patch['start_line']
        patch_cols = first_patch['end_col'] - first_patch['start_col']

        # Estimate full image dimensions
        max_line = max(np.load(f, allow_pickle=True)['end_line'] for f in patch_files)
        max_col = max(np.load(f, allow_pickle=True)['end_col'] for f in patch_files)

        # Get SLC and interferogram dimensions
        nlines = self.slcstack["nlines"]
        ncols = self.slcstack["ncols"]
        npages = self.slcstack["datastack"][0]["datastack"].shape[2]
        npages_interf = self.interfstack["datastack"][0]["datastack"].shape[2]

        print(f"   -> Assembling {nlines}x{ncols} image from {len(patch_files)} patches")

        # Create output arrays in chunks to manage memory
        chunk_size_lines = min(1000, nlines)  # Process in chunks of 1000 lines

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
        np.savez(output_file, slc_despeckle=final_slc, interf_filtered=final_interf)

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

        master_id = [self.slcstack["filename"].index(f) for f in self.slcstack["filename"] if f not in self.interfstack["filename"]][0]
        for i in range(n_interf):
            slave_id = self.interfstack["filename"][i]
            if self.input.InSAR_processor == 'snap':
                filename = os.path.join(path, f"{self.slcstack['filename'][master_id]}_{slave_id}{extension}")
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
        psds_file = os.path.join(self.config["processing_parameters"]["current_result"], "tomo/psds.npz")
        shp_file = os.path.join(self.config["processing_parameters"]["current_result"], "tomo/shp.npz")
        
        if self.input.ComSAR_flag:
            print("Step 2: COMSAR estimation\n")
            # Process each patch separately
            for patch_idx, (slc_patch, interf_patch) in enumerate(zip(self.slcstack["datastack"], self.interfstack["datastack"])):
                print(f"-> Processing patch {patch_idx + 1}/{len(self.slcstack['datastack'])}")
                ComSAR(slc_patch,
                       interf_patch,
                       self.shp['patches'][patch_idx],  # Use patch-specific SHP
                       self.input.InSAR_path,
                       self.BroNumthre,
                       self.Cohthre,
                       self.input.miniStackSize,
                       self.Cohthre_slc_filt,
                       self.input.Unified_flag,
                       self.input.InSAR_processor).run()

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
                coherence_dir = os.path.join(self.config["processing_parameters"]["current_result"], "tomo/coherence_buffer")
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
            slc_output_dir = os.path.join(self.input.InSAR_path, 'raw/rslc')
            interf_output_dir = os.path.join(self.input.InSAR_path, 'raw/diff0')
            os.makedirs(slc_output_dir, exist_ok=True)
            os.makedirs(interf_output_dir, exist_ok=True)

            # Export SLC files
            # print("-> Exporting processed SLC files...")
            self.slcstack["datastack"] = full_slc_despeckle
            self.slc_export(slc_output_dir, '.psar')

            # Export interferogram files
            # print("-> Exporting processed interferogram files...")
            self.interfstack["datastack"] = full_interf_filtered
            self.interf_export(interf_output_dir, '.psds')

            print("-> Processing complete! Results exported to raw/rslc and raw/diff0 directories.\n")

if __name__ == "__main__":
    with open(os.path.join(project_path, "in.json"), "r") as f:
        project_name = json.load(f)["PROJECT_NAME"]
    TomoSARControl(project_name=project_name).run()