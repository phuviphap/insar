# type: ignore
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import psutil
from tqdm import tqdm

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
        """Process a single patch and save coherence matrix to disk buffer"""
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
        
        # Process image pairs in smaller batches with spatial chunking
        batch_size = min(10, npages + 1)  # Much smaller batches
        image_pairs = [(ii, ss) for ii in range(npages + 1) for ss in range(ii + 1, npages + 1)]

        # Spatial chunking parameters
        spatial_chunk_size = min(64, nlines, nwidths)  # Process 64x64 blocks at a time

        for batch_start in range(0, len(image_pairs), batch_size):
            batch_end = min(batch_start + batch_size, len(image_pairs))
            batch_pairs = image_pairs[batch_start:batch_end]

            # Process each pair in the batch
            for ii, ss in batch_pairs:
                # Get image data
                slc_ii = slcstack_data[:, :, ii]
                slc_ss = slcstack_data[:, :, ss]
                inf_ii = inf_full[:, :, ii]
                inf_ss = inf_full[:, :, ss]

                # Calculate phase difference
                Dphi = np.exp(1j * np.angle(inf_ii * np.conj(inf_ss)))
                Interf = np.sqrt(slc_ii * slc_ss) * Dphi

                # Process in spatial chunks to reduce memory
                for y_start in range(0, nlines, spatial_chunk_size):
                    y_end = min(y_start + spatial_chunk_size, nlines)
                    for x_start in range(0, nwidths, spatial_chunk_size):
                        x_end = min(x_start + spatial_chunk_size, nwidths)

                        # Extract chunk data
                        chunk_slc_ii = slc_ii[y_start:y_end, x_start:x_end]
                        chunk_slc_ss = slc_ss[y_start:y_end, x_start:x_end]
                        chunk_interf = Interf[y_start:y_end, x_start:x_end]

                        # Pad chunks for window operations
                        pad_y = (RadiusRow, min(RadiusRow, nlines - y_end))
                        pad_x = (RadiusCol, min(RadiusCol, nwidths - x_end))

                        m1_chunk = np.pad(chunk_slc_ii, (pad_y, pad_x), mode='symmetric')
                        m2_chunk = np.pad(chunk_slc_ss, (pad_y, pad_x), mode='symmetric')
                        interf_chunk = np.pad(chunk_interf, (pad_y, pad_x), mode='symmetric')

                        # Process pixels in this chunk
                        chunk_result = np.zeros((y_end - y_start, x_end - x_start), dtype=np.complex64)

                        # Get SHP dimensions
                        _, total_pixels = shp_pixelind.shape
                        shp_width = total_pixels // nlines

                        # Process each pixel in chunk
                        for jj in range(x_end - x_start):
                            for kk in range(y_end - y_start):
                                # Local coordinates in padded chunk
                                x_local = jj + RadiusCol
                                y_local = kk + RadiusRow

                                # Extract windows
                                master_window = m1_chunk[y_local - RadiusRow:y_local + RadiusRow + 1,
                                                x_local - RadiusCol:x_local + RadiusCol + 1]
                                slave_window = m2_chunk[y_local - RadiusRow:y_local + RadiusRow + 1,
                                               x_local - RadiusCol:x_local + RadiusCol + 1]
                                interf_window = interf_chunk[y_local - RadiusRow:y_local + RadiusRow + 1,
                                                   x_local - RadiusCol:x_local + RadiusCol + 1]

                                # Map to SHP data space
                                global_jj = x_start + jj
                                global_kk = y_start + kk
                                shp_col = int((global_jj) * shp_width / nwidths)
                                pixel_idx = global_kk * shp_width + shp_col

                                # Get mask and apply
                                mask = shp_pixelind[:, pixel_idx]
                                MasterValue = master_window.flatten()[mask]
                                SlaveValue = slave_window.flatten()[mask]
                                InterfValue = interf_window.flatten()[mask]

                                # Compute coherence
                                nu = np.sum(InterfValue)
                                de1 = np.sum(MasterValue)
                                de2 = np.sum(SlaveValue)

                                chunk_result[kk, jj] = nu / np.sqrt(de1 * de2)

                        # Store chunk results
                        Coh[ii, ss, y_start:y_end, x_start:x_end] = chunk_result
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
            import os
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
        
        # Reduce workers to minimize memory pressure
        cpu_count = max(1, min(20, int(self.config["computing_resources"]["cpu"])))  # Limit to 4 max
        print(f"   -> Processing {len(patch_data)} coherence patches with {cpu_count} parallel workers")

        # Smaller chunks to reduce memory usage
        chunk_size = max(1, cpu_count // 2)  # Process fewer patches at once
        buffer_results = []

        for i in range(0, len(patch_data), chunk_size):
            chunk_end = min(i + chunk_size, len(patch_data))
            chunk_data = patch_data[i:chunk_end]

            print(f"   -> Processing chunk {i//chunk_size + 1}/{(len(patch_data) + chunk_size - 1)//chunk_size} "
                  f"({chunk_end - i} patches)")

            with ProcessPoolExecutor(max_workers=cpu_count) as executor:
                futures = [executor.submit(self.process_patch_buffered, data) for data in chunk_data]

                for future in tqdm(as_completed(futures), total=len(chunk_data),
                                 desc=f"   -> Chunk {i//chunk_size + 1}", unit="patch", leave=False):
                    result = future.result()
                    buffer_results.append(result)

            # Force garbage collection after each chunk
            import gc
            gc.collect()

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