#!/usr/bin/env python3

import logging
import multiprocessing
import os
import platform
import subprocess
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import List, Optional
import json
import numpy as np
import glob

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)

from modules.python.tsx.tomo.psclonlat import PSLonLat
from modules.python.tsx.tomo.pscphase import PSCPhase
from modules.python.tsx.tomo.pscdem import PSCDEM
from config.parser import ConfigParser

class MTExtractCands:
    """
    Extract candidate pixels data from patches
    """
    
    def __init__(self, project_name: str = "default", data_dir: str = None):
        """Initialize MTExtractCands class"""
        self.logger = self._setup_logger()
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(project_name)
        self.work_dir = self.config['processing_parameters']['current_result']
        if data_dir:
            self.work_dir = data_dir

        self.dophase = 1
        self.dolonlat = 1
        self.dodem = 1
        self.docands = 1
        self.precision = "f"
        self.byteswap = 1
        self.maskfile = None
        self.num_cores = 4
        
        # Set up log file
        log_dir = Path(self.work_dir) / "logs"
        log_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = log_dir / f"extract_cands_{timestamp}.log"
        self._setup_file_logger()
        
        # Set the executable path
        if platform.system() == "Linux":
            self.selsbc_path = Path(os.path.join(project_path, "modules/tomo/selsbc_patch"))
            self.selpsc_path = Path(os.path.join(project_path, "modules/tomo/selpsc_patch"))
            self.psclonlat = Path(os.path.join(project_path, "modules/tomo/psclonlat"))
            self.pscdem = Path(os.path.join(project_path, "modules/tomo/pscdem"))
            self.pscphase = Path(os.path.join(project_path, "modules/tomo/pscphase"))
            os.system(f"chmod +x {self.selsbc_path}")
            os.system(f"chmod +x {self.selpsc_path}")
            os.system(f"chmod +x {self.psclonlat}")
            os.system(f"chmod +x {self.pscdem}")
            os.system(f"chmod +x {self.pscphase}")
        else:
            self.selsbc_path = Path(os.path.join(project_path, "modules/tomo/selsbc_patch.exe"))
            self.selpsc_path = Path(os.path.join(project_path, "modules/tomo/selpsc_patch.exe"))
            self.psclonlat = Path(os.path.join(project_path, "modules/tomo/psclonlat.exe"))
            self.pscdem = Path(os.path.join(project_path, "modules/tomo/pscdem.exe"))
            self.pscphase = Path(os.path.join(project_path, "modules/tomo/pscphase.exe"))
        
    def _setup_logger(self):
        """Setup logging configuration"""
        logger = logging.getLogger('MTExtractCands')
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    def _setup_file_logger(self):
        """Setup file logging configuration"""
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    def _run_command(self, cmd: List[str], patch: str) -> bool:
        """
        Run a command and log its output
        
        Args:
            cmd: Command to run
            patch: Current patch being processed
            
        Returns:
            bool: True if command succeeded, False otherwise
        """
        try:
            self.logger.info(f"Executing command in patch {patch}: {' '.join(cmd)}")
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True
            )
            stdout, stderr = process.communicate()
            
            if stdout:
                self.logger.info(f"Command output:\n{stdout}")
            if stderr:
                self.logger.warning(f"Command warnings/errors:\n{stderr}")
                
            if process.returncode != 0:
                self.logger.error(f"Command failed with return code {process.returncode}")
                return False
            return True
        except Exception as e:
            self.logger.error(f"Error executing command: {str(e)}")
            return False

    def process_patch(self, 
                     patch: str,
                     dophase: bool = True,
                     dolonlat: bool = True,
                     dodem: bool = True,
                     docands: bool = True,
                     precision: str = "f",
                     byteswap: bool = False,
                     maskfile: Optional[str] = None) -> bool:
        """
        Process a single patch
        
        Args:
            patch: Patch directory name
            dophase: Whether to extract phase data
            dolonlat: Whether to extract lon/lat data
            dodem: Whether to extract DEM data
            docands: Whether to extract candidate data
            precision: Data precision ('s' for short, 'f' for float)
            byteswap: Whether to byteswap the data
            maskfile: Optional mask file path
            
        Returns:
            bool: True if processing succeeded, False otherwise
        """
        try:
            print(f"   -> Patch: {patch}")
            os.chdir(patch)
            
            # Process candidates
            if docands:
                if os.path.exists(f"{self.work_dir}/input/selsbc.in"):
                    # Select SB candidates
                    cmd = [
                        str(self.selsbc_path).replace('\\', '/'),
                        f"{self.work_dir}/input/selsbc.in",
                        f"{self.work_dir}/input/patch.in",
                        "pscands.1.ij",
                        "pscands.1.da",
                        "mean_amp.flt",
                        precision,
                        str(int(self.byteswap))
                    ]
                    if maskfile:
                        cmd.append(maskfile)
                else:
                    # Select PS candidates
                    cmd = [
                        str(self.selpsc_path).replace('\\', '/'),
                        f"{self.work_dir}/input/selpsc.in",
                        f"{self.work_dir}/input/patch.in",
                        "pscands.1.ij",
                        "pscands.1.da",
                        "mean_amp.flt",
                        precision,
                        str(int(self.byteswap))
                    ]
                    if maskfile:
                        cmd.append(maskfile)
                        
                with open(self.log_file, 'a') as log:
                    log.write(f"\n=== Processing {patch} with {'selsbc_patch' if os.path.exists(f'{self.work_dir}/input/selsbc.in') else 'selpsc_patch'} ===\n")
                    subprocess.run(' '.join(cmd), shell=True, stdout=log, stderr=log)
                
                # After docands subprocess, compute mean amplitude from rslc files
                self._update_mean_amp_from_rslc(patch)
                    
            # Process lon/lat
            if dolonlat:
                pslonlat = PSLonLat(f"{self.work_dir}/input/psclonlat.in", "pscands.1.ij", "pscands.1.ll", self.log_file)
                pslonlat.run()
                    
            # Process DEM
            if dodem:
                pscdem = PSCDEM(f"{self.work_dir}/input/pscdem.in", "pscands.1.ij", "pscands.1.hgt", log_file=self.log_file)
                pscdem.run()
                    
            # Process phase
            if dophase:
                pscphase = PSCPhase(f"{self.work_dir}/input/pscphase.in", "pscands.1.ij", "pscands.1.ph", self.log_file)
                pscphase.run()
            os.chdir("..")        
            return True
        except Exception as e:
            self.logger.error(f"Error processing patch {patch}: {str(e)}")
            return False
    
    def _update_mean_amp_from_rslc(self, patch: str):
        """
        Read all rslc files, compute mean amplitude over stack,
        keep only PS candidate pixels, and update mean_amp.flt
        
        Args:
            patch: Patch directory path
        """
        try:
            self.logger.info(f"Computing mean amplitude from RSLC files for {patch}")
            
            # Read length and width from input directory
            len_file = f"{self.work_dir}/input/len.txt"
            width_file = f"{self.work_dir}/input/width.txt"
            
            if not os.path.exists(len_file) or not os.path.exists(width_file):
                self.logger.warning(f"Could not find len.txt or width.txt in {self.work_dir}/input")
                return
            
            with open(len_file, 'r') as f:
                length = int(f.read().strip())
            with open(width_file, 'r') as f:
                width = int(f.read().strip())
            
            # Find rslc directory
            rslc_dir = f"{self.work_dir}/raw/rslc"
            if not os.path.exists(rslc_dir):
                self.logger.warning(f"RSLC directory not found: {rslc_dir}")
                return
            
            # Collect all .rslc files and sort chronologically
            rslc_files = sorted(glob.glob(os.path.join(rslc_dir, "*.rslc")))
            if not rslc_files:
                self.logger.warning(f"No .rslc files found in {rslc_dir}")
                return
            
            self.logger.info(f"Found {len(rslc_files)} RSLC files")
            
            # Read PS candidate locations
            ij_file = os.path.join(patch, "pscands.1.ij")
            if not os.path.exists(ij_file):
                self.logger.warning(f"PS candidates file not found: {ij_file}")
                return
            
            ps_data = np.loadtxt(ij_file, dtype=int)
            # Handle different formats: (pscid, row, col) or (row, col)
            if ps_data.shape[1] >= 3:
                ps_rows = ps_data[:, 1] - 1  # Convert to 0-based
                ps_cols = ps_data[:, 2] - 1  # Convert to 0-based
            elif ps_data.shape[1] == 2:
                ps_rows = ps_data[:, 0] - 1  # Convert to 0-based
                ps_cols = ps_data[:, 1] - 1  # Convert to 0-based
            else:
                self.logger.error(f"Unexpected PS data format in {ij_file}")
                return
            
            # Filter valid PS indices within image bounds
            valid_idx = (ps_rows >= 0) & (ps_rows < length) & (ps_cols >= 0) & (ps_cols < width)
            ps_rows = ps_rows[valid_idx]
            ps_cols = ps_cols[valid_idx]

            if ps_rows.size == 0:
                self.logger.warning("No valid PS candidate pixels within image bounds")
                return

            # Linear indices for PS pixels (row-major)
            lin_idx = ps_rows * width + ps_cols  # shape (n_ps,)

            # Accumulators for mean amplitude at PS pixels (computed across stack)
            n_ps = lin_idx.size
            sum_amp = np.zeros(n_ps, dtype=np.float64)
            count_amp = np.zeros(n_ps, dtype=np.int32)

            valid_image_count = 0

            for rslc_path in rslc_files:
                # Each .rslc file contains interleaved I and Q values (float32, big-endian, IQIQ...)
                try:
                    data = np.memmap(rslc_path, dtype='>f4', mode='r')
                except Exception as e:
                    self.logger.warning(f"Skipping {os.path.basename(rslc_path)}, memmap failed: {e}")
                    continue

                expected_size = length * width * 2
                if data.size != expected_size:
                    self.logger.warning(
                        f"Skipping {os.path.basename(rslc_path)}, unexpected data size: "
                        f"{data.size} != {expected_size}"
                    )
                    continue

                # Gather I/Q for PS pixels only (avoid full image load into RAM)
                i_vals = np.asarray(data[2 * lin_idx], dtype=np.float64)
                q_vals = np.asarray(data[2 * lin_idx + 1], dtype=np.float64)
                amp = np.sqrt(i_vals * i_vals + q_vals * q_vals)

                # Mask invalid or non-positive amplitudes
                valid_amp = np.isfinite(amp) & (amp > 0)
                if not np.any(valid_amp):
                    continue

                sum_amp[valid_amp] += amp[valid_amp]
                count_amp[valid_amp] += 1
                valid_image_count += 1

            if valid_image_count == 0 or count_amp.sum() == 0:
                self.logger.error("No valid amplitude data found in any .rslc image at PS locations")
                return

            # Compute mean amplitude only for PS pixels
            mean_ps_amp = np.full(n_ps, np.nan, dtype=np.float32)
            nonzero_idx = count_amp > 0
            mean_ps_amp[nonzero_idx] = (sum_amp[nonzero_idx] / count_amp[nonzero_idx]).astype(np.float32)

            # Write full-sized mean_amp.flt via memmap (to keep memory usage low)
            mean_amp_file = os.path.join(patch, "mean_amp.flt")
            mean_map = np.memmap(mean_amp_file, dtype='float32', mode='w+', shape=(length, width))
            mean_map[:] = np.nan  # initialize all to NaN
            mean_map[ps_rows, ps_cols] = mean_ps_amp
            # Ensure data is flushed to disk
            del mean_map

            self.logger.info(
                f"Successfully updated {mean_amp_file} with mean amplitude from {valid_image_count} RSLC images"
            )
            self.logger.info(f"Mean amplitude computed for {n_ps} PS candidate pixels")
            
        except Exception as e:
            self.logger.error(f"Error updating mean_amp.flt from RSLC files: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    def run(self, num_cores: Optional[int] = None) -> bool:
        """
        Run the extraction process for all patches in parallel
        
        Args:
            num_cores: Number of CPU cores to use (default: all available cores)
            
        Returns:
            bool: True if all processing succeeded, False otherwise
        """
        # Read patch list
        patch_list_file = f"{self.work_dir}/input/patch.list"
        try:
            with open(patch_list_file, 'r') as f:
                patches = [f"{str(self.work_dir)}/process/{line.strip()}" for line in f if line.strip()]
        except FileNotFoundError:
            self.logger.error(f"Patch list file {patch_list_file} not found")
            return False

        # Set number of cores to use
        if num_cores is None:
            num_cores = self.num_cores
        else:
            num_cores = min(num_cores, self.num_cores)
            
        # Create a partial function with the fixed parameters
        process_func = partial(
            self.process_patch,
            dophase=self.dophase,
            dolonlat=self.dolonlat,
            dodem=self.dodem,
            docands=self.docands,
            precision=self.precision,
            byteswap=self.byteswap,
            maskfile=self.maskfile
        )
            
        # Process patches in parallel
        with multiprocessing.Pool(processes=num_cores) as pool:
            results = pool.map(process_func, patches)
                
        # Check if all patches were processed successfully
        success = all(results)
        if not success:
            self.logger.error("Some patches failed to process")
                
        return success

if __name__ == "__main__":
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract candidate pixels data from patches"
    )
    parser.add_argument(
        "dophase",
        type=int,
        nargs="?",
        default=1,
        help="Whether to extract phase data (1) or not (0)"
    )
    parser.add_argument(
        "dolonlat",
        type=int,
        nargs="?",
        default=1,
        help="Whether to extract lon/lat data (1) or not (0)"
    )
    parser.add_argument(
        "dodem",
        type=int,
        nargs="?",
        default=1,
        help="Whether to extract DEM data (1) or not (0)"
    )
    parser.add_argument(
        "docands",
        type=int,
        nargs="?",
        default=1,
        help="Whether to extract candidate data (1) or not (0)"
    )
    parser.add_argument(
        "precision",
        type=str,
        nargs="?",
        default="f",
        choices=["s", "f"],
        help="Data precision ('s' for short, 'f' for float)"
    )
    parser.add_argument(
        "byteswap",
        type=int,
        nargs="?",
        default=1,
        help="Whether to byteswap the data (1) or not (0)"
    )
    parser.add_argument(
        "maskfile",
        type=str,
        nargs="?",
        default="",
        help="Optional mask file path"
    )
    parser.add_argument(
        "patch_list",
        type=str,
        nargs="?",
        default="input/patch.list",
        help="Path to patch list file"
    )
    parser.add_argument(
        "--cores",
        type=int,
        help="Number of CPU cores to use (default: all available cores)"
    )
    
    args = parser.parse_args()
    
    extractor = MTExtractCands(project_name="noibai")
    success = extractor.run(num_cores=args.cores)
    
    sys.exit(0 if success else 1)