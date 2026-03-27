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

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)

from modules.python.prestamps.psclonlat import PSLonLat
from modules.python.prestamps.pscphase import PSCPhase
from modules.python.prestamps.pscdem import PSCDEM
from config.parser import ConfigParser

class MTExtractCands:
    """
    Extract candidate pixels data from patches.

    This step runs selpsc_patch/selsbc_patch (binary) + psclonlat/pscdem/pscphase.
    Output count in pscands.1.ij is controlled mainly by selpsc.in (e.g. DA threshold)
    and optional mask — not by Python logic here.

    A large drop versus an earlier total (e.g. 580k → ~100k) after "stamps" usually happens
    in StaMPS steps 2–4, not in MTExtractCands: step 3 (_ps_select) applies coherence thresholds
    (select_method PERCENT / density), topofit re-estimation, and |K−K2| consistency; step 4 weeds
    adjacent PS when weed_neighbours=y. Compare line counts in logs below with step 3 prints.
    """
    
    def __init__(self, project_name: str = "default", data_dir: str = None, forced_points_dict: dict = None):
        """Initialize MTExtractCands class"""
        self.logger = self._setup_logger()
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(project_name)
        self.work_dir = self.config['processing_parameters']['current_result']
        if data_dir:
            self.work_dir = data_dir

        self.forced_points_dict = forced_points_dict or {}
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
        # Set the executable path
        if platform.system() == "Linux":
            self.selsbc_path = Path(os.path.join(project_path, "modules/python/prestamps/selsbc_patch"))
            self.selpsc_path = Path(os.path.join(project_path, "modules/python/prestamps/selpsc_patch"))
            self.psclonlat = Path(os.path.join(project_path, "modules/python/prestamps/psclonlat"))
            self.pscdem = Path(os.path.join(project_path, "modules/python/prestamps/pscdem"))
            self.pscphase = Path(os.path.join(project_path, "modules/python/prestamps/pscphase"))
            os.system(f"chmod +x {self.selsbc_path}")
            os.system(f"chmod +x {self.selpsc_path}")
            os.system(f"chmod +x {self.psclonlat}")
            os.system(f"chmod +x {self.pscdem}")
            os.system(f"chmod +x {self.pscphase}")
        else:
            self.selsbc_path = Path(os.path.join(project_path, "modules/python/prestamps/selsbc_patch.exe"))
            self.selpsc_path = Path(os.path.join(project_path, "modules/python/prestamps/selpsc_patch.exe"))
            self.psclonlat = Path(os.path.join(project_path, "modules/python/prestamps/psclonlat.exe"))
            self.pscdem = Path(os.path.join(project_path, "modules/python/prestamps/pscdem.exe"))
            self.pscphase = Path(os.path.join(project_path, "modules/python/prestamps/pscphase.exe"))
        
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

    def _count_pscands_ij(self, ij_path: Path) -> int:
        """Line count of pscands.1.ij (one candidate per line). Returns 0 if missing/empty."""
        try:
            if not ij_path.is_file():
                return 0
            with ij_path.open("r", encoding="utf-8", errors="replace") as f:
                return sum(1 for line in f if line.strip())
        except OSError:
            return 0
    
    def process_patch(self, 
                     patch: str,
                     dophase: bool = True,
                     dolonlat: bool = True,
                     dodem: bool = True,
                     docands: bool = True,
                     precision: str = "f",
                     byteswap: bool = False,
                     maskfile: Optional[str] = None,
                     forced_points: Optional[list] = None) -> bool:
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
            forced_points: Optional list of (y, x) forced points
            
        Returns:
            bool: True if processing succeeded, False otherwise
        """
        try:
            print(f"   -> Patch: {patch}")
            patch_name = os.path.basename(patch)
            os.chdir(patch)
            
            # Process candidates
            if docands:
                # Use passed maskfile or class-level maskfile
                current_mask = maskfile if maskfile else self.maskfile
                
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
                    if current_mask:
                        cmd.append(current_mask)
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
                    if current_mask:
                        cmd.append(current_mask)
                        
                with open(self.log_file, 'a') as log:
                    log.write(f"\n=== Processing {patch} with {'selsbc_patch' if os.path.exists(f'{self.work_dir}/input/selsbc.in') else 'selpsc_patch'} ===\n")
                    # Construct clean command string (omitting empty mask if needed)
                    cmd_str = ' '.join([c for c in cmd if c])
                    subprocess.run(cmd_str, shell=True, stdout=log, stderr=log)

                # --- Append forced points ---
                if forced_points:
                    print(f"      -> Appending {len(forced_points)} forced points to {patch_name}")
                    last_id = 0
                    natural_count = 0
                    if os.path.exists("pscands.1.ij"):
                        try:
                            # Read the IDs from existing file to avoid collision
                            # pscands.1.ij format: ID Y X
                            existing = np.loadtxt("pscands.1.ij")
                            if existing.ndim == 2 and len(existing) > 0:
                                last_id = int(existing[:, 0].max())
                                natural_count = len(existing)
                            elif existing.ndim == 1 and len(existing) > 0: # Handle case with single point
                                last_id = int(existing[0])
                                natural_count = 1
                        except Exception as e:
                            self.logger.warning(f"Could not read existing pscands.1.ij for last_id in {patch_name}: {e}. Starting IDs from 0.")
                            last_id = 0
                            natural_count = 0
                    
                    # Create/Initialize pscands.1.forced
                    # 0 for naturally selected points
                    with open("pscands.1.forced", "w") as f_forced:
                        for _ in range(natural_count):
                            f_forced.write("0\n")

                    survey_ll_path = "forced_survey.ll"
                    survey_rows = []

                    def _forced_yx(fp):
                        if fp is None:
                            return None, None
                        if len(fp) == 4:
                            return int(fp[0]), int(fp[1])
                        return int(fp[0]), int(fp[1])

                    with open("pscands.1.ij", "a") as f_ij:
                        for fp in forced_points:
                            y, x = _forced_yx(fp)
                            last_id += 1
                            f_ij.write(f"{last_id} {y} {x}\n")
                            if len(fp) == 4:
                                survey_rows.append((float(fp[2]), float(fp[3])))
                    
                    # Also append to pscands.1.da and pscands.1.forced
                    if os.path.exists("pscands.1.da"):
                        with open("pscands.1.da", "a") as f_da:
                            with open("pscands.1.forced", "a") as f_forced:
                                for _ in forced_points:
                                    # Use a low D_A value (0.01) for forced points to ensure they are kept
                                    f_da.write("0.010000\n")
                                    # Mark as forced point (1)
                                    f_forced.write("1\n")

                    if survey_rows:
                        with open(survey_ll_path, "w") as fs:
                            for slon, slat in survey_rows:
                                fs.write(f"{slon} {slat}\n")

                    n_final_ij = self._count_pscands_ij(Path("pscands.1.ij"))
                    msg2 = f"      -> {patch_name}: {n_final_ij} candidates in pscands.1.ij after appending forced points"
                    print(msg2)
                    self.logger.info(msg2)
                    
                    # Log the addition to the main log file
                    if self.log_file:
                        try:
                            with open(self.log_file, "a") as f_log:
                                f_log.write(f"\n--- FORCED POINTS ---\n")
                                f_log.write(f"Successfully appended {len(forced_points)} forced points (CR) to pscands.1.ij, pscands.1.da, and pscands.1.forced\n")
                                f_log.write(f"---------------------\n\n")
                        except Exception:
                            pass
                    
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
                patch_names = [line.strip() for line in f if line.strip()]
                patches = [f"{str(self.work_dir)}/process/{p}" for p in patch_names]
        except FileNotFoundError:
            self.logger.error(f"Patch list file {patch_list_file} not found")
            return False

        # Gather forced points for each patch
        forced_points_list = [self.forced_points_dict.get(p) for p in patch_names]

        # Set number of cores to use
        if num_cores is None:
            num_cores = self.num_cores
        else:
            num_cores = min(num_cores, self.num_cores)
            
        # Create a list of tuples for starmap
        patch_args = []
        for i, patch in enumerate(patches):
            patch_args.append((
                patch,
                self.dophase,
                self.dolonlat,
                self.dodem,
                self.docands,
                self.precision,
                self.byteswap,
                self.maskfile,
                forced_points_list[i]
            ))
            
        # Process patches in parallel
        with multiprocessing.Pool(processes=num_cores) as pool:
            results = pool.starmap(self.process_patch, patch_args)
                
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