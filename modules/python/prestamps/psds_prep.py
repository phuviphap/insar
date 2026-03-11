import glob
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.append(project_path)

from modules.python.prestamps.extract_pixels import MTExtractCands
from modules.python.prestamps.ps_parms import Parms
from config.parser import ConfigParser


class PSDS_Prep:
    def __init__(self, master_date, data_dir, da_thresh=None, rg_patches=1, az_patches=1, 
                 rg_overlap=50, az_overlap=50, maskfile=None, project_name="default"):
        """
        Initialize PSDS preparation class
        
        Args:
            master_date (str): Master date in YYYYMMDD format
            data_dir (str): Data directory path
            da_thresh (float): Amplitude dispersion threshold (default: 0.4 for PS, 0.6 for SB)
            rg_patches (int): Number of patches in range (default: 1)
            az_patches (int): Number of patches in azimuth (default: 1)
            rg_overlap (int): Overlapping pixels between patches in range (default: 50)
            az_overlap (int): Overlapping pixels between patches in azimuth (default: 50)
            maskfile (str): Optional mask file path
        """
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        if platform.system() == "Linux":
            self.calamp_path = Path(os.path.join(project_path, "modules/python/prestamps/calamp"))
            os.system(f"chmod +x {self.calamp_path}")
        else:
            self.calamp_path = Path(os.path.join(project_path, "modules/python/prestamps/calamp.exe"))

        self.master_date = master_date
        self.data_dir = Path(data_dir.replace('\\', '/'))
        self.rg_patches = int(rg_patches)
        self.az_patches = int(az_patches)
        self.rg_overlap = int(rg_overlap)
        self.az_overlap = int(az_overlap)
        self.maskfile = maskfile
        self.work_dir = self.data_dir
        
        # Set up log file
        if "PART" in str(self.work_dir) or self.work_dir.name == 'raw':
            self.work_dir = self.work_dir.parent
        log_dir = self.work_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f"psds_prep_{timestamp}.log")
        
        # Check if small baseline processing
        self.sb_flag = (self.data_dir / "SMALL_BASELINES").exists()
        
        # Set default da_thresh based on processing type
        if da_thresh is None:
            self.da_thresh = 0.6 if self.sb_flag else 0.4
        else:
            self.da_thresh = da_thresh
            
        # Initialize other attributes
        self.width = None
        self.length = None
        self.rsc_file = None

        os.makedirs(self.work_dir / "input", exist_ok=True)
        
    def find_rsc_file(self):
        """Find the RSC file based on processing type"""
        # Determine base path for file searches
        str_data_dir = str(self.data_dir).replace('\\', '/')
        if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
            # PART folder case or raw folder: data_dir is already the raw folder
            base_path = self.data_dir
            raw_prefix = ""
        else:
            # Normal case: data_dir is parent of raw folder
            base_path = self.data_dir
            raw_prefix = "raw/"

        # Check if we have PART directories (tiling)
        self.part_dirs = glob.glob(os.path.dirname(os.path.dirname(os.path.dirname(base_path))) + "/process/coreg/part*")
        if self.part_dirs:
            # When tiling is used, expand search to include more patterns
            print(f"-> Found {len(self.part_dirs)} PART directories, using expanded search for .par files")
            # Try broader search patterns for tiling
            all_par_files = [str(base_path) + "/rslc/" + f for f in os.listdir(base_path / "rslc") if f.endswith(".par")]
            master_par_files = [f for f in all_par_files if self.master_date in str(f)]
            if master_par_files:
                self.rsc_file = str(master_par_files[0]).replace('\\', '/')
                return

        # Original search for .par files
        if self.sb_flag:
            rsc_files = list(base_path.glob(f"{raw_prefix}SMALL_BASELINES/*/{self.master_date}.*slc.par"))
            if rsc_files:
                self.rsc_file = str(rsc_files[-1]).replace('\\', '/')
        else:
            rsc_files = list(base_path.glob(f"{raw_prefix}*slc/{self.master_date}.*slc.par"))
            if rsc_files:
                self.rsc_file = str(rsc_files[0]).replace('\\', '/')

        if not self.rsc_file:
            raise FileNotFoundError("Could not find RSC file")
            
    def get_dimensions(self):
        """Get width and length from RSC file"""
        with open(self.rsc_file, 'r') as f:
            for line in f:
                if 'range_samples' in line:
                    self.width = int(line.split()[1])
                elif 'azimuth_lines' in line:
                    self.length = int(line.split()[1])
                    
        if not self.width or not self.length:
            raise ValueError("Could not determine image dimensions from RSC file")
            
    def create_patches(self):
        """Create patch directories and configuration files"""
        os.makedirs(self.work_dir / "process", exist_ok=True)
        width_p = self.width // self.rg_patches
        length_p = self.length // self.az_patches
        
        # Remove existing patch directories
        for patch_dir in self.work_dir.glob("process/PATCH_*"):
            if patch_dir.is_dir():
                import shutil
                shutil.rmtree(patch_dir)
                
        # Create patch list file
        with open(self.work_dir / "input/patch.list", 'w') as f:
            pass
            
        patch_num = 0
        for irg in range(self.rg_patches):
            for iaz in range(self.az_patches):
                patch_num += 1
                
                # Calculate patch boundaries
                start_rg1 = width_p * irg + 1
                start_rg = max(1, start_rg1 - self.rg_overlap)
                end_rg1 = width_p * (irg + 1)
                end_rg = min(self.width, end_rg1 + self.rg_overlap)
                
                start_az1 = length_p * iaz + 1
                start_az = max(1, start_az1 - self.az_overlap)
                end_az1 = length_p * (iaz + 1)
                end_az = min(self.length, end_az1 + self.az_overlap)
                
                # Create patch directory
                patch_dir = self.work_dir / f"process/PATCH_{patch_num}"
                patch_dir.mkdir(exist_ok=True)
                
                # Write patch configuration files
                with open(self.work_dir / "input" / "patch.in", 'w') as f:
                    f.write(f"{start_rg}\n{end_rg}\n{start_az}\n{end_az}\n")
                    
                with open(self.work_dir / "input" / "patch_noover.in", 'w') as f:
                    f.write(f"{start_rg1}\n{end_rg1}\n{start_az1}\n{end_az1}\n")
                    
                with open(self.work_dir / "input" / "patch.list", 'a') as f:
                    f.write(f"PATCH_{patch_num}\n")
                    
    def prepare_psds_files(self):
        """Prepare PSDs files for processing"""
        # Determine base path for file searches
        str_data_dir = str(self.data_dir).replace('\\', '/')
        if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
            # PART folder case or raw folder: data_dir is already the raw folder
            base_path = self.data_dir
            raw_prefix = ""
        else:
            # Normal case: data_dir is parent of raw folder
            base_path = self.data_dir
            raw_prefix = "raw/"

        # Write width to pscphase.in
        with open(self.work_dir / "input" / "pscphase.in", 'w') as f:
            f.write(f"{self.width}\n")
            if self.sb_flag:
                psds_files = list(base_path.glob(f"{raw_prefix}SMALL_BASELINES/*/*.psds"))
            else:
                psds_files = list(base_path.glob(f"{raw_prefix}diff0/*.psds"))
            psds_files = list(sorted(psds_files, key = lambda x: int(x.stem.split('_')[-1])))
            for psds_file in psds_files:
                psds_file = str(psds_file).replace('\\', '/')
                if platform.system() == "Linux":
                    f.write(f"{psds_file}\n")
                else:
                    f.write("    "+psds_file+"\n")

        # Write width to pscdem.in
        with open(self.work_dir / "input" / "pscdem.in", 'w') as f:
            f.write(f"{self.width}\n")
            dem_files = list(base_path.glob(f"{raw_prefix}geo/*dem.rdc"))
            for dem_file in dem_files:
                dem_file = str(dem_file).replace('\\', '/')
                f.write(f"{dem_file}\n")

        # Write width to psclonlat.in
        with open(self.work_dir / "input" / "psclonlat.in", 'w') as f:
            f.write(f"{self.width}\n")
            lon_files = list(base_path.glob(f"{raw_prefix}geo/*.lon"))
            lat_files = list(base_path.glob(f"{raw_prefix}geo/*.lat"))
            for lon_file in lon_files:
                lon_file = str(lon_file).replace('\\', '/')
                f.write(f"{lon_file}\n")
            for lat_file in lat_files:
                lat_file = str(lat_file).replace('\\', '/')
                f.write(f"{lat_file}\n")
        
                
    def run(self):
        """Main execution method"""
        # try:
        start_time = time.time()
        self.find_rsc_file()
        self.get_dimensions()
        
        # Write processor type
        with open(self.work_dir / "input" / "processor.txt", 'w') as f:
            f.write("snap\n")

        # Write initial parameters
        parms = Parms(self.project_name, self.work_dir)
        parms.initialize()

        # Calibrate amplitudes
        selfile = self.work_dir / "input" / "selsbc.in" if self.sb_flag else self.work_dir / "input" / "selpsc.in"
        if os.path.exists(selfile):
            os.remove(selfile)

        # Determine base path for file searches
        str_data_dir = str(self.data_dir).replace('\\', '/')
        if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
            # PART folder case or raw folder: data_dir is already the raw folder
            base_path = str(self.data_dir)
            raw_prefix = ""
        else:
            # Normal case: data_dir is parent of raw folder
            base_path = str(self.data_dir)
            raw_prefix = "raw/"

        with open(self.work_dir / "input" / "calamp.in", 'w') as f:
            for file in glob.glob(f"{base_path}/{raw_prefix}*slc/*.psar"):
                file = file.replace('\\', '/')
                if os.path.exists(os.path.join(self.work_dir, "corrupted_slc.txt")):
                    with open(os.path.join(self.work_dir, "corrupted_slc.txt"), "r") as f2:
                        corrupted_file = f2.read().split('\n')[0]
                        if corrupted_file in file:
                            file = file.replace(corrupted_file, corrupted_file.replace('.psar', '.rslc'))
                f.write(f"{file}\n")
        command = f"{self.calamp_path} {self.work_dir}/input/calamp.in {self.width} {self.work_dir}/input/calamp.out f 1 {self.maskfile}"
        
        # Run calamp and log its output
        with open(self.log_file, 'w') as log:
            log.write(f"=== Running calamp command ===\n")
            log.write(f"Command: {command}\n\n")
            log.write("Output:\n")
            try:
                # Use subprocess.run instead of Popen for better control
                process = subprocess.run(
                    command,
                    shell=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                    check=False,  # Don't raise exception on non-zero return code
                    creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
                )
                
                if process.stdout:
                    log.write(process.stdout)
                if process.stderr:
                    log.write(f"\nErrors/Warnings:\n{process.stderr}")
                log.write(f"\nReturn code: {process.returncode}\n")
                
                if process.returncode != 0:
                    print(f"Error: calamp failed with return code {process.returncode}")
                    print(f"Check log file for details: {self.log_file}")
                    sys.exit(1)
                    
            except Exception as e:
                error_msg = f"Error executing calamp command: {str(e)}"
                print(error_msg)
                log.write(f"\n{error_msg}\n")
                sys.exit(1)
            
        # Write dimensions to files
        with open(self.work_dir / "input/width.txt", 'w') as f:
            f.write(f"{self.width}\n")
        with open(self.work_dir / "input/len.txt", 'w') as f:
            f.write(f"{self.length}\n")
        with open(self.work_dir / "input/rsc.txt", 'w') as f:
            f.write(f"{self.rsc_file}\n")
        with open(self.work_dir / selfile, 'w') as f:
            f.write(f"{self.da_thresh}\n")
            f.write(f"{self.width}\n")
            with open(self.work_dir / "input/calamp.out", 'r') as f2:
                for line in f2.readlines():
                    if platform.system() == "Linux":
                        f.write(line)
                    else:
                        f.write("         " + line)
            
        self.create_patches()
        self.prepare_psds_files()
        
        print(f"-> Processing {self.rg_patches} patch(es) in range and {self.az_patches} in azimuth")
        print(f"-> Amplitude Dispersion Threshold: {self.da_thresh}")

        # Run mt_extract_cands
        print("-> Extracting candidate PS pixels...")
        mt_extract_cands = MTExtractCands(self.project_name, self.work_dir)
        mt_extract_cands.run()

        end_time = time.time()
        print(f"-> Total preparation time: {(end_time - start_time)/60:.2f} minutes")
            
        # except Exception as e:
        #     print(f"Error: {str(e)}")
        #     sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: psds_prep.py project_name yyyymmdd datadir da_thresh [rg_patches az_patches rg_overlap az_overlap maskfile]")
        print("    project_name = project name")
        print("    yyyymmdd                 = master date")
        print("    datadir                  = data directory (with expected structure)")
        print("    da_thresh                = (delta) amplitude dispersion threshold")
        print("                                typical values: 0.4 for PS, 0.6 for SB")
        print("    rg_patches (default 1)   = number of patches in range")
        print("    az_patches (default 1)   = number of patches in azimuth")
        print("    rg_overlap (default 50)  = overlapping pixels between patches in range")
        print("    az_overlap (default 50) = overlapping pixels between patches in azimuth")
        print("    maskfile (optional) char file, same dimensions as slcs, 0 to include, 1 otherwise")
        
        sys.exit(4)
        
    project_name = sys.argv[1]
    master_date = sys.argv[2]
    data_dir = sys.argv[3]
    da_thresh = float(sys.argv[4]) if len(sys.argv) > 4 else None
    rg_patches = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    az_patches = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    rg_overlap = int(sys.argv[7]) if len(sys.argv) > 7 else 50
    az_overlap = int(sys.argv[8]) if len(sys.argv) > 8 else 50
    maskfile = sys.argv[9] if len(sys.argv) > 9 else None
    prep = PSDS_Prep(master_date, data_dir, da_thresh, rg_patches, az_patches, 
                     rg_overlap, az_overlap, maskfile, project_name)
    prep.run()