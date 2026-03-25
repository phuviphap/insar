import os
import sys
import numpy as np
import glob
import rasterio
from rasterio.transform import xy

class PSLonLat:
    def __init__(self, parm_file, ij_file=None, ll_file=None, log_file=None, coreg_dir=None):
        """
        Initialize PS LonLat extraction
        
        Args:
            parm_file (str): Path to parameter file containing width and length info
            ij_file (str, optional): Path to PS candidate locations file. Defaults to 'pscands.1.ij'
            ll_file (str, optional): Path to output lon/lat file. Defaults to 'pscands.1.ll'
            log_file (str, optional): Path to log file. If None, no logging will be performed.
            coreg_dir (str, optional): Path to coreg directory. If None, will try to find it automatically.
        """
        self.parm_file = parm_file
        self.ij_file = ij_file or 'pscands.1.ij'
        self.ll_file = ll_file or 'pscands.1.ll'
        self.log_file = log_file
        self.coreg_dir = coreg_dir

        # Initialize variables
        self.length = None
        self.width = None
        self.transform = None

    def _log(self, message, level="INFO"):
        """Write message to log file with timestamp"""
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(f"{message}\n")
            
    def read_parm_file(self):
        """Read parameter file to get width and length"""
        try:
            with open(self.parm_file, 'r') as f:
                # Read width
                self.width = int(f.readline().strip())

            # Read length from len.txt in the same directory as parm_file
            parm_dir = os.path.split(self.parm_file)[0]
            len_file = os.path.join(parm_dir, 'len.txt')
            if os.path.exists(len_file):
                with open(len_file, 'r') as f:
                    self.length = int(f.readline().strip())
            else:
                # Try parent directory
                parent_len_file = os.path.join(os.path.dirname(parm_dir), 'len.txt')
                if os.path.exists(parent_len_file):
                    with open(parent_len_file, 'r') as f:
                        self.length = int(f.readline().strip())
                else:
                    raise FileNotFoundError(f"Could not find len.txt in {parm_dir} or parent directory")
                
        except Exception as e:
            self._log(f"Error reading parameter file: {str(e)}", "ERROR")
            sys.exit(1)
            
    def read_ps_candidates(self):
        """Read PS candidate locations from input file"""
        try:
            # Read PS candidate locations (format: pscid, row, col, where row/col are 1-based)
            ps_data = np.loadtxt(self.ij_file, dtype=int)
            return ps_data
        except Exception as e:
            self._log(f"Error reading PS candidate file: {str(e)}", "ERROR")
            sys.exit(1)
    
    def find_coreg_transform(self):
        """Find and read transform from first coreg output"""
        try:
            # If coreg_dir is not provided, try to find it automatically
            if self.coreg_dir is None:
                # Try to find coreg directory relative to parm_file
                parm_dir = os.path.abspath(os.path.dirname(self.parm_file))
                # Go up to find process/coreg
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(parm_dir)))
                coreg_base = os.path.join(base_dir, "process", "coreg")
            else:
                coreg_base = self.coreg_dir
            
            # Look for part* directories or direct coreg folders with *_TC.data
            # First try recursive search for *_TC.data folders (as in notebook)
            coreg_folders = sorted(glob.glob(os.path.join(coreg_base, "**", "*_TC.data"), recursive=True))
            
            if not coreg_folders:
                # Try alternative: look for any folder with .data extension
                coreg_folders = glob.glob(os.path.join(coreg_base, "*", "*.data"), recursive=True)
                if not coreg_folders:
                    # Try part* directories
                    part_dirs = glob.glob(os.path.join(coreg_base, "part*"))
                    if part_dirs:
                        for d in part_dirs:
                            folders = glob.glob(os.path.join(d, "*_TC.data"))
                            if folders:
                                coreg_folders.extend(folders)
            
            # Search for georeferenced files in coreg folders
            for dfolder in sorted(coreg_folders):
                # Check if dfolder is a file or directory
                if os.path.isfile(dfolder):
                    dfolder = os.path.dirname(dfolder)
                
                # Look for i*.img, *.tif, *.vrt files
                i_candidates = glob.glob(os.path.join(dfolder, "i*.img"))
                if not i_candidates:
                    # Try parent directory
                    parent_dir = os.path.dirname(dfolder) if os.path.isdir(dfolder) else dfolder
                    i_candidates = glob.glob(os.path.join(parent_dir, "i*.img"))
                
                for i_file in i_candidates:
                    # Try different extensions
                    possible_meta = [
                        i_file.replace('.img', '.tif'),
                        i_file.replace('.img', '.vrt'),
                        i_file
                    ]
                    
                    for meta_path in possible_meta:
                        if os.path.exists(meta_path):
                            try:
                                with rasterio.open(meta_path) as src:
                                    transform = src.transform
                                    if transform is not None:
                                        self.transform = transform
                                        self._log(f"Found transform from: {meta_path}")
                                        return True
                            except Exception as e:
                                self._log(f"Error reading {meta_path}: {str(e)}", "WARNING")
                                continue
                
                # Also try direct tif/vrt/img files in the folder
                for ext in ['*.tif', '*.vrt', '*.img']:
                    candidates = glob.glob(os.path.join(dfolder, ext))
                    for candidate in candidates:
                        try:
                            with rasterio.open(candidate) as src:
                                transform = src.transform
                                if transform is not None:
                                    self.transform = transform
                                    self._log(f"Found transform from: {candidate}")
                                    return True
                        except Exception:
                            continue
            
            raise RuntimeError("Could not find a georeferenced file (.tif, .vrt, .img with transform) in coreg directories!")
            
        except Exception as e:
            self._log(f"Error finding coreg transform: {str(e)}", "ERROR")
            sys.exit(1)
    
    def build_lonlat_grid(self):
        """Build lon/lat grid from pixel grid using transform"""
        try:
            # Build pixel grid from self.length and self.width
            rows = np.arange(self.length)
            cols = np.arange(self.width)
            grid_rows, grid_cols = np.meshgrid(rows, cols, indexing='ij')
            
            # Apply transform to convert pixel grid to lon-lat grid
            flat_rows = grid_rows.ravel()
            flat_cols = grid_cols.ravel()
            xs, ys = xy(self.transform, flat_rows, flat_cols)
            
            # Reshape to 2D arrays
            lon_grid = np.array(xs).reshape(grid_rows.shape)
            lat_grid = np.array(ys).reshape(grid_rows.shape)
            
            return lon_grid, lat_grid
            
        except Exception as e:
            self._log(f"Error building lon/lat grid: {str(e)}", "ERROR")
            sys.exit(1)
            
            
    def extract_lonlat(self):
        """Extract lon/lat values for PS candidates"""
        # Read parameter file
        self.read_parm_file()
        self._log(f"Width: {self.width}")
        self._log(f"Length: {self.length}")
        
        # Find transform from coreg output
        self.find_coreg_transform()
        
        # Build lon/lat grid
        lon_grid, lat_grid = self.build_lonlat_grid()
        
        # Read PS candidates
        ps_data = self.read_ps_candidates()
        
        # Extract lon/lat values for each PS candidate
        lonlat_values = []
        for i, row in enumerate(ps_data):
            # Handle different input formats
            if len(row) >= 3:
                pscid = row[0]
                y = row[1]  # 1-based row
                x = row[2]  # 1-based col
            elif len(row) == 2:
                pscid = i + 1
                y = row[0]  # 1-based row
                x = row[1]  # 1-based col
            else:
                self._log(f"Unexpected row format: {row}", "WARNING")
                continue
            
            # Convert to 0-based indexing for array access
            y_idx = y - 1
            x_idx = x - 1
            
            # Check bounds
            if y_idx < 0 or y_idx >= self.length or x_idx < 0 or x_idx >= self.width:
                self._log(f"PS candidate {pscid} out of bounds: row={y}, col={x}", "WARNING")
                lonlat_values.append([np.nan, np.nan])
                continue
            
            # Get lon/lat values from grid
            lon = lon_grid[y_idx, x_idx]
            lat = lat_grid[y_idx, x_idx]
            
            lonlat_values.append([lon, lat])
            
            # Print progress every 100,000 candidates
            if pscid % 100000 == 0:
                self._log(f"{pscid} PS candidates processed")
                
        return np.array(lonlat_values)
    
    def write_output(self, lonlat_values):
        """Write lon/lat values to output file"""
        try:
            # Write lon/lat values directly
            with open(self.ll_file, 'w') as f:
                # Write each lon/lat pair on a new line
                for lon, lat in lonlat_values:
                    f.write(f"{float(lon):.16f} {float(lat):.16f}\n")
            self._log(f"Successfully wrote lon/lat values to {self.ll_file}")
        except Exception as e:
            self._log(f"Error writing output file: {str(e)}", "ERROR")
            sys.exit(1)
            
    def run(self):
        """Main execution method"""
        self._log(f"Processing PS candidates from {self.ij_file}")
        
        # Extract lon/lat values
        lonlat_values = self.extract_lonlat()
        
        # Write output
        self.write_output(lonlat_values)

def main():
    if len(sys.argv) < 2:
        print("Usage: psclonlat.py parmfile [pscands.1.ij] [pscands.1.ll]")
        print("\nInput parameters:")
        print("  parmfile   (input)  width of lon/lat files (range bins)")
        print("                      name of lon file (float)")
        print("                      name of lat file (float)")
        print("  pscands.1.ij (input)  location of permanent scatterer candidates")
        print("  pscands.1.ll (output) lon/lat of permanent scatterer candidates")
        sys.exit(1)
        
    parm_file = sys.argv[1]
    ij_file = sys.argv[2] if len(sys.argv) > 2 else None
    ll_file = sys.argv[3] if len(sys.argv) > 3 else None
    
    ps_lonlat = PSLonLat(parm_file, ij_file, ll_file)
    ps_lonlat.run()

if __name__ == "__main__":
    main() 