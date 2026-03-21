import os
import sys
import numpy as np

class PSCPhase:
    def __init__(self, parm_file, ij_file=None, ph_file=None, log_file=None):
        """
        Initialize PSCPhase extraction

        Args:
            parm_file (str): Path to parameter file containing width and ifg file paths
            ij_file (str, optional): Path to PS candidate locations file. Defaults to 'pscands.1.ij'
            ph_file (str, optional): Path to output phase file. Defaults to 'pscands.1.ph'
            log_file (str, optional): Path to log file. If None, no logging will be performed.
        """
        self.parm_file = parm_file
        self.ij_file = ij_file or 'pscands.1.ij'
        self.ph_file = ph_file or 'pscands.1.ph'
        self.log_file = log_file

        self.width = None
        self.ifg_filenames = []
        self.SUN_RASTER_MAGIC = 0x59a66a95

    def _log(self, message, level="INFO"):
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(f"{message}\n")

    def read_parm_file(self):
        try:
            with open(self.parm_file, 'r') as f:
                self.width = int(f.readline().strip())
                savepos = f.tell()
                num_files = 0
                while True:
                    line = f.readline()
                    if not line:
                        break
                    num_files += 1
                f.seek(savepos)
                self.ifg_filenames = [f.readline().strip() for _ in range(num_files)]
        except Exception as e:
            self._log(f"Error reading parameter file: {str(e)}", "ERROR")
            sys.exit(1)

    def read_ps_candidates(self):
        ij_list = []
        try:
            with open(self.ij_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        pscid, y, x = map(int, parts[:3])
                        ij_list.append((pscid, y, x))
            return ij_list
        except Exception as e:
            self._log(f"Error reading PS candidate file: {str(e)}", "ERROR")
            sys.exit(1)

    def run(self):
        self.read_parm_file()
        ij_list = self.read_ps_candidates()

        if not ij_list:
            open(self.ph_file, 'wb').close()
            return

        # Pre-compute flat pixel indices for all candidates (avoids per-pixel seeks)
        linear_idx = np.array([(y * self.width + x) for _, y, x in ij_list], dtype=np.int64)
        n_cands = len(linear_idx)

        with open(self.ph_file, 'wb') as out_f:
            for ifg_filename in self.ifg_filenames:
                if not os.path.exists(ifg_filename):
                    print(f"Error opening file {ifg_filename}")
                    sys.exit(1)

                # Detect Sun raster header
                offset = 0
                with open(ifg_filename, 'rb') as f:
                    header = f.read(4)
                    if len(header) == 4 and int.from_bytes(header, 'little') == self.SUN_RASTER_MAGIC:
                        print('sun raster file - skipping header')
                        offset = 32

                # Memory-map and view as (n_pixels, 8) byte array for vectorized extraction
                raw = np.memmap(ifg_filename, dtype=np.uint8, mode='r', offset=offset)
                n_pixels = len(raw) // 8
                chunks = raw[:n_pixels * 8].reshape(n_pixels, 8)

                # Clamp indices to valid range, then extract all candidates in one operation
                valid_idx = np.clip(linear_idx, 0, n_pixels - 1)
                out_f.write(chunks[valid_idx].tobytes())

def main():
    if len(sys.argv) < 2:
        print("Usage: pscphase.py parmfile [pscands.1.ij] [pscands.1.ph]")
        sys.exit(1)
    parm_file = sys.argv[1]
    ij_file = sys.argv[2] if len(sys.argv) > 2 else None
    ph_file = sys.argv[3] if len(sys.argv) > 3 else None
    psc_phase = PSCPhase(parm_file, ij_file, ph_file)
    psc_phase.run()

if __name__ == "__main__":
    main() 