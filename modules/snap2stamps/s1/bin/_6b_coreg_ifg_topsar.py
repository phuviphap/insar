#type:ignore
import os
import shutil
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
import rasterio.errors

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
s1_graphs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "graphs")) + os.sep
from config.parser import ConfigParser

warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)

class ImageTiler:
    """Split large SAR images into smaller tiles with overlap using SNAP GPT."""

    def __init__(self, project_name="default"):
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        
    def prepare_folder(self):
        for folder in [self.config["project_definition"]["coreg_folder"], self.config["project_definition"]["ifg_folder"]]:
            if not os.path.exists(folder):
                os.makedirs(folder)
        

    def get_raster_dimensions(self, dim_file):
        """Return (width, height) from a BEAM-DIMAP .dim file. Fallback to reading .img if needed."""
        try:
            tree = ET.parse(dim_file)
            root = tree.getroot()
            w_node = root.find(".//NCOLS")
            h_node = root.find(".//NROWS")
            if w_node is not None and h_node is not None:
                return int(float(w_node.text)), int(float(h_node.text))
        except Exception:
            pass
        # Fallback: read first .img inside sibling .data folder
        data_dir = dim_file.replace('.dim', '.data')
        if os.path.isdir(data_dir):
            for fname in os.listdir(data_dir):
                if fname.endswith('.img'):
                    try:
                        with rasterio.open(os.path.join(data_dir, fname)) as src:
                            return src.width, src.height
                    except Exception:
                        continue
        raise RuntimeError(f"Cannot read raster dimensions for {dim_file}")

    def _list_dim_files(self, folder_path):
        return [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.dim')]

    def _delete_product(self, dim_path):
        try:
            shutil.rmtree(dim_path.replace('.dim', '.data'), ignore_errors=True)
        except Exception:
            pass
        try:
            if os.path.exists(dim_path):
                os.remove(dim_path)
        except Exception:
            pass

    def _most_common_size(self, size_list):
        counts = {}
        for size in size_list:
            counts[size] = counts.get(size, 0) + 1
        # Return size with max frequency
        return max(counts, key=counts.get) if counts else None

    def prune_uncommon_dimensions(self):
        """Keep only products that share the common (width,height) across coreg and ifg; delete others."""
        coreg_folder = self.config["project_definition"]["coreg_folder"]
        ifg_folder = self.config["project_definition"]["ifg_folder"]
        coreg_dims = self._list_dim_files(coreg_folder) if os.path.isdir(coreg_folder) else []
        ifg_dims = self._list_dim_files(ifg_folder) if os.path.isdir(ifg_folder) else []
        all_dims = coreg_dims + ifg_dims
        sizes = []
        for d in all_dims:
            try:
                sizes.append(self.get_raster_dimensions(d))
            except Exception:
                continue
        common_size = self._most_common_size(sizes)
        if common_size is None:
            return []
        kept = []
        for d in all_dims:
            try:
                sz = self.get_raster_dimensions(d)
                if sz == common_size:
                    kept.append(d)
                else:
                    self._delete_product(d)
            except Exception:
                self._delete_product(d)
        return kept

    def _compute_tiles_one_axis(self, total_length, overlap_ratio=0.2, min_tile_size=1000):
        """Compute optimal number of tiles along one axis with given overlap ratio.
        Returns list of (start, end) windows that fully cover the axis.

        The algorithm determines the number of tiles needed to achieve the desired overlap
        while ensuring full coverage and reasonable tile sizes.
        """
        if total_length <= min_tile_size:
            # Image is too small for tiling, return single tile
            return [(0, total_length)]

        # Calculate maximum tile size that allows for the desired overlap
        # We want tiles to overlap by exactly overlap_ratio
        # For N tiles, we have N-1 overlaps
        # Total coverage = N * tile_size - (N-1) * overlap_size = total_length
        # overlap_size = overlap_ratio * tile_size
        # So: N * tile_size - (N-1) * overlap_ratio * tile_size = total_length
        # tile_size * (N - (N-1) * overlap_ratio) = total_length
        # tile_size = total_length / (N - (N-1) * overlap_ratio)

        # Rearranging: N * tile_size * (1 - overlap_ratio) + tile_size * overlap_ratio = total_length
        # tile_size * (N * (1 - overlap_ratio) + overlap_ratio) = total_length
        # tile_size = total_length / (N * (1 - overlap_ratio) + overlap_ratio)

        # We want to maximize tile size (minimize N) while ensuring tile_size >= min_tile_size
        # Start with N=2 and increase until tile_size >= min_tile_size

        n_tiles = 2
        while True:
            # Calculate tile size for current N
            numerator = total_length
            denominator = n_tiles * (1 - overlap_ratio) + overlap_ratio

            if denominator <= 0:
                # Edge case: overlap_ratio = 1.0, infinite overlap
                tile_size = total_length // n_tiles
            else:
                tile_size = int(np.ceil(numerator / denominator))

            if tile_size >= min_tile_size or n_tiles >= 10:  # Limit to prevent too many tiles
                break

            n_tiles += 1

        print(f"   -> Using {n_tiles} tiles with {overlap_ratio:.1%} overlap (tile_size ≈ {tile_size})")

        # Now compute the actual windows
        overlap_size = int(tile_size * overlap_ratio)

        windows = []
        for i in range(n_tiles):
            if i == 0:
                # First tile starts at 0
                start = 0
                end = min(tile_size, total_length)
            elif i == n_tiles - 1:
                # Last tile ends at total_length
                end = total_length
                start = max(0, end - tile_size)
            else:
                # Middle tiles: start at previous end minus overlap
                prev_end = windows[-1][1]
                start = max(0, prev_end - overlap_size)
                end = min(total_length, start + tile_size)

            windows.append((start, end))

        return windows

    def _render_and_run_subset(self, input_dim, out_suffix_idx, x0, y0, x1, y1):
        template_xml = os.path.join(s1_graphs_dir, 'tosubset.xml')
        graph2run = os.path.join(s1_graphs_dir, 'tosubset2run.xml')
        with open(template_xml, 'r') as f:
            filedata = f.read()

        # Determine output folder and create part subfolder
        input_dir = os.path.dirname(input_dim)
        part_folder = f"part{out_suffix_idx}"
        output_dir = os.path.join(input_dir, part_folder)

        # Create the part subfolder if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Prepare output filename in the part subfolder
        base_filename = os.path.splitext(os.path.basename(input_dim))[0]
        output_path = os.path.join(output_dir, f"{base_filename}.dim")

        region_str = f"{x0},{y0},{x1},{y1}"
        filedata = filedata.replace('INPUT', input_dim)
        filedata = filedata.replace('OUTPUT', output_path)
        filedata = filedata.replace('SUBSETREGION', region_str)
        with open(graph2run, 'w') as f:
            f.write(filedata)
        args = [self.config["snap_gpt"]["gptbin_path"], graph2run, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        stdout = process.communicate()[0]
        print('SNAP STDOUT:{}'.format(stdout))
        if process.returncode != 0:
            raise RuntimeError(f"SNAP GPT failed for tile {out_suffix_idx} of {os.path.basename(input_dim)}")

    def _tiles_already_exist(self, input_dim):
        """Check if tiles already exist for the given input file."""
        import glob
        input_dir = os.path.dirname(input_dim)
        base_filename = os.path.splitext(os.path.basename(input_dim))[0]

        # Look for any existing part folders for this file
        part_pattern = os.path.join(input_dir, "part*", f"{base_filename}.dim")
        existing_parts = glob.glob(part_pattern)

        # If any tiles exist, assume tiling is complete (simplified check for dynamic tiling)
        return len(existing_parts) > 0

    def _save_tile_regions(self, dim_path, width, height, overlap_ratio):
        """Save tile regions to pixel_regions.txt for use during merging."""
        import os

        # Determine split orientation
        split_by_cols = width > height

        # Compute tile windows
        if split_by_cols:
            wins = self._compute_tiles_one_axis(width, overlap_ratio=overlap_ratio)
        else:
            wins = self._compute_tiles_one_axis(height, overlap_ratio=overlap_ratio)

        # Get base filename for this product
        base_filename = os.path.splitext(os.path.basename(dim_path))[0]

        # Save regions to file in the data folder (fresh file each run)
        data_dir = self.config["project_definition"]["data_folder"]
        regions_file = os.path.join(data_dir, "pixel_regions.txt")

        # Write fresh PART regions (empty file each time)
        with open(regions_file, 'w') as f:
            for idx, win in enumerate(wins, start=1):
                part_name = f"PART{idx}"
                if split_by_cols:
                    # Splitting by columns (width): start_line, end_line, start_col, end_col
                    start_col, end_col = win
                    f.write(f"{part_name}: 0,{height},{start_col},{end_col}\n")
                else:
                    # Splitting by rows (height): start_line, end_line, start_col, end_col
                    start_line, end_line = win
                    f.write(f"{part_name}: {start_line},{end_line},0,{width}\n")

        print(f"Saved tile regions to data folder: {regions_file} (ensuring uniqueness)")

    def process(self, overlap_ratio=0.2):
        """Split each .dim in process/coreg and process/ifg into tiles using SNAP Subset graph.

        - Keeps only products with common dimensions, deletes others
        - Automatically determines optimal number of tiles based on overlap_ratio
        - Splits along longer axis with computed number of tiles
        - Saves tiles in subfolders: part1/, part2/, etc.
        - Saves tile regions to data/pixel_regions.txt for merging
        - Skips processing if tiles already exist
        """
        # Prune uncommon sizes first and get kept files
        kept = self.prune_uncommon_dimensions()
        for dim_path in sorted(kept):
            # Check if tiles already exist (simplified check)
            if self._tiles_already_exist(dim_path):
                print(f"Skip {os.path.basename(dim_path)}: tiles already exist")
                continue

            try:
                width, height = self.get_raster_dimensions(dim_path)
            except Exception as e:
                print(f"Skip {os.path.basename(dim_path)}: cannot read dims ({e})")
                continue

            # Save tile regions for this file
            self._save_tile_regions(dim_path, width, height, overlap_ratio)

            # Determine split orientation
            split_by_cols = width > height
            if split_by_cols:
                wins = self._compute_tiles_one_axis(width, overlap_ratio=overlap_ratio)
                for idx, (x0, x1) in enumerate(wins, start=1):
                    self._render_and_run_subset(dim_path, idx, x0, 0, x1, height)
            else:
                wins = self._compute_tiles_one_axis(height, overlap_ratio=overlap_ratio)
                for idx, (y0, y1) in enumerate(wins, start=1):
                    self._render_and_run_subset(dim_path, idx, 0, y0, width, y1)
    
if __name__ == "__main__":
    # Split tiles for existing coreg/ifg products with 40% overlap (optimal tile count determined automatically)
    ImageTiler(project_name="default").process(overlap_ratio=0.4)


