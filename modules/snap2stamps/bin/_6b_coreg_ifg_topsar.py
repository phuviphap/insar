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

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)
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

    def _compute_tiles_one_axis(self, total_length, n_tiles=5, overlap_ratio=0.2):
        """Compute n_tiles windows along one axis with given overlap. Returns list of (start, end)."""
        # Derive tile length L so that coverage with overlap spans image
        denom = 1.0 + (n_tiles - 1) * (1.0 - overlap_ratio)
        L = int(np.ceil(total_length / denom))
        step = int(np.floor(L * (1.0 - overlap_ratio)))
        if step <= 0:
            step = max(1, L - 1)
        starts = [i * step for i in range(n_tiles)]
        windows = []
        for i, s in enumerate(starts):
            e = s + L
            if i == n_tiles - 1:
                e = total_length
                s = max(0, e - L)
            windows.append((max(0, min(s, total_length - 1)), max(1, min(e, total_length))))
        return windows

    def _render_and_run_subset(self, input_dim, out_suffix_idx, x0, y0, x1, y1):
        graphs_folder = self.config["project_definition"]["graphs_folder"]
        template_xml = os.path.join(graphs_folder, 'tosubset.xml')
        graph2run = os.path.join(graphs_folder, 'tosubset2run.xml')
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

    def _tiles_already_exist(self, input_dim, n_tiles):
        """Check if tiles already exist for the given input file."""
        input_dir = os.path.dirname(input_dim)
        base_filename = os.path.splitext(os.path.basename(input_dim))[0]

        # Check if all part folders exist and contain the expected files
        for tile_idx in range(1, n_tiles + 1):
            part_folder = f"part{tile_idx}"
            output_dir = os.path.join(input_dir, part_folder)
            expected_dim = os.path.join(output_dir, f"{base_filename}.dim")
            expected_data = os.path.join(output_dir, f"{base_filename}.data")

            if not (os.path.exists(expected_dim) and os.path.exists(expected_data)):
                return False
        return True

    def split_tiles(self, n_tiles=5, overlap_ratio=0.2):
        """Split each .dim in process/coreg and process/ifg into tiles using SNAP Subset graph.

        - Keeps only products with common dimensions, deletes others
        - Splits along longer axis with n_tiles and overlap_ratio
        - Saves tiles in subfolders: part1/, part2/, part3/, part4/, part5/
        - Skips processing if tiles already exist
        """
        # Prune uncommon sizes first and get kept files
        kept = self.prune_uncommon_dimensions()
        for dim_path in sorted(kept):
            # Check if tiles already exist
            if self._tiles_already_exist(dim_path, n_tiles):
                print(f"Skip {os.path.basename(dim_path)}: tiles already exist")
                continue

            try:
                width, height = self.get_raster_dimensions(dim_path)
            except Exception as e:
                print(f"Skip {os.path.basename(dim_path)}: cannot read dims ({e})")
                continue
            # Determine split orientation
            split_by_cols = width > height
            if split_by_cols:
                wins = self._compute_tiles_one_axis(width, n_tiles=n_tiles, overlap_ratio=overlap_ratio)
                for idx, (x0, x1) in enumerate(wins, start=1):
                    self._render_and_run_subset(dim_path, idx, x0, 0, x1, height)
            else:
                wins = self._compute_tiles_one_axis(height, n_tiles=n_tiles, overlap_ratio=overlap_ratio)
                for idx, (y0, y1) in enumerate(wins, start=1):
                    self._render_and_run_subset(dim_path, idx, 0, y0, width, y1)
    
if __name__ == "__main__":
    # Split tiles for existing coreg/ifg products into 5 tiles with 20% overlap
    ImageTiler(project_name="default").split_tiles(n_tiles=5, overlap_ratio=0.2)


