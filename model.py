# type:ignore[reportMissingImports]

import glob
import json
import math
import os
import re
import subprocess
from datetime import datetime

from tqdm import tqdm

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings

import numpy as np
import rasterio
import tensorflow
from rasterio.errors import NotGeoreferencedWarning
from tensorflow.keras.layers import (
            Input, Conv2D, BatchNormalization, LeakyReLU, Dropout
        )
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Subtract

from config.parser import ConfigParser

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


class ModelTrainer:
    def __init__(self, project_name: str = None):
        super().__init__()
        # Use provided project_name or default to 'default'
        self.project_name = project_name if project_name else 'default'
        
        # Initialize default values
        self.config = None
        self.polygon = None
        self.snap_region = None
        self.subset_folder = None
        self.project_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Load project configuration
        self._load_project_config()
        
        # Load model parameters
        self._load_model_params()

    def _load_project_config(self):
        """Load project configuration from config.json"""
        try:
            config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config', 'config.json')
            self.config_parser = ConfigParser(config_path)
            self.config = self.config_parser.get_project_config(self.project_name)
            
            # Create polygon from aoi_bbox like in snap2stamps
            self.polygon = f"POLYGON (({self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_min']},{self.config['aoi_bbox']['lon_max']} {self.config['aoi_bbox']['lat_min']},{self.config['aoi_bbox']['lon_max']} {self.config['aoi_bbox']['lat_max']},{self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_max']},{self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_min']}))"
            
            # Create SNAP-compatible region format (x,y,width,height)
            lon_min = self.config['aoi_bbox']['lon_min']
            lat_min = self.config['aoi_bbox']['lat_min']
            lon_max = self.config['aoi_bbox']['lon_max']
            lat_max = self.config['aoi_bbox']['lat_max']
            width = lon_max - lon_min
            height = lat_max - lat_min
            self.snap_region = f"{lon_min},{lat_min},{width},{height}"
            
        except Exception as e:
            print(f"Warning: Could not load project config for '{self.project_name}': {e}")
            self.config = None
            self.polygon = None
            self.snap_region = None
            self.subset_folder = None

        # Session attributes set later during the pipeline
        self.is_complex_mode = False    # True when working with I/Q channels
        self.orig_C = None              # original complex channel count (master + slaves)
        self.patch_channels = None      # number of channels per patch (real-valued)
        self.tiles_padded_shapes = None # (C_real, H_pad, W_pad) for merging
        self.orig_hw = None             # (H_orig, W_orig) for merging
        self.stride = None              # stride used for patching
        self.model = None               # keras model

        # normalization params for channels (after complex->channels interleaving)
        self.norm_min = None   # shape (C_real,)
        self.norm_max = None   # shape (C_real,)

        # Optionally used by the old amplitude pipeline
        self.amp_nor_shape = None
        self.min_amp_log = None
        self.max_amp_log = None

        # Subset parameters
        self.subset_region = None  # [x0, y0, x1, y1] for subset region
        # self.subset_folder is set in _load_project_config, don't override it here

    # ---------------------------
    # Config / parameters
    # ---------------------------
    def _load_model_params(self):
        # Load model.json from project directory
        model_json_path = os.path.join(self.project_dir, 'model.json')
        with open(model_json_path, 'r') as f:
            model_params = json.load(f)

        self.control = model_params['control']
        self.params = model_params['params']

        self.ranging = self.params['range']
        self.ovlp_rate = self.params['ovlp_rate']
        self.patch_size = self.params['patch_size']
        self.epochs = self.params['epochs']
        self.batch_size = self.params['batch_size']
        self.learning_rate = self.params['learning_rate']
        self.patience = self.params['patience']
        self.restore_best_weights = self.params['restore_best_weights']

        print("Model parameters:")
        for key, value in self.params.items():
            print(f"   {key}: {value}")
        print(f"Model config loaded from: {model_json_path}")

    def create_subset(self):
        """
        Create subset of SAR data using SNAP GPT with tosubset.xml template.
        Uses polygon from project config (aoi_bbox) for subsetting.
        Subsets all master and slave data files and saves them to process/subset folder.
        """
        # Set subset folder from project config
        self.subset_folder = self.project_dir + '/process/subset'
        os.makedirs(self.subset_folder, exist_ok=True)

        # Check if subset folder is available
        if not self.subset_folder:
            print("No subset folder available. Skipping subset creation.")
            return
            
        if not self.polygon:
            print("No polygon available from project config. Skipping subset creation.")
            return
            
        print(f"Creating subset with polygon: {self.polygon}")
        print(f"Subset folder: {self.subset_folder}")
        
        # Get all DIM files to subset using project config paths
        master_folder = self.project_dir + '/data/master'
        slaves_folder = self.project_dir + '/data/slaves'
        
        master_files = glob.glob(f'{master_folder}/**/*.dim', recursive=True)
        slave_files = glob.glob(f'{slaves_folder}/**/*.dim', recursive=True)
        
        all_files = master_files + slave_files
        all_files = [f.replace('\\', '/') for f in all_files]
        
        if not all_files:
            print("No DIM files found for subsetting.")
            return
            
        print(f"   -> Found {len(all_files)} DIM files to subset")
        
        # Get SNAP GPT path from config or auto-detect
        gpt_path = self._get_gpt_path()
        if not gpt_path:
            print("SNAP GPT not found. Please install SNAP or specify gpt_path in config.")
            return
            
        # Process each file
        for i, dim_file in enumerate(tqdm(all_files, desc="Creating subsets")):
            try:
                self._subset_single_file(dim_file, gpt_path)
            except Exception as e:
                print(f"Error subsetting {dim_file}: {e}")
                continue
                
        print(f"Subset creation completed. Files saved to: {self.subset_folder}")

    def _get_gpt_path(self):
        """
        Get SNAP GPT executable path from config or try common locations.
        """
        # First try to get from config
        if self.config and 'snap_gpt' in self.config:
            gpt_path = self.config['snap_gpt'].get('gptbin_path')
            if gpt_path and os.path.exists(gpt_path):
                return gpt_path
        
        # Try common SNAP installation paths
        common_paths = [
            r"C:\Program Files\snap\bin\gpt.exe",
            r"C:\Users\{}\AppData\Local\snap\bin\gpt.exe".format(os.getenv('USERNAME', '')),
            "/opt/snap/bin/gpt",
            "/usr/local/snap/bin/gpt"
        ]
        
        for path in common_paths:
            if os.path.exists(path):
                return path
                
        # Check if gpt is in PATH
        try:
            result = subprocess.run(['gpt', '--version'], capture_output=True, text=True)
            if result.returncode == 0:
                return 'gpt'
        except:
            pass
            
        return None

    def _subset_single_file(self, input_dim, gpt_path):
        """
        Subset a single DIM file using SNAP GPT with tosubset.xml template.
        Uses polygon from project config for geographic subsetting.
        """
        # Load the tosubset.xml template from project config
        graphs_folder = self.project_dir + '/modules/snap2stamps/graphs'
        template_path = os.path.join(graphs_folder, 'tosubset_model.xml')
        if not os.path.exists(template_path):
            print(f"Template not found: {template_path}")
            return
            
        with open(template_path, 'r') as f:
            template_content = f.read()
            
        # Create output path in subset folder maintaining master/slaves structure
        # Determine if this is a master or slave file
        master_folder = self.project_dir + '/data/master'
        slaves_folder = self.project_dir + '/data/slaves'
        
        if input_dim.startswith(master_folder):
            # This is a master file
            relative_path = os.path.relpath(input_dim, master_folder)
            output_path = os.path.join(self.subset_folder, 'master', relative_path)
        elif input_dim.startswith(slaves_folder):
            # This is a slave file
            relative_path = os.path.relpath(input_dim, slaves_folder)
            output_path = os.path.join(self.subset_folder, 'slaves', relative_path)
        else:
            # Fallback: use relative path from data folder
            data_folder = self.project_dir + '/data'
            relative_path = os.path.relpath(input_dim, data_folder)
            output_path = os.path.join(self.subset_folder, relative_path)
            
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)
        
        # Replace placeholders in template
        template_content = template_content.replace('INPUT', input_dim)
        template_content = template_content.replace('OUTPUT', output_path)
        template_content = template_content.replace('SUBSETREGION', self.polygon)
        
        # Write temporary graph file
        temp_graph = os.path.join(self.subset_folder, 'temp_subset.xml')
        with open(temp_graph, 'w') as f:
            f.write(template_content)
            
        # Get cache and CPU settings from config
        cache_size = "2048"  # default
        cpu_count = "4"      # default
        
        if self.config and 'computing_resources' in self.config:
            cache_size = self.config['computing_resources'].get('cache', '2048')
            cpu_count = str(self.config['computing_resources'].get('cpu', 4))
        
        # Run SNAP GPT
        args = [gpt_path, temp_graph, '-c', cache_size, '-q', cpu_count]
        try:
            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            stdout, stderr = process.communicate()
            
            if process.returncode != 0:
                print(f"SNAP GPT failed for {os.path.basename(input_dim)}: {stdout}")
                return
            else:
                print(f"Successfully subsetted: {os.path.basename(input_dim)}")
                
        except Exception as e:
            print(f"Error running SNAP GPT for {input_dim}: {e}")
        finally:
            # Clean up temporary file
            if os.path.exists(temp_graph):
                os.remove(temp_graph)

    # ---------------------------
    # I/Q helpers (INTERLEAVED)
    # ---------------------------
    def complex_to_channels(self, data_complex):
        """
        Convert (H, W, C) complex array to (H, W, C*2) float with I/Q interleaved:
        layout: [I0, Q0, I1, Q1, ..., I_{C-1}, Q_{C-1}]
        """
        I = np.real(data_complex).astype(np.float32)
        Q = np.imag(data_complex).astype(np.float32)
        # stack last axis: (H,W,C,2) then reshape to (H,W,2*C) with interleaving
        stacked = np.stack([I, Q], axis=-1)  # (H,W,C,2)
        H, W, C = stacked.shape[:3]
        return stacked.reshape(H, W, C * 2)

    def channels_to_complex(self, data_channels, C):
        """
        Convert (H, W, 2*C) interleaved channels back to (H, W, C) complex
        """
        H, W, _ = data_channels.shape
        arr = data_channels.reshape(H, W, C, 2)  # (H,W,C,2) where [:,:,:,0]=I, [:,:,:,1]=Q
        I = arr[..., 0]
        Q = arr[..., 1]
        return I + 1j * Q

    # ---------------------------
    # ENVI loading + date filters
    # ---------------------------
    def load_envi_data(self, file_list):
        """
        Loads data from a list of ENVI format files using rasterio.
        Returns (N_files, H, W) float array.
        Handles cases where images may have different widths by cropping to minimum common size.
        """
        if not file_list:
            return np.array([])
        
        data_arrays = []
        shapes = []
        
        # First pass: load all data and collect shapes
        for file_path in file_list:
            with rasterio.open(file_path) as src:
                data = src.read(1)
                # Keep your flipping behavior
                data = np.flip(np.flip(data, axis=1), axis=0)
                data = np.flip(data, axis=0)
                data_arrays.append(data)
                shapes.append(data.shape)
        
        # Check if all shapes are the same
        first_shape = shapes[0]
        all_same_shape = all(s == first_shape for s in shapes)
        
        if all_same_shape:
            # All images have the same shape, can directly stack
            return np.array(data_arrays)
        else:
            # Images have different shapes, crop to minimum common size
            print(f"Warning: Images have different shapes. Shapes found: {shapes}")
            min_height = min(s[0] for s in shapes)
            min_width = min(s[1] for s in shapes)
            print(f"Cropping all images to common size: ({min_height}, {min_width})")
            
            # Crop all arrays to minimum size
            cropped_arrays = []
            for data in data_arrays:
                cropped = data[:min_height, :min_width]
                cropped_arrays.append(cropped)
            
            return np.array(cropped_arrays)

    def extract_date_from_path(self, path):
        match = re.search(r'(\d{8})', path)
        if match:
            return int(match.group(1))
        return None

    def filter_files_by_date(self, file_list, start_date, end_date):
        filtered = []
        for f in file_list:
            date = self.extract_date_from_path(f)
            if date is not None:
                # Handle different range cases
                if start_date is None and end_date is None:
                    # Case: [null, null] - include all files
                    filtered.append(f)
                elif start_date is None and end_date is not None:
                    # Case: [null, end_date] - include files up to end_date
                    if date <= end_date:
                        filtered.append(f)
                elif start_date is not None and end_date is None:
                    # Case: [start_date, null] - include files from start_date onwards
                    if date >= start_date:
                        filtered.append(f)
                else:
                    # Case: [start_date, end_date] - include files in range
                    if start_date <= date <= end_date:
                        filtered.append(f)
        return filtered

    def reading_data(self):
        """
        Loads master and slave stacks as complex-valued cube (H, W, C).
        Channel 0 = master, channels 1..C-1 = slaves.
        If subset folder exists, reads from subset data instead of original data.
        """
        # Handle flexible range parameter
        if isinstance(self.ranging, list) and len(self.ranging) == 2:
            start_date, end_date = self.ranging
        else:
            # Fallback for backward compatibility
            start_date, end_date = None, None
            
        # Print range information
        if start_date is None and end_date is None:
            print("Date range: No filtering (using all available data)")
        elif start_date is None and end_date is not None:
            print(f"Date range: All data up to {end_date}")
        elif start_date is not None and end_date is None:
            print(f"Date range: All data from {start_date} onwards")
        else:
            print(f"Date range: {start_date} to {end_date}")

        # Check if subset folder exists and use it instead of original data
        if self.subset_folder and os.path.exists(self.subset_folder):
            print(f"Reading data from subset folder: {self.subset_folder}")
            # Use subset folder paths with master/slaves structure
            self.i_mst_files_all = glob.glob(f'{self.subset_folder}/master/**/*.data/i_*.img', recursive=True)
            self.q_mst_files_all = glob.glob(f'{self.subset_folder}/master/**/*.data/q_*.img', recursive=True)
            self.i_slv_files_all = glob.glob(f'{self.subset_folder}/slaves/**/*.data/i_*.img', recursive=True)
            self.q_slv_files_all = glob.glob(f'{self.subset_folder}/slaves/**/*.data/q_*.img', recursive=True)
        else:
            print("Reading data from original data folder")
            # Use project config paths for original data
            master_folder = self.project_dir + '/data/master'
            slaves_folder = self.project_dir + '/data/slaves'
            
            self.i_mst_files_all = glob.glob(f'{master_folder}/**/*.data/i_*.img', recursive=True)
            self.q_mst_files_all = glob.glob(f'{master_folder}/**/*.data/q_*.img', recursive=True)
            self.i_slv_files_all = glob.glob(f'{slaves_folder}/**/*.data/i_*.img', recursive=True)
            self.q_slv_files_all = glob.glob(f'{slaves_folder}/**/*.data/q_*.img', recursive=True)

        self.i_slv_files = self.filter_files_by_date(self.i_slv_files_all, start_date, end_date)
        self.q_slv_files = self.filter_files_by_date(self.q_slv_files_all, start_date, end_date)

        print(self.i_slv_files)
        print(self.q_slv_files)

        I_masters = self.load_envi_data(self.i_mst_files_all)
        Q_masters = self.load_envi_data(self.q_mst_files_all)
        master = I_masters + 1j * Q_masters

        I_slaves = self.load_envi_data(self.i_slv_files)
        Q_slaves = self.load_envi_data(self.q_slv_files)
        slaves = I_slaves + 1j * Q_slaves

        print("master shape:", master.shape)
        print("slaves shape:", slaves.shape)

        data = np.concatenate([master, slaves])        # (C, H, W)
        data = np.transpose(data, (1, 2, 0))           # (H, W, C)
        data_amp = np.abs(data)
        data_amp = self.log_transform(data_amp)
        data_phase = np.angle(data)
        # Store phase normalization bounds for inverse transform after prediction
        self.min_phase = float(data_phase.min())
        self.max_phase = float(data_phase.max())
        data_phase = (data_phase - self.min_phase)/(self.max_phase - self.min_phase + 1e-8)
        data = np.stack([data_amp, data_phase], axis=-1)   # (N, H, W, 2)
        data = np.transpose(data, (0, 2, 1, 3))            # (C, W, H, 2)
        data = np.transpose(data, (1, 0, 2, 3))            # (N, H, W, 2)
        print("read data shape:", data.shape, "complex?:", np.iscomplexobj(data))
        return data

    # ---------------------------
    # (Optional) amplitude log-transform (legacy real-valued pipeline)
    # ---------------------------
    def log_transform(self, data):
        _amp = np.abs(data)
        _amp_log = np.log(_amp + 1)
        self.min_amp_log = np.min(_amp_log)
        self.max_amp_log = np.max(_amp_log)
        _amp_nor = (_amp_log - self.min_amp_log) / (self.max_amp_log - self.min_amp_log + 1e-8)
        self.amp_nor_shape = _amp_nor.shape
        return _amp_nor

    # ---------------------------
    # Normalization helpers (min-max per channel)
    # ---------------------------
    def compute_normalization(self, img_channels):
        """
        img_channels: (H, W, C_real) float array (channels are interleaved I/Q)
        Stores self.norm_min and self.norm_max (length C_real).
        """
        C_real = img_channels.shape[-1]
        self.norm_min = np.zeros((C_real,), dtype=np.float32)
        self.norm_max = np.zeros((C_real,), dtype=np.float32)
        for c in range(C_real):
            mn = float(np.min(img_channels[..., c]))
            mx = float(np.max(img_channels[..., c]))
            self.norm_min[c] = mn
            self.norm_max[c] = mx if mx > mn else mn + 1.0  # avoid zero range

    def apply_normalization(self, img_channels):
        """
        In-place min-max normalize to [0,1] using stored norm_min/max.
        """
        if self.norm_min is None or self.norm_max is None:
            self.compute_normalization(img_channels)
        denom = (self.norm_max - self.norm_min)
        denom[denom == 0] = 1.0
        img_norm = (img_channels - self.norm_min.reshape((1, 1, -1))) / denom.reshape((1, 1, -1))
        return img_norm.astype(np.float32)

    def inverse_normalize(self, img_norm):
        """
        img_norm: (H, W, C_real) or (H, W, 2) predicted master channels in normalized space.
        Returns denormalized values in original scale.
        """
        return (img_norm * (self.norm_max.reshape((1, 1, -1)) - self.norm_min.reshape((1, 1, -1)))) + self.norm_min.reshape((1, 1, -1))

    # ---------------------------
    # Patch extraction (with normalization if complex)
    # ---------------------------
    def extract_patches(self, img, patch_size=128, stride=64):
        """
        Works on real-valued (H,W,C_real) OR complex (H,W,C).
        Also supports batch mode: (N, H, W, C_real) or (N, H, W, C).
        If complex is passed, it converts to real channels (I/Q), normalizes across channels,
        and remembers:
          - self.is_complex_mode
          - self.orig_C
          - self.patch_channels
          - self.tiles_padded_shapes (C_real, H_pad, W_pad)
          - self.orig_hw (H, W)
        Returns:
          patches: (N_patches, patch_size, patch_size, C_real) where N_patches is total number of patches
        """
        self.stride = int(self.patch_size * (1 - self.ovlp_rate))
        img_real = img
        
        # Handle both single image (H, W, C) and batch (N, H, W, C) cases
        if img_real.ndim == 3:
            # Single image: (H, W, C_real)
            img_real = img_real[np.newaxis, ...]  # Add batch dimension: (1, H, W, C_real)
            is_single_image = True
        else:
            is_single_image = False
        
        N_batch, H, W, C_real = img_real.shape
        pad_H = ((H - self.patch_size + self.stride - 1) // self.stride) * self.stride + self.patch_size
        pad_W = ((W - self.patch_size + self.stride - 1) // self.stride) * self.stride + self.patch_size

        patches = []
        # Process each image in the batch
        for i in range(N_batch):
            pad_img = np.zeros((pad_H, pad_W, C_real), dtype=img_real.dtype)
            pad_img[:H, :W, :] = img_real[i]  # Extract single image from batch
            for y in range(0, pad_H - self.patch_size + 1, self.stride):
                for x in range(0, pad_W - self.patch_size + 1, self.stride):
                    patch = pad_img[y:y+self.patch_size, x:x+self.patch_size, :]
                    patches.append(patch)

        patches = np.stack(patches, axis=0)  # (N_patches, patch_size, patch_size, C_real)

        # Save metadata for reconstruction / model build (use first image's dimensions)
        self.patch_channels = C_real
        self.tiles_padded_shapes = (C_real, pad_H, pad_W)
        self.orig_hw = (H, W)
        # Track batch reconstruction info
        num_patches_y = (pad_H - self.patch_size) // self.stride + 1
        num_patches_x = (pad_W - self.patch_size) // self.stride + 1
        self.num_images = N_batch
        self.patches_per_image = num_patches_y * num_patches_x
        return patches

    # ---------------------------
    # Train/test sampling (master = Y, slaves = X)
    # ---------------------------
    def create_training_samples(self, tiles):
        """
        tiles: (N, ph, pw, C_real)
        Split tiles into 80% for training and 20% for testing.
        Use all training tiles (80%) for X_train/Y_train.
        Use all test tiles (20%) for X_test/Y_test.
        """
        N, H, W, C = tiles.shape

        # Step 1: Split tiles into 80% for training and 20% for testing
        rate = int(0.8 * N)
        train_tiles = tiles[:rate, :, :, :]  # 80% of tiles for training
        self.test_tiles = tiles[rate:, :, :, :]   # 20% of tiles for testing
        
        # Step 2: Use all training tiles for training, and test_tiles for testing
        # Use the same tiles for both X and Y (no master/slave separation)
        self.X_train = train_tiles  # (N_train, H, W, C)
        self.Y_train = train_tiles  # (N_train, H, W, C)
        self.X_test = self.test_tiles  # (N_test, H, W, C)
        self.Y_test = self.test_tiles  # (N_test, H, W, C)

        print("Training samples:")
        print("   X_train:", self.X_train.shape)
        print("   Y_train:", self.Y_train.shape)
        print("   X_test:",  self.X_test.shape)
        print("   Y_test:",  self.Y_test.shape)

    # ---------------------------
    # Model
    # ---------------------------
    def model_building(self):
        """
        Build an optimized Noise2Noise CNN model for InSAR amplitude+phase or I/Q data.
        - Supports 1 or 2 input channels.
        - Uses residual learning: predicts noise and subtracts it from the input.
        - Deeper and more stable with BatchNorm + LeakyReLU.
        - Tuned for small 64x64 patches.
        """
        in_ch = int(self.X_train.shape[-1])
        out_ch = int(self.Y_train.shape[-1])

        inp = Input(shape=(self.patch_size, self.patch_size, in_ch))

        # ===== Encoder-like convolution stack =====
        x = Conv2D(64, (3, 3), padding='same')(inp)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Conv2D(64, (3, 3), padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.1)(x)

        x = Conv2D(128, (3, 3), padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.1)(x)

        x = Conv2D(64, (3, 3), padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)

        x = Conv2D(32, (3, 3), padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)

        # ===== Predict residual noise =====
        noise_pred = Conv2D(out_ch, (3, 3), activation='linear', padding='same')(x)

        # ===== Residual learning: denoised = input - noise_pred =====
        out = Subtract()([inp, noise_pred])

        self.model = Model(inputs=inp, outputs=out, name="Noise2Noise_InSAR")

        # ===== Compile =====
        self.model.compile(
            optimizer=Adam(self.learning_rate),
            loss='mse',
            metrics=['mae']
        )

        self.model.summary()

        # ===== Early stopping =====
        self.early_stop = EarlyStopping(
            monitor='val_loss',
            patience=self.patience,
            restore_best_weights=self.restore_best_weights
        )

    def training(self):
        self.model.fit(
            self.X_train, self.Y_train,
            batch_size=self.batch_size,
            epochs=self.epochs,
            verbose=1,
            callbacks=[self.early_stop]
        )
        models_dir = f'{self.project_dir}/data/models'
        os.makedirs(models_dir, exist_ok=True)
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.control['model_path'] = os.path.join(models_dir, f'model_{current_time}.h5')
        self.model.save(self.control['model_path'])

    # ---------------------------
    # Prediction (real-valued path only)
    # ---------------------------
    def predict(self, tiles=None):
        """
        Unified prediction:
          - If tiles is provided (N, ph, pw, C), predict on tiles.
          - Else, predict on ALL created samples (X_train + X_test). Requires create_training_samples.
        """
        if self.control.get('model_path') and os.path.exists(self.control['model_path']):
            self.model = tensorflow.keras.models.load_model(self.control['model_path'], compile=False)

        if tiles is not None:
            print("Predict on tiles:", tiles.shape)
            preds = self.model.predict(tiles, batch_size=self.batch_size, verbose=1)
            preds_dir = f'{self.project_dir}/data/preds'
            os.makedirs(preds_dir, exist_ok=True)
            pred_name = os.path.join(
                preds_dir,
                f'preds_{os.path.split(self.control.get("model_path",""))[1].split(".")[0]}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.npy'
            )
            np.save(pred_name, preds)
            self.control['pred_path'] = pred_name
            self.update_json()
            print("Saved predictions:", pred_name)
            return preds

    # ---------------------------
    # Merge back to full image (channels-last)
    # ---------------------------
    def reconstruct_from_patches_numpy(self, patches, image_shape, patch_size, stride):
        """
        Reconstruct full image from patches.
        patches: (N, ph, pw, C)  where C is channels-last (e.g. C=2 or C=6)
        image_shape: (H, W, C)
        Returns: (H, W, C)
        """
        H, W, C = image_shape
        reconstructed = np.zeros((H, W, C), dtype=np.float32)
        weight = np.zeros((H, W, C), dtype=np.float32)

        idx = 0
        for i in range(0, H - patch_size + 1, stride):
            for j in range(0, W - patch_size + 1, stride):
                reconstructed[i:i + patch_size, j:j + patch_size, :] += patches[idx]
                weight[i:i + patch_size, j:j + patch_size, :] += 1
                idx += 1

        reconstructed /= np.maximum(weight, 1e-8)
        return reconstructed

    def merge_patches(self):
        """
        Load saved predictions (N_total_patches, ph, pw, C) and stitch back to full image(s).
        Uses metadata saved by extract_patches: tiles_padded_shapes, orig_hw,
        num_images, patches_per_image.
        """
        if not self.control.get('pred_path'):
            print("No prediction path found. Run prediction first.")
            return None

        preds_pairs = np.load(self.control['pred_path'])
        print("Loaded preds shape:", preds_pairs.shape)

        # Reconstruct directly in channels-last order
        # tiles_padded_shapes stored as (C_real, H_pad, W_pad)
        C_real, H_pad, W_pad = self.tiles_padded_shapes
        H_orig, W_orig = self.orig_hw if self.orig_hw is not None else (H_pad, W_pad)

        # Support batched inputs from extract_patches
        channels_out = preds_pairs.shape[-1]
        if hasattr(self, 'num_images') and hasattr(self, 'patches_per_image') and self.num_images is not None and self.patches_per_image is not None:
            N_total = preds_pairs.shape[0]
            expected = self.num_images * self.patches_per_image
            if N_total != expected:
                raise ValueError(f"Pred patches {N_total} != expected {expected} (= {self.num_images} * {self.patches_per_image})")

            images = []
            for i in range(self.num_images):
                s = i * self.patches_per_image
                e = (i + 1) * self.patches_per_image
                img_patches = preds_pairs[s:e, ...]
                image_shape = (H_pad, W_pad, channels_out)
                img_rec = self.reconstruct_from_patches_numpy(
                    patches=img_patches,
                    image_shape=image_shape,
                    patch_size=self.patch_size,
                    stride=self.stride
                )
                img_rec = img_rec[:H_orig, :W_orig, :]
                images.append(img_rec)
            reconstructed = np.stack(images, axis=0)  # (N_images, H, W, C)
            print("Merged batched images shape:", reconstructed.shape)
        else:
            # Single-image fallback
            image_shape = (H_pad, W_pad, channels_out)
            reconstructed = self.reconstruct_from_patches_numpy(
                patches=preds_pairs,
                image_shape=image_shape,
                patch_size=self.patch_size,
                stride=self.stride
            )
            reconstructed = reconstructed[:H_orig, :W_orig, :]
            print("Merged (H_orig,W_orig,C_out):", reconstructed.shape)

        # Inverse normalization back to real-value scales for amplitude and phase
        # Expect channel order: [amp_norm, phase_norm]
        if reconstructed.ndim == 4:
            # Batched images: (N_images, H, W, 2)
            amp_norm = reconstructed[..., 0]
            phase_norm = reconstructed[..., 1]
            # amplitude: inverse min-max in log domain then exp()-1
            amp_log = amp_norm * (self.max_amp_log - self.min_amp_log) + self.min_amp_log
            amp_real = np.exp(amp_log) - 1.0
            # phase: inverse min-max
            phase_real = phase_norm * (self.max_phase - self.min_phase) + self.min_phase
            reconstructed = np.stack([amp_real, phase_real], axis=-1)
        else:
            # Single image: (H, W, 2)
            amp_norm = reconstructed[..., 0]
            phase_norm = reconstructed[..., 1]
            amp_log = amp_norm * (self.max_amp_log - self.min_amp_log) + self.min_amp_log
            amp_real = np.exp(amp_log) - 1.0
            phase_real = phase_norm * (self.max_phase - self.min_phase) + self.min_phase
            reconstructed = np.stack([amp_real, phase_real], axis=-1)

        out_name = self.control['pred_path'].replace("preds_", "merged_").replace(".npy", "_merged.npy")
        np.save(out_name, reconstructed)
        self.control['merged_path'] = out_name
        self.update_json()
        print(f"Merged image saved: {out_name} shape: {reconstructed.shape}")
        return reconstructed

    def save_data(self):
        """
        Save the merged slave data (exclude master) back to original I and Q format using the original file paths.
        Loads the merged data (N, H, W, 2) where the first image is the master (should be excluded),
        and splits the rest (slaves) into separate I and Q files using the same filenames as in reading_data().
        """
        if not self.control.get('merged_path'):
            print("No merged data path found. Run merge_patches first.")
            return None

        if not self.is_complex_mode:
            print("save_data is only implemented for complex mode.")
            return None

        # Check if we have the original file paths stored
        if not hasattr(self, 'i_slv_files') or not hasattr(self, 'q_slv_files'):
            print("Original file paths not found. Make sure to run reading_data() first.")
            return None

        # Load the merged data (N, H, W, 2) where N is 1 (master) + number of slave images
        merged_data = np.load(self.control['merged_path'])
        print(f"Loaded merged data shape: {merged_data.shape}")

        # Check shape
        if merged_data.ndim != 4 or merged_data.shape[-1] != 2:
            print("Merged data must have shape (N, H, W, 2) where N=1+number of slave images.")
            return None

        N_total, H, W, C2 = merged_data.shape
        if C2 != 2:
            print("Last dimension of merged data must be 2 (I and Q channels).")
            return None

        # Exclude master: slaves start at index 1
        slave_data = merged_data[1:]
        num_slaves = slave_data.shape[0]

        # Extract I and Q components of slaves (num_slaves, H, W)
        amp_data = slave_data[..., 0]
        phase_data = slave_data[..., 1]

        I_data = amp_data * np.cos(phase_data)
        Q_data = amp_data * np.sin(phase_data)

        saved_files = []

        # Prepare slave file lists only (exclude master since it's not predicted)
        all_i_files = self.i_slv_files
        all_q_files = self.q_slv_files

        print(f"Saving to {len(all_i_files)} I files and {len(all_q_files)} Q files for {num_slaves} slaves.")

        for c in range(num_slaves):
            if c >= len(all_i_files) or c >= len(all_q_files):
                print(f"Warning: Not enough original files for slave image {c}")
                continue

            original_i_path = all_i_files[c]
            original_q_path = all_q_files[c]

            i_data = I_data[c]  # (H, W)
            q_data = Q_data[c]  # (H, W)

            i_output_path = original_i_path
            q_output_path = original_q_path

            # Ensure output directories exist
            os.makedirs(os.path.dirname(i_output_path), exist_ok=True)
            os.makedirs(os.path.dirname(q_output_path), exist_ok=True)

            try:
                # Read original metadata to preserve ENVI format parameters
                original_i_hdr_path = original_i_path.replace('.img', '.hdr')
                original_q_hdr_path = original_q_path.replace('.img', '.hdr')

                i_meta = self._get_envi_metadata(original_i_path, original_i_hdr_path)
                q_meta = self._get_envi_metadata(original_q_path, original_q_hdr_path)

                i_meta.update({
                    'height': i_data.shape[0],
                    'width': i_data.shape[1],
                    'dtype': i_data.dtype
                })
                q_meta.update({
                    'height': q_data.shape[0],
                    'width': q_data.shape[1],
                    'dtype': q_data.dtype
                })

                with rasterio.open(i_output_path, 'w', **i_meta) as dst:
                    dst.write(i_data, 1)
                with rasterio.open(q_output_path, 'w', **q_meta) as dst:
                    dst.write(q_data, 1)

                self._copy_and_update_header_simple(original_i_path, i_output_path)
                self._copy_and_update_header_simple(original_q_path, q_output_path)

                saved_files.extend([i_output_path, q_output_path])
                print(f"Saved complex slave image {c}:")
                print(f"  I: {os.path.basename(i_output_path)}")
                print(f"  Q: {os.path.basename(q_output_path)}")

            except Exception as e:
                print(f"Error saving complex slave image {c} as ENVI: {e}")
                # Fallback to numpy save
                i_npy_path = i_output_path.replace('.img', '.npy')
                q_npy_path = q_output_path.replace('.img', '.npy')
                np.save(i_npy_path, i_data)
                np.save(q_npy_path, q_data)
                saved_files.extend([i_npy_path, q_npy_path])
                print(f"Saved complex slave image {c} as numpy:")
                print(f"  I: {os.path.basename(i_npy_path)}")
                print(f"  Q: {os.path.basename(q_npy_path)}")

        self.control['saved_files'] = saved_files

        print(f"Total files saved: {len(saved_files)}")
        print("Original slave files have been overwritten with processed data")

        return saved_files

    def _get_envi_metadata(self, img_path, hdr_path):
        """
        Extract metadata from original ENVI files to preserve format parameters.
        Returns metadata dict for rasterio.open()
        """
        try:
            # Try to read from original file if it exists
            if os.path.exists(img_path):
                with rasterio.open(img_path) as src:
                    meta = src.meta.copy()
                    # Ensure ENVI driver
                    meta.update({'driver': 'ENVI'})
                    return meta
        except Exception as e:
            print(f"Warning: Could not read metadata from {img_path}: {e}")
        
        # Fallback: create basic ENVI metadata
        return {
            'driver': 'ENVI',
            'interleave': 'bsq',
            'count': 1,
            'compress': None
        }

    def _copy_and_update_header_simple(self, original_img_path, output_img_path):
        """
        Update the header file to indicate processed data.
        Since we're overwriting original files, we update band names to show processing.
        """
        hdr_path = original_img_path.replace('.img', '.hdr')
        
        if not os.path.exists(hdr_path):
            print(f"Warning: Header file not found: {hdr_path}")
            return
            
        try:
            # Read header file
            with open(hdr_path, 'r') as f:
                header_lines = f.readlines()
            
            # Update band names line only
            updated_lines = []
            for line in header_lines:
                if line.strip().startswith('band names'):
                    # Add _processed suffix to band name if not already present
                    if '_processed' not in line:
                        updated_line = line.rstrip().replace(' }', '_processed }') + '\n'
                    else:
                        updated_line = line
                    updated_lines.append(updated_line)
                else:
                    updated_lines.append(line)
            
            # Write updated header file back to original location
            with open(hdr_path, 'w') as f:
                f.writelines(updated_lines)
                
        except Exception as e:
            print(f"Warning: Could not update header file {hdr_path}: {e}")

    def update_json(self):
        new_dict = {}
        new_dict['control'] = self.control
        new_dict['params'] = self.params
        with open(os.path.join(self.project_dir, 'model.json'), 'w') as f:
            json.dump(new_dict, f, indent=4)

if __name__ == "__main__":
    import argparse
    
    # Set up command line argument parsing
    parser = argparse.ArgumentParser(description='Model Trainer for InSAR processing')
    parser.add_argument('--project', '-p', type=str, default=None, 
                       help='Project name to use (e.g., noibai, maychai, default)')
    parser.add_argument('--list-projects', action='store_true',
                       help='List available projects and exit')
    
    args = parser.parse_args()
    
    # List available projects if requested
    if args.list_projects:
        try:
            config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config', 'config.json')
            with open(config_path, 'r') as f:
                config = json.load(f)
            print("Available projects:")
            for project_name in config.get('projects', {}).keys():
                print(f"  - {project_name}")
            exit(0)
        except Exception as e:
            print(f"Error loading config: {e}")
            exit(1)
    
    # Initialize ModelTrainer with project_name from command line or model.json
    model_trainer = ModelTrainer(args.project)
    print("-"*50)
    
    # Create subset if requested
    print("Creating subset...")
    if model_trainer.control.get('create_subset', False):
        model_trainer.create_subset()
    print("-"*50)
    
    print("Reading data...")
    if model_trainer.control.get('read_data', False):
        data = model_trainer.reading_data()
        print(f"Data shape: {data.shape}")
        print("-"*50)

    print("-"*50)
    print("Creating patches...")
    if model_trainer.control.get('create_patches', False):
        tiles = model_trainer.extract_patches(data)
        print("Tiles shape:", tiles.shape)
    print("-"*50)

    print("Creating training samples...")
    if model_trainer.control.get('create_training_samples', False):
        model_trainer.create_training_samples(tiles)
    print("-"*50)

    print("Model building...")
    if model_trainer.control.get('build_model', False):
        model_trainer.model_building()
    print("-"*50)

    print("Training...")
    if model_trainer.control.get('train', False):
        model_trainer.training()
    print("-"*50)

    print("Predicting...")
    if model_trainer.control.get('predict', False):
        preds = model_trainer.predict(tiles)
    print("-"*50)

    print("Merging patches...")
    if model_trainer.control.get('merge_patches', False):
        merged = model_trainer.merge_patches()
    print("-"*50)
    
    print("Saving data...")
    if model_trainer.control.get('save_data', False):
        saved_files = model_trainer.save_data()
    model_trainer.update_json()
    print("-"*50)

