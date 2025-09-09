# type:ignore[reportMissingImports]

import glob
import json
import math
import os
import re
from datetime import datetime

from tqdm import tqdm

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
import numpy as np
import rasterio
import tensorflow
from keras.layers import Input
from rasterio.errors import NotGeoreferencedWarning
from skimage.util import view_as_windows
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


class ModelTrainer:
    def __init__(self, project_dir: str):
        super().__init__()
        self.project_dir = project_dir
        self._load_model_params()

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

    # ---------------------------
    # Config / parameters
    # ---------------------------
    def _load_model_params(self):
        with open(os.path.join(self.project_dir, 'model.json'), 'r') as f:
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
        """
        data_arrays = []
        for file_path in file_list:
            with rasterio.open(file_path) as src:
                data = src.read(1)
                # Keep your flipping behavior
                data = np.flip(np.flip(data, axis=1), axis=0)
                data = np.flip(data, axis=0)
                data_arrays.append(data)
        return np.array(data_arrays)

    def extract_date_from_path(self, path):
        match = re.search(r'(\d{8})', path)
        if match:
            return int(match.group(1))
        return None

    def filter_files_by_date(self, file_list, start_date, end_date):
        filtered = []
        for f in file_list:
            date = self.extract_date_from_path(f)
            if date is not None and start_date <= date <= end_date:
                filtered.append(f)
        return filtered

    def reading_data(self):
        """
        Loads master and slave stacks as complex-valued cube (H, W, C).
        Channel 0 = master, channels 1..C-1 = slaves.
        """
        start_date, end_date = self.ranging

        self.i_mst_files_all = glob.glob(f'{self.project_dir}/data/master/**/*.data/i_*.img', recursive=True)
        self.q_mst_files_all = glob.glob(f'{self.project_dir}/data/master/**/*.data/q_*.img', recursive=True)

        self.i_slv_files_all = glob.glob(f'{self.project_dir}/data/slaves/**/*.data/i_*.img', recursive=True)
        self.q_slv_files_all = glob.glob(f'{self.project_dir}/data/slaves/**/*.data/q_*.img', recursive=True)

        self.i_slv_files = self.filter_files_by_date(self.i_slv_files_all, start_date, end_date)
        self.q_slv_files = self.filter_files_by_date(self.q_slv_files_all, start_date, end_date)

        I_masters = self.load_envi_data(self.i_mst_files_all)
        Q_masters = self.load_envi_data(self.q_mst_files_all)
        master = I_masters + 1j * Q_masters

        I_slaves = self.load_envi_data(self.i_slv_files)
        Q_slaves = self.load_envi_data(self.q_slv_files)
        slaves = I_slaves + 1j * Q_slaves

        data = np.concatenate([master, slaves])        # (C, H, W)
        data = np.transpose(data, (1, 2, 0))           # (H, W, C)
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
        If complex is passed, it converts to real channels (I/Q), normalizes across channels,
        and remembers:
          - self.is_complex_mode
          - self.orig_C
          - self.patch_channels
          - self.tiles_padded_shapes (C_real, H_pad, W_pad)
          - self.orig_hw (H, W)
        Returns:
          patches: (N, patch_size, patch_size, C_real)
        """
        if np.iscomplexobj(img):
            self.is_complex_mode = True
            self.orig_C = img.shape[-1]
            img_channels = self.complex_to_channels(img)   # (H, W, orig_C*2)
            # store original H/W
            H, W = img_channels.shape[:2]
            self.orig_hw = (H, W)

            # compute normalization over the whole image and apply it
            self.compute_normalization(img_channels)
            img_real = self.apply_normalization(img_channels)
        else:
            self.is_complex_mode = False
            img_real = img
            H, W, _ = img_real.shape
            self.orig_C = img_real.shape[-1]
            self.orig_hw = (H, W)
            # For non-complex path we do not auto-normalize here (keeping legacy behavior)

        H, W, C_real = img_real.shape

        pad_H = ((H - patch_size + stride - 1) // stride) * stride + patch_size
        pad_W = ((W - patch_size + stride - 1) // stride) * stride + patch_size

        pad_img = np.zeros((pad_H, pad_W, C_real), dtype=img_real.dtype)
        pad_img[:H, :W, :] = img_real

        patches = []
        for y in range(0, pad_H - patch_size + 1, stride):
            for x in range(0, pad_W - patch_size + 1, stride):
                patch = pad_img[y:y+patch_size, x:x+patch_size, :]
                patches.append(patch)

        patches = np.stack(patches, axis=0)  # (N, ph, pw, C_real)

        # Save metadata for reconstruction / model build
        self.patch_channels = C_real
        self.tiles_padded_shapes = (C_real, pad_H, pad_W)
        return patches, (pad_H, pad_W, C_real)

    def create_patches(self, data):
        """
        Wrapper that stores stride and calls extract_patches.
        'data' can be complex (H,W,C) or real (H,W,C_real).
        """
        self.stride = int(self.patch_size * (1 - self.ovlp_rate))
        tiles, _ = self.extract_patches(data, self.patch_size, self.stride)
        return tiles

    # ---------------------------
    # Train/test sampling (master = Y, slaves = X)
    # ---------------------------
    def create_training_samples(self, tiles):
        """
        tiles: (N, ph, pw, C_real)
        Complex mode:
          - C_real == 2 * C (I/Q interleaved). We take the first complex channel (master I/Q) as Y (2 channels),
            and the remaining (C-1) complex channels (each 2 channels) as X.
          - We then create per-slave samples:
            X_train: (N*(C-1), ph, pw, 2)  ; one I/Q pair per sample
            Y_train: (N*(C-1), ph, pw, 2)  ; master repeated to match
        Non-complex mode (legacy):
          - master is channel 0, slaves are 1..C-1. We create 1-channel pairs.
        """
        N, H, W, C_real = tiles.shape

        if self.is_complex_mode:
            C = self.orig_C
            assert C_real == 2 * C, f"Expected {2*C} channels (I/Q), got {C_real}"

            # Reshape to (N, H, W, C, 2) → last dim are [I, Q]
            tiles_pairs = tiles.reshape(N, H, W, C, 2)

            # Master (first complex channel) → (N,H,W,1,2)
            Y_pairs = tiles_pairs[:, :, :, 0:1, :]

            # Slaves (remaining complex channels) → (N,H,W,C-1,2)
            X_pairs = tiles_pairs[:, :, :, 1:, :]

            # Split into train/test (keep order)
            X_train, X_test, Y_train, Y_test = train_test_split(
                X_pairs, Y_pairs, test_size=0.2, random_state=42, shuffle=False
            )

            # Now convert from per-tile stacks to per-slave samples
            # X_train: (N_tr, H, W, C-1, 2) → (N_tr*(C-1), H, W, 2)
            self.X_train = X_train.transpose(0, 3, 1, 2, 4).reshape(-1, H, W, 2)
            self.X_test  = X_test.transpose(0, 3, 1, 2, 4).reshape(-1, H, W, 2)

            # Repeat master for each slave
            self.Y_train = np.repeat(Y_train, repeats=(C-1), axis=0).reshape(-1, H, W, 2)
            self.Y_test  = np.repeat(Y_test,  repeats=(C-1), axis=0).reshape(-1, H, W, 2)

        else:
            # Legacy real-valued path: master = channel 0, slaves = 1..C-1 (each 1-channel)
            C = C_real
            X = tiles[:, :, :, 1:]       # (N,H,W,C-1)
            Y = tiles[:, :, :, 0:1]      # (N,H,W,1)

            X_train, X_test, Y_train, Y_test = train_test_split(
                X, Y, test_size=0.2, random_state=42, shuffle=False
            )

            # Create per-slave samples: (N*(C-1), H, W, 1)
            self.X_train = X_train.reshape(-1, H, W, 1)
            self.X_test  = X_test.reshape(-1, H, W, 1)

            self.Y_train = np.repeat(Y_train, X_train.shape[-1], axis=0).reshape(-1, H, W, 1)
            self.Y_test  = np.repeat(Y_test,  X_test.shape[-1],  axis=0).reshape(-1, H, W, 1)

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
        Build a simple CNN with input channels driven by prepared training tensors:
          - complex mode: in_ch = 2  (I/Q per sample)
          - real legacy:  in_ch = 1  (single band)
        Output channels follow Y_train shape (so model outputs 2 channels for I/Q).
        """
        in_ch = int(self.X_train.shape[-1])
        out_ch = int(self.Y_train.shape[-1])
        self.model = Sequential([
            Input(shape=(self.patch_size, self.patch_size, in_ch)),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            Conv2D(32, (3, 3), activation='relu', padding='same'),
            Conv2D(out_ch, (3, 3), activation='linear', padding='same')
        ])
        self.model.compile(optimizer=Adam(self.learning_rate), loss='mse')
        self.model.summary()
        self.early_stop = EarlyStopping(
            monitor='loss', patience=self.patience, restore_best_weights=self.restore_best_weights
        )

    def training(self):
        self.model.fit(
            self.X_train, self.Y_train,
            batch_size=self.batch_size,
            epochs=self.epochs,
            verbose=1,
            callbacks=[self.early_stop],
            validation_data=(self.X_test, self.Y_test)
        )
        models_dir = f'{self.project_dir}/data/models'
        os.makedirs(models_dir, exist_ok=True)
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.control['model_path'] = os.path.join(models_dir, f'model_{current_time}.h5')
        self.model.save(self.control['model_path'])

    # ---------------------------
    # Prediction (returns per-tile per-channel I/Q predictions)
    # ---------------------------
    def predict(self, tiles):
        """
        tiles: (N, ph, pw, C_real)  — the same patch tensor produced by create_patches().
        For complex mode:
          - tiles are reshaped to (N, ph, pw, C, 2)
          - model predicts per-slave outputs (I/Q). We build preds_pairs shape (N, ph, pw, C, 2)
            where preds_pairs[..., 0, :] = original master (normalized) and preds_pairs[..., c, :]
            for c>=1 are model predictions when giving slave-c as input.
          - We save flattened preds_flat = preds_pairs.reshape(N, ph, pw, C*2) for backward compatibility.
        Returns:
          preds_pairs (N, ph, pw, C, 2)
        """
        if self.control.get('model_path') and os.path.exists(self.control['model_path']):
            self.model = tensorflow.keras.models.load_model(self.control['model_path'], compile=False)

        if self.is_complex_mode:
            N, ph, pw, C_real = tiles.shape
            C = self.orig_C
            assert C_real == 2 * C
            tiles_pairs = tiles.reshape(N, ph, pw, C, 2)  # (N, ph, pw, C, 2)

            # prepare output container
            preds_pairs = np.zeros((N, ph, pw, C, 2), dtype=np.float32)

            # Keep the master channel as-is (normalized) in preds[... ,0,:]
            preds_pairs[..., 0, :] = tiles_pairs[..., 0, :]  # preserve master

            # prepare slave inputs (exclude master index 0)
            slaves = tiles_pairs[..., 1:, :]  # (N, ph, pw, C-1, 2)
            X_in = slaves.transpose(0, 3, 1, 2, 4).reshape(-1, ph, pw, 2)  # (N*(C-1), ph, pw, 2)
            print("Predict (complex) on (all slaves flattened):", X_in.shape)

            Y_pred_per_slave = self.model.predict(X_in, batch_size=self.batch_size, verbose=1)  # (N*(C-1), ph, pw, 2)

            # reshape back to (N, ph, pw, C-1, 2)
            Y_pred_pairs = Y_pred_per_slave.reshape(N, (C - 1), ph, pw, 2).transpose(0, 2, 3, 1, 4)

            # store into preds_pairs for channels 1..C-1
            preds_pairs[..., 1:, :] = Y_pred_pairs  # (N, ph, pw, C-1, 2)

            # also provide flattened version (N, ph, pw, C*2) for saving/old downstream code
            preds_flat = preds_pairs.reshape(N, ph, pw, C * 2)

            # save flattened preds (backwards compatible)
            preds_dir = f'{self.project_dir}/data/preds'
            os.makedirs(preds_dir, exist_ok=True)
            pred_name = os.path.join(
                preds_dir,
                f'preds_{os.path.split(self.control.get("model_path",""))[1].split(".")[0]}_{datetime.now().strftime("%Y%m%d_%H%M%S")}_flat.npy'
            )
            np.save(pred_name, preds_flat)
            self.control['pred_path'] = pred_name
            print("Saved flattened predictions:", pred_name)

            # also save structured preds (optional, easier debugging)
            pred_struct_name = pred_name.replace("_flat.npy", "_pairs.npy")
            np.save(pred_struct_name, preds_pairs)
            print("Saved structured (pairs) predictions:", pred_struct_name)

            return preds_pairs

        else:
            # Legacy path (single band)
            print("Predict (real) on:", tiles.shape)
            preds = self.model.predict(tiles, batch_size=self.batch_size, verbose=1)  # (N, ph, pw, 1)
            preds_dir = f'{self.project_dir}/data/preds'
            os.makedirs(preds_dir, exist_ok=True)
            pred_name = os.path.join(
                preds_dir,
                f'preds_{os.path.split(self.control.get("model_path",""))[1].split(".")[0]}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.npy'
            )
            np.save(pred_name, preds)
            self.control['pred_path'] = pred_name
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
        Loads saved structured predictions (N, ph, pw, C, 2) and stitches them back to full image:
          - Complex mode: loads _pairs.npy -> reshape to (N, ph, pw, C*2) -> reconstruct (H,W,C*2) -> inverse-normalize -> save as (H_orig, W_orig, C*2)
          - Real mode:    preds are (N, ph, pw, 1)  -> reconstruct (H,W,1)
        Saves merged output and returns it.
        """
        if not self.control.get('pred_path'):
            print("No prediction path found. Run prediction first.")
            return None

        if self.is_complex_mode:
            # Load the structured pairs file instead of flattened
            pairs_path = self.control['pred_path'].replace("_flat.npy", "_pairs.npy")
            if not os.path.exists(pairs_path):
                print(f"Pairs file not found: {pairs_path}. Using flattened predictions instead.")
                preds_pairs = np.load(self.control['pred_path'])  # fallback to flat
                print("Loaded flattened preds shape:", preds_pairs.shape)
            else:
                preds_pairs = np.load(pairs_path)  # (N, ph, pw, C, 2)
                print("Loaded pairs preds shape:", preds_pairs.shape)
                
                # Reshape to flattened format for reconstruction: (N, ph, pw, C*2)
                N, ph, pw, C, _ = preds_pairs.shape
                preds_pairs = preds_pairs.reshape(N, ph, pw, C * 2)
                print("Reshaped to flattened for reconstruction:", preds_pairs.shape)
        else:
            preds_pairs = np.load(self.control['pred_path'])  # flattened preds: (N, ph, pw, channels)
            print("Loaded preds shape:", preds_pairs.shape)

        # Reconstruct directly in channels-last order
        # tiles_padded_shapes stored as (C_real, H_pad, W_pad)
        C_real, H_pad, W_pad = self.tiles_padded_shapes
        H_orig, W_orig = self.orig_hw if self.orig_hw is not None else (H_pad, W_pad)

        # image_shape for reconstruction expects (H_pad, W_pad, channels_out)
        image_shape = (H_pad, W_pad, preds_pairs.shape[-1])
        reconstructed = self.reconstruct_from_patches_numpy(
            patches=preds_pairs,
            image_shape=image_shape,
            patch_size=self.patch_size,
            stride=self.stride
        )  # (H_pad, W_pad, C_out)

        # Crop to original shape
        reconstructed = reconstructed[:H_orig, :W_orig, :]
        print("Merged (H_orig,W_orig,C_out):", reconstructed.shape)

        if self.is_complex_mode:
            # We have all C channels interleaved I/Q (C_out should equal C_real = C*2)
            if self.norm_min is None or self.norm_max is None:
                raise RuntimeError("Normalization parameters missing — did you run create_patches with complex data?")

            # Denormalize all channels (channels-last)
            reconstructed_denorm = self.inverse_normalize(reconstructed)  # (H, W, C*2)

            # Save the denormalized result with shape (H_orig, W_orig, C*2) - no conversion to complex
            out_name = self.control['pred_path'].replace("preds_", "merged_").replace("_flat.npy", "_merged.npy")
            np.save(out_name, reconstructed_denorm)
            self.control['merged_path'] = out_name
            print(f"Merged image saved: {out_name} shape: {reconstructed_denorm.shape}")
            return reconstructed_denorm
        else:
            out_name = self.control['pred_path'].replace("preds_", "merged_").replace(".npy", "_merged.npy")
            np.save(out_name, reconstructed)
            self.control['merged_path'] = out_name
            print(f"Merged image saved: {out_name} shape: {reconstructed.shape}")
            return reconstructed

    def save_data(self):
        """
        Save the merged data back to original I and Q format using the original file paths.
        Loads the merged data (H, W, C*2) and splits it back into separate I and Q files
        using the exact same filenames and paths that were loaded during reading_data().
        """
        if not self.control.get('merged_path'):
            print("No merged data path found. Run merge_patches first.")
            return None
            
        if not self.is_complex_mode:
            print("save_data is only implemented for complex mode.")
            return None
            
        # Check if we have the original file paths stored
        if not hasattr(self, 'i_mst_files_all') or not hasattr(self, 'q_mst_files_all'):
            print("Original file paths not found. Make sure to run reading_data() first.")
            return None
            
        # Load the merged data (H, W, C*2)
        merged_data = np.load(self.control['merged_path'])
        print(f"Loaded merged data shape: {merged_data.shape}")
        
        H, W, C_times_2 = merged_data.shape
        C = C_times_2 // 2  # number of complex images
        
        # Reshape to (H, W, C, 2) format where last dim is [I, Q]
        data_pairs = merged_data.reshape(H, W, C, 2)
        
        # Extract I and Q components
        I_data = data_pairs[..., 0]  # (H, W, C) - all I components
        Q_data = data_pairs[..., 1]  # (H, W, C) - all Q components
        
        saved_files = []
        
        # Prepare all file lists in order: master files + filtered slave files
        all_i_files = self.i_mst_files_all + self.i_slv_files
        all_q_files = self.q_mst_files_all + self.q_slv_files
        
        print(f"Saving to {len(all_i_files)} I files and {len(all_q_files)} Q files")
        
        # Save each complex image back to its original file location
        for c in range(C):
            if c >= len(all_i_files) or c >= len(all_q_files):
                print(f"Warning: Not enough original files for complex image {c}")
                continue
                
            # Get original file paths
            original_i_path = all_i_files[c]
            original_q_path = all_q_files[c]
            
            # Prepare data for saving (flip back to match original ENVI format)
            i_data = I_data[:, :, c]
            q_data = Q_data[:, :, c]
            
            # Apply the reverse flipping that was done during loading
            i_data = np.flip(i_data, axis=0)
            i_data = np.flip(np.flip(i_data, axis=1), axis=0)
            
            q_data = np.flip(q_data, axis=0)
            q_data = np.flip(np.flip(q_data, axis=1), axis=0)
            
            # Use original paths to overwrite the original data
            i_output_path = original_i_path
            q_output_path = original_q_path
            
            # Ensure output directories exist
            os.makedirs(os.path.dirname(i_output_path), exist_ok=True)
            os.makedirs(os.path.dirname(q_output_path), exist_ok=True)
            
            # Save as ENVI format using rasterio with proper metadata
            try:
                # Read original metadata to preserve ENVI format parameters
                original_i_hdr_path = original_i_path.replace('.img', '.hdr')
                original_q_hdr_path = original_q_path.replace('.img', '.hdr')
                
                # Get metadata from original files if they exist
                i_meta = self._get_envi_metadata(original_i_path, original_i_hdr_path)
                q_meta = self._get_envi_metadata(original_q_path, original_q_hdr_path)
                
                # Update metadata for processed data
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
                
                # Save I component with metadata
                with rasterio.open(i_output_path, 'w', **i_meta) as dst:
                    dst.write(i_data, 1)
                
                # Save Q component with metadata
                with rasterio.open(q_output_path, 'w', **q_meta) as dst:
                    dst.write(q_data, 1)
                
                # Copy and update header files with proper band names
                self._copy_and_update_header_simple(original_i_path, i_output_path)
                self._copy_and_update_header_simple(original_q_path, q_output_path)
                    
                saved_files.extend([i_output_path, q_output_path])
                print(f"Saved complex image {c}:")
                print(f"  I: {os.path.basename(i_output_path)}")
                print(f"  Q: {os.path.basename(q_output_path)}")
                
            except Exception as e:
                print(f"Error saving complex image {c} as ENVI: {e}")
                # Fallback to numpy save
                i_npy_path = i_output_path.replace('.img', '.npy')
                q_npy_path = q_output_path.replace('.img', '.npy')
                np.save(i_npy_path, i_data)
                np.save(q_npy_path, q_data)
                saved_files.extend([i_npy_path, q_npy_path])
                print(f"Saved complex image {c} as numpy:")
                print(f"  I: {os.path.basename(i_npy_path)}")
                print(f"  Q: {os.path.basename(q_npy_path)}")
        
        # Update control with saved file paths
        self.control['saved_files'] = saved_files
        
        print(f"Total files saved: {len(saved_files)}")
        print("Original files have been overwritten with processed data")
        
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
    project_dir = os.path.dirname(os.path.abspath(__file__))
    model_trainer = ModelTrainer(project_dir)
    print("-"*50)
    print("Reading data...")
    if model_trainer.control.get('read_data', False):
        data = model_trainer.reading_data()
    print("-"*50)

    # If data is complex, use I/Q pipeline (skip amplitude log_transform)
    if np.iscomplexobj(locals().get('data', np.zeros((1,1,1)))):
        print("Complex-valued data detected => using I/Q pipeline.")
        amp = None
        model_trainer.is_complex_mode = True
    else:
        model_trainer.is_complex_mode = False
        print("Real-valued data detected.")
        if model_trainer.control.get('log_transform', False):
            print("-"*50)
            print("Log transforming data...")
            amp = model_trainer.log_transform(data)
        else:
            amp = data

    print("-"*50)
    print("Creating patches...")
    if model_trainer.control.get('create_patches', False):
        to_patch = data if model_trainer.is_complex_mode else amp
        tiles = model_trainer.create_patches(to_patch)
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
        # returns preds_pairs shape (N, ph, pw, C, 2) in complex-mode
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

