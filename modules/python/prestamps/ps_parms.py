# type: ignore
import os
import sys
from pathlib import Path
import numpy as np
from datetime import datetime
import json
import logging
from typing import Optional, Any, Dict

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.append(project_path)

from config.parser import ConfigParser

class Parms:
    def __init__(self, project_name="default", data_dir=None):
        """
        Initialize parameters class for PS/SB processing
        
        Args:
            project_conf_path (str): Path to project configuration file
        """
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        if data_dir is None:
            self.work_dir = self.config['processing_parameters']['current_result']
        else:
            self.work_dir = data_dir
        self.parms = {
            'Created': datetime.today(),
            'small_baseline_flag': 'n'  # PS ifgs with single masters
        }
        self.logger = self._setup_logger()
        self.load()
        
    def _setup_logger(self):
        """Setup logging configuration"""
        logger = logging.getLogger('Parms')
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger
        
    def _get_processor(self):
        """Get processor type from processor.txt file"""
        processor_file = Path(self.work_dir) / 'processor.txt'
        
        # Try to find processor.txt in current and parent directories
        for _ in range(3):
            if processor_file.exists():
                with open(processor_file, 'r') as f:
                    processor = f.read().strip()
                    if processor.lower() in ['gamma', 'doris']:
                        #self.logger.warning("This processor is not supported (doris and gamma)")
                        pass
                    return processor
            processor_file = Path('..') / processor_file
            
        return 'doris'  # default processor
        
    def _set_default_parameters(self):
        """Set default parameter values if not already set"""
        defaults = {
            'max_topo_err': 20,
            'quick_est_gamma_flag': 'y',
            'select_reest_gamma_flag': 'y',
            'filter_grid_size': 50,
            'filter_weighting': 'P-square',
            'gamma_change_convergence': 0.005,
            'gamma_max_iterations': 3,
            'slc_osf': 1,
            'clap_win': 32,
            'clap_low_pass_wavelength': 800,
            'clap_alpha': 1,
            'clap_beta': 0.3,
            'select_method': 'DENSITY',
            'gamma_stdev_reject': 0,
            'weed_time_win': 730,
            'weed_max_noise': float('inf'),
            'weed_zero_elevation': 'n',
            # 0 = off. Else: drop extra PS within this distance (m) in local xy (single-linkage clusters).
            'weed_proximity_m': 0,
            'weed_neighbours': 'n',
            'unwrap_patch_phase': 'n',
            'drop_ifg_index': [],
            'unwrap_la_error_flag': 'y',
            'unwrap_spatial_cost_func_flag': 'n',
            'unwrap_prefilter_flag': 'y',
            # y: allow grid-based auto IRLS vs SNAPHU when unwrap_method is generic; n: follow unwrap_method only
            'unwrap_snaphu': 'y',
            'unwrap_parallel': True,
            'ts_smooth_yearly': 'n',
            'ts_smooth_sigma_days': 365.25,
            # off | gaussian | trend_preserving | auto (GIS export: pick smoothing by spatial std of VLOS)
            'ts_smooth_mode': 'off',
            'ts_smooth_residual_sigma_days': 120.0,
            'ts_smooth_auto_target_mm_yr': 2.0,
            'ts_smooth_auto_max_rows': 8000,
            'unwrap_grid_size': 200,
            'unwrap_gold_n_win': 32,
            'unwrap_alpha': 8,
            'unwrap_time_win': 730,
            'unwrap_gold_alpha': 0.8,
            'unwrap_hold_good_values': 'n',
            'scla_drop_index': [],
            'scn_wavelength': 100,
            'scn_time_win': 365,
            'scn_deramp_ifg': [],
            'scn_kriging_flag': 'n',
            'ref_lon': [-float('inf'), float('inf')],
            'ref_lat': [-float('inf'), float('inf')],
            'ref_centre_lonlat': [0, 0],
            'ref_radius': float('inf'),
            'ref_velocity': 0,
            'n_cores': 1,
            'plot_dem_posting': 90,
            'plot_scatterer_size': 120,
            'plot_pixels_scatterer': 3,
            'plot_color_scheme': 'inflation',
            'shade_rel_angle': [90, 45],
            'lonlat_offset': [0, 0],
            'merge_standard_dev': float('inf'),
            'scla_method': 'L2',
            'scla_deramp': 'n',
            'subtr_tropo': 'n',
            'unwrap_needs_aps_pass2': 'n',
            'tropo_method': 'a_l',
            'dem_vertical_datum': 'orthometric',
            'geoid_model': 'EGM2008'
        }
        
        # Set SB-specific defaults
        if self.parms['small_baseline_flag'].lower() == 'y':
            defaults.update({
                'density_rand': 2,
                'percent_rand': 1,
                'weed_standard_dev': float('inf'),
                'unwrap_method': '3D_QUICK',
                'merge_resample_size': 100,
                'sb_scla_drop_index': [],
                'preserve_pixels': True,  # New parameter to preserve pixels during merge
                'disable_grid_resampling': False,  # New parameter to disable grid resampling
                'adaptive_grid': True,  # New parameter to control adaptive grid sizing
                'preserve_duplicates': False  # New parameter to control duplicate removal
            })
        else:
            defaults.update({
                'density_rand': 20,
                'percent_rand': 20,
                'weed_standard_dev': 1.0,
                'unwrap_method': '3D',
                'merge_resample_size': 0,
                'preserve_pixels': True,  # New parameter to preserve pixels during merge
                'disable_grid_resampling': False,  # New parameter to disable grid resampling
                'adaptive_grid': True,  # New parameter to control adaptive grid sizing
                'preserve_duplicates': False  # New parameter to control duplicate removal
            })
            
        # Apply defaults for missing parameters
        for key, value in defaults.items():
            if key not in self.parms:
                self.parms[key] = value
                
    def _load_lambda_heading(self):
        """Load lambda and heading from files"""
        for param, filename in [('lambda', 'lambda.1.in'), ('heading', 'heading.1.in')]:
            if param not in self.parms:
                filepath = Path(filename)
                for _ in range(3):
                    if filepath.exists():
                        try:
                            with open(filepath, 'r') as f:
                                self.parms[param] = float(f.read().strip())
                            break
                        except (ValueError, IOError):
                            pass
                    filepath = Path('..') / filepath
                else:
                    self.parms[param] = float('nan')
                    
    def initialize(self):
        """Initialize parameters with default values"""
        # Get processor type
        self.parms['insar_processor'] = self._get_processor()
        
        # Set default parameters
        self._set_default_parameters()
        
        # Load lambda and heading
        self._load_lambda_heading()
        
        # Save parameters
        self.save()
        
    def save(self):
        """Save parameters to file"""
        # Ensure work_dir is a Path object and normalize it
        work_dir_path = Path(self.work_dir)
        
        # Check if work_dir points to a 'raw' folder - if so, use parent
        if work_dir_path.name == 'raw':
            work_dir_path = work_dir_path.parent
        
        # Ensure work_dir doesn't point to a 'process' folder - if so, use parent
        if work_dir_path.name == 'process':
            work_dir_path = work_dir_path.parent
        
        os.makedirs(work_dir_path / 'process', exist_ok=True)
        parmfile = work_dir_path / 'process/parms.json'
        
        try:
            # Convert datetime to string for JSON serialization
            parms_dict = self.parms.copy()
            parms_dict['Created'] = parms_dict['Created'].strftime('%Y-%m-%d')
            
            with open(parmfile, 'w') as f:
                json.dump(parms_dict, f, indent=4)
                
            # Log new parameters
            for key, value in self.parms.items():
                if isinstance(value, (int, float)):
                    #self.logger.info(f"{key} = {value}")
                    None
                else:
                    #self.logger.info(f"{key} = {str(value)}")
                    None
                    
        except (IOError, PermissionError) as e:
            self.logger.warning(f"Could not save parameters: {str(e)}")
            
    def load(self):
        """Load parameters from file"""
        parmfile = Path(self.work_dir) / 'process/parms.json'
        
        if parmfile.exists():
            try:
                with open(parmfile, 'r') as f:
                    loaded_parms = json.load(f)
                    # Convert Created string back to datetime
                    loaded_parms['Created'] = datetime.strptime(
                        loaded_parms['Created'], '%Y-%m-%d')
                    self.parms.update(loaded_parms)
            except (IOError, json.JSONDecodeError) as e:
                self.logger.error(f"Error loading parameters: {str(e)}")
                
    def get(self, key, default=None):
        """Get parameter value"""
        return self.parms.get(key, default)
        
    def set(self, key, value):
        """Set parameter value"""
        self.parms[key] = value
        
    def __getitem__(self, key):
        """Allow dictionary-like access to parameters"""
        return self.parms[key]
        
    def __setitem__(self, key, value):
        """Allow dictionary-like setting of parameters"""
        self.parms[key] = value

if __name__ == "__main__":
    # Example usage
    parms = Parms()
    parms.initialize() 