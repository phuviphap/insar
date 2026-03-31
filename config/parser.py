# type: ignore
import json
import os
import time
import psutil
import platform
from typing import Optional, Dict, Any, List, Union
import distro
import subprocess

# Local imports
try:
    from modules.utils.imagery_db import ImageryDB
except ImportError:
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from modules.utils.imagery_db import ImageryDB

class ConfigParser:
    def __init__(self, config_path: str, readonly: bool = False):
        # If the caller passes config/config.json but a root-level config.json exists,
        # prefer the root one (user-specific, gitignored, never committed).
        abs_path = os.path.abspath(config_path)
        if (os.path.basename(abs_path) == 'config.json'
                and os.path.basename(os.path.dirname(abs_path)) == 'config'):
            root_dir = os.path.dirname(os.path.dirname(abs_path))
            root_config = os.path.join(root_dir, 'config.json')
            if os.path.exists(root_config):
                abs_path = root_config
            elif not os.path.exists(abs_path) and not readonly:
                # Neither root nor config/ version exists — create at root level (same as in.json/control.json)
                with open(root_config, 'w') as fw:
                    fw.write('{}')
                abs_path = root_config
        self.config_path = abs_path.replace('\\', '/')
        self.readonly = readonly
        self.config = self._load_config()
        # Derive project_path from config.json location.
        # If config.json is inside a 'config/' subdirectory, project_path is the parent.
        # If config.json is at the project root (gitignored), project_path IS that directory.
        config_dir = os.path.dirname(self.config_path)
        if os.path.basename(config_dir) == 'config':
            self.project_path = os.path.abspath(os.path.dirname(config_dir)).replace('\\', '/')
        else:
            self.project_path = os.path.abspath(config_dir).replace('\\', '/')
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file, with one retry for transient write contention"""
        for attempt in range(2):
            try:
                with open(self.config_path, 'r') as f:
                    content = f.read()
                if not content.strip():
                    raise json.JSONDecodeError("empty file", "", 0)
                return json.loads(content)
            except FileNotFoundError:
                raise FileNotFoundError(f"Configuration file not found at {self.config_path}")
            except json.JSONDecodeError:
                if attempt == 0:
                    time.sleep(0.1)
                    continue
                raise ValueError(f"Invalid JSON format in configuration file {self.config_path}")
    
    def reload_config(self) -> None:
        """Reload configuration from JSON file to get latest values"""
        self.config = self._load_config()
    
    def get_project_config(self, project_name: str) -> Dict[str, Any]:
        """Get configuration for a specific project"""
        projects = self.config.setdefault('projects', {})

        # Auto-create a project entry when it does not exist
        if project_name not in projects:
            # Check if this is a base project name (no _DESC or _ASC suffix)
            if not project_name.endswith("_DESC") and not project_name.endswith("_ASC"):
                desc_name = f"{project_name}_DESC"
                asc_name = f"{project_name}_ASC"
                
                # Create DESC sub-project
                if desc_name not in projects:
                    projects[desc_name] = self._create_project_config(desc_name)
                    # Always update paths using self.project_path
                    projects[desc_name] = self._validate_and_fix_paths(projects[desc_name], desc_name)
                
                # Create ASC sub-project
                if asc_name not in projects:
                    projects[asc_name] = self._create_project_config(asc_name)
                    # Always update paths using self.project_path
                    projects[asc_name] = self._validate_and_fix_paths(projects[asc_name], asc_name)
                
                self._save_config()
                # Return DESC config as default (no base project config created)
                return projects[desc_name]
            else:
                # Sub-project: create normally
                projects[project_name] = self._create_project_config(project_name)
                # Always update paths using self.project_path
                projects[project_name] = self._validate_and_fix_paths(projects[project_name], project_name)
                self._save_config()

        config = projects[project_name]
        
        # Always validate and fix paths to use self.project_path (ensures paths are correct on any system)
        config = self._validate_and_fix_paths(config, project_name)
        
        return config
    
    def _validate_and_fix_paths(self, config: Dict[str, Any], project_name: str) -> Dict[str, Any]:
        """Always update paths in config to use self.project_path derived from config.json location"""
        # Normalize project_path to use forward slashes
        project_path = self.project_path.replace('\\', '/')
        
        # Read BBOX and FRAME from in.json to preserve correct values
        in_json_path = os.path.join(self.project_path, 'in.json').replace('\\', '/')
        
        bbox_from_json = None
        frame_from_json = None
        mask_from_json = None
        forced_points_from_json = None
        phase_linking_from_json = None
        shp_test_from_json = None
        stamps_flag_from_json = None
        imagery_root_from_json = None
        download_range_from_json = None
        in_config = {}

        if os.path.exists(in_json_path):
            try:
                with open(in_json_path, 'r') as f:
                    in_config = json.load(f)
                    # Get BBOX from in.json if available and valid
                    bbox_val = in_config.get('search', {}).get('bbox') or in_config.get('BBOX')
                    if bbox_val:
                        if isinstance(bbox_val, list) and len(bbox_val) == 4:
                            if all(x is not None for x in bbox_val):
                                bbox_from_json = bbox_val

                    # Get FRAME from in.json if available
                    frame_val = in_config.get('search', {}).get('frame')
                    if frame_val is None:
                        frame_val = in_config.get('FRAME')
                    if frame_val is not None:
                        # FRAME can be a single number or list [desc_frame, asc_frame]
                        if isinstance(frame_val, list) and len(frame_val) >= 2:
                            # Extract frame based on project direction
                            if project_name.endswith("_DESC"):
                                frame_from_json = frame_val[0]
                            elif project_name.endswith("_ASC"):
                                frame_from_json = frame_val[1] if len(frame_val) > 1 else frame_val[0]
                            else:
                                frame_from_json = frame_val[0] if len(frame_val) > 0 else None
                        elif isinstance(frame_val, list) and len(frame_val) == 1:
                            frame_from_json = frame_val[0]
                        else:
                            frame_from_json = frame_val

                    # Get MASK and FORCED_POINTS
                    stamps_cfg = in_config.get('stamps', {})
                    mask_from_json = stamps_cfg.get('mask') if stamps_cfg.get('mask') is not None else in_config.get('MASK')
                    forced_points_from_json = stamps_cfg.get('forced_points') if stamps_cfg.get('forced_points') is not None else in_config.get('FORCED_POINTS')

                    # Override phase linking method if specified in in.json
                    tomo_cfg = in_config.get('tomo', {})
                    phase_linking_from_json = tomo_cfg.get('phase_linking_method') or in_config.get('tomo_phase_linking_method')
                    shp_test_from_json = tomo_cfg.get('shp_test') or in_config.get('tomo_shp_test')

                    # Get STAMPS flag to filter result folders by processing type
                    stamps_flag_from_json = stamps_cfg.get('mode') or in_config.get('STAMPS')

                    # Get DOWNLOAD_RANGE
                    search_cfg = in_config.get('search', {})
                    dr = search_cfg.get('download_range') or in_config.get('DOWNLOAD_RANGE')
                    if dr and isinstance(dr, list) and len(dr) >= 2:
                        download_range_from_json = dr

                    # Get optional imagery_root (base archive path) from in.json
                    imagery_root_from_json = (
                        search_cfg.get('imagery_root')
                        or search_cfg.get('root_folder')
                        or in_config.get('imagery_root')
                        or in_config.get('root_folder')
                        or in_config.get('imagery', {}).get('root_folder')
                        or in_config.get('imagery', {}).get('imagery_root')
                    )
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                pass
        
        # Get project_definition
        project_def = config.get('project_definition', {})

        # Always keep project_name consistent with the project key
        # (prevents DESC project_name leaking into ASC config via merge)
        if project_name.endswith(('_DESC', '_ASC')):
            config['project_name'] = project_name

        # Always update project folder to use self.project_path
        project_def['project_folder'] = project_path
        
        # Update all folder paths based on project_path
        data_folder = os.path.join(project_path, 'data').replace('\\', '/')
        project_def['data_folder'] = data_folder + '/'
        project_def['graphs_folder'] = os.path.join(project_path, 'modules', 'snap2stamps', 'graphs').replace('\\', '/') + '/'
        project_def['log_folder'] = os.path.join(project_path, 'logs').replace('\\', '/') + '/'
        
        # Get direction from project name first, then fall back to config
        direction = None
        if project_name.endswith("_ASC"):
            direction = "ASCENDING"
        elif project_name.endswith("_DESC"):
            direction = "DESCENDING"
        
        # If not found in project name, get from config
        if not direction:
            direction = config.get('search_parameters', {}).get('direction', 'DESCENDING')
        
        # Ensure direction is uppercase
        direction = direction.upper() if direction else 'DESCENDING'
        
        # Update search_parameters direction to match
        search_params = config.get('search_parameters', {})
        search_params['direction'] = direction
        
        # Update frame from in.json if available, otherwise keep existing
        if frame_from_json is not None:
            search_params['frame'] = frame_from_json

        # Update download range (start_date, end_date)
        if download_range_from_json:
            search_params['start_date'] = download_range_from_json[0]
            search_params['end_date'] = download_range_from_json[1]

        imagery_cfg = config.get('imagery', {})
        imagery_cfg.setdefault('root_folder', '')
        config['imagery'] = imagery_cfg

        project_def['master_folder'] = os.path.join(data_folder, 'master', direction).replace('\\', '/') + '/'
        project_def['slaves_folder'] = os.path.join(data_folder, 'slaves', direction).replace('\\', '/') + '/'
        project_def['coreg_folder'] = os.path.join(project_path, 'process', 'coreg').replace('\\', '/') + '/'
        project_def['ifg_folder'] = os.path.join(project_path, 'process', 'ifg').replace('\\', '/') + '/'
        project_def['stamp_folder'] = os.path.join(project_path, 'results').replace('\\', '/') + '/'
        project_def['config_path'] = os.path.join(project_path, 'modules', 'snap2stamps', 'bin', 'project.conf').replace('\\', '/')
        
        # Update master path if it exists - extract date and rebuild with new project path
        if 'master' in project_def and project_def['master']:
            old_master = project_def['master']
            # Extract date folder from old master path
            # Format: old_project_folder/data/master/DIRECTION/YYYYMMDD/YYYYMMDD_M.dim
            parts = old_master.replace('\\', '/').split('/')
            if 'master' in parts:
                master_idx = parts.index('master')
                if master_idx + 2 < len(parts):
                    date_part = parts[master_idx + 2]
                    new_master = os.path.join(project_def['master_folder'], date_part, f"{date_part}_M.dim").replace('\\', '/')
                    project_def['master'] = new_master
        
        # Scan result folders and update current_result based on orbit.txt and version numbers
        self._scan_and_update_result_folders(project_name, project_def, config, stamps_flag_from_json)
        
        # Update cache files
        cache_files = config.get('cache_files', {})
        cache_files['download_cache'] = os.path.join(data_folder, 'download_cache.txt').replace('\\', '/')
        cache_files['broken_cache'] = os.path.join(data_folder, 'broken_cache.txt').replace('\\', '/')
        cache_files['baseline_cache'] = os.path.join(data_folder, 'baseline_cache.txt').replace('\\', '/')
        
        # Update search parameters
        search_params['datalake'] = os.path.join(data_folder, 'lake.json').replace('\\', '/')
        
        # Remove frame_desc and frame_asc if they exist (sub-projects should only have 'frame')
        if 'frame_desc' in search_params:
            del search_params['frame_desc']
        if 'frame_asc' in search_params:
            del search_params['frame_asc']
        
        # Update BBOX from in.json if available, otherwise keep existing
        if bbox_from_json is not None:
            aoi_bbox = config.get('aoi_bbox', {})
            aoi_bbox['lon_min'] = bbox_from_json[0]
            aoi_bbox['lat_min'] = bbox_from_json[1]
            aoi_bbox['lon_max'] = bbox_from_json[2]
            aoi_bbox['lat_max'] = bbox_from_json[3]
            config['aoi_bbox'] = aoi_bbox
            
        # Update MASK and FORCED_POINTS
        if mask_from_json is not None:
            config['MASK'] = mask_from_json
        if forced_points_from_json is not None:
            config['FORCED_POINTS'] = forced_points_from_json

        # Ensure imagery configuration exists for this project.
        # Only set imagery_root if explicitly provided in in.json.
        # If not provided, leave root_folder empty so that callers fall back
        # to scanning the project's data/ folder (original behaviour).
        imagery_cfg = config.get('imagery', {})
        if imagery_root_from_json:
            imagery_root = os.path.abspath(str(imagery_root_from_json)).replace('\\', '/')
            if not imagery_root.endswith('/'):
                imagery_root = imagery_root + '/'
            imagery_cfg['root_folder'] = imagery_root
        else:
            # Explicitly clear so null/absent in in.json always disables imagery_root,
            # even if config.json already has a stale non-empty value.
            imagery_cfg['root_folder'] = ''
        config['imagery'] = imagery_cfg

        if phase_linking_from_json is not None:
            config.setdefault('processing_parameters', {}).setdefault(
                'psds_optimization', {})['phase_linking_method'] = phase_linking_from_json
        if shp_test_from_json is not None:
            config.setdefault('processing_parameters', {}).setdefault(
                'psds_optimization', {})['shp_test'] = shp_test_from_json

        # VSAR hybrid PS+DS configuration
        _vsar = in_config.get('vsar', {})
        vsar_cfg = {
            'enabled': _vsar.get('enabled', in_config.get('VSAR_ENABLED', False)),
            'phase_linking_method': _vsar.get('phase_linking_method') or in_config.get('vsar_phase_linking_method', 'emi'),
            'shp_test': _vsar.get('shp_test') or in_config.get('vsar_shp_test', 'bws'),
            'calwin': _vsar.get('calwin') or in_config.get('vsar_calwin', [15, 15]),
            'alpha': _vsar['alpha'] if 'alpha' in _vsar else in_config.get('vsar_alpha', 0.05),
            'bronum_min': _vsar['bronum_min'] if 'bronum_min' in _vsar else in_config.get('vsar_bronum_min', 5),
            'coh_min': _vsar['coh_min'] if 'coh_min' in _vsar else in_config.get('vsar_coh_min', 0.4),
            'tile_size': _vsar.get('tile_size') or in_config.get('vsar_tile_size', 512),
            'reference_idx': _vsar['reference_idx'] if 'reference_idx' in _vsar else in_config.get('vsar_reference_idx', 0),
            'exclude_ps': _vsar['exclude_ps'] if 'exclude_ps' in _vsar else in_config.get('vsar_exclude_ps', True),
        }
        config.setdefault('processing_parameters', {})['vsar'] = vsar_cfg

        # Update snap_gpt path based on platform
        plf = platform.system()
        snap_gpt = config.get('snap_gpt', {})
        if plf == "Windows":
            gpt = "C:/Program Files/snap/bin/gpt.exe"
        elif plf == "Linux":
            ubuntu_version = distro.version()
            if ubuntu_version.startswith("18."):
                gpt = os.path.split(os.path.abspath(__file__))[0].split('insar')[0] + 'snap/bin/gpt'
            elif not os.path.exists("/usr/local/snap/bin/gpt"):
                username = subprocess.check_output(["whoami"]).decode('utf-8').strip()
                gpt = f"/home/{username}/snap/bin/gpt"
            else:
                gpt = "/usr/local/snap/bin/gpt"
        else:
            # Default fallback (macOS or other)
            gpt = "/usr/local/snap/bin/gpt"
        snap_gpt['gptbin_path'] = gpt.replace('\\', '/')
        config['snap_gpt'] = snap_gpt
        
        # Save updated config
        self.config['projects'][project_name] = config
        self._save_config()
        
        return config
    
    def update_project_config(self, project_name: str, config_data: Dict[str, Any]) -> None:
        """Update configuration for a specific project"""
        projects = self.config.setdefault('projects', {})
        
        # Check if this is a base project name (no _DESC or _ASC suffix)
        if not project_name.endswith("_DESC") and not project_name.endswith("_ASC"):
            # Base project: update both DESC and ASC sub-projects
            desc_name = f"{project_name}_DESC"
            asc_name = f"{project_name}_ASC"
            
            # Update DESC sub-project if it exists
            if desc_name in projects:
                # Merge config_data into DESC config (preserve direction-specific values)
                desc_config = projects[desc_name]
                for key, value in config_data.items():
                    # Never overwrite project_name — sub-project must keep its own name
                    if key == 'project_name':
                        continue
                    if isinstance(value, dict) and isinstance(desc_config.get(key), dict):
                        # Merge dictionaries, but skip direction-specific fields
                        sub_dict = dict(value)
                        if key == 'project_definition':
                            sub_dict.pop('master', None)  # master is direction-specific
                        desc_config[key].update(sub_dict)
                    else:
                        desc_config[key] = value
                # Always force project_name to the correct sub-project name
                desc_config['project_name'] = desc_name
                projects[desc_name] = desc_config
                # Always validate and fix paths after update
                projects[desc_name] = self._validate_and_fix_paths(projects[desc_name], desc_name)

            # Update ASC sub-project if it exists
            if asc_name in projects:
                # Merge config_data into ASC config (preserve direction-specific values)
                asc_config = projects[asc_name]
                for key, value in config_data.items():
                    # Never overwrite project_name — sub-project must keep its own name
                    if key == 'project_name':
                        continue
                    if isinstance(value, dict) and isinstance(asc_config.get(key), dict):
                        # Merge dictionaries, but skip direction-specific fields
                        sub_dict = dict(value)
                        if key == 'project_definition':
                            sub_dict.pop('master', None)  # master is direction-specific
                        asc_config[key].update(sub_dict)
                    else:
                        asc_config[key] = value
                # Always force project_name to the correct sub-project name
                asc_config['project_name'] = asc_name
                projects[asc_name] = asc_config
                # Always validate and fix paths after update
                projects[asc_name] = self._validate_and_fix_paths(projects[asc_name], asc_name)
            
            # If neither sub-project exists, create them first
            if desc_name not in projects and asc_name not in projects:
                # Create sub-projects first
                self.get_project_config(desc_name)
                self.get_project_config(asc_name)
                # Then update them
                self.update_project_config(project_name, config_data)
                return
        else:
            # Sub-project: update normally
            if project_name not in projects:
                # If project doesn't exist, create it first
                projects[project_name] = self._create_project_config(project_name)
            # Merge config_data into existing config (always update paths)
            existing_config = projects[project_name]
            for key, value in config_data.items():
                if isinstance(value, dict) and isinstance(existing_config.get(key), dict):
                    # Merge dictionaries - always update paths
                    existing_config[key].update(value)
                else:
                    # Replace entire section
                    existing_config[key] = value
            projects[project_name] = existing_config
            # Always validate and fix paths after update
            projects[project_name] = self._validate_and_fix_paths(projects[project_name], project_name)
        
        self._save_config()
    
    def _save_config(self) -> None:
        """Save configuration to JSON file. Skipped in readonly mode (worker processes)."""
        if self.readonly:
            return
        tmp_path = self.config_path + f'.{os.getpid()}.tmp'
        try:
            with open(tmp_path, 'w') as f:
                json.dump(self.config, f, indent=2)
            os.replace(tmp_path, self.config_path)
        except (PermissionError, OSError):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    
    def _scan_and_update_result_folders(self, project_name: str, project_def: Dict[str, Any], config: Dict[str, Any], stamps_flag: str = None) -> None:
        """Scan result folders to detect DESCENDING/ASCENDING based on orbit.txt and update current_result.
        Prioritizes orbit.txt, falls back to largest odd version for DESCENDING, even for ASCENDING.
        Only considers folders matching stamps_flag type (NORMAL, PSDS, TOMO) when provided.
        """
        stamp_folder = project_def.get('stamp_folder', '')
        if not stamp_folder or not os.path.exists(stamp_folder):
            return

        # Determine if this is DESCENDING or ASCENDING project
        is_desc = project_name.endswith("_DESC")
        is_asc = project_name.endswith("_ASC")

        if not is_desc and not is_asc:
            # Base project - scan for both directions
            return

        target_direction = "DESCENDING" if is_desc else "ASCENDING"

        # Scan all result folders
        candidate_folders = []
        try:
            for folder_name in os.listdir(stamp_folder):
                folder_path = os.path.join(stamp_folder, folder_name)
                if not os.path.isdir(folder_path):
                    continue

                # Check if it matches INSAR_*_*_v* pattern
                if not folder_name.startswith("INSAR_") or "_v" not in folder_name:
                    continue

                # Filter by processing type (NORMAL, PSDS, TOMO, etc.) if stamps_flag is known
                if stamps_flag:
                    folder_type = folder_name.upper()
                    flag_upper = stamps_flag.upper()
                    if f"_{flag_upper}_" not in folder_type:
                        continue
                
                # Extract version number
                try:
                    version_str = folder_name.split("_v")[-1]
                    version_num = int(version_str)
                except (ValueError, IndexError):
                    continue
                
                # Check for orbit.txt in input folder
                orbit_file = os.path.join(folder_path, "input", "orbit.txt")
                folder_direction = None
                if os.path.exists(orbit_file):
                    try:
                        with open(orbit_file, 'r') as f:
                            orbit_content = f.read().strip().upper()
                            if "DESCENDING" in orbit_content:
                                folder_direction = "DESCENDING"
                            elif "ASCENDING" in orbit_content:
                                folder_direction = "ASCENDING"
                    except:
                        pass
                
                # Fallback to version parity if orbit.txt is missing or invalid
                if not folder_direction:
                    folder_direction = "DESCENDING" if version_num % 2 != 0 else "ASCENDING"
                
                # If it matches our target direction, add to candidates
                if folder_direction == target_direction:
                    candidate_folders.append((version_num, folder_path))
                    
        except Exception as e:
            print(f"-> Warning: Error scanning result folders: {e}")
            return
        
        # Update current_result based on candidates
        if candidate_folders:
            processing_params = config.get('processing_parameters', {})
            existing_result = processing_params.get('current_result', '')

            # Don't override current_result if it already points to a valid existing path.
            # The explicit value set by _update_config (after export) must be preserved so
            # that switching stamps_flag (e.g. NORMAL → TOMO) picks the correct core-type
            # folder even when multiple INSAR_*_v* folders with the same version number exist.
            if existing_result and os.path.exists(existing_result):
                return

            # Sort by version number and take the highest one
            candidate_folders.sort(key=lambda x: x[0], reverse=True)
            highest_version_folder = candidate_folders[0][1]

            processing_params['current_result'] = highest_version_folder.replace('\\', '/')
            config['processing_parameters'] = processing_params

    def _create_project_config(self, project_name: str) -> Dict[str, Any]:
        """
        Create a new project configuration using the default project as a template.
        Falls back to sensible paths relative to the repository root if defaults
        are missing.
        """
        base_projects = self.config.get('projects', {})
        template = base_projects.get('default', {})

        # Deep copy template without mutating the default
        new_project: Dict[str, Any] = json.loads(json.dumps(template))

        # Always use self.project_path (derived from config.json location)
        base_dir = self.project_path

        def ensure_section(section: str, default_value: Dict[str, Any]) -> Dict[str, Any]:
            new_project.setdefault(section, {})
            if not isinstance(new_project[section], dict):
                new_project[section] = {}
            for key, value in default_value.items():
                new_project[section].setdefault(key, value)
            return new_project[section]

        def normalize(path: str) -> str:
            return path.replace('//', '/')

        # Determine direction from project name suffix
        direction = None
        if project_name.endswith("_ASC"):
            direction = "ASCENDING"
        elif project_name.endswith("_DESC"):
            direction = "DESCENDING"
        
        # Always use direction-specific folders following snap2stamps.py structure:
        # data/master/DESCENDING, data/master/ASCENDING, data/slaves/DESCENDING, data/slaves/ASCENDING
        # When direction is specified, use that specific direction folder
        # When direction is not specified, default to DESCENDING but all direction folders will be created
        if direction:
            # Direction-specific project: use the specific direction folder
            master_folder = normalize(f"{base_dir}/data/master/{direction}/")
            slaves_folder = normalize(f"{base_dir}/data/slaves/{direction}/")
        else:
            # Base project (no direction): use DESCENDING as default
            master_folder = normalize(f"{base_dir}/data/master/DESCENDING/")
            slaves_folder = normalize(f"{base_dir}/data/slaves/DESCENDING/")

        # Determine suffix for other folders (logs, coreg, ifg, results) if using split processing
        suffix = ""
        if project_name.endswith("_ASC") or project_name.endswith("_DESC"):
            suffix = "_" + project_name.split("_")[-1]

        # Project definition & paths - always use direction-specific folders
        ensure_section('project_definition', {
            'project_folder': base_dir,
            'graphs_folder': normalize(f"{base_dir}/modules/snap2stamps/graphs/"),
            'log_folder': normalize(f"{base_dir}/logs/"),
            'data_folder': normalize(f"{base_dir}/data/"),
            'master_folder': master_folder,
            'slaves_folder': slaves_folder,
            'coreg_folder': normalize(f"{base_dir}/process/coreg/"),
            'ifg_folder': normalize(f"{base_dir}/process/ifg/"),
            'stamp_folder': normalize(f"{base_dir}/results/"),
            'config_path': normalize(f"{base_dir}/modules/snap2stamps/bin/project.conf")
        })
        
        # Don't create folders here - folders should only be created by Initialize class
        # Creating folders here can cause issues if called during config access
        # Folders will be created properly when Initialize.__init__ is called

        # Cache files
        ensure_section('cache_files', {
            'download_cache': normalize(f"{base_dir}/data/download_cache.txt"),
            'broken_cache': normalize(f"{base_dir}/data/broken_cache.txt"),
            'baseline_cache': normalize(f"{base_dir}/data/baseline_cache.txt")
        })

        # Search parameters
        # Direction is already determined above
        # If no direction suffix, default to DESCENDING (no base projects with direction=null)
        final_direction = direction if direction else "DESCENDING"
        ensure_section('search_parameters', {
            'datalake': normalize(f"{base_dir}/data/lake.json"),
            'direction': final_direction,  # Always set to a direction (DESCENDING or ASCENDING)
            'frame': None
        })

        # Processing parameters
        ensure_section('processing_parameters', {
            'iw1': 'IW1',
            'first_burst': 5,
            'last_burst': 5,
            'old_master': None,
            'max_perp': 150.0,
            'da_threshold': 0.4,
            'reest_flag': 1,
            'current_result': None,
            'ministack': 5,
            'unified': 0,
            'ptype': None,
            'max_topo_err': None,  # Will be calculated from HoA during export
            'psds_optimization': {
                'max_mle_iterations': 10,
                'early_stopping_tolerance': 0.0001,
                'block_processing_size': 1,
                'adaptive_coherence_threshold': 0.6,
                'phase_linking_method': 'adaptive'
            },
            'coherence_optimization': {
                'vectorized_processing': True,
                'parallel_chunks': True,
                'n_coherence_workers': max(1, round((os.cpu_count() or 2) * 0.8)),
                'use_stride_tricks': True,
                'chunk_size_lines': 50
            }
        })

        # Bounding box and other metadata
        ensure_section('aoi_bbox', {
            'lon_min': None,
            'lat_min': None,
            'lon_max': None,
            'lat_max': None
        })

        ensure_section('snap_gpt', {
            'gptbin_path': "C:/Program Files/snap/bin/gpt.exe" if platform.system() == "Windows" else "/usr/local/snap/bin/gpt"
        })

        ensure_section('api_flags', {'comsar': 0})

        ensure_section('gnss', {
            'remote_gnssfile': '',
            'server_name': '',
            'server_ip': '',
            'nrovers': 2
        })

        # Use available resources by default
        ensure_section('computing_resources', {
            'cpu': max(1, round((os.cpu_count() or 2) * 0.8)),
            'cache': f"{max(1, round(psutil.virtual_memory().total / (1024 ** 3) * 0.5))}G"
        })

        # Assign project name for traceability
        new_project.setdefault('project_name', project_name)

        return new_project

class Initialize:
    def __init__(self, bbox: List[float], direction: str, frame, sub_swath: Optional[str] = None, 
                 max_perp: Optional[float] = None, ptype: Optional[str] = None, 
                 stack_size: Optional[int] = None, unified_flag: Optional[int] = None,
                 project_name: str = "default", config_path: Optional[str] = None):
        super().__init__()
        plf = platform.system()
        
        self.bbox = bbox
        self.direction = direction
        self.frame = frame
        self.sub_swath = sub_swath
        self.max_perp = max_perp
        self.ptype = ptype
        self.stack_size = stack_size
        self.unified_flag = unified_flag
        self.project_name = project_name
        
        # Initialize config parser
        if not config_path:
            config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                     'config', 'config.json')
        self.config_parser = ConfigParser(config_path)
        
        # Read in.json to get BBOX and FRAME if not provided
        in_json_path = os.path.join(os.path.dirname(config_path), '..', 'in.json')
        in_json_path = os.path.abspath(in_json_path).replace('\\', '/')
        
        # Load BBOX and FRAME from in.json if parameters are None/empty
        if (not self.bbox or all(x is None for x in self.bbox)) and os.path.exists(in_json_path):
            try:
                with open(in_json_path, 'r') as f:
                    in_config = json.load(f)
                    bbox_val = in_config.get('search', {}).get('bbox') or in_config.get('BBOX')
                    if bbox_val:
                        self.bbox = bbox_val
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                pass  # Use provided bbox or default

        # Load FRAME from in.json if not provided
        if self.frame is None and os.path.exists(in_json_path):
            try:
                with open(in_json_path, 'r') as f:
                    in_config = json.load(f)
                    frame_value = in_config.get('search', {}).get('frame') or in_config.get('FRAME')
                    if frame_value is not None:
                        # FRAME can be a single number or list [desc_frame, asc_frame]
                        if isinstance(frame_value, list) and len(frame_value) >= 2:
                            # First number is for descending, second for ascending
                            self.frame = frame_value
                        elif isinstance(frame_value, list) and len(frame_value) == 1:
                            # Single value in list, use for both
                            self.frame = frame_value[0]
                        elif frame_value is not None:
                            # Single number
                            self.frame = frame_value
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                pass  # Use provided frame or default
        
        # Get project folder - check existing config first, then use config parser's project_path
        # Always validate that the path exists on the current system
        project_folder = None
        if self.project_name in self.config_parser.config.get('projects', {}):
            existing_config = self.config_parser.config['projects'][self.project_name]
            existing_project_folder = existing_config.get('project_definition', {}).get('project_folder')
            if existing_project_folder:
                # Normalize path separators
                existing_project_folder = existing_project_folder.replace('\\', '/')
                # Check if path exists on current system
                if os.path.exists(existing_project_folder):
                    project_folder = os.path.abspath(existing_project_folder).replace('\\', '/')
        
        # If no existing project folder found or path doesn't exist, use config parser's project_path
        # This ensures folders are created in the correct project root, not in config folder
        if not project_folder:
            project_folder = self.config_parser.project_path.replace('\\', '/')
        
        # Normalize Windows path format (only on Windows)
        if plf == "Windows":
            project_in_disk = project_folder[0].upper()
            if ':' in project_folder:
                project_folder = f"{project_in_disk}:{project_folder.split(':')[1]}"
        
        # Determine direction: use passed direction parameter first, then check project name suffix
        if direction is None:
            # If direction not passed, infer from project name suffix
            if project_name.endswith("_ASC"):
                direction = "ASCENDING"
            elif project_name.endswith("_DESC"):
                direction = "DESCENDING"
            else:
                # No direction specified and no suffix: default to DESCENDING
                direction = "DESCENDING"
        else:
            # Normalize direction to uppercase
            direction = direction.upper() if direction else "DESCENDING"
        
        # Check if this is a base project name (no _DESC or _ASC suffix)
        is_base_project = not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC")

        # Determine available directions from ImageryDB if possible
        db_directions = set()
        if os.path.exists(in_json_path):
            try:
                with open(in_json_path, 'r') as f:
                    in_config = json.load(f)
                    imagery_root = in_config.get('search', {}).get('imagery_root') or in_config.get('imagery_root') or in_config.get('imagery', {}).get('root_folder')
                    if imagery_root:
                        idb = ImageryDB(imagery_root, project_name=self.project_name if is_base_project else self.project_name.rsplit('_', 1)[0])
                        dr = in_config.get('search', {}).get('download_range') or in_config.get('DOWNLOAD_RANGE', [None, None])
                        products = idb.list_ready_products(start_date=dr[0], end_date=dr[1])
                        for p in products:
                            db_directions.add(p['direction'].upper())
                        if products:
                            print(f"-> ImageryDB: Found {len(products)} products ({', '.join(db_directions)})")
            except:
                pass

        # If base project, create both DESC and ASC sub-projects
        if is_base_project:
            desc_name = f"{self.project_name}_DESC"
            asc_name = f"{self.project_name}_ASC"

            # Check if we should create sub-projects based on DB or existing data/ folders.
            # Filesystem check covers both slaves/ and master/ so that any pre-existing
            # download is detected even when imagery_root is not configured.
            has_desc = (
                "DESCENDING" in db_directions
                or os.path.exists(os.path.join(project_folder, 'data', 'slaves', 'DESCENDING'))
                or os.path.exists(os.path.join(project_folder, 'data', 'master', 'DESCENDING'))
            )
            has_asc = (
                "ASCENDING" in db_directions
                or os.path.exists(os.path.join(project_folder, 'data', 'slaves', 'ASCENDING'))
                or os.path.exists(os.path.join(project_folder, 'data', 'master', 'ASCENDING'))
            )

            # Default to creating both if no data yet
            if not has_desc and not has_asc:
                has_desc = True
                has_asc = True

            # Handle frame: can be a single number or list [desc_frame, asc_frame]
            desc_frame = self.frame[0] if isinstance(self.frame, list) and len(self.frame) > 0 else self.frame
            asc_frame = self.frame[1] if isinstance(self.frame, list) and len(self.frame) > 1 else self.frame

            if has_desc:
                # Create DESC sub-project (recursive call - safe because desc_name ends with _DESC)
                Initialize(
                    self.bbox, "DESCENDING", desc_frame, self.sub_swath,
                    self.max_perp, self.ptype, self.stack_size, self.unified_flag,
                    desc_name, config_path
                )

            if has_asc:
                # Create ASC sub-project (recursive call - safe because asc_name ends with _ASC)
                Initialize(
                    self.bbox, "ASCENDING", asc_frame, self.sub_swath,
                    self.max_perp, self.ptype, self.stack_size, self.unified_flag,
                    asc_name, config_path
                )

            # Return early - sub-projects are created, no need to create base project
            return
        
        # Update configuration for sub-project FIRST (before creating folders/files)
        # Determine bbox to use: prioritize provided bbox, then in.json, then existing config
        current_bbox = self.bbox
        
        # If bbox is not provided or empty, try to get from in.json first
        if not self.bbox or all(x is None for x in self.bbox):
            if os.path.exists(in_json_path):
                try:
                    with open(in_json_path, 'r') as f:
                        in_config = json.load(f)
                        if 'BBOX' in in_config and in_config['BBOX']:
                            # Check if BBOX is not empty
                            bbox_from_json = in_config['BBOX']
                            if isinstance(bbox_from_json, list) and len(bbox_from_json) == 4:
                                # Check if all values are not None
                                if all(x is not None for x in bbox_from_json):
                                    current_bbox = bbox_from_json
                except (FileNotFoundError, json.JSONDecodeError, KeyError):
                    pass
        
        # If still empty, try to get from existing config (for existing projects)
        if (not current_bbox or all(x is None for x in current_bbox)) and self.project_name in self.config_parser.config.get('projects', {}):
            existing_config = self.config_parser.config['projects'][self.project_name]
            eb = existing_config.get('aoi_bbox', {})
            current_bbox = [
                eb.get('lon_min'), eb.get('lat_min'),
                eb.get('lon_max'), eb.get('lat_max')
            ]
        
        # Set up system resources
        n_cores = round(os.cpu_count() * 0.8)
        total_ram = round(psutil.virtual_memory().total / (1024 ** 3) * 0.8)
        
        # Set up GPT path based on platform
        if plf == "Windows":
            gpt = "C:/Program Files/snap/bin/gpt.exe"
        elif plf == "Linux":
            ubuntu_version = distro.version()
            if ubuntu_version.startswith("18."):
                gpt = os.path.split(os.path.abspath(__file__))[0].split('insar')[0] + 'snap/bin/gpt'
            elif not os.path.exists("/usr/local/snap/bin/gpt"):
                username = subprocess.check_output(["whoami"]).decode('utf-8').strip()
                gpt = f"/home/{username}/snap/bin/gpt"
                print(f"GPT path: {gpt}")
            else:
                gpt = "/usr/local/snap/bin/gpt"
        
        # Normalize all folder paths to ensure trailing slashes
        def normalize_path(path: str) -> str:
            """Normalize path with trailing slash"""
            path = path.replace('\\', '/')
            if path and not path.endswith('/'):
                path = path + '/'
            return path
        
        # Define folder structure - always use direction-specific folders
        master_folder_path = project_folder + f'/data/master/{direction}/'
        slaves_folder_path = project_folder + f'/data/slaves/{direction}/'
        graphs_folder = project_folder + '/modules/snap2stamps/graphs/'
        
        folders = {
            'log_folder': project_folder + f'/logs/',
            'data_folder': project_folder + '/data/',
            'master_folder': master_folder_path,
            'slaves_folder': slaves_folder_path,
            'coreg_folder': project_folder + f'/process/coreg/',
            'ifg_folder': project_folder + f'/process/ifg/',
            'stamp_folder': project_folder + f'/results/',
            'process_folder': project_folder + '/process/'
        }
        
        # Set up cache files
        cache_files = {
            'download_cache': project_folder + '/data/download_cache.txt',
            'broken_cache': project_folder + '/data/broken_cache.txt',
            'baseline_cache': project_folder + f'/data/baseline_cache.txt',
            'datalake': project_folder + '/data/lake.json'
        }
        
        # Check for existing master in master folder (if it exists)
        existing_master = ""
        existing_old_master = ""
        if os.path.exists(folders['master_folder']) and os.listdir(folders['master_folder']):
            master_date = os.listdir(folders['master_folder'])[0]
            existing_master = normalize_path(folders['master_folder']) + master_date + f"/{master_date}_M.dim"
            existing_old_master = master_date
        
        # Check for existing current_result
        existing_current_result = ""
        if os.path.exists(folders['stamp_folder']):
            existing_current_result = self._get_highest_version_folder(folders['stamp_folder'])
        
        # Build config_data with normalized paths
        config_data = {
            'project_definition': {
                'project_folder': normalize_path(project_folder).rstrip('/'),
                'graphs_folder': normalize_path(graphs_folder),
                'log_folder': normalize_path(folders['log_folder']),
                'data_folder': normalize_path(folders['data_folder']),
                'master_folder': normalize_path(folders['master_folder']),
                'master': existing_master,
                'slaves_folder': normalize_path(folders['slaves_folder']),
                'coreg_folder': normalize_path(folders['coreg_folder']),
                'ifg_folder': normalize_path(folders['ifg_folder']),
                'stamp_folder': normalize_path(folders['stamp_folder']),
                'config_path': normalize_path(project_folder).rstrip('/') + '/modules/snap2stamps/bin/project.conf'
            },
            'cache_files': {
                'download_cache': cache_files['download_cache'].replace('\\', '/'),
                'broken_cache': cache_files['broken_cache'].replace('\\', '/'),
                'baseline_cache': cache_files['baseline_cache'].replace('\\', '/')
            },
            'search_parameters': {
                'datalake': cache_files['datalake'].replace('\\', '/'),
                # Set direction: use the determined direction (from parameter or project name suffix)
                # Never allow direction=null (base projects are not supported - must use _DESC or _ASC suffix)
                'direction': direction,  # Use the direction variable determined above
                # Frame: for sub-projects, use the corresponding frame number
                # If frame is a list [desc_frame, asc_frame], extract the correct one based on direction
                'frame': self.frame if not isinstance(self.frame, list) else (
                    self.frame[0] if direction == 'DESCENDING' and len(self.frame) > 0 else
                    self.frame[1] if direction == 'ASCENDING' and len(self.frame) > 1 else
                    self.frame[0] if len(self.frame) > 0 else None
                )
            },
            'processing_parameters': {
                'iw1': self.sub_swath if self.sub_swath != None else '',  # Will be auto-detected from BBOX during burst detection
                'first_burst': 5,  # Default value from conf files
                'last_burst': 5,  # Default value from conf files
                'old_master': existing_old_master,  # Will be set when master is selected
                'max_perp': self.max_perp or 150.0,  # Default from conf files
                'da_threshold': 0.4,  # Default from conf files
                'reest_flag': 1,  # Default from conf files
                # current_result will be set during export step
                # If folders exist, find the one with highest version number (same logic as export)
                # Otherwise leave it empty for export to set
                'current_result': existing_current_result,  # Will be updated during export step
                'ministack': self.stack_size or 5,  # Default from conf files
                'unified': self.unified_flag or 0,  # Default from conf files
                'ptype': self.ptype,
                'max_topo_err': None  # Will be calculated from HoA during export
            },
            'aoi_bbox': {
                'lon_min': current_bbox[0] if current_bbox and len(current_bbox) > 0 else None,
                'lat_min': current_bbox[1] if current_bbox and len(current_bbox) > 1 else None,
                'lon_max': current_bbox[2] if current_bbox and len(current_bbox) > 2 else None,
                'lat_max': current_bbox[3] if current_bbox and len(current_bbox) > 3 else None
            },
            'snap_gpt': {
                'gptbin_path': gpt
            },
            'api_flags': {
                'comsar': 0  # Default from conf files
            },
            'gnss': {
                'remote_gnssfile': 'C:/Users/ViphapCom2/Documents/GNSS_Viphap/gnss/data/output.csv',  # Default from conf files
                'server_name': 'ViphapCom2',  # Default from conf files
                'server_ip': '192.168.101.100',  # Default from conf files
                'nrovers': 2  # Default from conf files
            },
            'computing_resources': {
                'cpu': n_cores,
                'cache': f"{total_ram}G"
            }
        }
        
        # Update JSON config FIRST - before creating folders/files
        self.config_parser.update_project_config(self.project_name, config_data)
        
        # Now create folders and files based on the updated config
        # Always create all direction-specific folders first
        direction_folders = [
            project_folder + '/data/master/DESCENDING/',
            project_folder + '/data/master/ASCENDING/',
            project_folder + '/data/slaves/DESCENDING/',
            project_folder + '/data/slaves/ASCENDING/'
        ]
        for folder in direction_folders:
            os.makedirs(folder, exist_ok=True)
        
        # Create remaining folders
        for folder in folders.values():
            os.makedirs(folder, exist_ok=True)
        
        # Create cache files if they don't exist
        for file_path in cache_files.values():
            if not os.path.exists(file_path):
                # Ensure directory exists
                file_dir = os.path.dirname(file_path)
                if file_dir and not os.path.exists(file_dir):
                    os.makedirs(file_dir, exist_ok=True)
                with open(file_path, 'w') as f:
                    if file_path.endswith('.json'):
                        json.dump([], f, indent=4)
                    f.close()
    
    def _get_highest_version_folder(self, stamp_folder: str) -> str:
        """Get the folder with the highest version number from stamp_folder for the current project direction.
        Prioritizes orbit.txt, falls back to master date matching and odd/even version numbers.
        """
        if not os.path.exists(stamp_folder) or not os.listdir(stamp_folder):
            return ''
        
        # Determine direction from project name if it's a sub-project
        project_direction = "DESCENDING" # Default
        if self.project_name.endswith("_DESC"):
            project_direction = "DESCENDING"
        elif self.project_name.endswith("_ASC"):
            project_direction = "ASCENDING"
        
        # Get master date from direction-specific master folder
        master_date = None
        # Get master folder for this direction
        data_folder = os.path.dirname(os.path.dirname(stamp_folder))  # Go up from results/ to project root
        master_folder = os.path.join(data_folder, "data", "master", project_direction)
        if os.path.exists(master_folder):
            # Get the first date folder (master date)
            date_folders = [f for f in os.listdir(master_folder) 
                            if os.path.isdir(os.path.join(master_folder, f)) and len(f) == 8 and f.isdigit()]
            if date_folders:
                master_date = sorted(date_folders)[0]  # Use the earliest date (master)
        
        all_folders = [f for f in os.listdir(stamp_folder) 
                      if os.path.isdir(os.path.join(stamp_folder, f))]
        
        # Find folders matching INSAR_*_*_v* pattern
        candidates = []
        for folder in all_folders:
            if not folder.startswith("INSAR_") or "_v" not in folder:
                continue
                
            try:
                # Extract date from folder name (INSAR_YYYYMMDD_*_v*)
                parts = folder.split("_")
                folder_date = parts[1] if len(parts) >= 2 else None
                
                # Check for orbit.txt
                folder_direction = None
                orbit_file = os.path.join(stamp_folder, folder, "input", "orbit.txt")
                if os.path.exists(orbit_file):
                    try:
                        with open(orbit_file, 'r') as f:
                            content = f.read().strip().upper()
                            if "DESCENDING" in content:
                                folder_direction = "DESCENDING"
                            elif "ASCENDING" in content:
                                folder_direction = "ASCENDING"
                    except:
                        pass
                
                version_str = folder.split("_v")[-1]
                version_num = int(version_str)
                
                # If orbit.txt is missing, fallback to odd/even
                if not folder_direction:
                    folder_direction = "DESCENDING" if version_num % 2 != 0 else "ASCENDING"
                
                # Filter by direction
                if folder_direction != project_direction:
                    continue
                    
                # If we have a master_date, also filter by it to be safe
                if master_date and folder_date and folder_date != master_date:
                    continue
                
                candidates.append((version_num, folder))
            except (ValueError, IndexError):
                pass
        
        if candidates:
            # Sort by version number and get the highest
            candidates.sort(key=lambda x: x[0], reverse=True)
            highest_version_folder = candidates[0][1]
            return os.path.join(stamp_folder, highest_version_folder)
            
        return ''

if __name__ == "__main__":
    try:
        bbox = [106.6969, 10.7615, 106.7275, 10.7945]
        Initialize(bbox, "DESCENDING", 540, project_name="default")
    except Exception as e:
        print(f"Engage project structure fails due to\n{e}\n")