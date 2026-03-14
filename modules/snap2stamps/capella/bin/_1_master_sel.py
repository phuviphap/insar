# type: ignore
import os
import subprocess
import sys
import shutil
import platform
import time
import re
from datetime import datetime, timedelta

import numpy as np

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser
from modules.utils._data_detector import *

class MasterSelect:
    def __init__(self, reest_flag, identity_master, subprocess=False, project_name="default"):
        super().__init__()
        
        self.reset_master = bool(int(reest_flag))  # 0 or 1 (reselect)
        self.subprocess = subprocess
        self.identity_master = identity_master

        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
                    
        self.graph2runms = os.path.join(self.config["project_definition"]["graphs_folder"], "toslaves2run.xml")
        self.graph2runsm = os.path.join(self.config["project_definition"]["graphs_folder"], "tomaster2run.xml")
        self.plf = platform.system()
        
        # Ensure slaves folder has proper date-nested structure (move flat files into YYYYMMDD folders)
        try:
            self.organize_slaves_structure()
        except Exception as e:
            print(f"-> Warning: Could not organize slaves structure: {e}")
        
        # After organizing, refresh file lists to reflect new structure
        self.master_files = self.get_files_in_directory(self.config["project_definition"]["master_folder"])
        self.slave_files = self.get_files_in_directory(self.config["project_definition"]["slaves_folder"])
        
        # Extract dates for comparison (Capella only)
        def get_date_from_file(f):
            if is_capella_file(f):
                return extract_date_from_capella(f)
            return f[:8] if len(f) >= 8 else f
        
        self.all_files = sorted(set(self.master_files + self.slave_files))
        
        self.no_initial_master = False

    def organize_slaves_structure(self):
        """
        Move all non-folder raw items (.tif, .json, *_extended.json) in the slaves root
        into date-named subfolders (YYYYMMDD).
        - For Capella or Sentinel-1, extract date via detector; else fallback to first 8-digit token.
        """
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(slaves_root):
            return
        for item in os.listdir(slaves_root):
            src_path = os.path.join(slaves_root, item)
            if os.path.isdir(src_path):
                continue
            # Only organize known raw items
            lower = item.lower()
            if not (lower.endswith('.tif') or lower.endswith('.json')):
                continue
            # Determine date from filename using detector registry
            detector = detect_data_type(item)
            date_str = detector.extract_date(item) if detector else None
            if not date_str:
                # Fallback: find first 8-digit sequence
                m = re.search(r"(\d{8})", item)
                date_str = m.group(1) if m else None
            if not date_str:
                # Skip files without recognizable date
                continue
            dest_folder = os.path.join(slaves_root, date_str)
            os.makedirs(dest_folder, exist_ok=True)
            try:
                shutil.move(src_path, os.path.join(dest_folder, item))
            except Exception:
                pass

    def check_master_data_completeness(self) -> bool:
        """Check if master folder contains a usable Capella .dim and its .data folder at root."""
        master_root = self.config["project_definition"]["master_folder"]
        if not os.path.exists(master_root):
            print("-> Master folder does not exist")
            return False
        capella_dim = get_capella_dim_file(master_root)
        if capella_dim and os.path.getsize(capella_dim) > 0:
            capella_data = capella_dim.replace('.dim', '.data')
            if os.path.exists(capella_data):
                return True
            print("-> Master folder missing .data folder alongside .dim")
        else:
            print("-> No Capella .dim found in master folder root or file is empty")
        return False

    def trigger_single_date_download(self, date_str):
        """
        Trigger download for a specific date when master data is missing or incomplete.
        NOTE: Capella data does not support downloads - this will always fail for Capella.
        """
        # Capella data must be pre-processed, no downloads supported
        print(f"-> Capella data does not support downloads. Data for {date_str} must be pre-processed.")
        return False

    def modify_master(self, master_info):
        """Modify the project.conf file with the new MASTER and OLD_MASTER values."""
        master_path = str(master_info[0]).replace('\\', '/').replace('//', '/') if master_info[0] else None
        
        # Validate that master path exists before updating config
        if master_path and not os.path.exists(master_path):
            # Try to find the actual master location
            master_root = self.config["project_definition"]["master_folder"]
            if os.path.exists(master_root):
                # Look for .dim file in master root or date subfolders
                capella_dim = get_capella_dim_file(master_root)
                if capella_dim:
                    master_path = capella_dim
                    print(f"-> Warning: Original master path not found, using: {master_path}")
                else:
                    # Check date subfolders
                    for item in os.listdir(master_root):
                        date_folder = os.path.join(master_root, item)
                        if os.path.isdir(date_folder):
                            capella_dim = get_capella_dim_file(date_folder)
                            if capella_dim:
                                master_path = capella_dim
                                print(f"-> Warning: Original master path not found, using: {master_path}")
                                break
                    else:
                        print(f"-> Error: Master path does not exist: {master_info[0]}")
                        print(f"-> Master folder contents: {os.listdir(master_root) if os.path.exists(master_root) else 'does not exist'}")
                        return False
        
        if master_path:
            self.config['project_definition']['master'] = master_path
        if master_info[1]:
            self.config['processing_parameters']['old_master'] = master_info[1][0:8] if len(master_info[1]) >= 8 else master_info[1]
        self.config_parser.update_project_config(self.project_name, self.config)
        self.config_parser._load_config()
        self.config = self.config_parser.get_project_config(self.project_name)
        return True

    def get_files_in_directory(self, directory, extension=None):
        """Returns a sorted list of unique filenames (or specific extensions) from a directory."""
        if not os.path.exists(directory):
            return []
        files = []
        for f in os.listdir(directory):
            # For Capella data, treat folders with CAPELLA_*.dim files as the "file"
            if os.path.isdir(os.path.join(directory, f)):
                dim_file = get_capella_dim_file(os.path.join(directory, f))
                if dim_file:
                    files.append(f)  # Use folder name for Capella
                elif not extension or f.endswith(extension):
                    files.append(f)
            elif not extension or f.endswith(extension):
                files.append(f)
        return sorted(set(files))

    def move_slaves(self, exclude: str = None):
        """Move/copy any extra items from master root back to slaves root, excluding the current master item."""
        master_root = self.config["project_definition"]["master_folder"]
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(master_root):
            return
        exclude_name = exclude.replace("\\", "/").split("/")[-1] if exclude else None
        for item in os.listdir(master_root):
            if item == exclude_name:
                continue
            src_path = os.path.join(master_root, item)
            dst_path = os.path.join(slaves_root, item)
            try:
                if os.path.isdir(src_path):
                    shutil.move(src_path, dst_path)
                else:
                    shutil.move(src_path, dst_path)
            except Exception:
                pass

    def move_master(self, src_item_path: str):
        """Move selected item (file or folder) from slaves into master root without renaming."""
        master_root = self.config["project_definition"]["master_folder"]
        os.makedirs(master_root, exist_ok=True)
        
        # Ensure source path exists
        if not os.path.exists(src_item_path):
            print(f"-> Error: Source path does not exist: {src_item_path}")
            return False
        
        dst_path = os.path.join(master_root, os.path.basename(src_item_path))
        
        # If destination already exists, remove it first
        if os.path.exists(dst_path):
            try:
                if os.path.isdir(dst_path):
                    shutil.rmtree(dst_path)
                else:
                    os.remove(dst_path)
            except Exception as e:
                print(f"-> Warning: Could not remove existing destination: {e}")
                return False
        
        try:
            if os.path.isdir(src_item_path):
                shutil.move(src_item_path, dst_path)
                print(f"-> Successfully moved folder: {os.path.basename(src_item_path)} to master")
            else:
                shutil.move(src_item_path, dst_path)
                print(f"-> Successfully moved file: {os.path.basename(src_item_path)} to master")
            return True
        except Exception as e:
            print(f"-> Error moving {src_item_path} to {dst_path}: {e}")
            return False
    
    def master_to_slave(self, item_name: str):
        """Copy item from master root to slaves root (simple format sync)."""
        master_root = self.config["project_definition"]["master_folder"]
        slaves_root = self.config["project_definition"]["slaves_folder"]
        src = os.path.join(master_root, item_name)
        dst = os.path.join(slaves_root, item_name)
        if os.path.isdir(src):
            if not os.path.exists(dst):
                shutil.copytree(src, dst)
        elif os.path.exists(src):
            shutil.copy2(src, dst)
        
    def slave_to_master(self, item_name: str):
        """Copy item from slaves root to master root (simple format sync)."""
        master_root = self.config["project_definition"]["master_folder"]
        slaves_root = self.config["project_definition"]["slaves_folder"]
        src = os.path.join(slaves_root, item_name)
        dst = os.path.join(master_root, item_name)
        os.makedirs(master_root, exist_ok=True)
        if os.path.isdir(src):
            if not os.path.exists(dst):
                shutil.copytree(src, dst)
        elif os.path.exists(src):
            shutil.copy2(src, dst)

    def _get_master_path(self, master_date_folder):
        """Helper to determine master .dim path or fallback to date folder."""
        capella_dim = get_capella_dim_file(master_date_folder)
        if not capella_dim:
            capella_dim = get_capella_dim_file(self.config["project_definition"]["master_folder"])
        return capella_dim if capella_dim else master_date_folder
    
    def _process_master_selection(self, selected_master, old_master, master_in):
        """Common logic for processing master selection and moving files."""
        master_root = self.config["project_definition"]["master_folder"]
        
        # Skip if master already exists (unless forcing reset)
        if not self.no_initial_master:
            master_date_folder = os.path.join(master_root, selected_master)
            if os.path.exists(master_date_folder):
                print("-> Selected master already exists in master folder. Skipping reselecting...\n")
                return selected_master
        
        # Move master from slaves if needed
        if master_in == "s":
            print("-> New MASTER found in /slaves/")
            src_path = os.path.join(self.config["project_definition"]["slaves_folder"], selected_master)
            print(f"-> Moving from: {src_path}")
            if not self.move_master(src_path):
                print(f"-> Failed to move master. Check paths and permissions.")
                sys.exit(1)
        
        time.sleep(1)
        self.move_slaves(selected_master)
        
        # Verify move succeeded
        master_date_folder = os.path.join(master_root, selected_master)
        if not os.path.exists(master_date_folder):
            print(f"-> Error: Master folder was not moved successfully. Expected: {master_date_folder}")
            sys.exit(1)
        
        print(f"Moved {selected_master} to {master_root}")
        
        # Update config with master path
        output_name = self._get_master_path(master_date_folder)
        if not self.modify_master([output_name, old_master]):
            print("-> Failed to update master in configuration")
            sys.exit(1)
        print("New MASTER updated to configuration\n")

    def _get_sorted_files_by_date(self):
        """
        Sort all files by their extracted dates (chronologically).
        Returns a list of files sorted by date (earliest first).
        """
        def get_date_from_file(f):
            """Extract date from file using detector, fallback to first 8 digits."""
            detector = detect_data_type(f)
            if detector:
                date_str = detector.extract_date(f)
                if date_str:
                    return date_str
            # Fallback: try to find 8-digit date pattern
            match = re.search(r'(\d{8})', f)
            if match:
                return match.group(1)
            # If no date found, return a far future date to push to end
            return "99999999"
        
        # Create list of (date, file) tuples and sort by date
        files_with_dates = [(get_date_from_file(f), f) for f in self.all_files]
        # Sort by date (YYYYMMDD format sorts correctly as string)
        files_with_dates.sort(key=lambda x: x[0])
        # Return just the file names in sorted order
        return [f for _, f in files_with_dates]
    
    def select_master(self):
        # Check if master folder is empty after organization
        master_root = self.config["project_definition"]["master_folder"]
        master_is_empty = not os.path.exists(master_root) or not os.listdir(master_root)
        
        if master_is_empty:
            print("-> Master folder is empty. Triggering automatic master selection...")
            self.reset_master = True
            self.no_initial_master = True
        
        # Select master
        if self.identity_master:
            selected_master = [f for f in self.all_files if str(self.identity_master) in f][0]
        else:
            # Sort files by date and select the first (earliest) date
            sorted_files = self._get_sorted_files_by_date()
            if sorted_files:
                selected_master = sorted_files[0]
                print(f"-> Files sorted by date. Selecting earliest date as master.")
            else:
                # Fallback to original logic if no dates found
                selected_master = self.all_files[0] if self.all_files else None
        
        print(f"Selected MASTER = {selected_master}\n")
        
        # Determine if master is in slaves or master folder
        if self.reset_master:
            master_in = "s" if selected_master in self.slave_files else "m"
        else:
            master_in = "m"
        
        # Get old master for config update
        old_master = self.master_files[0] if self.master_files else (
            self.config["project_definition"]["master"].split("/")[-1] if "/" in self.config["project_definition"]["master"] 
            else self.config["project_definition"]["master"].split("\\")[-1] if "\\" in self.config["project_definition"]["master"]
            else ""
        )
        
        # Validate existing master if not resetting
        if not self.reset_master and self.master_files:
            if not self.check_master_data_completeness():
                print("-> Warning: Master folder exists but data may be incomplete")
        
        # Process master selection
        if self.reset_master:
            if not self.identity_master:
                print("Reselecting MASTER...")
            self._process_master_selection(selected_master, old_master, master_in)
        else:
            # Keep current master, just update config
            self.move_slaves(selected_master)
            master_path = self._get_master_path(master_root)
            if not self.modify_master([master_path, old_master]):
                print("-> Failed to update master in configuration")
            print("Keeping current MASTER.")

        return selected_master

if __name__ == "__main__":
    try:
        MasterSelect(1).select_master()
    except Exception as e:
        print(f"Select master fails due to\n{e}")
        