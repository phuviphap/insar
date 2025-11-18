import customtkinter as ctk
import tkinter as tk
from PIL import Image, ImageTk
import os
import json
import subprocess
import threading
import sys

# Ensure project root is in sys.path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Patch CTkToolTip to work with CustomTkinter's scaling tracker
try:
    from CTkToolTip import CTkToolTip
    # Add missing method that CustomTkinter's scaling tracker expects
    if not hasattr(CTkToolTip, 'block_update_dimensions_event'):
        def block_update_dimensions_event(self):
            """Dummy method to satisfy CustomTkinter's scaling tracker"""
            pass
        CTkToolTip.block_update_dimensions_event = block_update_dimensions_event
except ImportError:
    CTkToolTip = None

# Import view classes
from .views import ToolsView, ControlView, ModelView

# Safe wrapper for CTkToolTip to prevent AttributeError from scaling tracker
def safe_tooltip(widget, message, delay=0.5):
    """Safely create a CTkToolTip, catching AttributeError from DPI scaling tracker"""
    if CTkToolTip is None:
        return
    try:
        CTkToolTip(widget, message=message, delay=delay)
    except (AttributeError, Exception):
        # CTkToolTip may not be compatible with CustomTkinter's scaling tracker
        # Silently ignore the error - tooltips are a nice-to-have feature
        pass

class Dashboard(ctk.CTkFrame):
    def __init__(self, parent, project_path=None, *args, **kwargs):
        super().__init__(parent, fg_color="transparent", *args, **kwargs)
        
        self.project_path = project_path
        self.control_json_path = None
        self.control_data = {}
        self.model_json_path = None
        self.model_data = {}
        self.current_view = "control"  # "control", "model_training", or "tools"
        
        # Tool system (lazy import to avoid circular dependencies)
        self.available_tools = {}
        self.current_tool_instance = None
        self.current_tool_name = None
        self._tools_loaded = False
        
        # Load icons for process buttons
        project_path_abs = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        icons_path = os.path.join(project_path_abs, 'app', 'assets', 'icon')
        play_icon_path = os.path.join(icons_path, 'play48.png')
        check_icon_path = os.path.join(icons_path, 'check50.png')
        loading_gif_path = os.path.join(icons_path, 'loading.gif')
        
        if os.path.exists(play_icon_path):
            self.play_icon = ctk.CTkImage(light_image=Image.open(play_icon_path), size=(18, 18))
        else:
            self.play_icon = None
        
        if os.path.exists(check_icon_path):
            self.check_icon = ctk.CTkImage(light_image=Image.open(check_icon_path), size=(18, 18))
        else:
            self.check_icon = None
        
        # Store loading gif path for animated loading
        self.loading_gif_path = loading_gif_path if os.path.exists(loading_gif_path) else None
        
        # Track processing state
        self.processing_phase = None
        self.vinsar_process = None
        self.model_process = None  # Track model.py process
        self.step_check_icons = {}  # Store check icons for each step
        self.model_processing = False  # Track if model training is running
        
        # Map step keys to progress bar keys for completion tracking
        self.step_to_progress_map = {
            "download_run": "download_progress",
            "master_split_run": "master_split_progress",
            "slave_split_run": "slaves_split_progress",
            "coreg_ifg_run": "coreg_ifg_progress",
            "stamps_export_run": "stamps_export_progress"
        }
        
        # Track pending step completions (steps that should be marked complete when progress reaches 100%)
        self.pending_step_completions = set()
        
        # Initialize control.json path and load data
        if self.project_path:
            self.update_control_path(self.project_path)
            self.update_model_path(self.project_path)
            self._load_in_json()
        else:
            # Try to load from current directory if no project path
            self.control_json_path = os.path.join(os.path.abspath('.'), 'control.json')
            self.load_control_json()
            self.model_json_path = os.path.join(os.path.abspath('.'), 'model.json')
            self.load_model_json()
            self._load_in_json()
        
        # Initialize view handlers
        self.tools_view = ToolsView(self)
        self.control_view = ControlView(self)
        self.model_view = ModelView(self)
        
        # Top button row
        self.create_top_buttons()
        
        # Create Process All button after control_view is initialized
        self._create_process_all_button()
        
        # Main content area with cards (start with control view)
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.pack(fill="both", expand=True)
        
        self.control_view.show()
        # Update button states to show Process All button for Control view
        self._update_top_button_states()
    
    def update_control_path(self, project_path):
        """Update the path to control.json based on project folder"""
        self.project_path = project_path
        # Try to find control.json in project root
        control_path = os.path.join(project_path, 'control.json')
        if os.path.exists(control_path):
            self.control_json_path = control_path
        else:
            # Fallback to current directory
            self.control_json_path = os.path.join(os.path.abspath('.'), 'control.json')
        
        # Load control.json
        self.load_control_json()
        
        # Update checkboxes if they already exist
        if hasattr(self, 'phase_vars'):
            self.control_view.update_all_checkboxes()
    
    def update_model_path(self, project_path):
        """Update the path to model.json based on project folder"""
        # Try to find model.json in project root
        model_path = os.path.join(project_path, 'model.json')
        if os.path.exists(model_path):
            self.model_json_path = model_path
        else:
            # Fallback to current directory
            self.model_json_path = os.path.join(os.path.abspath('.'), 'model.json')
        
        # Load model.json
        self.load_model_json()
    
    def _load_in_json(self):
        """Load in.json and check for MASTER parameter"""
        # Locate in.json in project path or current directory
        if hasattr(self, 'project_path') and self.project_path:
            in_json_path = os.path.join(self.project_path, 'in.json')
            if os.path.exists(in_json_path):
                self.in_json_path = in_json_path
            else:
                self.in_json_path = os.path.join(os.path.abspath('.'), 'in.json')
        else:
            self.in_json_path = os.path.join(os.path.abspath('.'), 'in.json')
        
        # Check for MASTER parameter
        if self.in_json_path and os.path.exists(self.in_json_path):
            try:
                with open(self.in_json_path, 'r', encoding='utf-8') as f:
                    in_data = json.load(f)
                    master_param = in_data.get("MASTER", "")
                    
                    # If MASTER exists and is not empty, extract date from it
                    if master_param and master_param.strip():
                        import re
                        # Extract 8-digit date pattern (YYYYMMDD)
                        date_match = re.search(r'(\d{8})', master_param)
                        if date_match:
                            master_date = date_match.group(1)
                            # Update master date in UI via control view
                            if hasattr(self, 'snap2stamp_stats_vars') and 'master_date' in self.snap2stamp_stats_vars:
                                self.control_view._update_master_date(master_date)
            except Exception as e:
                print(f"Error loading in.json: {e}")
    
    def load_model_json(self):
        """Load model.json file"""
        if self.model_json_path and os.path.exists(self.model_json_path):
            try:
                with open(self.model_json_path, 'r', encoding='utf-8') as f:
                    self.model_data = json.load(f)
                
                # Ensure create_subset exists in control (for backwards compatibility)
                if "control" not in self.model_data:
                    self.model_data["control"] = {}
                if "create_subset" not in self.model_data["control"]:
                    self.model_data["control"]["create_subset"] = False
                    self.save_model_json()  # Save to add missing field
            except Exception as e:
                # Initialize with default values
                self.model_data = {
                    "control": {
                        "create_subset": False,
                        "read_data": False,
                        "log_transform": False,
                        "create_patches": False,
                        "create_training_samples": False,
                        "build_model": False,
                        "train": False,
                        "predict": False,
                        "merge_patches": False,
                        "save_data": False,
                        "model_path": "",
                        "pred_path": "",
                        "merged_path": ""
                    },
                    "params": {
                        "range": [],
                        "ovlp_rate": None,
                        "patch_size": None,
                        "epochs": None,
                        "batch_size": None,
                        "learning_rate": None,
                        "patience": None,
                        "restore_best_weights": False
                    }
                }
                self.save_model_json()
        else:
            # Initialize with defaults
            self.model_data = {
                "control": {
                    "create_subset": False,
                    "read_data": False,
                    "log_transform": False,
                    "create_patches": False,
                    "create_training_samples": False,
                    "build_model": False,
                    "train": False,
                    "predict": False,
                    "merge_patches": False,
                    "save_data": False,
                    "model_path": "",
                    "pred_path": "",
                    "merged_path": ""
                },
                "params": {
                    "range": [],
                    "ovlp_rate": None,
                    "patch_size": None,
                    "epochs": None,
                    "batch_size": None,
                    "learning_rate": None,
                    "patience": None,
                    "restore_best_weights": False
                }
            }
            self.save_model_json()
    
    def save_model_json(self):
        """Save model.json file"""
        if self.model_json_path:
            try:
                with open(self.model_json_path, 'w', encoding='utf-8') as f:
                    json.dump(self.model_data, f, indent=4, ensure_ascii=False)
            except Exception as e:
                print(f"Error saving model.json: {e}")
    
    def load_control_json(self):
        """Load control.json file"""
        if self.control_json_path and os.path.exists(self.control_json_path):
            try:
                with open(self.control_json_path, 'r', encoding='utf-8') as f:
                    self.control_data = json.load(f)
            except Exception as e:
                # Initialize with default values if file doesn't exist or is invalid
                self.control_data = {
                    "mamanger_run": False,  # Note: typo in original file
                    "stamps_run": False,
                    "crlink_run": False,
                    "initialize_run": False,
                    "download_run": False,
                    "master_select_run": False,
                    "master_split_run": False,
                    "slave_split_run": False,
                    "coreg_ifg_run": False,
                    "tiling_run": False,
                    "stamps_export_run": False,
                    "stamps_prep_run": False
                }
                self.save_control_json()
        else:
            # Initialize with defaults
            self.control_data = {
                "mamanger_run": False,
                "stamps_run": False,
                "crlink_run": False,
                "initialize_run": False,
                "download_run": False,
                "master_select_run": False,
                "master_split_run": False,
                "slave_split_run": False,
                "coreg_ifg_run": False,
                "tiling_run": False,
                "stamps_export_run": False,
                "stamps_prep_run": False
            }
            self.save_control_json()
    
    def save_control_json(self):
        """Save control.json file"""
        if self.control_json_path:
            try:
                with open(self.control_json_path, 'w', encoding='utf-8') as f:
                    json.dump(self.control_data, f, indent=4, ensure_ascii=False)
            except Exception as e:
                print(f"Error saving control.json: {e}")
    
    def create_top_buttons(self):
        """Create top button row"""
        button_frame = ctk.CTkFrame(self, fg_color="transparent")
        button_frame.pack(fill="x", padx=20, pady=(20, 10))
        
        # Tools button (always show, will check availability when clicked)
        self.tools_btn = ctk.CTkButton(
            button_frame,
            text="Geometry Tools",
            font=("Inter Bold", 12),
            fg_color="#E8F5F1",  # Light color when not selected
            text_color="#333333",
            hover_color="#5BD7AA",
            height=32,
            width=100,
            command=self.switch_to_tools_view
        )
        self.tools_btn.pack(side="left", padx=(0, 10))
        
        # Control button
        self.control_btn = ctk.CTkButton(
            button_frame,
            text="Control",
            font=("Inter Bold", 12),
            fg_color="#5BD7AA",  # Highlighted (default view)
            text_color="#FFFFFF",
            hover_color="#4AC39A",
            height=32,
            width=100,
            command=self.switch_to_control_view
        )
        self.control_btn.pack(side="left", padx=(0, 10))
        
        # Model Training button
        self.model_training_btn = ctk.CTkButton(
            button_frame,
            text="Model Training",
            font=("Inter Bold", 12),
            fg_color="#E8F5F1",  # Light color when not selected
            text_color="#333333",
            hover_color="#5BD7AA",
            height=32,
            width=130,
            command=self.switch_to_model_view
        )
        self.model_training_btn.pack(side="left")
        
        # Process All button will be created after control_view is initialized
        # See _create_process_all_button() method
    
    def _create_process_all_button(self):
        """Create Process All button for top navigation (Control view only)"""
        # Find the button frame (parent of navigation buttons)
        button_frame = self.model_training_btn.master
        
        # Create container frame for button and GIF loader
        process_all_container = ctk.CTkFrame(button_frame, fg_color="transparent")
        process_all_container.pack(side="right")
        # Hide by default - will be shown when Control view is active
        process_all_container.pack_forget()
        
        # Store container reference for visibility control
        self.process_all_container = process_all_container
        
        # Create icon-only button using CTkLabel (similar to phase buttons)
        if self.play_icon:
            self.process_all_btn = ctk.CTkLabel(
                process_all_container,
                image=self.play_icon,
                text="",
                cursor="hand2",
                bg_color="transparent"
            )
            self.process_all_btn.bind("<Button-1>", lambda e: self.control_view.process_all_phases())
        else:
            self.process_all_btn = ctk.CTkLabel(
                process_all_container,
                text="▶",
                font=("Inter Bold", 14),
                cursor="hand2",
                bg_color="transparent"
            )
            self.process_all_btn.bind("<Button-1>", lambda e: self.control_view.process_all_phases())
        self.process_all_btn.pack(side="left")
        safe_tooltip(self.process_all_btn, "Process All")
        
        # Create CTkGif with loading.gif (hidden initially)
        self.process_all_loader = None
        if hasattr(self, 'loading_gif_path') and self.loading_gif_path:
            try:
                if os.path.exists(self.loading_gif_path):
                    from app.components.addons.CTkGif import CTkGif
                    self.process_all_loader = CTkGif(
                        process_all_container,
                        path=self.loading_gif_path,
                        width=18,
                        height=18
                    )
                    self.process_all_loader.pack_forget()  # Hide initially
            except Exception as e:
                print(f"Could not create CTkGif for Process All: {e}")
                self.process_all_loader = None
    
    def switch_to_tools_view(self):
        """Switch to tools view"""
        self.tools_view.switch_to()
    
    def switch_to_control_view(self):
        """Switch to control view"""
        self.control_view.switch_to()
    
    def switch_to_model_view(self):
        """Switch to model training view"""
        self.model_view.switch_to()
    
    def _update_top_button_states(self):
        """Update top navigation button colors based on current view"""
        # Default unselected state
        unselected_color = "#E8F5F1"
        unselected_text = "#333333"
        # Selected state
        selected_color = "#5BD7AA"
        selected_text = "#FFFFFF"
        
        # Show/hide Process All button based on current view
        if hasattr(self, 'process_all_container'):
            if self.current_view == "control":
                self.process_all_container.pack(side="right")
            else:
                self.process_all_container.pack_forget()
        
        # Reset all buttons to unselected state
        if hasattr(self, 'tools_btn'):
            self.tools_btn.configure(fg_color=unselected_color, text_color=unselected_text)
        if hasattr(self, 'control_btn'):
            self.control_btn.configure(fg_color=unselected_color, text_color=unselected_text)
        if hasattr(self, 'model_training_btn'):
            self.model_training_btn.configure(fg_color=unselected_color, text_color=unselected_text)
        
        # Highlight the current view button
        if self.current_view == "tools" and hasattr(self, 'tools_btn'):
            self.tools_btn.configure(fg_color=selected_color, text_color=selected_text)
        elif self.current_view == "control" and hasattr(self, 'control_btn'):
            self.control_btn.configure(fg_color=selected_color, text_color=selected_text)
        elif self.current_view == "model_training" and hasattr(self, 'model_training_btn'):
            self.model_training_btn.configure(fg_color=selected_color, text_color=selected_text)
    
    def clear_content(self):
        """Clear content frame"""
        for widget in self.content_frame.winfo_children():
            widget.destroy()
        
        # Clear widget references to allow proper recreation
        if hasattr(self, 'snap2stamp_stats_card'):
            self.snap2stamp_stats_card = None
