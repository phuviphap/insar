"""
Model View - Handles the Model Training panel
All model training panel logic migrated from dashboard.py
"""
import customtkinter as ctk
import tkinter as tk
import os
import json
import subprocess
import threading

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
from PIL import Image

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from app.components.addons.CTkGif import CTkGif


class ModelView:
    """Manages the Model Training panel view"""
    
    def __init__(self, dashboard):
        """
        Initialize Model View
        
        Args:
            dashboard: Reference to Dashboard instance
        """
        self.dashboard = dashboard
    
    def show(self):
        """Show model training cards view"""
        self.create_model_cards()
        self.update_model_checkboxes()
        self.update_model_params()
        
        # Update patch size in statistics from model.json
        if hasattr(self.dashboard, 'model_stats_vars') and hasattr(self.dashboard, 'model_data'):
            patch_size = None
            if "params" in self.dashboard.model_data and "patch_size" in self.dashboard.model_data["params"]:
                patch_size = self.dashboard.model_data["params"]["patch_size"]
            self._update_patch_size(patch_size)
    
    def switch_to(self):
        """Switch to model training view"""
        if self.dashboard.current_view == "model_training":
            # Reload model.json (useful when model.py has updated paths) and update button state
            self.dashboard.load_model_json()
            if hasattr(self.dashboard, 'model_control_vars'):
                self.update_model_checkboxes()
            if hasattr(self.dashboard, 'model_param_vars'):
                self.update_model_params()
            self.dashboard._update_top_button_states()
        else:
            self.dashboard.current_view = "model_training"
            self.dashboard._update_top_button_states()
            self.dashboard.clear_content()
            self.show()
    
    # ============= All Model Training Panel Methods =============
    
    def create_model_cards(self):
        """Create model training cards container"""
        cards_container = ctk.CTkFrame(self.dashboard.content_frame, fg_color="transparent")
        cards_container.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Statistics card at the top
        self.dashboard.model_stats_card = self.create_model_stats_card(cards_container)
        self.dashboard.model_stats_card.pack(fill="x", pady=(0, 20))
        
        # Two cards side by side - fill both horizontal and vertical
        cards_row = ctk.CTkFrame(cards_container, fg_color="transparent")
        cards_row.pack(fill="both", expand=True)
        
        # First card: Control steps
        self.dashboard.model_control_card = self.create_model_control_card(cards_row)
        self.dashboard.model_control_card.pack(side="left", fill="both", expand=True, padx=(0, 15))
        
        # Second card: Parameters
        self.dashboard.model_params_card = self.create_model_params_card(cards_row)
        self.dashboard.model_params_card.pack(side="left", fill="both", expand=True)
    
    def create_model_stats_card(self, parent):
        """Create statistics card showing images read and training samples"""
        card = ctk.CTkFrame(
            parent,
            corner_radius=10,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF"
        )
        
        # Header
        header_frame = ctk.CTkFrame(card, fg_color="#F8FAF9", corner_radius=9)
        header_frame.pack(fill="x", padx=1, pady=(1, 0))
        
        header_content = ctk.CTkFrame(header_frame, fg_color="transparent")
        header_content.pack(fill="x", padx=20, pady=(15, 15))
        
        header_label = ctk.CTkLabel(
            header_content,
            text="Training Statistics",
            font=("Inter Bold", 14),
            bg_color="transparent"
        )
        header_label.pack(side="left", fill="x", expand=True)
        
        # Content area
        content_frame = ctk.CTkFrame(card, fg_color="transparent")
        content_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))
        
        # Statistics row
        stats_row = ctk.CTkFrame(content_frame, fg_color="transparent")
        stats_row.pack(fill="x", pady=(0, 0))
        
        # Initialize statistics variables
        if not hasattr(self.dashboard, 'model_stats_vars'):
            self.dashboard.model_stats_vars = {
                'images_read': tk.StringVar(value="0"),
                'training_samples': tk.StringVar(value="0"),
                'testing_samples': tk.StringVar(value="0"),
                'image_size': tk.StringVar(value="N/A"),
                'patch_size': tk.StringVar(value="N/A")
            }
        
        # First row: Images Read, Training Samples, Testing Samples
        # Images read stat
        images_frame = ctk.CTkFrame(stats_row, fg_color="transparent")
        images_frame.pack(side="left", fill="x", expand=True, padx=(0, 15))
        
        ctk.CTkLabel(
            images_frame,
            text="Images Read",
            font=("Inter", 11),
            text_color="#666666"
        ).pack(anchor="w", pady=(0, 5))
        
        images_value_label = ctk.CTkLabel(
            images_frame,
            textvariable=self.dashboard.model_stats_vars['images_read'],
            font=("Inter Bold", 16),
            text_color="#5BD7AA"
        )
        images_value_label.pack(anchor="w")
        
        # Training samples stat
        training_samples_frame = ctk.CTkFrame(stats_row, fg_color="transparent")
        training_samples_frame.pack(side="left", fill="x", expand=True, padx=(0, 15))
        
        ctk.CTkLabel(
            training_samples_frame,
            text="Training Samples",
            font=("Inter", 11),
            text_color="#666666"
        ).pack(anchor="w", pady=(0, 5))
        
        training_samples_value_label = ctk.CTkLabel(
            training_samples_frame,
            textvariable=self.dashboard.model_stats_vars['training_samples'],
            font=("Inter Bold", 16),
            text_color="#5BD7AA"
        )
        training_samples_value_label.pack(anchor="w")
        
        # Testing samples stat
        testing_samples_frame = ctk.CTkFrame(stats_row, fg_color="transparent")
        testing_samples_frame.pack(side="left", fill="x", expand=True)
        
        ctk.CTkLabel(
            testing_samples_frame,
            text="Testing Samples",
            font=("Inter", 11),
            text_color="#666666"
        ).pack(anchor="w", pady=(0, 5))
        
        testing_samples_value_label = ctk.CTkLabel(
            testing_samples_frame,
            textvariable=self.dashboard.model_stats_vars['testing_samples'],
            font=("Inter Bold", 16),
            text_color="#5BD7AA"
        )
        testing_samples_value_label.pack(anchor="w")
        
        # Second row: Image Size and Patch Size
        stats_row2 = ctk.CTkFrame(content_frame, fg_color="transparent")
        stats_row2.pack(fill="x", pady=(15, 0))
        
        # Image size stat
        image_size_frame = ctk.CTkFrame(stats_row2, fg_color="transparent")
        image_size_frame.pack(side="left", fill="x", expand=True, padx=(0, 15))
        
        ctk.CTkLabel(
            image_size_frame,
            text="Image Size",
            font=("Inter", 11),
            text_color="#666666"
        ).pack(anchor="w", pady=(0, 5))
        
        image_size_value_label = ctk.CTkLabel(
            image_size_frame,
            textvariable=self.dashboard.model_stats_vars['image_size'],
            font=("Inter Bold", 16),
            text_color="#5BD7AA"
        )
        image_size_value_label.pack(anchor="w")
        
        # Patch size stat
        patch_size_frame = ctk.CTkFrame(stats_row2, fg_color="transparent")
        patch_size_frame.pack(side="left", fill="x", expand=True)
        
        ctk.CTkLabel(
            patch_size_frame,
            text="Patch Size",
            font=("Inter", 11),
            text_color="#666666"
        ).pack(anchor="w", pady=(0, 5))
        
        patch_size_value_label = ctk.CTkLabel(
            patch_size_frame,
            textvariable=self.dashboard.model_stats_vars['patch_size'],
            font=("Inter Bold", 16),
            text_color="#5BD7AA"
        )
        patch_size_value_label.pack(anchor="w")
        
        return card
    
    def create_model_control_card(self, parent):
        """Create card for model training control steps"""
        card = ctk.CTkFrame(
            parent,
            corner_radius=10,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF",
            width=400
        )
        
        # Header with play button
        header_frame = ctk.CTkFrame(card, fg_color="#F8FAF9", corner_radius=9)
        header_frame.pack(fill="x", padx=1, pady=(1, 0))
        
        # Inner frame for header content
        header_content = ctk.CTkFrame(header_frame, fg_color="transparent")
        header_content.pack(fill="x", padx=20, pady=(15, 15))
        
        header_label = ctk.CTkLabel(
            header_content,
            text="Training Steps",
            font=("Inter Bold", 14),
            bg_color="transparent"
        )
        header_label.pack(side="left", fill="x", expand=True)
        
        # Container frame for process button and loader (so we can swap them)
        process_btn_container = ctk.CTkFrame(header_content, fg_color="transparent")
        process_btn_container.pack(side="right", padx=(10, 0))
        
        # Process button for training steps
        if hasattr(self.dashboard, 'play_icon') and self.dashboard.play_icon:
            process_btn = ctk.CTkLabel(
                process_btn_container,
                image=self.dashboard.play_icon,
                text="",
                cursor="hand2",
                bg_color="transparent"
            )
            process_btn.bind("<Button-1>", lambda e: self.process_model_training("training_steps"))
            process_btn.pack()
            safe_tooltip(process_btn, "Run Training")
        else:
            process_btn = ctk.CTkLabel(
                process_btn_container,
                text="▶",
                font=("Inter Bold", 14),
                cursor="hand2",
                bg_color="transparent"
            )
            process_btn.bind("<Button-1>", lambda e: self.process_model_training("training_steps"))
            process_btn.pack()
            safe_tooltip(process_btn, "Run Training")
        
        # Create CTkGif with loading.gif (hidden initially)
        loader = None
        if hasattr(self.dashboard, 'loading_gif_path') and self.dashboard.loading_gif_path:
            try:
                if os.path.exists(self.dashboard.loading_gif_path):
                    loader = CTkGif(process_btn_container, path=self.dashboard.loading_gif_path, width=18, height=18)
                    loader.pack_forget()  # Hide initially
            except Exception as e:
                print(f"Could not create CTkGif: {e}")
                loader = None
        
        # Store references for swapping between play icon and loader
        if not hasattr(self.dashboard, 'model_process_buttons'):
            self.dashboard.model_process_buttons = {}
        if not hasattr(self.dashboard, 'model_process_loaders'):
            self.dashboard.model_process_loaders = {}
        
        self.dashboard.model_process_buttons["training_steps"] = process_btn
        self.dashboard.model_process_loaders["training_steps"] = loader
        
        # Content area - scrollable for long lists
        content_frame = ctk.CTkScrollableFrame(card, fg_color="transparent")
        content_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))
        
        # Initialize control vars if not exists
        if not hasattr(self.dashboard, 'model_control_vars'):
            self.dashboard.model_control_vars = {}
        
        # Create checkboxes for control steps
        control_steps = [
            ("create_subset", "Create Subset"),
            ("read_data", "Read Data"),
            ("log_transform", "Log Transform"),
            ("create_patches", "Create Patches"),
            ("create_training_samples", "Create Training Samples"),
            ("build_model", "Build Model"),
            ("train", "Train"),
            ("predict", "Predict"),
            ("merge_patches", "Merge Patches"),
            ("save_data", "Save Data")
        ]
        
        # Initialize model step check icons if not exists
        if not hasattr(self.dashboard, 'model_step_check_icons'):
            self.dashboard.model_step_check_icons = {}
        
        for key, label in control_steps:
            # Frame for checkbox and check icon - ensure proper horizontal layout
            step_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
            step_frame.pack(fill="x", pady=(0, 8))
            step_frame.grid_columnconfigure(0, weight=1)  # Allow checkbox to expand
            
            self.dashboard.model_control_vars[key] = tk.BooleanVar()
            checkbox = ctk.CTkCheckBox(
                step_frame,
                text=label,
                variable=self.dashboard.model_control_vars[key],
                font=("Inter", 12),
                command=lambda k=key: self.on_model_control_change(k),
                fg_color="#5BD7AA",
                hover_color="#4AC39A",
                checkmark_color="#FFFFFF"
            )
            checkbox.grid(row=0, column=0, sticky="w")
            
            # Check icon placeholder (initially hidden) - positioned on the right
            if self.dashboard.check_icon:
                check_label = ctk.CTkLabel(
                    step_frame,
                    image=None,
                    text="",
                    width=18,
                    height=18
                )
                check_label.grid(row=0, column=1, sticky="e", padx=(5, 0))
                check_label.grid_remove()  # Hide initially
                self.dashboard.model_step_check_icons[key] = check_label
            else:
                check_label = ctk.CTkLabel(
                    step_frame,
                    text="✓",
                    font=("Inter", 12),
                    text_color="#4AC39A",
                    width=18,
                    height=18
                )
                check_label.grid(row=0, column=1, sticky="e", padx=(5, 0))
                check_label.grid_remove()  # Hide initially
                self.dashboard.model_step_check_icons[key] = check_label
        
        # Path inputs for model_path, pred_path, merged_path
        path_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        path_frame.pack(fill="x", pady=(10, 0))
        
        self.dashboard.model_path_vars = {}
        path_inputs = [
            ("model_path", "Model Path"),
            ("pred_path", "Prediction Path"),
            ("merged_path", "Merged Path")
        ]
        
        # Path inputs frame with refresh button
        path_header = ctk.CTkFrame(path_frame, fg_color="transparent")
        path_header.pack(fill="x", pady=(5, 0))
        
        ctk.CTkLabel(path_header, text="Paths", font=("Inter Bold", 11), text_color="#666666").pack(side="left")
        
        # Refresh button to reload paths from model.json
        refresh_btn = ctk.CTkButton(
            path_header,
            text="Refresh",
            font=("Inter", 10),
            fg_color="#E0E0E0",
            text_color="#333333",
            hover_color="#D0D0D0",
            height=25,
            width=70,
            command=self.refresh_model_paths
        )
        refresh_btn.pack(side="right")
        
        for key, label in path_inputs:
            ctk.CTkLabel(path_frame, text=label, font=("Inter", 11), text_color="#666666").pack(anchor="w", pady=(5, 2))
            self.dashboard.model_path_vars[key] = tk.StringVar()
            
            # Entry frame with browse button
            entry_frame = ctk.CTkFrame(path_frame, fg_color="transparent")
            entry_frame.pack(fill="x", pady=(0, 5))
            
            entry = ctk.CTkEntry(
                entry_frame,
                textvariable=self.dashboard.model_path_vars[key],
                font=("Inter", 11),
                height=30
            )
            entry.pack(side="left", fill="x", expand=True, padx=(0, 5))
            entry.bind("<KeyRelease>", lambda e, k=key: self.on_model_path_change(k))
            
            # Browse button for file selection
            browse_btn = ctk.CTkButton(
                entry_frame,
                text="...",
                font=("Inter", 10),
                fg_color="#E0E0E0",
                text_color="#333333",
                hover_color="#D0D0D0",
                height=30,
                width=35,
                command=lambda k=key: self.browse_model_path(k)
            )
            browse_btn.pack(side="right")
        
        return card
    
    def create_model_params_card(self, parent):
        """Create card for model training parameters"""
        card = ctk.CTkFrame(
            parent,
            corner_radius=10,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF",
            width=400
        )
        
        # Header with play button
        header_frame = ctk.CTkFrame(card, fg_color="#F8FAF9", corner_radius=9)
        header_frame.pack(fill="x", padx=1, pady=(1, 0))
        
        # Inner frame for header content
        header_content = ctk.CTkFrame(header_frame, fg_color="transparent")
        header_content.pack(fill="x", padx=20, pady=(15, 15))
        
        header_label = ctk.CTkLabel(
            header_content,
            text="Parameters",
            font=("Inter Bold", 14),
            bg_color="transparent"
        )
        header_label.pack(side="left", fill="x", expand=True)
        
        # Container frame for save button and loader (so we can swap them)
        save_btn_container = ctk.CTkFrame(header_content, fg_color="transparent")
        save_btn_container.pack(side="right", padx=(10, 0))
        
        # Save button for parameters (saves params to model.json)
        if hasattr(self.dashboard, 'play_icon') and self.dashboard.play_icon:
            save_btn = ctk.CTkLabel(
                save_btn_container,
                image=self.dashboard.play_icon,
                text="",
                cursor="hand2",
                bg_color="transparent"
            )
            save_btn.bind("<Button-1>", lambda e: self.save_parameters_to_json())
            save_btn.pack()
            safe_tooltip(save_btn, "Save Parameters to model.json")
        else:
            save_btn = ctk.CTkLabel(
                save_btn_container,
                text="▶",
                font=("Inter Bold", 14),
                cursor="hand2",
                bg_color="transparent"
            )
            save_btn.bind("<Button-1>", lambda e: self.save_parameters_to_json())
            save_btn.pack()
            safe_tooltip(save_btn, "Save Parameters to model.json")
        
        # Create CTkGif with loading.gif (hidden initially)
        loader = None
        if hasattr(self.dashboard, 'loading_gif_path') and self.dashboard.loading_gif_path:
            try:
                if os.path.exists(self.dashboard.loading_gif_path):
                    loader = CTkGif(save_btn_container, path=self.dashboard.loading_gif_path, width=18, height=18)
                    loader.pack_forget()  # Hide initially
            except Exception as e:
                print(f"Could not create CTkGif: {e}")
                loader = None
        
        # Store references for swapping between play icon and loader
        if not hasattr(self.dashboard, 'model_params_save_btn'):
            self.dashboard.model_params_save_btn = None
            self.dashboard.model_params_loader = None
            self.dashboard.model_params_save_btn_container = None
        
        self.dashboard.model_params_save_btn = save_btn
        self.dashboard.model_params_loader = loader
        self.dashboard.model_params_save_btn_container = save_btn_container
        
        # Content area (scrollable for long lists)
        content_frame = ctk.CTkScrollableFrame(card, fg_color="transparent")
        content_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))
        
        # Initialize param vars if not exists
        if not hasattr(self.dashboard, 'model_param_vars'):
            self.dashboard.model_param_vars = {}
        
        # Create input fields for parameters
        param_items = [
            ("range", "Date Range to Training (list, e.g. ['20250101', '20250901'])"),
            ("ovlp_rate", "Overlap Rate"),
            ("patch_size", "Patch Size"),
            ("epochs", "Epochs"),
            ("batch_size", "Batch Size"),
            ("learning_rate", "Learning Rate"),
            ("patience", "Patience"),
            ("restore_best_weights", "Restore Best Weights")
        ]
        
        for key, label in param_items:
            ctk.CTkLabel(content_frame, text=label, font=("Inter", 11), text_color="#666666").pack(anchor="w", pady=(5, 2))
            
            if key == "restore_best_weights":
                # Boolean checkbox
                self.dashboard.model_param_vars[key] = tk.BooleanVar()
                checkbox = ctk.CTkCheckBox(
                    content_frame,
                    text="Enable",
                    variable=self.dashboard.model_param_vars[key],
                    font=("Inter", 11),
                    command=lambda k=key: self.on_model_param_change(k),
                    fg_color="#5BD7AA",
                    hover_color="#4AC39A",
                    checkmark_color="#FFFFFF"
                )
                checkbox.pack(anchor="w", pady=(0, 10))
            else:
                # Text/Number entry
                self.dashboard.model_param_vars[key] = tk.StringVar()
                entry = ctk.CTkEntry(
                    content_frame,
                    textvariable=self.dashboard.model_param_vars[key],
                    font=("Inter", 11),
                    height=30
                )
                entry.pack(fill="x", pady=(0, 10))
                entry.bind("<KeyRelease>", lambda e, k=key: self.on_model_param_change(k))
        
        return card
    
    def on_model_control_change(self, key):
        """Handle model control checkbox change"""
        value = self.dashboard.model_control_vars[key].get()
        if "control" not in self.dashboard.model_data:
            self.dashboard.model_data["control"] = {}
        self.dashboard.model_data["control"][key] = value
        self.dashboard.save_model_json()
        
        # Show/hide check icon based on checkbox state
        self.update_check_icon_for_step(key, value)
    
    def on_model_path_change(self, key):
        """Handle model path entry change"""
        value = self.dashboard.model_path_vars[key].get()
        if "control" not in self.dashboard.model_data:
            self.dashboard.model_data["control"] = {}
        self.dashboard.model_data["control"][key] = value
        self.dashboard.save_model_json()
    
    def on_model_param_change(self, key):
        """Handle model parameter change"""
        if key == "restore_best_weights":
            value = self.dashboard.model_param_vars[key].get()
            if "params" not in self.dashboard.model_data:
                self.dashboard.model_data["params"] = {}
            self.dashboard.model_data["params"][key] = value
        else:
            value = self.dashboard.model_param_vars[key].get()
            if "params" not in self.dashboard.model_data:
                self.dashboard.model_data["params"] = {}
            # Try to parse as number or list
            try:
                # Try to parse as list first
                if value.strip().startswith('[') and value.strip().endswith(']'):
                    parsed = json.loads(value)
                    self.dashboard.model_data["params"][key] = parsed
                else:
                    # Try to parse as number
                    if '.' in value:
                        parsed = float(value) if value else None
                    else:
                        parsed = int(value) if value else None
                    self.dashboard.model_data["params"][key] = parsed
            except:
                # Keep as string if parsing fails
                self.dashboard.model_data["params"][key] = value if value else None
            
            # If patch_size changed, update statistics
            if key == "patch_size":
                patch_size = self.dashboard.model_data["params"].get("patch_size")
                if hasattr(self.dashboard, 'model_stats_vars'):
                    self._update_patch_size(patch_size)
        
        self.dashboard.save_model_json()
    
    def update_model_checkboxes(self):
        """Update model control checkboxes from model_data"""
        if hasattr(self.dashboard, 'model_control_vars') and "control" in self.dashboard.model_data:
            for key, var in self.dashboard.model_control_vars.items():
                if key in self.dashboard.model_data["control"]:
                    value = bool(self.dashboard.model_data["control"][key])
                    var.set(value)
                    # Show/hide check icon based on checkbox state
                    self.update_check_icon_for_step(key, value)
            
            # Update path entries
            if hasattr(self.dashboard, 'model_path_vars'):
                for key, var in self.dashboard.model_path_vars.items():
                    if key in self.dashboard.model_data["control"]:
                        var.set(str(self.dashboard.model_data["control"][key] or ""))
    
    def update_model_params(self):
        """Update model parameter fields from model_data"""
        if hasattr(self.dashboard, 'model_param_vars') and "params" in self.dashboard.model_data:
            for key, var in self.dashboard.model_param_vars.items():
                if key in self.dashboard.model_data["params"]:
                    value = self.dashboard.model_data["params"][key]
                    if isinstance(value, bool):
                        var.set(value)
                    elif isinstance(value, list):
                        var.set(json.dumps(value))
                    else:
                        var.set(str(value) if value is not None else "")
    
    def refresh_model_paths(self):
        """Refresh model paths from model.json (useful when model.py updates the file)"""
        # Reload model.json
        self.dashboard.load_model_json()
        # Update path entries
        self.update_model_checkboxes()
        print("Model paths refreshed from model.json")
    
    def browse_model_path(self, key):
        """Open file browser to select path for model_path, pred_path, or merged_path"""
        from tkinter import filedialog
        
        # Determine file type based on key
        if key == "model_path":
            # Model file selection (.h5)
            filetypes = [("Keras Model", "*.h5"), ("All Files", "*.*")]
            initialdir = os.path.dirname(self.dashboard.model_path_vars[key].get()) if self.dashboard.model_path_vars[key].get() else None
            if not initialdir or not os.path.exists(initialdir):
                # Try project directory
                if self.dashboard.project_path:
                    initialdir = os.path.join(self.dashboard.project_path, 'data', 'models')
                    if not os.path.exists(initialdir):
                        initialdir = self.dashboard.project_path
        elif key == "pred_path":
            # Prediction file selection (.npy)
            filetypes = [("NumPy Array", "*.npy"), ("All Files", "*.*")]
            initialdir = os.path.dirname(self.dashboard.model_path_vars[key].get()) if self.dashboard.model_path_vars[key].get() else None
            if not initialdir or not os.path.exists(initialdir):
                if self.dashboard.project_path:
                    initialdir = os.path.join(self.dashboard.project_path, 'data', 'preds')
                    if not os.path.exists(initialdir):
                        initialdir = self.dashboard.project_path
        else:  # merged_path
            # Merged file selection (.npy)
            filetypes = [("NumPy Array", "*.npy"), ("All Files", "*.*")]
            initialdir = os.path.dirname(self.dashboard.model_path_vars[key].get()) if self.dashboard.model_path_vars[key].get() else None
            if not initialdir or not os.path.exists(initialdir):
                if self.dashboard.project_path:
                    initialdir = os.path.join(self.dashboard.project_path, 'data', 'preds')
                    if not os.path.exists(initialdir):
                        initialdir = self.dashboard.project_path
        
        # Open file dialog
        file_path = filedialog.askopenfilename(
            title=f"Select {key.replace('_', ' ').title()}",
            filetypes=filetypes,
            initialdir=initialdir
        )
        
        if file_path:
            self.dashboard.model_path_vars[key].set(file_path)
            self.on_model_path_change(key)
    
    def process_model_training(self, source):
        """Process model training by running model.py"""
        # Prevent multiple simultaneous processes
        if self.dashboard.model_processing:
            print(f"Model training already in progress")
            return
        
        # Save current state to model.json first
        self.dashboard.save_model_json()
        
        # If source is "parameters", update all parameters first
        if source == "parameters":
            self.update_parameters_to_json()
        
        # Show loading state
        self.dashboard.model_processing = True
        self.show_model_loading_state(source, True)
        
        # Clear all check icons before starting (for fresh run indication)
        self.clear_model_step_check_icons()
        
        # Reset statistics
        if hasattr(self.dashboard, 'model_stats_vars'):
            self.dashboard.model_stats_vars['images_read'].set("0")
            self.dashboard.model_stats_vars['training_samples'].set("0")
            self.dashboard.model_stats_vars['testing_samples'].set("0")
            self.dashboard.model_stats_vars['image_size'].set("N/A")
        
        # Update patch size from model.json
        if hasattr(self.dashboard, 'model_stats_vars') and hasattr(self.dashboard, 'model_data'):
            patch_size = None
            if "params" in self.dashboard.model_data and "patch_size" in self.dashboard.model_data["params"]:
                patch_size = self.dashboard.model_data["params"]["patch_size"]
            self._update_patch_size(patch_size)
        
        # Run model.py in a separate thread
        thread = threading.Thread(target=self._run_model_thread, args=(source,), daemon=True)
        thread.start()
    
    def _run_model_thread(self, source):
        """Run model.py in a separate thread to prevent UI freezing"""
        try:
            # Determine working directory (project path or current directory)
            work_dir = self.dashboard.project_path if self.dashboard.project_path else os.path.abspath('.')
            
            # Run model.py
            model_path = os.path.join(work_dir, 'model.py')
            if not os.path.exists(model_path):
                # Try in current directory
                model_path = os.path.join(os.path.abspath('.'), 'model.py')
            
            if os.path.exists(model_path):
                import sys
                # Set environment for unbuffered output
                env = os.environ.copy()
                env['PYTHONUNBUFFERED'] = '1'
                
                if sys.platform == 'win32':
                    self.dashboard.model_process = subprocess.Popen(
                        ['python', '-u', model_path],  # -u flag for unbuffered output
                        cwd=work_dir,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,  # Line buffered
                        universal_newlines=True,
                        env=env,  # Set environment for unbuffered output
                        creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
                    )
                else:
                    self.dashboard.model_process = subprocess.Popen(
                        ['python', '-u', model_path],  # -u flag for unbuffered output
                        cwd=work_dir,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,  # Line buffered
                        universal_newlines=True,
                        env=env  # Set environment for unbuffered output
                    )
                
                # Read output in a separate thread to prevent blocking
                output_thread = threading.Thread(
                    target=self._read_model_output,
                    args=(source,),
                    daemon=True
                )
                output_thread.start()
                
                # Wait for process in current thread (non-blocking for UI)
                while True:
                    if self.dashboard.model_process.poll() is not None:
                        break
                    import time
                    time.sleep(0.1)
                
                # Update UI on completion
                self.dashboard.after_idle(self._on_model_complete, source)
            else:
                print(f"Error: model.py not found at {model_path}")
                self.dashboard.after_idle(self._on_model_complete, source)
                
        except Exception as e:
            print(f"Error running model.py: {e}")
            import traceback
            traceback.print_exc()
            self.dashboard.after_idle(self._on_model_complete, source)
    
    def _read_model_output(self, source):
        """Read model.py subprocess output in a separate thread to prevent blocking"""
        if not self.dashboard.model_process or not self.dashboard.model_process.stdout:
            return
        
        import re
        
        # Track which steps have been marked to avoid duplicates
        completed_steps = set()
        
        # Map output patterns to step keys for Model Training
        # Based on model.py output patterns (lines start with "Reading data...", "Creating patches...", etc.)
        step_patterns = [
            (r"Creating subset\.\.\.|create.*subset.*complete|Subset.*complete", "create_subset"),
            (r"Reading data\.\.\.|Read.*data.*complete|read data", "read_data"),
            (r"Log transforming|log.*transform.*complete", "log_transform"),
            (r"Creating patches\.\.\.|create.*patches.*complete|Tiles shape", "create_patches"),
            (r"Creating training samples\.\.\.|create.*training.*samples.*complete|Training samples:", "create_training_samples"),
            (r"Model building\.\.\.|build.*model.*complete|Model:", "build_model"),
            (r"Training\.\.\.|train.*complete|Epoch.*loss", "train"),
            (r"Predicting\.\.\.|predict.*complete|Saved.*predictions", "predict"),
            (r"Merging patches\.\.\.|merge.*patches.*complete|Merged.*saved", "merge_patches"),
            (r"Saving data\.\.\.|save.*data.*complete|Total files saved", "save_data"),
        ]
        
        try:
            # Read output line by line (this runs in a separate thread)
            for line in iter(self.dashboard.model_process.stdout.readline, ''):
                if not line:
                    break
                line = line.strip()
                if line:
                    print(line)
                    # Parse output to detect step completion and extract statistics
                    line_lower = line.lower()
                    
                    # Extract image dimensions and number of images from "Data shape: (H, W, C)"
                    # Format: "Data shape: (1502, 24587, 5)" where:
                    # - First number (H) is height
                    # - Second number (W) is width
                    # - Last number (C) is number of images/channels
                    data_shape_match = re.search(r'Data\s+shape:\s*\((\d+),\s*(\d+),\s*(\d+)\)', line)
                    if data_shape_match:
                        height = int(data_shape_match.group(1))
                        width = int(data_shape_match.group(2))
                        total_images = int(data_shape_match.group(3))
                        if hasattr(self.dashboard, 'model_stats_vars'):
                            self.dashboard.after_idle(self._update_images_read, total_images)
                            self.dashboard.after_idle(self._update_image_size, height, width)
                    
                    # Also try the older pattern for backwards compatibility
                    master_match = re.search(r'master\s+shape:\s*\((\d+),', line_lower)
                    slaves_match = re.search(r'slaves\s+shape:\s*\((\d+),', line_lower)
                    if master_match and slaves_match:
                        master_count = int(master_match.group(1))
                        slaves_count = int(slaves_match.group(1))
                        total_images = master_count + slaves_count
                        if hasattr(self.dashboard, 'model_stats_vars'):
                            self.dashboard.after_idle(self._update_images_read, total_images)
                    
                    # Extract training samples count from "Training samples:" section
                    # Format: "   X_train: (N, H, W, C)" where N is the number of training samples
                    x_train_match = re.search(r'X_train:\s*\((\d+),', line)
                    if x_train_match:
                        samples_count = int(x_train_match.group(1))
                        if hasattr(self.dashboard, 'model_stats_vars'):
                            self.dashboard.after_idle(self._update_training_samples, samples_count)
                    
                    # Extract testing samples count from "Training samples:" section
                    # Format: "   X_test: (N, H, W, C)" where N is the number of testing samples
                    x_test_match = re.search(r'X_test:\s*\((\d+),', line)
                    if x_test_match:
                        test_samples_count = int(x_test_match.group(1))
                        if hasattr(self.dashboard, 'model_stats_vars'):
                            self.dashboard.after_idle(self._update_testing_samples, test_samples_count)
                    
                    # Check each pattern for step completion
                    for pattern, step_key in step_patterns:
                        if step_key not in completed_steps and re.search(pattern, line_lower, re.IGNORECASE):
                            # Mark as complete when we detect the step
                            completed_steps.add(step_key)
                            self.dashboard.after_idle(self.mark_model_step_complete, step_key)
                            break  # Only mark once per line
        except Exception as e:
            print(f"Error reading model.py output: {e}")
    
    def _update_images_read(self, count):
        """Update images read count in statistics card"""
        if hasattr(self.dashboard, 'model_stats_vars') and 'images_read' in self.dashboard.model_stats_vars:
            self.dashboard.model_stats_vars['images_read'].set(str(count))
    
    def _update_training_samples(self, count):
        """Update training samples count in statistics card"""
        if hasattr(self.dashboard, 'model_stats_vars') and 'training_samples' in self.dashboard.model_stats_vars:
            # Format large numbers with commas
            formatted_count = f"{count:,}" if count > 0 else "0"
            self.dashboard.model_stats_vars['training_samples'].set(formatted_count)
    
    def _update_testing_samples(self, count):
        """Update testing samples count in statistics card"""
        if hasattr(self.dashboard, 'model_stats_vars') and 'testing_samples' in self.dashboard.model_stats_vars:
            # Format large numbers with commas
            formatted_count = f"{count:,}" if count > 0 else "0"
            self.dashboard.model_stats_vars['testing_samples'].set(formatted_count)
    
    def _update_image_size(self, height, width):
        """Update image size (H x W) in statistics card"""
        if hasattr(self.dashboard, 'model_stats_vars') and 'image_size' in self.dashboard.model_stats_vars:
            formatted_size = f"{height:,} x {width:,}"
            self.dashboard.model_stats_vars['image_size'].set(formatted_size)
    
    def _update_patch_size(self, patch_size):
        """Update patch size in statistics card"""
        if hasattr(self.dashboard, 'model_stats_vars') and 'patch_size' in self.dashboard.model_stats_vars:
            if patch_size is not None:
                self.dashboard.model_stats_vars['patch_size'].set(str(patch_size))
            else:
                self.dashboard.model_stats_vars['patch_size'].set("N/A")
    
    def _on_model_complete(self, source):
        """Handle model.py completion"""
        # Hide loading state
        self.show_model_loading_state(source, False)
        
        self.dashboard.model_processing = False
        self.dashboard.model_process = None
        
        # Reload model.json to see updated paths
        self.dashboard.load_model_json()
        if hasattr(self.dashboard, 'model_control_vars'):
            self.update_model_checkboxes()
        if hasattr(self.dashboard, 'model_param_vars'):
            self.update_model_params()
    
    def show_model_loading_state(self, source, is_loading):
        """Show/hide loading animation on model training process button using CTkGif"""
        if not hasattr(self.dashboard, 'model_process_buttons') or source not in self.dashboard.model_process_buttons:
            return
        
        process_btn = self.dashboard.model_process_buttons[source]
        
        if is_loading:
            # Hide play icon and show CTkGif
            process_btn.pack_forget()
            if (hasattr(self.dashboard, 'model_process_loaders') and 
                source in self.dashboard.model_process_loaders and 
                self.dashboard.model_process_loaders[source] is not None):
                loader = self.dashboard.model_process_loaders[source]
                loader.pack()
                try:
                    loader.start()
                except:
                    pass  # If start method doesn't exist, gif may auto-start
                loader.configure(cursor="wait")
        else:
            # Hide CTkGif and restore play icon
            if (hasattr(self.dashboard, 'model_process_loaders') and 
                source in self.dashboard.model_process_loaders and 
                self.dashboard.model_process_loaders[source] is not None):
                loader = self.dashboard.model_process_loaders[source]
                try:
                    loader.stop()
                except:
                    pass  # If stop method doesn't exist, ignore
                loader.pack_forget()
            process_btn.pack()
            if self.dashboard.play_icon:
                process_btn.configure(image=self.dashboard.play_icon)
            process_btn.configure(cursor="hand2")
    
    def update_parameters_to_json(self):
        """Update all parameter values to model.json from UI fields"""
        # Ensure all parameter values are synced from UI to model_data
        if hasattr(self.dashboard, 'model_param_vars') and "params" not in self.dashboard.model_data:
            self.dashboard.model_data["params"] = {}
        
        # Update all parameters from UI to model_data
        if hasattr(self.dashboard, 'model_param_vars'):
            for key, var in self.dashboard.model_param_vars.items():
                if key == "restore_best_weights":
                    value = var.get()
                    if "params" not in self.dashboard.model_data:
                        self.dashboard.model_data["params"] = {}
                    self.dashboard.model_data["params"][key] = value
                else:
                    value = var.get()
                    if "params" not in self.dashboard.model_data:
                        self.dashboard.model_data["params"] = {}
                    # Try to parse as number or list
                    try:
                        # Try to parse as list first
                        if value.strip().startswith('[') and value.strip().endswith(']'):
                            parsed = json.loads(value)
                            self.dashboard.model_data["params"][key] = parsed
                        else:
                            # Try to parse as number
                            if '.' in value:
                                parsed = float(value) if value else None
                            else:
                                parsed = int(value) if value else None
                            self.dashboard.model_data["params"][key] = parsed
                    except:
                        # Keep as string if parsing fails
                        self.dashboard.model_data["params"][key] = value if value else None
        
        # Save to JSON
        self.dashboard.save_model_json()
        print("Parameters updated to model.json")
    
    def save_parameters_to_json(self):
        """Save parameters to model.json (called by Parameters play icon)"""
        # Show loader and hide play icon
        if hasattr(self.dashboard, 'model_params_save_btn') and self.dashboard.model_params_save_btn:
            self.dashboard.model_params_save_btn.pack_forget()
        
        if (hasattr(self.dashboard, 'model_params_loader') and 
            self.dashboard.model_params_loader is not None):
            self.dashboard.model_params_loader.pack()
            # Start the CTkGif animation
            try:
                self.dashboard.model_params_loader.start()
            except:
                pass  # If start method doesn't exist, gif may auto-start
        
        # Update the UI immediately
        self.dashboard.update_idletasks()
        
        # Save parameters
        self.update_parameters_to_json()
        
        # Small delay to show loader (even if save is instant)
        self.dashboard.after(1000, self._restore_save_button)
    
    def _restore_save_button(self):
        """Restore the play icon after saving"""
        # Hide CTkGif and stop animation
        if (hasattr(self.dashboard, 'model_params_loader') and 
            self.dashboard.model_params_loader is not None):
            try:
                self.dashboard.model_params_loader.stop()
            except:
                pass  # If stop method doesn't exist, ignore
            self.dashboard.model_params_loader.pack_forget()
        
        # Show play icon again
        if hasattr(self.dashboard, 'model_params_save_btn') and self.dashboard.model_params_save_btn:
            self.dashboard.model_params_save_btn.pack()
    
    def mark_model_step_complete(self, step_key):
        """Mark a model training step as complete by showing check icon (regardless of checkbox state)"""
        if hasattr(self.dashboard, 'model_step_check_icons') and step_key in self.dashboard.model_step_check_icons:
            check_label = self.dashboard.model_step_check_icons[step_key]
            if self.dashboard.check_icon:
                check_label.configure(image=self.dashboard.check_icon)
            else:
                check_label.configure(text="✓", text_color="#4AC39A")
            # Show the check icon (even if checkbox is unchecked)
            check_label.grid(row=0, column=1, sticky="e", padx=(5, 0))
            print(f"Model training step {step_key} marked as complete")
    
    def clear_model_step_check_icons(self):
        """Clear all model training step check icons (hide them)"""
        if hasattr(self.dashboard, 'model_step_check_icons'):
            for step_key, check_label in self.dashboard.model_step_check_icons.items():
                check_label.grid_remove()
    
    def update_check_icon_for_step(self, step_key, is_checked):
        """Show or hide check icon for a training step based on checkbox state"""
        if hasattr(self.dashboard, 'model_step_check_icons') and step_key in self.dashboard.model_step_check_icons:
            check_label = self.dashboard.model_step_check_icons[step_key]
            if is_checked:
                # Show check icon when checkbox is checked
                if self.dashboard.check_icon:
                    check_label.configure(image=self.dashboard.check_icon)
                else:
                    check_label.configure(text="✓", text_color="#4AC39A")
                check_label.grid(row=0, column=1, sticky="e", padx=(5, 0))
            else:
                # Hide check icon when checkbox is unchecked
                check_label.grid_remove()
