"""
Control View - Handles the Control panel (SNAP2STAMPS processing)
All control panel logic migrated from dashboard.py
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


class ControlView:
    """Manages the Control panel view"""
    
    def __init__(self, dashboard):
        """
        Initialize Control View
        
        Args:
            dashboard: Reference to Dashboard instance
        """
        self.dashboard = dashboard
    
    def show(self):
        """Show control phase cards view"""
        # Always recreate the statistics card (it may have been destroyed when switching views)
        # Statistics variables are preserved, so values will be maintained
        self.create_snap2stamp_stats_card()
        self.create_phase_cards()
        self.update_all_checkboxes()
    
    def switch_to(self):
        """Switch to control view"""
        if self.dashboard.current_view == "control":
            # Reload control.json and update button state
            self.dashboard.load_control_json()
            self.update_all_checkboxes()
            self.dashboard._update_top_button_states()
        else:
            self.dashboard.current_view = "control"
            self.dashboard._update_top_button_states()
            self.dashboard.clear_content()
            self.show()
    
    # ============= All Control Panel Methods =============
    
    def create_snap2stamp_stats_card(self):
        """Create SNAP2STAMPS statistics card"""
        # Only create if in control view
        if not hasattr(self.dashboard, 'content_frame'):
            return
        
        # Remove old stats card if exists (if not already destroyed)
        if hasattr(self.dashboard, 'snap2stamp_stats_card') and self.dashboard.snap2stamp_stats_card is not None:
            try:
                # Check if widget still exists (hasn't been destroyed)
                try:
                    self.dashboard.snap2stamp_stats_card.winfo_exists()
                    self.dashboard.snap2stamp_stats_card.destroy()
                except tk.TclError:
                    # Widget already destroyed, just clear the reference
                    pass
            except:
                pass
            finally:
                self.dashboard.snap2stamp_stats_card = None
        
        # Ensure statistics variables are initialized (preserve existing values if they exist)
        if not hasattr(self.dashboard, 'snap2stamp_stats_vars'):
            self.dashboard.snap2stamp_stats_vars = {
                'master_date': tk.StringVar(value="N/A"),
                'total_images': tk.StringVar(value="0"),
                'download_progress': tk.DoubleVar(value=0.0),
                'master_split_progress': tk.DoubleVar(value=0.0),
                'slaves_split_progress': tk.DoubleVar(value=0.0),
                'coreg_ifg_progress': tk.DoubleVar(value=0.0),
                'stamps_export_progress': tk.DoubleVar(value=0.0)
            }
        
        # Create new stats card directly in content_frame
        # Note: Statistics variables are preserved, so values will remain when card is recreated
        self.dashboard.snap2stamp_stats_card = self._create_snap2stamp_stats_card_content(self.dashboard.content_frame)
        self.dashboard.snap2stamp_stats_card.pack(fill="x", padx=20, pady=(10, 10))
    
    def _create_snap2stamp_stats_card_content(self, parent):
        """Create statistics card content for SNAP2STAMPS"""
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
        header_content.pack(fill="x", padx=20, pady=(10, 10))
        
        # Centered label in header
        header_label = ctk.CTkLabel(
            header_content,
            text="SNAP2STAMPS Statistics",
            font=("Inter Bold", 14),
            bg_color="transparent"
        )
        header_label.pack(anchor="center")
        
        # Content area - reduced padding
        content_frame = ctk.CTkFrame(card, fg_color="transparent")
        content_frame.pack(fill="both", expand=True, padx=20, pady=(10, 15))
        
        # Statistics variables are initialized in create_snap2stamp_stats_card()
        # They are preserved across view switches, so we just use existing ones
        if not hasattr(self.dashboard, 'snap2stamp_stats_vars'):
            # Fallback initialization if somehow not already initialized
            self.dashboard.snap2stamp_stats_vars = {
                'master_date': tk.StringVar(value="N/A"),
                'total_images': tk.StringVar(value="0"),
                'download_progress': tk.DoubleVar(value=0.0),
                'master_split_progress': tk.DoubleVar(value=0.0),
                'slaves_split_progress': tk.DoubleVar(value=0.0),
                'coreg_ifg_progress': tk.DoubleVar(value=0.0),
                'stamps_export_progress': tk.DoubleVar(value=0.0)
            }
        
        # First row: Master Date and Total Images - more compact
        stats_row1 = ctk.CTkFrame(content_frame, fg_color="transparent")
        stats_row1.pack(fill="x", pady=(0, 8))
        
        # Master date - inline layout to save space
        master_date_frame = ctk.CTkFrame(stats_row1, fg_color="transparent")
        master_date_frame.pack(side="left", fill="x", expand=True, padx=(0, 15))
        
        master_date_inner = ctk.CTkFrame(master_date_frame, fg_color="transparent")
        master_date_inner.pack(fill="x")
        
        ctk.CTkLabel(
            master_date_inner,
            text="Master Date:",
            font=("Inter", 11),
            text_color="#666666"
        ).pack(side="left", padx=(0, 5))
        
        master_date_label = ctk.CTkLabel(
            master_date_inner,
            textvariable=self.dashboard.snap2stamp_stats_vars['master_date'],
            font=("Inter Bold", 13),
            text_color="#5BD7AA"
        )
        master_date_label.pack(side="left")
        
        # Total images - inline layout
        total_images_frame = ctk.CTkFrame(stats_row1, fg_color="transparent")
        total_images_frame.pack(side="left", fill="x", expand=True)
        
        total_images_inner = ctk.CTkFrame(total_images_frame, fg_color="transparent")
        total_images_inner.pack(fill="x")
        
        ctk.CTkLabel(
            total_images_inner,
            text="Total Images:",
            font=("Inter", 11),
            text_color="#666666"
        ).pack(side="left", padx=(0, 5))
        
        total_images_label = ctk.CTkLabel(
            total_images_inner,
            textvariable=self.dashboard.snap2stamp_stats_vars['total_images'],
            font=("Inter Bold", 13),
            text_color="#5BD7AA"
        )
        total_images_label.pack(side="left")
        
        # Progress bars section - arrange in 2 columns for compactness
        progress_section = ctk.CTkFrame(content_frame, fg_color="transparent")
        progress_section.pack(fill="x", pady=(0, 0))
        
        # Left column for progress bars
        progress_left = ctk.CTkFrame(progress_section, fg_color="transparent")
        progress_left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Right column for progress bars
        progress_right = ctk.CTkFrame(progress_section, fg_color="transparent")
        progress_right.pack(side="left", fill="both", expand=True)
        
        # Download progress - left column
        self._create_progress_item(progress_left, "Download", 'download_progress', 0)
        
        # Master split progress - left column
        self._create_progress_item(progress_left, "Master Split", 'master_split_progress', 1)
        
        # Slaves split progress - left column
        self._create_progress_item(progress_left, "Slaves Split", 'slaves_split_progress', 2)
        
        # Coreg/IFG progress - right column
        self._create_progress_item(progress_right, "Coregistration & IFG", 'coreg_ifg_progress', 0)
        
        # StaMPS export progress - right column
        self._create_progress_item(progress_right, "StaMPS Export", 'stamps_export_progress', 1)
        
        return card
    
    def _create_progress_item(self, parent, label, progress_var_key, index):
        """Create a progress item with label and progress bar - compact version"""
        item_frame = ctk.CTkFrame(parent, fg_color="transparent")
        item_frame.pack(fill="x", pady=(0, 6 if index < 2 else 0))
        
        # Label and percentage - more compact
        label_frame = ctk.CTkFrame(item_frame, fg_color="transparent")
        label_frame.pack(fill="x", pady=(0, 3))
        
        ctk.CTkLabel(
            label_frame,
            text=label,
            font=("Inter", 10),
            text_color="#666666"
        ).pack(side="left")
        
        # Percentage label - preserve existing value if label already exists
        if not hasattr(self.dashboard, 'snap2stamp_progress_labels'):
            self.dashboard.snap2stamp_progress_labels = {}
        
        # Use existing label value if available, otherwise start at "0%"
        if progress_var_key in self.dashboard.snap2stamp_progress_labels:
            percent_var = self.dashboard.snap2stamp_progress_labels[progress_var_key]
        else:
            percent_var = tk.StringVar(value="0%")
            self.dashboard.snap2stamp_progress_labels[progress_var_key] = percent_var
        
        percent_label = ctk.CTkLabel(
            label_frame,
            textvariable=percent_var,
            font=("Inter", 10),
            text_color="#666666"
        )
        percent_label.pack(side="right")
        
        # Progress bar - smaller height
        progress_bar = ctk.CTkProgressBar(
            item_frame,
            variable=self.dashboard.snap2stamp_stats_vars[progress_var_key],
            progress_color="#5BD7AA",
            fg_color="#E0E0E0",
            height=12,
            width=400
        )
        progress_bar.pack(fill="x")
        
        # Store progress bar reference for updates
        if not hasattr(self.dashboard, 'snap2stamp_progress_bars'):
            self.dashboard.snap2stamp_progress_bars = {}
        self.dashboard.snap2stamp_progress_bars[progress_var_key] = progress_bar
        
        return item_frame

    def create_phase_cards(self):
        """Create phase cards container"""
        cards_container = ctk.CTkFrame(self.dashboard.content_frame, fg_color="transparent")
        cards_container.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Create scrollable frame for cards
        scrollable_frame = ctk.CTkFrame(cards_container, fg_color="transparent")
        scrollable_frame.pack(fill="both", expand=True)
        
        # Initialize phase_vars dictionary
        if not hasattr(self.dashboard, 'phase_vars'):
            self.dashboard.phase_vars = {}
        
        # Three phase cards in a row
        cards_row = ctk.CTkFrame(scrollable_frame, fg_color="transparent")
        cards_row.pack(fill="both", expand=True, pady=(0, 20))
        
        # SNAP2STAMP card
        self.dashboard.snap2stamp_card = self.create_phase_card(
            cards_row,
            "SNAP2STAMP",
            "mamanger_run",  # Note: typo "mamanger_run" in original control.json
            self.create_snap2stamp_checkboxes
        )
        self.dashboard.snap2stamp_card.pack(side="left", fill="both", expand=True, padx=(0, 15))
        
        # STAMPS card
        self.dashboard.stamps_card = self.create_phase_card(
            cards_row,
            "STAMPS",
            "stamps_run",
            None
        )
        self.dashboard.stamps_card.pack(side="left", fill="both", expand=True, padx=(0, 15))
        
        # CORNER REFLECTORS card
        self.dashboard.cr_card = self.create_phase_card(
            cards_row,
            "CORNER REFLECTORS",
            "crlink_run",
            None
        )
        self.dashboard.cr_card.pack(side="left", fill="both", expand=True)
    
    def create_phase_card(self, parent, title, phase_key, checkbox_creator):
        """Create a phase card with checkbox header"""
        card = ctk.CTkFrame(
            parent,
            corner_radius=10,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF",
            width=300
        )
        
        # Phase checkbox as card header
        if not hasattr(self.dashboard, 'phase_vars'):
            self.dashboard.phase_vars = {}
        self.dashboard.phase_vars[phase_key] = tk.BooleanVar()
        
        # Header frame with checkbox and process button
        header_frame = ctk.CTkFrame(card, fg_color="#F8FAF9", corner_radius=9)
        header_frame.pack(fill="x", padx=1, pady=(1, 0))
        
        # Inner frame for checkbox and button
        header_content = ctk.CTkFrame(header_frame, fg_color="transparent")
        header_content.pack(fill="x", padx=20, pady=(15, 15))
        
        phase_checkbox = ctk.CTkCheckBox(
            header_content,
            text=title,
            variable=self.dashboard.phase_vars[phase_key],
            font=("Inter Bold", 14),
            command=lambda: self.on_phase_checkbox_change(phase_key),
            fg_color="#5BD7AA",
            hover_color="#4AC39A",
            checkmark_color="#FFFFFF",
            corner_radius=5
        )
        phase_checkbox.pack(side="left", fill="x", expand=True)
        
        # Container frame for process button and loader (so we can swap them)
        process_btn_container = ctk.CTkFrame(header_content, fg_color="transparent")
        process_btn_container.pack(side="right", padx=(10, 0))
        
        # Process button for this phase
        if hasattr(self.dashboard, 'play_icon') and self.dashboard.play_icon:
            process_btn = ctk.CTkLabel(
                process_btn_container,
                image=self.dashboard.play_icon,
                text="",
                cursor="hand2",
                bg_color="transparent"
            )
            process_btn.bind("<Button-1>", lambda e, pk=phase_key: self.process_phase(pk))
            process_btn.pack()
            safe_tooltip(process_btn, f"Process {title}")
        else:
            process_btn = ctk.CTkLabel(
                process_btn_container,
                text="▶",
                font=("Inter Bold", 14),
                cursor="hand2",
                bg_color="transparent"
            )
            process_btn.bind("<Button-1>", lambda e, pk=phase_key: self.process_phase(pk))
            process_btn.pack()
            safe_tooltip(process_btn, f"Process {title}")
        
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
        
        # Store process button and loader references
        if not hasattr(self.dashboard, 'phase_process_buttons'):
            self.dashboard.phase_process_buttons = {}
        if not hasattr(self.dashboard, 'phase_process_loaders'):
            self.dashboard.phase_process_loaders = {}
        
        self.dashboard.phase_process_buttons[phase_key] = process_btn
        self.dashboard.phase_process_loaders[phase_key] = loader
        
        # Content area - use scrollable frame for SNAP2STAMP card
        if phase_key == "mamanger_run":  # SNAP2STAMP phase
            content_frame = ctk.CTkScrollableFrame(card, fg_color="transparent")
            content_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))
        else:
            content_frame = ctk.CTkFrame(card, fg_color="transparent")
            content_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))
        
        # Create sub-checkboxes if creator function provided
        if checkbox_creator:
            checkbox_creator(content_frame)
        
        # Initialize checkbox value from control_data
        if phase_key in self.dashboard.control_data:
            self.dashboard.phase_vars[phase_key].set(bool(self.dashboard.control_data[phase_key]))
        
        return card
    
    def create_snap2stamp_checkboxes(self, parent):
        """Create checkboxes for SNAP2STAMP phase with check icons"""
        if not hasattr(self.dashboard, 'sub_vars'):
            self.dashboard.sub_vars = {}
        
        checkbox_items = [
            ("initialize_run", "Initialize project parameters"),
            ("download_run", "Download data"),
            ("master_select_run", "Select Master Image"),
            ("master_split_run", "Split Master Image"),
            ("slave_split_run", "Split Slave Images"),
            ("coreg_ifg_run", "Coregistration and Interferogram"),
            ("tiling_run", "Data Tiling"),
            ("stamps_export_run", "StaMPS Export"),
            ("stamps_prep_run", "StaMPS Preparation")
        ]
        
        for key, label in checkbox_items:
            # Frame for checkbox and check icon
            step_frame = ctk.CTkFrame(parent, fg_color="transparent")
            step_frame.pack(fill="x", pady=(0, 8))
            
            self.dashboard.sub_vars[key] = tk.BooleanVar()
            checkbox = ctk.CTkCheckBox(
                step_frame,
                text=label,
                variable=self.dashboard.sub_vars[key],
                font=("Inter", 12),
                command=lambda k=key: self.on_sub_checkbox_change(k),
                fg_color="#5BD7AA",
                hover_color="#4AC39A",
                checkmark_color="#FFFFFF"
            )
            checkbox.pack(side="left", anchor="w")
            
            # Check icon placeholder (initially hidden)
            if self.dashboard.check_icon:
                check_label = ctk.CTkLabel(
                    step_frame,
                    image=None,
                    text="",
                    width=18,
                    height=18
                )
                check_label.pack_forget()  # Hide initially
                self.dashboard.step_check_icons[key] = check_label
            else:
                check_label = ctk.CTkLabel(
                    step_frame,
                    text="✓",
                    font=("Inter", 12),
                    text_color="#4AC39A",
                    width=18,
                    height=18
                )
                check_label.pack_forget()  # Hide initially
                self.dashboard.step_check_icons[key] = check_label
            
            # Initialize checkbox value from control_data
            if key in self.dashboard.control_data:
                self.dashboard.sub_vars[key].set(bool(self.dashboard.control_data[key]))
    
    def on_phase_checkbox_change(self, phase_key):
        """Handle phase checkbox change"""
        value = self.dashboard.phase_vars[phase_key].get()
        self.dashboard.control_data[phase_key] = value
        self.dashboard.save_control_json()
    
    def on_sub_checkbox_change(self, key):
        """Handle sub-checkbox change"""
        value = self.dashboard.sub_vars[key].get()
        self.dashboard.control_data[key] = value
        self.dashboard.save_control_json()
        
        # Hide check icon if checkbox is unchecked
        if not value and key in self.dashboard.step_check_icons:
            self.dashboard.step_check_icons[key].pack_forget()
    
    def update_all_checkboxes(self):
        """Update all checkboxes from control_data"""
        # Update phase checkboxes
        if hasattr(self.dashboard, 'phase_vars'):
            for phase_key, var in self.dashboard.phase_vars.items():
                if phase_key in self.dashboard.control_data:
                    var.set(bool(self.dashboard.control_data[phase_key]))
        
        # Update sub-checkboxes
        if hasattr(self.dashboard, 'sub_vars'):
            for sub_key, var in self.dashboard.sub_vars.items():
                if sub_key in self.dashboard.control_data:
                    checkbox_value = bool(self.dashboard.control_data[sub_key])
                    var.set(checkbox_value)
                    # Hide check icon if checkbox is unchecked
                    if not checkbox_value and sub_key in self.dashboard.step_check_icons:
                        self.dashboard.step_check_icons[sub_key].pack_forget()
    
    def process_phase(self, phase_key):
        """Process a single phase by running vinsar.py"""
        # Prevent multiple simultaneous processes
        if self.dashboard.processing_phase is not None:
            print(f"Already processing phase: {self.dashboard.processing_phase}")
            return
        
        # Turn off other phases
        for pk, var in self.dashboard.phase_vars.items():
            if pk != phase_key:
                var.set(False)
                self.dashboard.control_data[pk] = False
        
        # Enable this phase
        self.dashboard.phase_vars[phase_key].set(True)
        self.dashboard.control_data[phase_key] = True
        
        # Save control.json
        self.dashboard.save_control_json()
        
        # Show loading state
        self.dashboard.processing_phase = phase_key
        self.show_loading_state(phase_key, True)
        
        # Clear all check icons before starting (for fresh run indication)
        self.clear_step_check_icons()
        
        # Reset statistics
        self._reset_snap2stamp_stats()
        
        # Clear pending step completions and completed steps tracking
        if hasattr(self.dashboard, 'pending_step_completions'):
            self.dashboard.pending_step_completions.clear()
        if hasattr(self.dashboard, 'completed_steps_without_progress'):
            self.dashboard.completed_steps_without_progress.clear()
        
        # Run vinsar.py in a separate thread
        thread = threading.Thread(target=self._run_vinsar_thread, args=(phase_key,), daemon=True)
        thread.start()
    
    def process_all_phases(self):
        """Process all currently enabled phases by running vinsar.py (does not auto-enable phases)"""
        # Prevent multiple simultaneous processes
        if self.dashboard.processing_phase is not None:
            print(f"Already processing phase: {self.dashboard.processing_phase}")
            return
        
        # Check which phases are currently enabled by the user
        enabled_phases = []
        for phase_key, var in self.dashboard.phase_vars.items():
            if var.get():
                enabled_phases.append(phase_key)
                # Ensure control.json reflects current checkbox state
                if phase_key in self.dashboard.control_data:
                    self.dashboard.control_data[phase_key] = True
        
        # If no phases are enabled, don't proceed
        if not enabled_phases:
            print("No phases are enabled. Please enable at least one phase before running Process All.")
            return
        
        # Save control.json (only with currently enabled phases)
        self.dashboard.save_control_json()
        
        # Show loading state only for enabled phases
        self.dashboard.processing_phase = "all"
        for phase_key in enabled_phases:
            self.show_loading_state(phase_key, True)
        
        # Show loading state for Process All button
        self.show_process_all_loading_state(True)
        
        # Clear all check icons before starting (for fresh run indication)
        self.clear_step_check_icons()
        
        # Reset statistics
        self._reset_snap2stamp_stats()
        
        # Clear pending step completions and completed steps tracking
        if hasattr(self.dashboard, 'pending_step_completions'):
            self.dashboard.pending_step_completions.clear()
        if hasattr(self.dashboard, 'completed_steps_without_progress'):
            self.dashboard.completed_steps_without_progress.clear()
        
        # Run vinsar.py in a separate thread
        thread = threading.Thread(target=self._run_vinsar_thread, args=("all",), daemon=True)
        thread.start()
    
    def _run_vinsar_thread(self, phase_key):
        """Run vinsar.py in a separate thread to prevent UI freezing"""
        try:
            # Determine working directory (project path or current directory)
            work_dir = self.dashboard.project_path if self.dashboard.project_path else os.path.abspath('.')
            
            # Run vinsar.py
            vinsar_path = os.path.join(work_dir, 'vinsar.py')
            if not os.path.exists(vinsar_path):
                # Try in current directory
                vinsar_path = os.path.join(os.path.abspath('.'), 'vinsar.py')
            
            if os.path.exists(vinsar_path):
                import sys
                # Set environment for unbuffered output
                env = os.environ.copy()
                env['PYTHONUNBUFFERED'] = '1'
                
                if sys.platform == 'win32':
                    self.dashboard.vinsar_process = subprocess.Popen(
                        ['python', '-u', vinsar_path],  # -u flag for unbuffered output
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
                    self.dashboard.vinsar_process = subprocess.Popen(
                        ['python', '-u', vinsar_path],  # -u flag for unbuffered output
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
                    target=self._read_subprocess_output,
                    args=(phase_key,),
                    daemon=True
                )
                output_thread.start()
                
                # Wait for process in current thread (non-blocking for UI)
                while True:
                    if self.dashboard.vinsar_process.poll() is not None:
                        break
                    import time
                    time.sleep(0.1)
                
                # Update UI on completion (using after_idle for thread safety)
                self.dashboard.after_idle(self._on_vinsar_complete, phase_key)
            else:
                print(f"Error: vinsar.py not found at {vinsar_path}")
                self.dashboard.after_idle(self._on_vinsar_complete, phase_key)
                
        except Exception as e:
            print(f"Error running vinsar.py: {e}")
            import traceback
            traceback.print_exc()
            self.dashboard.after_idle(self._on_vinsar_complete, phase_key)
    
    def _read_subprocess_output(self, phase_key):
        """Read subprocess output in a separate thread to prevent blocking"""
        if not self.dashboard.vinsar_process or not self.dashboard.vinsar_process.stdout:
            return
        
        import re
        
        # Track which steps have been marked to avoid duplicates
        completed_steps = set()
        
        # Map output patterns to step keys for SNAP2STAMP phase
        step_patterns = [
            (r"Step 1.*Initialize|initialization|running.*step 1", "initialize_run"),
            (r"Step 2.*Download|Running.*Step 2.*Download|Download.*complete|download.*finished", "download_run"),
            (r"Step 3.*Select.*MASTER|Select.*Master|master.*selected", "master_select_run"),
            (r"Splitting master|master.*split.*complete|split master", "master_split_run"),
            (r"Splitting slaves|slave.*split.*complete|split.*slave", "slave_split_run"),
            (r"Step 4.*Coregistration|Coregistration.*complete|interferogram.*complete", "coreg_ifg_run"),
            (r"Step 4b.*Tiling|Tiling.*complete|tiling.*finished", "tiling_run"),
            (r"Step 5.*StaMPS Export|Export.*complete|stamps.*export.*complete", "stamps_export_run"),
            (r"Step 6.*StaMPS Preparation|Preparation.*complete|stamps.*prep.*complete", "stamps_prep_run"),
        ]
        
        try:
            # Read output line by line (this runs in a separate thread)
            for line in iter(self.dashboard.vinsar_process.stdout.readline, ''):
                if not line:
                    break
                line = line.strip()
                if line:
                    print(line)
                    # Parse output to detect step completion
                    line_lower = line.lower()
                    
                    # Parse "Selected MASTER = " output to extract master date (only if MASTER in in.json is empty)
                    if "Selected MASTER" in line:
                        # Check if MASTER parameter in in.json is empty or None
                        use_selected_master = True
                        if hasattr(self.dashboard, 'in_json_path') and self.dashboard.in_json_path and os.path.exists(self.dashboard.in_json_path):
                            try:
                                with open(self.dashboard.in_json_path, 'r', encoding='utf-8') as f:
                                    in_data = json.load(f)
                                    master_param = in_data.get("MASTER", "")
                                    # Only use Selected MASTER output if MASTER param is empty or None
                                    if master_param and master_param.strip():
                                        use_selected_master = False
                            except:
                                pass  # If error reading, fall back to using Selected MASTER
                        
                        if use_selected_master:
                            master_match = re.search(r'Selected MASTER\s*=\s*(.+)', line, re.IGNORECASE)
                            if master_match:
                                selected_master = master_match.group(1).strip()
                                # Extract date from selected_master (format: S1A_IW_SLC__1SDV_20250510... or YYYYMMDD)
                                # Try to find 8-digit date pattern
                                date_match = re.search(r'(\d{8})', selected_master)
                                if date_match:
                                    master_date = date_match.group(1)
                                    self.dashboard.after_idle(self._update_master_date, master_date)
                    
                    # Parse progress messages (format: PROGRESS:key:value or PROGRESS:key:current/total:percent)
                    if line.startswith("PROGRESS:"):
                        self._parse_progress_line(line)
                    
                    # Track step patterns for completion detection
                    for pattern, step_key in step_patterns:
                        if step_key not in completed_steps and re.search(pattern, line_lower, re.IGNORECASE):
                            completed_steps.add(step_key)
                            # Steps with progress bars: add to pending, will be marked complete when progress reaches 100%
                            # Steps without progress bars: track as completed but don't show icon until subprocess finishes
                            if step_key in self.dashboard.step_to_progress_map:
                                # Has progress bar - wait for 100%
                                self.dashboard.pending_step_completions.add(step_key)
                            else:
                                # No progress bar - track as completed, but don't show icon yet
                                # Store in pending_step_completions to be marked when subprocess completes
                                if not hasattr(self.dashboard, 'completed_steps_without_progress'):
                                    self.dashboard.completed_steps_without_progress = set()
                                self.dashboard.completed_steps_without_progress.add(step_key)
        except Exception as e:
            print(f"Error reading subprocess output: {e}")
    
    def _on_vinsar_complete(self, phase_key):
        """Handle vinsar.py completion"""
        # Wait a moment for any final progress messages to be processed
        # Check if all pending step completions have been resolved (progress reached 100%)
        has_pending = hasattr(self.dashboard, 'pending_step_completions') and len(self.dashboard.pending_step_completions) > 0
        
        if has_pending:
            # There are still steps waiting for progress to reach 100%
            # Check again after a short delay
            self.dashboard.after(500, self._on_vinsar_complete, phase_key)
            return
        
        # All pending completions have been resolved - now show check icons for completed steps
        # Mark steps that completed without progress bars
        if hasattr(self.dashboard, 'completed_steps_without_progress'):
            for step_key in self.dashboard.completed_steps_without_progress:
                self.mark_step_complete(step_key)
            # Clear the set after marking
            self.dashboard.completed_steps_without_progress.clear()
        
        # All pending completions have been resolved - clear loading state
        if phase_key == "all":
            # Only hide loading for phases that were actually enabled (check current checkbox state)
            for pk, var in self.dashboard.phase_vars.items():
                if var.get():
                    self.show_loading_state(pk, False)
            # Hide loading state for Process All button
            self.show_process_all_loading_state(False)
        else:
            self.show_loading_state(phase_key, False)
        
        self.dashboard.processing_phase = None
        self.dashboard.vinsar_process = None
        
        # Reload control.json to see current state
        self.dashboard.load_control_json()
        self.update_all_checkboxes()
    
    def show_loading_state(self, phase_key, is_loading):
        """Show/hide loading animation on process button using CTkGif"""
        if phase_key not in self.dashboard.phase_process_buttons:
            return
        
        process_btn = self.dashboard.phase_process_buttons[phase_key]
        
        if is_loading:
            # Hide play icon and show CTkGif
            process_btn.pack_forget()
            if (hasattr(self.dashboard, 'phase_process_loaders') and 
                phase_key in self.dashboard.phase_process_loaders and 
                self.dashboard.phase_process_loaders[phase_key] is not None):
                loader = self.dashboard.phase_process_loaders[phase_key]
                loader.pack()
                try:
                    loader.start()
                except:
                    pass  # If start method doesn't exist, gif may auto-start
                loader.configure(cursor="wait")
        else:
            # Hide CTkGif and restore play icon
            if (hasattr(self.dashboard, 'phase_process_loaders') and 
                phase_key in self.dashboard.phase_process_loaders and 
                self.dashboard.phase_process_loaders[phase_key] is not None):
                loader = self.dashboard.phase_process_loaders[phase_key]
                try:
                    loader.stop()
                except:
                    pass  # If stop method doesn't exist, ignore
                loader.pack_forget()
            process_btn.pack()
            if self.dashboard.play_icon:
                process_btn.configure(image=self.dashboard.play_icon)
            process_btn.configure(cursor="hand2")
    
    def show_process_all_loading_state(self, is_loading):
        """Show/hide loading animation on Process All button using CTkGif"""
        if not hasattr(self.dashboard, 'process_all_btn') or not hasattr(self.dashboard, 'process_all_loader'):
            return
        
        if is_loading:
            # Hide play icon and show CTkGif
            self.dashboard.process_all_btn.pack_forget()
            if (hasattr(self.dashboard, 'process_all_loader') and 
                self.dashboard.process_all_loader is not None):
                loader = self.dashboard.process_all_loader
                loader.pack()
                try:
                    loader.start()
                except:
                    pass  # If start method doesn't exist, gif may auto-start
                loader.configure(cursor="wait")
        else:
            # Hide CTkGif and restore play icon
            if (hasattr(self.dashboard, 'process_all_loader') and 
                self.dashboard.process_all_loader is not None):
                loader = self.dashboard.process_all_loader
                try:
                    loader.stop()
                except:
                    pass  # If stop method doesn't exist, ignore
                loader.pack_forget()
            self.dashboard.process_all_btn.pack(side="left")
            if self.dashboard.play_icon:
                self.dashboard.process_all_btn.configure(image=self.dashboard.play_icon)
            self.dashboard.process_all_btn.configure(cursor="hand2")
    
    def mark_step_complete(self, step_key):
        """Mark a step as complete by showing check icon only if checkbox is checked"""
        # Only show check icon if the corresponding checkbox is checked
        if hasattr(self.dashboard, 'sub_vars') and step_key in self.dashboard.sub_vars:
            checkbox_checked = self.dashboard.sub_vars[step_key].get()
            if not checkbox_checked:
                # Checkbox is not checked, don't show check icon
                return
        
        if step_key in self.dashboard.step_check_icons:
            check_label = self.dashboard.step_check_icons[step_key]
            if self.dashboard.check_icon:
                check_label.configure(image=self.dashboard.check_icon)
            else:
                check_label.configure(text="✓", text_color="#4AC39A")
            # Show the check icon only if checkbox is checked
            check_label.pack(side="right", padx=(5, 0))
            print(f"Step {step_key} marked as complete")
    
    def clear_step_check_icons(self):
        """Clear all step check icons (hide them)"""
        if hasattr(self.dashboard, 'step_check_icons'):
            for step_key, check_label in self.dashboard.step_check_icons.items():
                check_label.pack_forget()
    
    def _parse_progress_line(self, line):
        """Parse progress line from vinsar.py output"""
        # Format: PROGRESS:key:value or PROGRESS:key:current/total:percent
        try:
            parts = line.split(":", 2)  # Split into max 3 parts
            if len(parts) == 3:
                key = parts[1].strip()
                value = parts[2].strip()
                
                if key == "master_date":
                    self.dashboard.after_idle(self._update_master_date, value)
                elif key == "images_total":
                    self.dashboard.after_idle(self._update_total_images, int(value))
                elif key == "download":
                    self._parse_progress_value(value, 'download_progress')
                elif key == "master_split":
                    self._parse_progress_value(value, 'master_split_progress')
                elif key == "slaves_split":
                    self._parse_progress_value(value, 'slaves_split_progress')
                elif key == "coreg_ifg":
                    self._parse_progress_value(value, 'coreg_ifg_progress')
                elif key == "stamps_export":
                    self._parse_progress_value(value, 'stamps_export_progress')
        except Exception as e:
            print(f"Error parsing progress line '{line}': {e}")
    
    def _parse_progress_value(self, value, progress_key):
        """Parse progress value in format current/total:percent or just percent"""
        try:
            if '/' in value:
                # Format: current/total:percent
                parts = value.split(':')
                if len(parts) == 2:
                    current, total = parts[0].split('/')
                    percent = float(parts[1])
                else:
                    current, total = parts[0].split('/')
                    percent = (int(current) / int(total)) * 100 if int(total) > 0 else 0
            else:
                # Just percent
                percent = float(value)
            
            # Normalize to 0-1 for progress bar
            progress = percent / 100.0 if percent > 0 else 0.0
            # Use after(0) for immediate scheduling of UI updates
            self.dashboard.after(0, self._update_progress_bar, progress_key, progress, percent)
        except Exception as e:
            print(f"Error parsing progress value '{value}': {e}")
    
    def _update_master_date(self, date_str):
        """Update master date display"""
        if hasattr(self.dashboard, 'snap2stamp_stats_vars') and 'master_date' in self.dashboard.snap2stamp_stats_vars:
            # Format date from YYYYMMDD to YYYY-MM-DD
            if len(date_str) == 8 and date_str.isdigit():
                formatted = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
                self.dashboard.snap2stamp_stats_vars['master_date'].set(formatted)
            else:
                self.dashboard.snap2stamp_stats_vars['master_date'].set(date_str)
    
    def _update_total_images(self, count):
        """Update total images count"""
        if hasattr(self.dashboard, 'snap2stamp_stats_vars') and 'total_images' in self.dashboard.snap2stamp_stats_vars:
            self.dashboard.snap2stamp_stats_vars['total_images'].set(str(count))
    
    def _update_progress_bar(self, progress_key, progress_value, percent_value):
        """Update progress bar and percentage label"""
        if hasattr(self.dashboard, 'snap2stamp_stats_vars') and progress_key in self.dashboard.snap2stamp_stats_vars:
            self.dashboard.snap2stamp_stats_vars[progress_key].set(min(1.0, max(0.0, progress_value)))
            
            # Update percentage label
            if hasattr(self.dashboard, 'snap2stamp_progress_labels') and progress_key in self.dashboard.snap2stamp_progress_labels:
                self.dashboard.snap2stamp_progress_labels[progress_key].set(f"{percent_value:.1f}%")
            
            # Check if progress reached 100% - track completion but don't show icon until subprocess finishes
            if percent_value >= 100.0:
                # Find the step key that corresponds to this progress key
                for step_key, mapped_progress_key in self.dashboard.step_to_progress_map.items():
                    if mapped_progress_key == progress_key and step_key in self.dashboard.pending_step_completions:
                        # Step is complete (progress reached 100%), remove from pending
                        # Icon will be shown when subprocess completes in _on_vinsar_complete
                        self.dashboard.pending_step_completions.discard(step_key)
                        # Store as completed to show icon later
                        if not hasattr(self.dashboard, 'completed_steps_without_progress'):
                            self.dashboard.completed_steps_without_progress = set()
                        self.dashboard.completed_steps_without_progress.add(step_key)
                        break
    
    def _update_header_spacer(self, spacer, button):
        """Update left spacer width to match button width for proper centering"""
        try:
            if button and spacer:
                # Get button width after it's been rendered
                button.update_idletasks()
                button_width = button.winfo_width()
                spacer.configure(width=button_width)
        except:
            pass  # Ignore errors during initialization
    
    def _reset_snap2stamp_stats(self):
        """Reset SNAP2STAMPS statistics to initial state"""
        if hasattr(self.dashboard, 'snap2stamp_stats_vars'):
            self.dashboard.snap2stamp_stats_vars['master_date'].set("N/A")
            self.dashboard.snap2stamp_stats_vars['total_images'].set("0")
            self.dashboard.snap2stamp_stats_vars['download_progress'].set(0.0)
            self.dashboard.snap2stamp_stats_vars['master_split_progress'].set(0.0)
            self.dashboard.snap2stamp_stats_vars['slaves_split_progress'].set(0.0)
            self.dashboard.snap2stamp_stats_vars['coreg_ifg_progress'].set(0.0)
            self.dashboard.snap2stamp_stats_vars['stamps_export_progress'].set(0.0)
            
            # Reset percentage labels
            if hasattr(self.dashboard, 'snap2stamp_progress_labels'):
                for key in self.dashboard.snap2stamp_progress_labels:
                    self.dashboard.snap2stamp_progress_labels[key].set("0%")
