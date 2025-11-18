import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog
import os
import sys

# Ensure parent directory is in sys.path so 'app' is treated as a package
# This allows imports like 'from app.tools import ...' to work
# This must happen before any other imports that use 'app' as a package
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from components.sidebar import SideBar
from components.dashboard import Dashboard
from components.timeseries import TimeSeriesBoard

class InterferoApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("interfero")
        self.minsize(1200, 700)
        self.configure(bg="#F2F0EF")

        # Apply app icon (ICO for Windows taskbar/titlebar, PNG for cross-platform inheritance)
        try:
            assets_dir = os.path.join(os.path.dirname(__file__), 'assets')
            ico_path = os.path.join(assets_dir, 'logo32.ico')
            png_path = os.path.join(assets_dir, 'logo32.png')
            if os.path.exists(ico_path):
                self.iconbitmap(ico_path)
            if os.path.exists(png_path):
                # Keep a reference to avoid garbage collection
                self._iconphoto_image = tk.PhotoImage(file=png_path)
                # True => apply to this window and all future toplevels
                self.iconphoto(True, self._iconphoto_image)
        except Exception:
            pass

        # Center the window on the screen
        window_width = 1920
        window_height = 1080
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        x_pos = (screen_width - window_width) // 2
        y_pos = (screen_height - window_height) // 2
        self.geometry(f"{window_width}x{window_height}+{x_pos-9}+{y_pos}")

        # Project path button frame above main container
        self.project_path_frame = ctk.CTkFrame(self, fg_color="transparent", height=50)
        self.project_path_frame.grid(row=0, column=1, sticky="ew", padx=(12,12), pady=(10, 0))
        self.project_path_frame.grid_propagate(False)
        
        # Project path icon label (clickable)
        assets_dir = os.path.join(os.path.dirname(__file__), 'assets')
        icons_dir = os.path.join(assets_dir, 'icon')
        folder_icon_path = os.path.join(icons_dir, 'folder48.png')
        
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
        
        # Safe wrapper for CTkToolTip
        def safe_tooltip(widget, message):
            if CTkToolTip is None:
                return
            try:
                CTkToolTip(widget, message=message)
            except (AttributeError, Exception):
                pass
        
        if os.path.exists(folder_icon_path):
            from PIL import Image
            folder_icon = ctk.CTkImage(light_image=Image.open(folder_icon_path), size=(30, 30))
            self.project_path_btn = ctk.CTkLabel(
                self.project_path_frame,
                image=folder_icon,
                text="",
                cursor="hand2",
                bg_color="transparent"
            )
            self.project_path_btn.bind("<Button-1>", lambda e: self.set_project_path())
            safe_tooltip(self.project_path_btn, "Set project folder path")
        else:
            self.project_path_btn = ctk.CTkLabel(
                self.project_path_frame,
                text="📁",
                font=("Segoe UI", 14),
                cursor="hand2",
                bg_color="transparent"
            )
            self.project_path_btn.bind("<Button-1>", lambda e: self.set_project_path())
            safe_tooltip(self.project_path_btn, "Set project folder path")
        self.project_path_btn.pack(side="left", padx=(0, 10))
        
        # Store current project path
        self.current_project_path = None

        # Base layout: now use extracted SideBar with navigation callback
        self.sidebar = SideBar(self, on_navigate=self._handle_navigation)
        self.sidebar.grid(row=0, column=0, sticky="nsw", rowspan=2)

        # Modern main container frame with stroke and rounded corners
        self.main_container = ctk.CTkFrame(
            self,
            corner_radius=10,  # more pronounced rounding
            border_width=2,
            border_color="#E0ECE9",  # subtle light border for modern look
            fg_color="#FFFFFF"
        )
        self.main_container.grid(row=1, column=1, sticky="nsew", padx=(12, 12), pady=(10, 10))

        # Boards
        self.dashboard_board = None
        self.timeseries_board = None

        # Show dashboard by default
        self._show_dashboard_board()

        # Configure grid columns: column 1 (main container) gets all available space
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

    def _clear_main_container(self):
        try:
            for child in self.main_container.winfo_children():
                child.destroy()
        except Exception:
            pass

    def _show_dashboard_board(self):
        self._clear_main_container()
        self.dashboard_board = Dashboard(self.main_container, project_path=self.current_project_path)
        self.dashboard_board.pack(fill="both", expand=True)

    def _show_timeseries_board(self):
        self._clear_main_container()
        self.timeseries_board = TimeSeriesBoard(self.main_container)
        self.timeseries_board.pack(fill="both", expand=True)

    def _handle_navigation(self, destination):
        if destination == "dashboard":
            self._show_dashboard_board()
        elif destination == "ts_analysis":
            self._show_timeseries_board()
        elif destination == "map_viewer":
            # Placeholder: keep current until implemented
            pass
    
    def set_project_path(self):
        """Open folder dialog to select project path and update sidebar"""
        # Ensure window is focused and updated before showing dialog
        self.update_idletasks()
        self.focus_force()
        
        # Center dialog relative to main window
        folder = filedialog.askdirectory(
            title="Select Project Folder",
            parent=self
        )
        if folder:
            self.current_project_path = folder
            
            # Check if config.json exists in the selected folder
            config_json_path = os.path.join(folder, 'config', 'config.json')
            if not os.path.exists(config_json_path):
                config_json_path = os.path.join(folder, 'config.json')
            
            if os.path.exists(config_json_path):
                # Update sidebar with new config path
                self.sidebar.update_config_path(config_json_path)
                # Update dashboard with new project path
                if hasattr(self, 'dashboard'):
                    self.dashboard.update_control_path(folder)
                    self.dashboard.update_model_path(folder)
                    self.dashboard._load_in_json()


if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    app = InterferoApp()
    app.mainloop()
