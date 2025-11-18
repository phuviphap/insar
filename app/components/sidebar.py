import customtkinter as ctk
import tkinter as tk
from PIL import Image
import os
import ast
import json
import pywinstyles
import sys
import psutil

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(project_path)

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

from config.parser import Initialize, ConfigParser

ASSETS_PATH = os.path.join(project_path, 'app', 'assets')
ICONS_PATH = os.path.join(ASSETS_PATH, 'icon')
DEFAULT_CONFIG_PATH = os.path.join(project_path, 'config', 'config.json')
DEFAULT_INJSON_PATH = os.path.join(project_path, 'in.json')

def safe_tooltip(widget, message):
    """Safely create a CTkToolTip, catching AttributeError from DPI scaling tracker"""
    if CTkToolTip is None:
        return
    try:
        CTkToolTip(widget, message=message)
    except AttributeError:
        # CTkToolTip may not be compatible with CustomTkinter's scaling tracker
        # Silently ignore the error - tooltips are a nice-to-have feature
        pass

def make_window_draggable(window, drag_widget=None):
    """
    Make a window draggable by clicking and dragging on it.
    Works across multiple monitors.
    
    Args:
        window: The window to make draggable (CTkToplevel or CTk)
        drag_widget: Optional widget to bind drag events to (if None, uses window)
    """
    if drag_widget is None:
        drag_widget = window
    
    # Store initial click position
    start_x = 0
    start_y = 0
    
    def start_drag(event):
        nonlocal start_x, start_y
        # Get current window position
        start_x = event.x_root - window.winfo_x()
        start_y = event.y_root - window.winfo_y()
    
    def on_drag(event):
        # Calculate new position relative to screen
        new_x = event.x_root - start_x
        new_y = event.y_root - start_y
        # Update window position (works across screens)
        window.geometry(f"+{new_x}+{new_y}")
    
    # Bind mouse events to the drag widget (usually the window or header)
    drag_widget.bind("<Button-1>", start_drag)
    drag_widget.bind("<B1-Motion>", on_drag)

class SideBar(ctk.CTkFrame):
    def __init__(self, parent, on_navigate=None, *args, **kwargs):
        super().__init__(parent, width=320, fg_color="transparent", bg_color="transparent", *args, **kwargs)
        self._on_navigate = on_navigate
        self.grid_propagate(False)
        self.pack_propagate(False)
        
        # Store config paths (can be updated dynamically)
        self.CONFIG_PATH = DEFAULT_CONFIG_PATH
        self.INJSON_PATH = DEFAULT_INJSON_PATH

        # --- Header: Logo + Title ---
        header = ctk.CTkFrame(self, fg_color="transparent", bg_color="transparent")
        header.pack(padx=30, pady=(30, 0), anchor="nw")
        logo_path = os.path.join(ASSETS_PATH, 'logo64.png')
        if os.path.exists(logo_path):
            pil_logo = Image.open(logo_path)
            logo = ctk.CTkImage(light_image=pil_logo, size=(64, 64))
            logo_label = ctk.CTkLabel(header, image=logo, text=None, bg_color="transparent")
            logo_label.pack(side="left", anchor="center")
        title = ctk.CTkLabel(header, text="interfero", font=("Segoe UI", 20, "bold"), text_color="#5BD7AA", bg_color="transparent")
        title.pack(side="left", padx=(10,0), anchor="center")

        # --- Project row (text + add/modify icons) ---
        add_icon_path = os.path.join(ICONS_PATH, 'add50.png')
        add_icon = ctk.CTkImage(light_image=Image.open(add_icon_path), size=(22, 22)) if os.path.exists(add_icon_path) else None
        modify_icon_path = os.path.join(ICONS_PATH, 'modify64.png')
        modify_icon = ctk.CTkImage(light_image=Image.open(modify_icon_path), size=(22, 22)) if os.path.exists(modify_icon_path) else None
        project_header_frame = ctk.CTkFrame(self, fg_color="transparent", bg_color="transparent")
        project_header_frame.pack(padx=(37,0), pady=(10, 0), anchor="nw")
        ctk.CTkLabel(project_header_frame, text="Project", font=("Inter Black", 14), text_color="#000000", bg_color="transparent").pack(side="left")
        # Add button logic & ui
        if add_icon:
            add_icon_btn = ctk.CTkLabel(project_header_frame, image=add_icon, text=None, cursor="hand2", bg_color="transparent")
            add_icon_btn.pack(side="left", padx=(6, 0))
            add_icon_btn.bind("<Button-1>", lambda event:self.open_add_project_window(project_header_frame))
            safe_tooltip(add_icon_btn, "Define new project")
        # Modify button logic & ui
        if modify_icon:
            modify_icon_btn = ctk.CTkLabel(project_header_frame, image=modify_icon, text=None, cursor="hand2", bg_color="transparent")
            modify_icon_btn.pack(side="left", padx=(6, 0))
            modify_icon_btn.bind("<Button-1>", lambda event:self.open_modify_injson_window(project_header_frame))
            safe_tooltip(modify_icon_btn, "Edit input parameters")

        # --- Project select dropdown ---
        config_projects = self._load_projects()
        project_select_row = ctk.CTkFrame(self, fg_color="transparent", bg_color="transparent")
        project_select_row.pack(padx=(37,0), pady=(5,0), anchor="nw", fill="x")
        self.project_select = ctk.CTkComboBox(project_select_row, values=config_projects, width=200,
                                              border_width=0,
                                              button_hover_color="#FFFFFF",
                                              text_color="#000000", button_color="#FFFFFF",
                                              dropdown_fg_color="#FFFFFF", dropdown_text_color="#000000", dropdown_hover_color="#F2F0EF",
                                              font=("Inter", 14),
                                              dropdown_font=("Inter", 14))
        self.project_select.pack(side="left")
        # View and Edit icons next to combobox
        view_icon_path = os.path.join(ICONS_PATH, 'view50.png')
        edit_icon2_path = os.path.join(ICONS_PATH, 'edit64.png')
        view_icon = ctk.CTkImage(light_image=Image.open(view_icon_path), size=(22, 22)) if os.path.exists(view_icon_path) else None
        edit2_icon = ctk.CTkImage(light_image=Image.open(edit_icon2_path), size=(22, 22)) if os.path.exists(edit_icon2_path) else None
        if view_icon:
            view_icon_btn = ctk.CTkLabel(project_select_row, image=view_icon, text=None, cursor="hand2", bg_color="transparent")
            view_icon_btn.pack(side="left", padx=(8, 0))
            view_icon_btn.bind("<Button-1>", lambda e: self.open_view_project_window(project_select_row))
            safe_tooltip(view_icon_btn, "View selected project parameters")
        if edit2_icon:
            edit_icon_btn2 = ctk.CTkLabel(project_select_row, image=edit2_icon, text=None, cursor="hand2", bg_color="transparent")
            edit_icon_btn2.pack(side="left", padx=(6, 0))
            edit_icon_btn2.bind("<Button-1>", lambda e: self.open_edit_project_window(project_select_row))
            safe_tooltip(edit_icon_btn2, "Edit selected project parameters")

        # --- Apps section ---
        apps_header_frame = ctk.CTkFrame(self, fg_color="transparent", bg_color="transparent")
        apps_header_frame.pack(padx=(37,0), pady=(30, 0), anchor="nw")
        ctk.CTkLabel(apps_header_frame, text="Apps", font=("Inter Black", 14), text_color="#000000", bg_color="transparent").pack(side="left")
        control_panel_icon_path = os.path.join(ICONS_PATH, 'control30.png')
        panel_icon = ctk.CTkImage(light_image=Image.open(control_panel_icon_path), size=(25, 25)) if os.path.exists(control_panel_icon_path) else None

        apps_texts_frame = ctk.CTkFrame(self, fg_color="transparent", bg_color="transparent")
        apps_texts_frame.pack(padx=(37,0), pady=(10,0), anchor="nw", fill="x")
        
        # Track current active nav button (default to Dashboard)
        self.current_nav_button = "dashboard"
        
        # Button styling - same as top nav buttons
        selected_color = "#5BD7AA"
        selected_text = "#FFFFFF"
        unselected_color = "#E8F5F1"
        unselected_text = "#333333"
        
        # Dashboard button (default selected)
        self.dashboard_btn = ctk.CTkButton(
            apps_texts_frame,
            text="Dashboard",
            image=panel_icon,
            compound="left",
            font=("Inter Bold", 14),
            fg_color=selected_color,  # Highlighted (default view)
            text_color=selected_text,
            hover_color="#4AC39A",
            height=36,
            anchor="w",
            command=lambda: self._switch_nav_button("dashboard")
        )
        self.dashboard_btn.pack(fill="x", pady=(0, 3))
        
        # Time-series Analysis button
        self.ts_analysis_btn = ctk.CTkButton(
            apps_texts_frame,
            text="Time-series Analysis",
            image=panel_icon,
            compound="left",
            font=("Inter Bold", 14),
            fg_color=unselected_color,  # Light color when not selected
            text_color=unselected_text,
            hover_color="#5BD7AA",
            height=36,
            anchor="w",
            command=lambda: self._switch_nav_button("ts_analysis")
        )
        self.ts_analysis_btn.pack(fill="x", pady=(0, 3))
        
        # Map Viewer button
        self.map_viewer_btn = ctk.CTkButton(
            apps_texts_frame,
            text="Map Viewer",
            image=panel_icon,
            compound="left",
            font=("Inter Bold", 14),
            fg_color=unselected_color,  # Light color when not selected
            text_color=unselected_text,
            hover_color="#5BD7AA",
            height=36,
            anchor="w",
            command=lambda: self._switch_nav_button("map_viewer")
        )
        self.map_viewer_btn.pack(fill="x")
        
        # --- Footer: System resources (RAM and Disk) ---
        footer_frame = ctk.CTkFrame(self, fg_color="transparent", bg_color="transparent")
        footer_frame.pack(side="bottom", fill="x", padx=(37, 0), pady=(0, 20), anchor="sw")
        
        # RAM icon and label
        ram_icon_path = os.path.join(ICONS_PATH, 'ram64.png')
        ram_icon = ctk.CTkImage(light_image=Image.open(ram_icon_path), size=(20, 20)) if os.path.exists(ram_icon_path) else None
        
        ram_row = ctk.CTkFrame(footer_frame, fg_color="transparent", bg_color="transparent")
        ram_row.pack(fill="x", pady=(0, 5))
        
        if ram_icon:
            ram_icon_label = ctk.CTkLabel(ram_row, image=ram_icon, text="", bg_color="transparent")
            ram_icon_label.pack(side="left", padx=(0, 8))
        
        self.ram_label = ctk.CTkLabel(
            ram_row,
            text="RAM: Loading...",
            font=("Inter", 11),
            text_color="#666666",
            bg_color="transparent",
            anchor="w"
        )
        self.ram_label.pack(side="left", fill="x", expand=True)
        
        # Disk icon and label
        disk_icon_path = os.path.join(ICONS_PATH, 'disk50.png')
        disk_icon = ctk.CTkImage(light_image=Image.open(disk_icon_path), size=(20, 20)) if os.path.exists(disk_icon_path) else None
        
        disk_row = ctk.CTkFrame(footer_frame, fg_color="transparent", bg_color="transparent")
        disk_row.pack(fill="x")
        
        if disk_icon:
            disk_icon_label = ctk.CTkLabel(disk_row, image=disk_icon, text="", bg_color="transparent")
            disk_icon_label.pack(side="left", padx=(0, 8))
        
        self.disk_label = ctk.CTkLabel(
            disk_row,
            text="Disk: Loading...",
            font=("Inter", 11),
            text_color="#666666",
            bg_color="transparent",
            anchor="w"
        )
        self.disk_label.pack(side="left", fill="x", expand=True)
        
        # Start updating system info every 5 seconds
        self.update_system_info()
    
    def _format_bytes(self, bytes_value):
        """Format bytes to human readable format"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if bytes_value < 1024.0:
                return f"{bytes_value:.1f} {unit}"
            bytes_value /= 1024.0
        return f"{bytes_value:.1f} PB"
    
    def update_system_info(self):
        """Update RAM and disk information"""
        try:
            # Get RAM usage
            ram = psutil.virtual_memory()
            ram_used_gb = ram.used / (1024 ** 3)
            ram_total_gb = ram.total / (1024 ** 3)
            ram_percent = ram.percent
            self.ram_label.configure(text=f"RAM: {ram_used_gb:.1f} / {ram_total_gb:.1f} GB ({ram_percent:.0f}%)")
            
            # Get disk usage (for the drive containing the project)
            project_path_to_check = None
            try:
                # Try to get project folder from selected project
                selected_proj = self.project_select.get() if hasattr(self, 'project_select') else None
                if selected_proj:
                    with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
                        config_data = json.load(f)
                        if "projects" in config_data and selected_proj in config_data["projects"]:
                            proj_config = config_data["projects"][selected_proj]
                            if "project_definition" in proj_config and "project_folder" in proj_config["project_definition"]:
                                project_path_to_check = proj_config["project_definition"]["project_folder"]
            except:
                pass
            
            # Use project path or default to current directory
            if project_path_to_check and os.path.exists(project_path_to_check):
                disk_path = project_path_to_check
            else:
                disk_path = os.path.abspath('.')
            
            # Get drive letter from path
            try:
                drive = os.path.splitdrive(disk_path)[0]
                if not drive:
                    drive = 'C:'
                disk = psutil.disk_usage(drive + '\\' if drive else 'C:\\')
            except:
                disk = psutil.disk_usage('C:\\')
            
            disk_free_gb = disk.free / (1024 ** 3)
            disk_total_gb = disk.total / (1024 ** 3)
            disk_percent_free = (disk.free / disk.total) * 100
            
            # Show available disk space
            self.disk_label.configure(text=f"Disk: {disk_free_gb:.1f} GB available ({disk_percent_free:.0f}%)")
        except Exception as e:
            self.ram_label.configure(text="RAM: Error")
            self.disk_label.configure(text="Disk: Error")
        
        # Schedule next update in 5 seconds
        self.after(5000, self.update_system_info)
    
    def _load_projects(self):
        """Load project list from config file"""
        config_projects = ["Project A", "Project B", "Project C"]
        try:
            with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
                if "projects" in config_data:
                    config_projects = list(config_data["projects"].keys())
        except Exception:
            pass
        return config_projects
    
    def update_config_path(self, new_config_path):
        """Update the config path and reload projects"""
        # Update the config path
        self.CONFIG_PATH = new_config_path
        
        # Try to find in.json in the same directory
        config_dir = os.path.dirname(new_config_path)
        injson_candidate = os.path.join(config_dir, 'in.json')
        if os.path.exists(injson_candidate):
            self.INJSON_PATH = injson_candidate
        else:
            # Try parent directory
            parent_injson = os.path.join(os.path.dirname(config_dir), 'in.json')
            if os.path.exists(parent_injson):
                self.INJSON_PATH = parent_injson
        
        # Reload projects
        config_projects = self._load_projects()
        
        # Update combobox values
        if hasattr(self, 'project_select'):
            self.project_select.configure(values=config_projects)
            if config_projects:
                self.project_select.set(config_projects[0])

    def open_add_project_window(self, context):
        win = ctk.CTkToplevel(context)
        # Borderless dialog (no OS title bar)
        win.overrideredirect(True)
        win.title("Add Project")
        win.geometry("430x600")
        win.lift()
        win.update_idletasks()
        x = (win.winfo_screenwidth() // 2) - (430 // 2)
        y = (win.winfo_screenheight() // 2) - (600 // 2)
        win.geometry(f"430x600+{x}+{y}")
        win.focus()
        win.attributes('-topmost', 1)
        win.focus_force()
        win.after(10, lambda: win.attributes('-topmost', 0))
        container = ctk.CTkFrame(win, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        container.pack(fill="both", expand=True, padx=8, pady=8)
        
        # Create header frame for dragging (contains title)
        header_frame = ctk.CTkFrame(container, fg_color="transparent")
        header_frame.pack(fill="x", pady=(8, 0))
        title_label = ctk.CTkLabel(header_frame, text="Create New Project", font=("Inter Bold", 18))
        title_label.pack(pady=(18, 8))
        # Make window draggable via header area (title area)
        make_window_draggable(win, header_frame)
        proj_name_var = tk.StringVar()
        proj_name_entry = ctk.CTkEntry(container, textvariable=proj_name_var, placeholder_text="Enter project name, e.g. hnmetro")
        proj_name_entry.pack(pady=(8, 18), padx=24, fill="x")
        safe_tooltip(proj_name_entry, "Use letters, numbers, and underscores only (no spaces). Example: hnmetro")

        injson_keys = set()
        try:
            with open(self.INJSON_PATH, 'r', encoding='utf-8') as f:
                injson_data = json.load(f)
            injson_keys.update(k.lower() for k in injson_data.keys())
            injson_keys.update(k.upper() for k in injson_data.keys())
        except Exception:
            pass

        selected_proj_key = self.project_select.get()
        editable_dict = {}
        try:
            with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
                full_conf_data = json.load(f)
                projects = full_conf_data.get('projects', {})
                if selected_proj_key and selected_proj_key in projects:
                    import copy
                    editable_dict = copy.deepcopy(projects[selected_proj_key])
        except Exception as e:
            editable_dict = {}
        def flatten_config_by_order(conf_dict):
            flat = []
            def rec(prefix, val, level):
                if isinstance(val, dict):
                    if level == 0:
                        flat.append((prefix, None, True))
                        for sk, sv in val.items():
                            rec(f"{prefix}.{sk}", sv, level + 1)
                    else:
                        for sk, sv in val.items():
                            rec(f"{prefix}.{sk}", sv, level + 1)
                else:
                    flat.append((prefix, val, False))
            for k, v in conf_dict.items():
                rec(k, v, 0)
            return flat
        def inflate_config(flat):
            inflated = {}
            for k, v in flat.items():
                if '.' in k:
                    maink, subk = k.split('.', 1)
                    inflated.setdefault(maink, {})[subk] = v
                else:
                    inflated[k] = v
            return inflated
        param_vars = {}
        input_frame = ctk.CTkScrollableFrame(container, fg_color="#F8FAF9", width=380, height=370)
        input_frame.pack(padx=20, pady=(0,14), fill="both")
        raw_edit_dict = editable_dict if editable_dict else {}
        flat_ordered = flatten_config_by_order(raw_edit_dict)
        last_section = None
        parent_map = {
            'project_definition.project_folder': [
                'project_definition.log_folder',
                'project_definition.data_folder',
                'project_definition.master_folder',
                'project_definition.slaves_folder',
                'project_definition.raw_data_folder',
                'project_definition.coreg_folder',
                'project_definition.ifg_folder',
                'project_definition.stamp_folder',
                'project_definition.graphs_folder',
                'project_definition.config_path',
            ],
        }
        folder_suffix_map = {
            'log_folder': '/logs/',
            'data_folder': '/data/',
            'master_folder': '/data/master/',
            'slaves_folder': '/data/slaves/',
            'raw_data_folder': '/data/raw/',
            'coreg_folder': '/process/coreg/',
            'ifg_folder': '/process/ifg/',
            'stamp_folder': '/results/',
            'graphs_folder': '/modules/snap2stamps/graphs/',
            'config_path': '/modules/snap2stamps/bin/project.conf',
        }
        overridden_vars = set()
        def split_sect_key(k):
            if '.' in k:
                a, b = k.split('.', 1)
                return a, b
            return k, ''
        def auto_update_folder_fields(*args):
            pf_var = param_vars.get('project_definition.project_folder')
            if not pf_var:
                return
            pf_val = pf_var.get()
            for k in parent_map['project_definition.project_folder']:
                _, subkey = split_sect_key(k)
                suffix = folder_suffix_map.get(subkey, '')
                target_var = param_vars.get(k)
                if target_var and k not in overridden_vars:
                    target_var.set(f'{pf_val}{suffix}')
        for key, value, is_section in flat_ordered:
            if is_section:
                ctk.CTkLabel(input_frame, text=key, font=("Inter SemiBold", 13), text_color="#5BD7AA").pack(pady=(12,0), anchor="w")
                last_section = key
                continue
            labeldisp = key.split(".",1)[-1] if "." in key else key
            ctk.CTkLabel(input_frame, text=labeldisp, font=("Segoe UI", 12,"normal"), text_color="#7A7A7A").pack(anchor="w", pady=(6,0))
            show_val = value
            if key.startswith("processing_parameters.psds_optimization") or key.startswith("processing_parameters.coherence_optimization"):
                show_val = ""
            json_base = labeldisp.lower()
            if json_base in injson_keys:
                show_val = ""
            var = tk.StringVar()
            var.set(str(show_val) if show_val is not None else "")
            ent = ctk.CTkEntry(input_frame, textvariable=var)
            ent.pack(fill="x", pady=(1,5))
            bool_text = str(value).strip().lower()
            if bool_text in ("true", "false"):
                safe_tooltip(ent, "This parameter is boolean (True/False)")
            param_vars[key] = var
        pf_var = param_vars.get('project_definition.project_folder')
        def update_overridden(depkey):
            def _cb(*a):
                var = param_vars.get(depkey)
                pf_val = param_vars['project_definition.project_folder'].get() if 'project_definition.project_folder' in param_vars else None
                suffix = folder_suffix_map.get(depkey.split('.')[-1], '')
                autoval = f'{pf_val}{suffix}' if pf_val is not None else ''
                if var and var.get() != autoval:
                    overridden_vars.add(depkey)
                if var and var.get() == '':
                    overridden_vars.discard(depkey)
                    auto_update_folder_fields()
            return _cb
        if pf_var:
            pf_var.trace_add('write', lambda *a: auto_update_folder_fields())
        for depk in parent_map['project_definition.project_folder']:
            depvar = param_vars.get(depk)
            if depvar:
                depvar.trace_add('write', update_overridden(depk))
        auto_update_folder_fields()
        feedback_label = [None]
        def save_project():
            if feedback_label[0] is not None:
                feedback_label[0].destroy()
                feedback_label[0] = None
            new_name = proj_name_var.get().strip()
            if not new_name:
                feedback_label[0] = ctk.CTkLabel(container, text="Project name is required.", text_color="red")
                feedback_label[0].pack()
                return
            newflat = {k:v.get() for k,v in param_vars.items()}
            newconf = inflate_config(newflat)
            try:
                with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
                    conf_data = json.load(f)
                conf_data.setdefault("projects", {})[new_name] = newconf
                with open(self.CONFIG_PATH, 'w', encoding='utf-8') as f:
                    json.dump(conf_data, f, indent=2, ensure_ascii=False)
                # Reload projects in combobox
                config_projects = self._load_projects()
                self.project_select.configure(values=config_projects)
                win.destroy()
            except Exception as e:
                feedback_label[0] = ctk.CTkLabel(container, text=f"Failed: {e}", text_color="red")
                feedback_label[0].pack()
        btn_row = ctk.CTkFrame(container, fg_color="transparent")
        btn_row.pack(pady=(10,12))
        ctk.CTkButton(btn_row, text="Create", command=save_project, fg_color="#16C49A", font=("Inter Bold",14)).pack(side="left", padx=(0,8))
        ctk.CTkButton(btn_row, text="Cancel", command=win.destroy, fg_color="#DD5353", font=("Inter Bold",14)).pack(side="left")
        win.bind("<Escape>", lambda e: win.destroy())

    def open_modify_injson_window(self, context):
        win = ctk.CTkToplevel(context)
        # Borderless dialog (no OS title bar)
        win.overrideredirect(True)
        win.title("Edit Input Parameters")
        win.geometry("430x600")
        win.lift()
        win.update_idletasks()
        x = (win.winfo_screenwidth() // 2) - (430 // 2)
        y = (win.winfo_screenheight() // 2) - (600 // 2)
        win.geometry(f"430x600+{x}+{y}")
        win.focus()
        win.attributes('-topmost', 1)
        win.focus_force()
        win.after(10, lambda: win.attributes('-topmost', 0))
        container2 = ctk.CTkFrame(win, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        container2.pack(fill="both", expand=True, padx=8, pady=8)
        
        # Create header frame for dragging (contains title)
        header_frame2 = ctk.CTkFrame(container2, fg_color="transparent")
        header_frame2.pack(fill="x", pady=(8, 0))
        title_label2 = ctk.CTkLabel(header_frame2, text="Input Parameters", font=("Inter Bold", 18))
        title_label2.pack(pady=(18, 8))
        # Make window draggable via header area
        make_window_draggable(win, header_frame2)
        injson_data = {}
        try:
            with open(self.INJSON_PATH, 'r', encoding='utf-8') as f:
                injson_data = json.load(f)
        except Exception:
            injson_data = {}
        try:
            from collections import OrderedDict
            if not isinstance(injson_data, OrderedDict):
                injson_data = OrderedDict(injson_data)
        except ImportError:
            pass
        param_vars = {}
        dict_vars = {}
        input_frame = ctk.CTkScrollableFrame(container2, fg_color="#F8FAF9", width=380, height=370)
        input_frame.pack(padx=20, pady=(0,14), fill="both")
        def _try_parse_container(val):
            if isinstance(val, str):
                text = val.strip()
                if (text.startswith('{') and text.endswith('}')) or (text.startswith('[') and text.endswith(']')):
                    try:
                        return json.loads(text)
                    except Exception:
                        try:
                            return ast.literal_eval(text)
                        except Exception:
                            return None
            return None
        special_flatten = {"psds_optimization", "coherence_optimization"}
        for key, value in injson_data.items():
            parsed = _try_parse_container(value)
            # Force flatten for special keys even if value is a stringified dict
            if key in special_flatten and not isinstance(value, dict) and isinstance(value, str):
                try:
                    parsed_force = json.loads(value)
                except Exception:
                    try:
                        parsed_force = ast.literal_eval(value)
                    except Exception:
                        parsed_force = None
                if isinstance(parsed_force, dict):
                    parsed = parsed_force
            render_val = parsed if parsed is not None else value
            if isinstance(render_val, dict):
                # Section label for dict
                ctk.CTkLabel(input_frame, text=key, font=("Inter SemiBold", 13), text_color="#5BD7AA").pack(pady=(12,0), anchor="w")
                dict_vars[key] = {}
                for subk, subval in render_val.items():
                    ctk.CTkLabel(input_frame, text=subk, font=("Segoe UI", 12, "normal"), text_color="#7A7A7A").pack(anchor="w", pady=(6,0))
                    svar = tk.StringVar()
                    if isinstance(subval, list):
                        sdisp = ','.join(str(x) for x in subval)
                    else:
                        sdisp = str(subval) if subval is not None else ""
                    svar.set(sdisp)
                    sent = ctk.CTkEntry(input_frame, textvariable=svar)
                    sent.pack(fill="x", pady=(1,5))
                    dict_vars[key][subk] = (svar, subval)
            else:
                ctk.CTkLabel(input_frame, text=key, font=("Segoe UI", 12, "normal"), text_color="#7A7A7A").pack(anchor="w", pady=(6,0))
                var = tk.StringVar()
                base_val = render_val
                if isinstance(base_val, list):
                    disp_val = ','.join(str(x) for x in base_val)
                else:
                    disp_val = str(base_val) if base_val is not None else ""
                var.set(disp_val)
                ent = ctk.CTkEntry(input_frame, textvariable=var)
                ent.pack(fill="x", pady=(1,5))
                param_vars[key] = (var, base_val)
        feedback_label = [None]
        def save_json():
            if feedback_label[0] is not None:
                feedback_label[0].destroy()
                feedback_label[0] = None
            new_data = {}
            # Handle flat (non-dict) keys
            for key, (tvar, oval) in param_vars.items():
                sval = tvar.get()
                if isinstance(oval, list):
                    out_list = []
                    for i, item in enumerate(sval.split(",")):
                        item = item.strip()
                        if oval and i < len(oval):
                            if isinstance(oval[i], float):
                                try: out_list.append(float(item))
                                except: out_list.append(item)
                            elif isinstance(oval[i], int):
                                try: out_list.append(int(item))
                                except: out_list.append(item)
                            else:
                                out_list.append(item)
                        else:
                            out_list.append(item)
                    new_data[key] = out_list
                elif isinstance(oval, int):
                    try: new_data[key] = int(sval)
                    except: new_data[key] = sval
                elif isinstance(oval, float):
                    try: new_data[key] = float(sval)
                    except: new_data[key] = sval
                else:
                    new_data[key] = sval
            # Handle dict keys
            for dkey, submap in dict_vars.items():
                new_subdict = {}
                for subk, (svar, oval) in submap.items():
                    sval = svar.get()
                    if isinstance(oval, list):
                        out_list = []
                        for i, item in enumerate(sval.split(",")):
                            item = item.strip()
                            if oval and i < len(oval):
                                if isinstance(oval[i], float):
                                    try: out_list.append(float(item))
                                    except: out_list.append(item)
                                elif isinstance(oval[i], int):
                                    try: out_list.append(int(item))
                                    except: out_list.append(item)
                                else:
                                    out_list.append(item)
                            else:
                                out_list.append(item)
                        new_subdict[subk] = out_list
                    elif isinstance(oval, int):
                        try: new_subdict[subk] = int(sval)
                        except: new_subdict[subk] = sval
                    elif isinstance(oval, float):
                        try: new_subdict[subk] = float(sval)
                        except: new_subdict[subk] = sval
                    elif isinstance(oval, bool):
                        new_subdict[subk] = str(sval).strip().lower() in ("1","true","yes","on")
                    else:
                        new_subdict[subk] = sval
                new_data[dkey] = new_subdict
            try:
                with open(self.INJSON_PATH, 'w', encoding='utf-8') as f:
                    json.dump(new_data, f, indent=4, ensure_ascii=False)
                # After saving, call Initialize with parameters from the dialog
                bbox = new_data.get('BBOX')
                direction = new_data.get('DIRECTION')
                frame = new_data.get('FRAME')
                sub_swath = new_data.get('IW1')
                max_perp = new_data.get('MAX_PERP')
                ptype = new_data.get('TOMO_TYPE')
                stack_size = new_data.get('MSIZE')
                unified_flag = new_data.get('UNIFIED')
                project_name = new_data.get('PROJECT_NAME', 'default')
                try:
                    Initialize(
                        bbox=bbox,
                        direction=str(direction) if direction is not None else None,
                        frame=int(frame) if frame is not None else None,
                        sub_swath=str(sub_swath) if sub_swath is not None else None,
                        max_perp=float(max_perp) if max_perp is not None else None,
                        ptype=str(ptype) if ptype is not None else None,
                        stack_size=int(stack_size) if stack_size is not None else None,
                        unified_flag=int(unified_flag) if unified_flag is not None else None,
                        project_name=str(project_name) if project_name is not None else 'default'
                    )
                    win.destroy()
                except Exception as init_e:
                    feedback_label[0] = ctk.CTkLabel(container2, text=f"Initialize failed: {init_e}", text_color="#E67E22")
                    feedback_label[0].pack()
            except Exception as e:
                feedback_label[0] = ctk.CTkLabel(container2, text=f"Failed: {e}", text_color="red")
                feedback_label[0].pack()
        btn_row2 = ctk.CTkFrame(container2, fg_color="transparent")
        btn_row2.pack(pady=(10,12))
        ctk.CTkButton(btn_row2, text="Update", command=save_json, fg_color="#16C49A", font=("Inter Bold",14)).pack(side="left", padx=(0,8))
        ctk.CTkButton(btn_row2, text="Cancel", command=win.destroy, fg_color="#DD5353", font=("Inter Bold",14)).pack(side="left")
        win.bind("<Escape>", lambda e: win.destroy())

    def open_view_project_window(self, context):
        selected_proj_key = self.project_select.get()
        try:
            with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
                full_conf_data = json.load(f)
            projects = full_conf_data.get('projects', {})
            editable_dict = projects.get(selected_proj_key, {}) if selected_proj_key else {}
        except Exception:
            editable_dict = {}
        win = ctk.CTkToplevel(context)
        win.overrideredirect(True)
        win.title("View Project")
        win.geometry("600x600")
        win.lift(); win.update_idletasks()
        x = (win.winfo_screenwidth() // 2) - (600 // 2)
        y = (win.winfo_screenheight() // 2) - (600 // 2)
        win.geometry(f"600x600+{x}+{y}")
        win.focus(); win.attributes('-topmost', 1); win.focus_force(); win.after(10, lambda: win.attributes('-topmost', 0))
        container = ctk.CTkFrame(win, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        container.pack(fill="both", expand=True, padx=8, pady=8)
        
        # Create header frame for dragging (contains title)
        header_frame = ctk.CTkFrame(container, fg_color="transparent")
        header_frame.pack(fill="x", pady=(8, 0))
        title_label = ctk.CTkLabel(header_frame, text=f"Project: {selected_proj_key or '-'}", font=("Inter Bold", 18))
        title_label.pack(pady=(18, 8))
        # Make window draggable via header area
        make_window_draggable(win, header_frame)
        input_frame = ctk.CTkScrollableFrame(container, fg_color="#F8FAF9", width=520, height=440)
        input_frame.pack(padx=20, pady=(0,14), fill="both", expand=True)
        def flatten_config_by_order(conf_dict):
            flat = []
            def rec(prefix, val, level):
                if isinstance(val, dict):
                    if level == 0:
                        flat.append((prefix, None, True))
                        for sk, sv in val.items():
                            rec(f"{prefix}.{sk}", sv, level + 1)
                    else:
                        for sk, sv in val.items():
                            rec(f"{prefix}.{sk}", sv, level + 1)
                else:
                    flat.append((prefix, val, False))
            for k, v in conf_dict.items():
                rec(k, v, 0)
            return flat
        flat_ordered = flatten_config_by_order(editable_dict)
        for key, value, is_section in flat_ordered:
            if is_section:
                ctk.CTkLabel(input_frame, text=key, font=("Inter SemiBold", 13), text_color="#5BD7AA").pack(pady=(12,0), anchor="w")
                continue
            labeldisp = key.split(".",1)[-1] if "." in key else key
            ctk.CTkLabel(input_frame, text=labeldisp, font=("Segoe UI", 12,"normal"), text_color="#7A7A7A").pack(anchor="w", pady=(6,0))
            ent = ctk.CTkEntry(input_frame)
            ent.insert(0, str(value) if value is not None else "")
            ent.configure(state="disabled")
            ent.pack(fill="x", pady=(1,5))
        btn_row = ctk.CTkFrame(container, fg_color="transparent")
        btn_row.pack(pady=(10,12))
        ctk.CTkButton(btn_row, text="OK", command=win.destroy, fg_color="#16C49A", font=("Inter Bold",14)).pack(side="left", padx=(0,8))
        ctk.CTkButton(btn_row, text="Cancel", command=win.destroy, fg_color="#DD5353", font=("Inter Bold",14)).pack(side="left")
        win.bind("<Escape>", lambda e: win.destroy())

    def open_edit_project_window(self, context):
        selected_proj_key = self.project_select.get()
        try:
            with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
                full_conf_data = json.load(f)
            projects = full_conf_data.get('projects', {})
            editable_dict = projects.get(selected_proj_key, {}) if selected_proj_key else {}
        except Exception:
            editable_dict = {}
        win = ctk.CTkToplevel(context)
        win.overrideredirect(True)
        win.title("Edit Project")
        win.geometry("600x600")
        win.lift(); win.update_idletasks()
        x = (win.winfo_screenwidth() // 2) - (600 // 2)
        y = (win.winfo_screenheight() // 2) - (600 // 2)
        win.geometry(f"600x600+{x}+{y}")
        win.focus(); win.attributes('-topmost', 1); win.focus_force(); win.after(10, lambda: win.attributes('-topmost', 0))
        container = ctk.CTkFrame(win, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        container.pack(fill="both", expand=True, padx=8, pady=8)
        
        # Create header frame for dragging (contains title)
        header_frame = ctk.CTkFrame(container, fg_color="transparent")
        header_frame.pack(fill="x", pady=(8, 0))
        title_label = ctk.CTkLabel(header_frame, text=f"Project: {selected_proj_key or '-'}", font=("Inter Bold", 18))
        title_label.pack(pady=(18, 8))
        # Make window draggable via header area
        make_window_draggable(win, header_frame)
        input_frame = ctk.CTkScrollableFrame(container, fg_color="#F8FAF9", width=520, height=440)
        input_frame.pack(padx=20, pady=(0,14), fill="both", expand=True)
        def flatten_config_by_order(conf_dict):
            flat = []
            def rec(prefix, val, level):
                if isinstance(val, dict):
                    if level == 0:
                        flat.append((prefix, None, True))
                        for sk, sv in val.items():
                            rec(f"{prefix}.{sk}", sv, level + 1)
                    else:
                        for sk, sv in val.items():
                            rec(f"{prefix}.{sk}", sv, level + 1)
                else:
                    flat.append((prefix, val, False))
            for k, v in conf_dict.items():
                rec(k, v, 0)
            return flat
        def inflate_config(flat):
            inflated = {}
            for dotted_key, v in flat.items():
                parts = dotted_key.split('.')
                cur = inflated
                for p in parts[:-1]:
                    cur = cur.setdefault(p, {})
                cur[parts[-1]] = v
            return inflated
        flat_ordered = flatten_config_by_order(editable_dict)
        param_vars = {}
        for key, value, is_section in flat_ordered:
            if is_section:
                ctk.CTkLabel(input_frame, text=key, font=("Inter SemiBold", 13), text_color="#5BD7AA").pack(pady=(12,0), anchor="w")
                continue
            labeldisp = key.split(".",1)[-1] if "." in key else key
            ctk.CTkLabel(input_frame, text=labeldisp, font=("Segoe UI", 12,"normal"), text_color="#7A7A7A").pack(anchor="w", pady=(6,0))
            var = tk.StringVar(value=str(value) if value is not None else "")
            ent = ctk.CTkEntry(input_frame, textvariable=var)
            ent.pack(fill="x", pady=(1,5))
            param_vars[key] = var
        feedback_label = [None]
        def do_update():
            if feedback_label[0] is not None:
                feedback_label[0].destroy(); feedback_label[0] = None
            newflat = {k:v.get() for k,v in param_vars.items()}
            # attempt type conversion where possible based on original values
            def convert_like(orig, sval):
                # Preserve types based on original value shape; parse dict/list text
                try:
                    if isinstance(orig, bool):
                        return str(sval).strip().lower() in ("1","true","yes","on")
                    if isinstance(orig, int) and str(orig) == str(int(orig)):
                        return int(sval)
                    if isinstance(orig, float):
                        return float(sval)
                    if isinstance(orig, dict):
                        if isinstance(sval, (dict, list)):
                            return sval if isinstance(sval, dict) else orig
                        if isinstance(sval, str) and sval.strip() != "":
                            text = sval.strip()
                            try:
                                parsed = json.loads(text)
                            except Exception:
                                try:
                                    parsed = ast.literal_eval(text)
                                except Exception:
                                    parsed = None
                            return parsed if isinstance(parsed, dict) else orig
                        return orig
                    if isinstance(orig, list):
                        if isinstance(sval, (dict, list)):
                            return sval if isinstance(sval, list) else list(sval)
                        if isinstance(sval, str):
                            text = sval.strip()
                            if text == "":
                                return []
                            try:
                                parsed = json.loads(text)
                                if isinstance(parsed, list):
                                    return parsed
                            except Exception:
                                try:
                                    parsed2 = ast.literal_eval(text)
                                    if isinstance(parsed2, list):
                                        return parsed2
                                except Exception:
                                    pass
                            return [s.strip() for s in sval.split(',')]
                        try:
                            return list(sval)
                        except Exception:
                            return []
                except Exception:
                    return sval
                return sval
            typed_flat = {}
            for key, value, is_section in flat_ordered:
                if is_section: continue
                orig = value
                sval = newflat.get(key, "")
                typed_flat[key] = convert_like(orig, sval)
            newconf = inflate_config(typed_flat)
            try:
                cfg = ConfigParser(self.CONFIG_PATH)
                cfg.update_project_config(selected_proj_key, newconf)
                # Reload projects in combobox
                config_projects = self._load_projects()
                self.project_select.configure(values=config_projects)
                win.destroy()
            except Exception as e:
                feedback_label[0] = ctk.CTkLabel(container, text=f"Failed: {e}", text_color="red")
                feedback_label[0].pack()
        btn_row = ctk.CTkFrame(container, fg_color="transparent")
        btn_row.pack(pady=(10,12))
        ctk.CTkButton(btn_row, text="Update", command=do_update, fg_color="#16C49A", font=("Inter Bold",14)).pack(side="left", padx=(0,8))
        ctk.CTkButton(btn_row, text="Cancel", command=win.destroy, fg_color="#DD5353", font=("Inter Bold",14)).pack(side="left")
        win.bind("<Escape>", lambda e: win.destroy())
    
    def _switch_nav_button(self, button_name):
        """Switch navigation button and update button states"""
        # Update current nav button
        self.current_nav_button = button_name
        
        # Button styling - same as top nav buttons
        selected_color = "#5BD7AA"
        selected_text = "#FFFFFF"
        unselected_color = "#E8F5F1"
        unselected_text = "#333333"
        
        # Reset all buttons to unselected state
        if hasattr(self, 'dashboard_btn'):
            self.dashboard_btn.configure(fg_color=unselected_color, text_color=unselected_text)
        if hasattr(self, 'ts_analysis_btn'):
            self.ts_analysis_btn.configure(fg_color=unselected_color, text_color=unselected_text)
        if hasattr(self, 'map_viewer_btn'):
            self.map_viewer_btn.configure(fg_color=unselected_color, text_color=unselected_text)
        
        # Highlight the selected button
        if button_name == "dashboard" and hasattr(self, 'dashboard_btn'):
            self.dashboard_btn.configure(fg_color=selected_color, text_color=selected_text)
        elif button_name == "ts_analysis" and hasattr(self, 'ts_analysis_btn'):
            self.ts_analysis_btn.configure(fg_color=selected_color, text_color=selected_text)
        elif button_name == "map_viewer" and hasattr(self, 'map_viewer_btn'):
            self.map_viewer_btn.configure(fg_color=selected_color, text_color=selected_text)
        # Notify app about navigation change
        try:
            if callable(self._on_navigate):
                self._on_navigate(button_name)
        except Exception:
            pass
