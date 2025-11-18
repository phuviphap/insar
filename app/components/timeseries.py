import os
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, ttk

import customtkinter as ctk
import numpy as np
from PIL import Image

try:
    from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                   NavigationToolbar2Tk)
    from matplotlib.figure import Figure
except Exception:
    Figure = None
    FigureCanvasTkAgg = None

# Prefer CTkListbox for modern look; fall back to tkinter.Listbox if unavailable
try:
    from app.components.addons.CTkListBox import CTkListbox  # type: ignore
except Exception:  # pragma: no cover - fallback for environments without CTkListbox
    from tkinter import Listbox as CTkListbox  # type: ignore

# Ensure project root is in sys.path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from app.components.addons.AttributeFilterDialog import \
        AttributeFilterDialog
except Exception:
    from components.addons.AttributeFilterDialog import AttributeFilterDialog

try:
    from app.tools.data_handler import DataHandler
    from app.tools.statistics_handler import StatisticsHandler
    from app.tools.table_plot_handler import TablePlotHandler
    from app.tools.database_handler import DatabaseHandler
except Exception:
    from tools.data_handler import DataHandler
    from tools.statistics_handler import StatisticsHandler
    from tools.table_plot_handler import TablePlotHandler
    from tools.database_handler import DatabaseHandler


class TimeSeriesBoard(ctk.CTkFrame):
    def __init__(self, parent, *args, **kwargs):
        super().__init__(parent, fg_color="transparent", *args, **kwargs)
        self._content_root = None
        self.ICONS_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'icon')
        # Initialize handlers
        self.data_handler = DataHandler(self)
        self.database_handler = DatabaseHandler(self)
        self.table_plot_handler = TablePlotHandler(self)
        self.stats_handler = StatisticsHandler(self)
        self._build_ui()

    def _build_ui(self):
        container = ctk.CTkFrame(self, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=20, pady=10)

        card = ctk.CTkFrame(
            container,
            corner_radius=10,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF"
        )
        card.pack(fill="both", expand=True)

        # Header
        header = ctk.CTkFrame(card, fg_color="#F8FAF9", corner_radius=9)
        header.pack(fill="x", padx=1, pady=(1, 0))

        header_row = ctk.CTkFrame(header, fg_color="transparent")
        header_row.pack(fill="x", padx=16, pady=12)

        title = ctk.CTkLabel(header_row, text="Analytics", font=("Inter Bold", 14))
        title.pack(side="left")

        import_btn = ctk.CTkButton(
            header_row,
            image=ctk.CTkImage(light_image=Image.open(os.path.join(self.ICONS_PATH, 'import96.png')), size=(24, 24)),
            text="",
            fg_color="#16C49A",
            hover_color="#12a784",
            command=self._on_import_clicked,
            height=32,
            width=40
        )
        import_btn.pack(side="left", padx=(12, 0))

        # Trend button next to Import
        try:
            trend_icon_path = os.path.join(self.ICONS_PATH, 'trend64.png')
            trend_icon = ctk.CTkImage(light_image=Image.open(trend_icon_path), size=(24, 24)) if os.path.exists(trend_icon_path) else None
            trend_btn = ctk.CTkButton(
                header_row,
                image=trend_icon,
                text="",
                fg_color="#16C49A",
                hover_color="#12a784",
                command=self._on_trend_clicked if hasattr(self, '_on_trend_clicked') else None,
                height=32,
                width=40
            )
            trend_btn.pack(side="left", padx=(12, 0))
        except Exception:
            pass

        # Database button after Trend
        try:
            db_icon_path = os.path.join(self.ICONS_PATH, 'database50.png')
            db_icon = ctk.CTkImage(light_image=Image.open(db_icon_path), size=(24, 24)) if os.path.exists(db_icon_path) else None
            db_btn = ctk.CTkButton(
                header_row,
                image=db_icon,
                text="",
                fg_color="#16C49A",
                hover_color="#12a784",
                command=self._on_database_clicked if hasattr(self, '_on_database_clicked') else None,
                height=32,
                width=40
            )
            db_btn.pack(side="left", padx=(12, 0))
        except Exception:
            pass

        right_controls = ctk.CTkFrame(header_row, fg_color="transparent")
        right_controls.pack(side="right")

        # Replica controls: size entry and Up/Down toggles
        self.replica_size_var = tk.StringVar(value="2.0")
        size_frame = ctk.CTkFrame(right_controls, fg_color="transparent")
        size_frame.pack(side="right", padx=(12,0))
        ctk.CTkLabel(size_frame, text="Replica (mm)", font=("Inter", 10)).pack(side="left", padx=(0,4))
        self.replica_size_entry = ctk.CTkEntry(size_frame, width=60, textvariable=self.replica_size_var)
        self.replica_size_entry.pack(side="left")
        # Real-time updates on change
        try:
            self.replica_size_var.trace_add('write', lambda *a: self._debounced_replica_update())
        except Exception:
            pass
        self.replica_size_entry.bind('<KeyRelease>', lambda e: self._debounced_replica_update())
        self.replica_up_var = tk.BooleanVar(value=False)
        self.replica_down_var = tk.BooleanVar(value=False)
        self.replica_up_chk = ctk.CTkCheckBox(right_controls, text="Up", variable=self.replica_up_var, command=self._on_replica_change, font=("Inter", 10))
        self.replica_down_chk = ctk.CTkCheckBox(right_controls, text="Down", variable=self.replica_down_var, command=self._on_replica_change, font=("Inter", 10))
        self.replica_up_chk.pack(side="right", padx=(8,0))
        self.replica_down_chk.pack(side="right", padx=(6,0))

        # Filter dialog launcher (always far right)
        try:
            _flt_path = os.path.join(self.ICONS_PATH, 'filter90.png')
            _flt_img = ctk.CTkImage(light_image=Image.open(_flt_path), size=(24, 24)) if os.path.exists(_flt_path) else None
        except Exception:
            _flt_img = None
        filter_btn = ctk.CTkButton(
            right_controls,
            text='',
            fg_color="#E8F5F1",
            hover_color="#5BD7AA",
            height=32,
            width=36,
            command=self._open_filter_dialog,
            image=_flt_img
        )
        filter_btn.pack(side="right", padx=(12, 0))

        # Hide header controls (tools will be shown above records)
        try:
            right_controls.pack_forget()
        except Exception:
            pass

        # Content area: top chart panel and bottom records panel
        content = ctk.CTkFrame(card, fg_color="#FFFFFF")
        content.pack(fill="both", expand=True, padx=16, pady=16)
        # Use grid so records can stick to footer and expand
        try:
            content.grid_columnconfigure(0, weight=1)
            # row 2 (records) expands to bottom
            content.grid_rowconfigure(2, weight=1)
        except Exception:
            pass
        self._content_root = content

        # Top chart area (smaller)
        self._chart_area = ctk.CTkFrame(content, fg_color="#FFFFFF", height=300)
        try:
            self._chart_area.grid(row=0, column=0, sticky="ew")
        except Exception:
            self._chart_area.pack(fill="x")
        self._chart_area.pack_propagate(False)
        # Permanent split: plot host (left) and pie panel (right)
        try:
            chart_layout = ctk.CTkFrame(self._chart_area, fg_color="transparent")
            chart_layout.pack(fill="both", expand=True)
            try:
                chart_layout.grid_columnconfigure(0, weight=3)
                chart_layout.grid_columnconfigure(1, weight=2)
                chart_layout.grid_rowconfigure(0, weight=1)
            except Exception:
                pass
            self._plot_host = ctk.CTkFrame(chart_layout, fg_color="transparent")
            try:
                self._plot_host.grid(row=0, column=0, sticky="nsew")
            except Exception:
                self._plot_host.pack(side="left", fill="both", expand=True)
            self._stats_area = ctk.CTkFrame(chart_layout, fg_color="#FFFFFF", corner_radius=8)
            try:
                self._stats_area.grid(row=0, column=1, sticky="nsew", padx=(8,0))
            except Exception:
                self._stats_area.pack(side="left", fill="y", padx=(8,0), pady=(0,0))
            try:
                self._stats_area.pack_propagate(False)
            except Exception:
                pass
            # Placeholders
            self._load_label = ctk.CTkLabel(
                self._plot_host,
                text="Time-series plot will appear here",
                font=("Inter", 14),
                text_color="#666666"
            )
            self._load_label.pack(expand=True)
            try:
                header = ctk.CTkLabel(self._stats_area, text="Statistics", font=("Inter Bold", 12))
                header.pack(anchor="w", padx=8, pady=(8,4))
                ctk.CTkLabel(self._stats_area, text="Metrics will appear here", font=("Inter", 11), text_color="#666666").pack(expand=True)
            except Exception:
                pass
        except Exception:
            # Fallback to single area
            self._load_label = ctk.CTkLabel(
                self._chart_area,
                text="Time-series plot will appear here",
                font=("Inter", 14),
                text_color="#666666"
            )
            self._load_label.pack(expand=True)

        # Controls row (moved from header)
        controls_row = ctk.CTkFrame(content, fg_color="transparent")
        try:
            controls_row.grid(row=1, column=0, sticky="ew", pady=(10, 6))
        except Exception:
            controls_row.pack(fill="x", pady=(10, 6))
        left_controls = ctk.CTkFrame(controls_row, fg_color="transparent")
        left_controls.pack(side="left")
        right_controls2 = ctk.CTkFrame(controls_row, fg_color="transparent")
        right_controls2.pack(side="right")

        # Mode/Multi column
        self.multi_select_var = tk.BooleanVar(value=False)
        self.plot_mode_var = tk.StringVar(value="single")
        mode_col2 = ctk.CTkFrame(left_controls, fg_color="transparent")
        mode_col2.pack(side="left", padx=(0,12))
        # Recreate radios bound to same variables
        self.multi_check2 = ctk.CTkCheckBox(mode_col2, text="Multi", font=("Inter", 10),
                                           width=16, height=16, border_width=1,
                                           checkbox_width=20, checkbox_height=20,
                                           variable=self.multi_select_var, command=self._on_multi_toggle)
        self.multi_check2.pack(anchor="w", pady=(0,4))
        self.single_radio2 = ctk.CTkRadioButton(mode_col2, text="Single", variable=self.plot_mode_var, value="single",
                                               font=("Inter", 10), command=self._on_plot_mode_change)
        self.single_radio2.pack(anchor="w", pady=(0,4))
        self.mean_radio2 = ctk.CTkRadioButton(mode_col2, text="Mean", variable=self.plot_mode_var, value="mean",
                                             font=("Inter", 10), command=self._on_plot_mode_change)
        self.mean_radio2.pack(anchor="w")

        # Trend analysis controls (placed before Replica controls)
        try:
            trend_controls = ctk.CTkFrame(left_controls, fg_color="transparent")
            trend_controls.pack(side="left", padx=(18,0))

            # State vars
            self.trend_analysis_enabled = tk.BooleanVar(value=False)
            self.trend_component_var = tk.StringVar(value="All")
            self.show_trend_var = tk.BooleanVar(value=False)
            self.show_seasonal_var = tk.BooleanVar(value=False)
            self.show_residual_var = tk.BooleanVar(value=False)
            self.show_trendplus_var = tk.BooleanVar(value=False)
            self.show_raw_var = tk.BooleanVar(value=True)

            enable_trend_chk = ctk.CTkCheckBox(
                trend_controls,
                text="Enable Trend",
                font=("Inter", 10),
                variable=self.trend_analysis_enabled,
                command=lambda: self._on_trend_analysis_toggle()
            )
            enable_trend_chk.pack(side="left")

            self.trend_component_combo = ctk.CTkComboBox(
                trend_controls,
                values=["All", "Trend", "Seasonal", "Residual", "Trend+Seasonal"],
                variable=self.trend_component_var,
                width=160,
                font=("Inter", 10),
                command=lambda *_: self._on_trend_component_change()
            )
            # Disabled until enabled
            try:
                self.trend_component_combo.configure(state="disabled")
            except Exception:
                pass
            self.trend_component_combo.pack(side="left", padx=(8,0))

            # Raw visibility toggle (enabled only when trend mode is active)
            self.trend_raw_chk = ctk.CTkCheckBox(
                trend_controls,
                text="Raw",
                font=("Inter", 10),
                variable=self.show_raw_var,
                command=lambda: self._on_trend_component_change()
            )
            try:
                self.trend_raw_chk.configure(state="disabled")
            except Exception:
                pass
            self.trend_raw_chk.pack(side="left", padx=(8,0))
        except Exception:
            pass

        # Replica controls
        size_frame2 = ctk.CTkFrame(left_controls, fg_color="transparent")
        size_frame2.pack(side="left", padx=(12,0))
        ctk.CTkLabel(size_frame2, text="Replica (mm)", font=("Inter", 10)).pack(side="left", padx=(0,4))
        self.replica_size_entry2 = ctk.CTkEntry(size_frame2, width=60, textvariable=self.replica_size_var)
        self.replica_size_entry2.pack(side="left")
        self.replica_size_entry2.bind('<KeyRelease>', lambda e: self._debounced_replica_update())
        self.replica_up_chk2 = ctk.CTkCheckBox(left_controls, text="Up", variable=self.replica_up_var, command=self._on_replica_change, font=("Inter", 10))
        self.replica_up_chk2.pack(side="left", padx=(8,4))
        self.replica_down_chk2 = ctk.CTkCheckBox(left_controls, text="Down", variable=self.replica_down_var, command=self._on_replica_change, font=("Inter", 10))
        self.replica_down_chk2.pack(side="left", padx=(0,0))

        # (Relocated) Filter button will be placed near Records controls

        # Bottom records panel
        self._records_panel = ctk.CTkFrame(content, fg_color="#F8FAF9")
        try:
            self._records_panel.grid(row=2, column=0, sticky="nsew", pady=(16,0))
        except Exception:
            self._records_panel.pack(fill="both", expand=True, pady=(16,0))

        title_row = ctk.CTkFrame(self._records_panel, fg_color="transparent")
        title_row.pack(fill="x", pady=(8, 4), padx=8)
        # Left side: Records label + update controls
        left_tools = ctk.CTkFrame(title_row, fg_color="transparent")
        left_tools.pack(side="left")
        ctk.CTkLabel(left_tools, text="Records", font=("Inter Bold", 13)).pack(side="left", padx=(0,8))

        # Update target combobox (to the left of update button)
        self._update_target_var = tk.StringVar(value="Trend")
        self._update_target_combo = ctk.CTkComboBox(left_tools, values=["Trend", "Trend+Seasonal"],
                                                   variable=self._update_target_var, width=140)
        self._update_target_combo.pack(side="left", padx=(0,6))

        # Update icon button (selected rows)
        try:
            upd_img_path = os.path.join(self.ICONS_PATH, 'update50.png')
            upd_img = ctk.CTkImage(light_image=Image.open(upd_img_path), size=(20, 20)) if os.path.exists(upd_img_path) else None
        except Exception:
            upd_img = None
        upd_btn = ctk.CTkButton(left_tools, text="", image=upd_img, width=32, height=28,
                                fg_color="#E8F5F1", hover_color="#5BD7AA",
                                command=lambda: self._on_update_clicked())
        upd_btn.pack(side="left", padx=(0,8))

        # Update All icon button (red)
        upd_all_btn = ctk.CTkButton(left_tools, text="", image=upd_img, width=32, height=28,
                                    fg_color="#FEE2E2", hover_color="#EF4444",
                                    text_color="#FFFFFF",
                                    command=lambda: self._on_update_all_clicked())
        upd_all_btn.pack(side="left", padx=(0,8))

        # Filter button next to update buttons
        try:
            _flt_path2 = os.path.join(self.ICONS_PATH, 'filter90.png')
            _flt_img2 = ctk.CTkImage(light_image=Image.open(_flt_path2), size=(20, 20)) if os.path.exists(_flt_path2) else None
        except Exception:
            _flt_img2 = None
        filter_btn2 = ctk.CTkButton(left_tools, text='', fg_color="#E8F5F1", hover_color="#5BD7AA",
                                   height=28, width=36, command=self._open_filter_dialog,
                                   image=_flt_img2)
        filter_btn2.pack(side="left", padx=(0,8))

        # Right side: count
        right_tools = ctk.CTkFrame(title_row, fg_color="transparent")
        right_tools.pack(side="right")
        self._records_count_label = ctk.CTkLabel(right_tools, text="0 rows", font=("Inter", 12), text_color="#666666")
        self._records_count_label.pack(side="right")

        # Table container (ttk.Treeview with scrollbars)
        table_frame = ctk.CTkFrame(self._records_panel, fg_color="#FFFFFF", corner_radius=8)
        table_frame.pack(fill="both", expand=True, padx=8, pady=(0,8))
        self._table_container = table_frame
        self._tree = None
        self._tree_style_created = False
        self._row_by_iid = {}
        self._current_columns = []
        self._active_iids = set()

        # Internal storage
        self._fields = []
        self._records = []
        # Disk-backed storage (SQLite)
        self._db_path = None
        self._db_conn = None
        self._db_table = "records"
        self._total_rows = 0
        self._offset = 0
        self._page_size = 200
        self._db_lock = threading.Lock()
        # Pager UI hooks
        self._pager_label = None
        self._page_size_combo = None
        self._create_pager_controls(title_row)
        # Loading state
        self._loading = False
        self._loader_thread = None
        self._progress_label = ctk.CTkLabel(self._chart_area, text="", font=("Inter", 12), text_color="#888888")
        self._progress_label.pack(pady=(4,0))
        self._queued_path = None
        # Source tracking for updates
        self._source_type = None  # 'file' or 'db'
        self._source_path = None
        self._source_db = None  # dict: {url, schema, table}

    def _on_update_clicked(self):
        try:
            target = self._update_target_var.get()
            selected_iids = []
            try:
                if hasattr(self, '_tree') and self._tree is not None:
                    selected_iids = list(self._tree.selection()) or []
            except Exception:
                selected_iids = []
            if not selected_iids:
                # Nothing selected; provide gentle feedback
                try:
                    self._records_count_label.configure(text="Select row(s) to update")
                except Exception:
                    pass
                return
            ok, err = self.database_handler.update_time_series(self, target, selected_iids=selected_iids)
            if ok:
                try:
                    self._records_count_label.configure(text=f"{self._total_rows} rows (updated)")
                except Exception:
                    pass
                # Reload data so table reflects updates
                try:
                    self._reload_from_source()
                except Exception:
                    pass
            else:
                try:
                    self._records_count_label.configure(text=err or "Update failed")
                except Exception:
                    pass
        except Exception:
            pass

    def _on_update_all_clicked(self):
        try:
            target = self._update_target_var.get()
            ok, err = self.database_handler.update_time_series(self, target, selected_iids=None)
            if ok:
                try:
                    self._records_count_label.configure(text=f"{self._total_rows} rows (updated all)")
                except Exception:
                    pass
                try:
                    self._reload_from_source()
                except Exception:
                    pass
            else:
                try:
                    self._records_count_label.configure(text=err or "Update all failed")
                except Exception:
                    pass
        except Exception:
            pass

    def _reload_from_source(self):
        """Reload data from original source after updates."""
        try:
            # From file
            if getattr(self, '_source_type', None) == 'file' and getattr(self, '_source_path', None):
                path = self._source_path
                self._dispose_db()
                self._offset = 0
                self.table_plot_handler.clear_table()
                self.table_plot_handler.clear_chart()
                self.table_plot_handler.show_import_feedback(os.path.basename(path))
                self._start_background_load(path)
                return
            # From DB
            if getattr(self, '_source_type', None) == 'db' and getattr(self, '_source_db', None):
                info = self._source_db
                url = info.get('url'); schema = info.get('schema'); table = info.get('table')
                if not url or not table:
                    return
                engine = self.database_handler.get_engine(url)
                tmp_path, error = self.database_handler.import_table(engine, table, schema)
                if error or not tmp_path:
                    return
                self._dispose_db()
                self._offset = 0
                self.table_plot_handler.clear_table()
                self.table_plot_handler.clear_chart()
                self.table_plot_handler.show_import_feedback(os.path.basename(tmp_path))
                self._start_background_load(tmp_path)
        except Exception:
            pass

        # Trend default settings (stamps.py-aligned)
        try:
            self.trend_settings = {
                'min_points': 12,
                'hampel_window_size': 0,
                'hampel_n_sigma': 3,
                'savgol_window_length': 0,
                'savgol_polyorder': 0,
                'season_period_months': 12
            }
        except Exception:
            pass

    def _create_pager_controls(self, title_row):
        try:
            controls = ctk.CTkFrame(title_row, fg_color="transparent")
            controls.pack(side="right")
            # Page size
            self._page_size_combo = ctk.CTkComboBox(controls, values=["50","100","200","500","1000"], width=70)
            self._page_size_combo.set("200")
            self._page_size_combo.pack(side="right", padx=(8,0))
            self._page_size_combo.bind("<<ComboboxSelected>>", lambda e: self._on_change_page_size())
            # Pager label
            self._pager_label = ctk.CTkLabel(controls, text="0–0 / 0", font=("Inter", 11), text_color="#666666")
            self._pager_label.pack(side="right", padx=(8,0))
            # Next/Prev buttons with icons
            right_icon = ctk.CTkImage(light_image=Image.open(os.path.join(self.ICONS_PATH, 'right30.png')), size=(18, 18)) if os.path.exists(os.path.join(self.ICONS_PATH, 'right30.png')) else None
            left_icon = ctk.CTkImage(light_image=Image.open(os.path.join(self.ICONS_PATH, 'left30.png')), size=(18, 18)) if os.path.exists(os.path.join(self.ICONS_PATH, 'left30.png')) else None
            next_btn = ctk.CTkButton(controls, text="", image=right_icon, width=30, height=24, fg_color="#E8F5F1", hover_color="#5BD7AA", command=self._next_page)
            prev_btn = ctk.CTkButton(controls, text="", image=left_icon, width=30, height=24, fg_color="#E8F5F1", hover_color="#5BD7AA", command=self._prev_page)
            next_btn.pack(side="right", padx=(4,0))
            prev_btn.pack(side="right", padx=(4,0))
        except Exception:
            pass

    def _on_replica_change(self):
        self.table_plot_handler.on_replica_change()

    def _debounced_replica_update(self):
        try:
            if hasattr(self, '_replica_after') and self._replica_after:
                try:
                    self.after_cancel(self._replica_after)
                except Exception:
                    pass
            self._replica_after = self.after(150, self._on_replica_change)
        except Exception:
            self._on_replica_change()

    def _on_import_clicked(self):
        try:
            filetypes = [
                ("CSV files", "*.csv"),
                ("Shapefile", "*.shp"),
                ("GeoJSON", "*.geojson;*.json"),
                ("All files", "*.*"),
            ]
            parent_win = self.winfo_toplevel()
            path = filedialog.askopenfilename(parent=parent_win, title="Import data", filetypes=filetypes)
            if not path:
                return
            self._last_import_path = path
            self._source_type = 'file'
            self._source_path = path
            self._source_db = None
            # If currently loading, queue and return
            if self._loading:
                self._queued_path = path
                self._progress_label.configure(text="Queuing new dataset…")
                return
            # Reset and start load
            self._dispose_db()
            self._offset = 0
            self.table_plot_handler.clear_table()
            self.table_plot_handler.clear_chart()
            self.table_plot_handler.show_import_feedback(os.path.basename(path))
            self._start_background_load(path)
        except Exception:
            pass

    def _show_import_feedback(self, filename):
        self.table_plot_handler.show_import_feedback(filename)

    def _open_filter_dialog(self):
        fields = self._fields or self._infer_fields_from_last_import()
        parent = self.winfo_toplevel()
        AttributeFilterDialog(parent, fields=fields, on_apply=self._apply_filter)

    def _make_window_draggable(self, win, handle_widget):
        try:
            def start_move(event):
                try:
                    win._drag_start_x = event.x
                    win._drag_start_y = event.y
                except Exception:
                    pass
            def do_move(event):
                try:
                    x = event.x_root - getattr(win, '_drag_start_x', 0)
                    y = event.y_root - getattr(win, '_drag_start_y', 0)
                    win.geometry(f"+{x}+{y}")
                except Exception:
                    pass
            handle_widget.bind('<Button-1>', start_move)
            handle_widget.bind('<B1-Motion>', do_move)
        except Exception:
            pass

    def _on_trend_clicked(self):
        try:
            parent_win = self.winfo_toplevel()
            win = ctk.CTkToplevel(parent_win)
            try: win.overrideredirect(True)
            except Exception: pass
            try: win.attributes('-topmost', 1)
            except Exception: pass
            width, height = 500, 500
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            x, y = (sw - width) // 2, (sh - height) // 2
            win.geometry(f"{width}x{height}+{x}+{y}")
            win.lift(); win.focus()

            container = ctk.CTkFrame(win, fg_color="#FFFFFF", corner_radius=8)
            container.pack(fill="both", expand=True, padx=16, pady=16)
            
            # Inner content frame with padding from container edges
            content = ctk.CTkFrame(container, fg_color="transparent")
            content.pack(fill="both", expand=True, padx=16, pady=16)
            
            header = ctk.CTkFrame(content, fg_color="transparent")
            header.pack(fill="x", pady=(0, 12))
            title = ctk.CTkLabel(header, text="Trend Analysis", font=("Inter Bold", 16))
            title.pack(side="left")
            self._make_window_draggable(win, header)

            # Workflow selection
            workflow_frame = ctk.CTkFrame(content, fg_color="transparent")
            workflow_frame.pack(fill="x", pady=(0, 12))
            ctk.CTkLabel(workflow_frame, text="Workflow", font=("Inter", 12)).pack(anchor="w", pady=(0, 4))
            workflows = ["Time-series Decomposition"]
            workflow_var = tk.StringVar(value=workflows[0])
            workflow_combo = ctk.CTkComboBox(workflow_frame, values=workflows, variable=workflow_var)
            workflow_combo.pack(fill="x")

            # Dynamic form area (will be updated based on workflow selection)
            form_area = ctk.CTkFrame(content, fg_color="transparent")
            form_area.pack(fill="x", pady=(0, 12))

            # Store form widgets for cleanup
            form_widgets = {}
            current_form = None

            def create_timeseries_decomposition_form(parent_frame):
                """Create form for Time-series Decomposition workflow"""
                form = ctk.CTkFrame(parent_frame, fg_color="transparent")
                form.pack(fill="x", pady=(4,0))
                try:
                    form.grid_columnconfigure(0, weight=1)
                    form.grid_columnconfigure(1, weight=0)
                except Exception:
                    pass
                def add_row(row_idx, label, default_str):
                    lbl = ctk.CTkLabel(form, text=label, font=("Inter", 12))
                    lbl.grid(row=row_idx, column=0, sticky="w", padx=(0,8), pady=(4,0))
                    entry = ctk.CTkEntry(form, width=140)
                    entry.grid(row=row_idx, column=1, sticky="e", pady=(4,0))
                    try: entry.delete(0, 'end')
                    except Exception: pass
                    entry.insert(0, default_str)
                    return entry
                s = getattr(self, 'trend_settings', {})
                entries = {}
                entries['min_points'] = add_row(0, "Min points", str(s.get('min_points', 12)))
                entries['hampel_window_size'] = add_row(1, "Hampel window", str(s.get('hampel_window_size', 0)))
                entries['hampel_n_sigma'] = add_row(2, "Hampel n_sigma", str(s.get('hampel_n_sigma', 3)))
                entries['savgol_window_length'] = add_row(3, "SavGol window", str(s.get('savgol_window_length', 0)))
                entries['savgol_polyorder'] = add_row(4, "SavGol polyorder", str(s.get('savgol_polyorder', 0)))
                entries['season_period_months'] = add_row(5, "Season period (months)", str(s.get('season_period_months', 12)))
                entries['residual_threshold'] = add_row(6, "Residual threshold", str(s.get('residual_threshold', 0)))
                return form, entries

            def update_form_for_workflow(workflow_name):
                """Update the form area based on selected workflow"""
                nonlocal current_form, form_widgets
                # Clear existing form
                if current_form:
                    try:
                        current_form.destroy()
                    except Exception:
                        pass
                current_form = None
                form_widgets = {}

                # Create new form based on workflow
                if workflow_name == "Time-series Decomposition":
                    form, entries = create_timeseries_decomposition_form(form_area)
                    current_form = form
                    form_widgets = entries
                # Future workflows can be added here:
                # elif workflow_name == "Another Workflow":
                #     form, entries = create_another_workflow_form(form_area)
                #     current_form = form
                #     form_widgets = entries

            # Initial form creation
            update_form_for_workflow(workflow_var.get())

            # Update form when workflow changes
            def on_workflow_change(choice):
                update_form_for_workflow(choice)

            workflow_combo.configure(command=on_workflow_change)

            status = ctk.CTkLabel(content, text="", font=("Inter", 11), text_color="#666666")
            status.pack(fill="x", pady=(0, 12))

            def on_apply():
                try:
                    workflow = workflow_var.get()
                    self.trend_settings = self.trend_settings if hasattr(self, 'trend_settings') else {}
                    
                    # Apply settings based on current workflow
                    if workflow == "Time-series Decomposition":
                        if form_widgets:
                            min_points_entry = form_widgets.get('min_points')
                            hampel_w_entry = form_widgets.get('hampel_window_size')
                            hampel_s_entry = form_widgets.get('hampel_n_sigma')
                            savgol_w_entry = form_widgets.get('savgol_window_length')
                            savgol_p_entry = form_widgets.get('savgol_polyorder')
                            season_m_entry = form_widgets.get('season_period_months')
                            
                            if min_points_entry:
                                self.trend_settings['min_points'] = int(min_points_entry.get().strip() or 12)
                            if hampel_w_entry:
                                self.trend_settings['hampel_window_size'] = int(hampel_w_entry.get().strip() or 0)
                            if hampel_s_entry:
                                self.trend_settings['hampel_n_sigma'] = int(hampel_s_entry.get().strip() or 3)
                            if savgol_w_entry:
                                self.trend_settings['savgol_window_length'] = int(savgol_w_entry.get().strip() or 0)
                            if savgol_p_entry:
                                self.trend_settings['savgol_polyorder'] = int(savgol_p_entry.get().strip() or 0)
                            if season_m_entry:
                                self.trend_settings['season_period_months'] = int(season_m_entry.get().strip() or 12)
                            # residual threshold
                            rt_entry = form_widgets.get('residual_threshold')
                            if rt_entry:
                                try:
                                    self.trend_settings['residual_threshold'] = float(rt_entry.get().strip() or 0)
                                except Exception:
                                    self.trend_settings['residual_threshold'] = 0
                        # Recompute if enabled
                        if bool(getattr(self, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get()):
                            self.stats_handler.calculate_trend_analysis()
                            try: self.table_plot_handler.on_tree_select(None)
                            except Exception: pass
                        status.configure(text="Time-series Decomposition settings applied.")
                    # Future workflows can be handled here:
                    # elif workflow == "Another Workflow":
                    #     # Apply settings for other workflow
                    #     status.configure(text="Another Workflow settings applied.")
                    
                except Exception as e:
                    status.configure(text=f"Error: {e}")

            btns = ctk.CTkFrame(content, fg_color="transparent")
            btns.pack(fill="x", pady=(0, 0))
            try:
                btns.grid_columnconfigure(0, weight=1)
                btns.grid_columnconfigure(1, weight=0)
                btns.grid_columnconfigure(2, weight=1)
            except Exception:
                pass
            apply_btn = ctk.CTkButton(btns, text="Apply", fg_color="#16C49A", hover_color="#12a784", command=on_apply)
            close_btn2 = ctk.CTkButton(btns, text="Close", fg_color="#E0ECE9", text_color="#333333", hover_color="#CFE7E2", command=win.destroy)
            apply_btn.grid(row=0, column=1, padx=6)
            close_btn2.grid(row=0, column=2, padx=6)
        except Exception:
            pass

    def _on_database_clicked(self):
        try:
            parent_win = self.winfo_toplevel()
            win = ctk.CTkToplevel(parent_win)
            try: win.overrideredirect(True)
            except Exception: pass
            try: win.attributes('-topmost', 1)
            except Exception: pass
            width, height = 520, 700
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            x, y = (sw - width) // 2, (sh - height) // 2
            win.geometry(f"{width}x{height}+{x}+{y}")
            win.lift(); win.focus()

            container = ctk.CTkFrame(win, fg_color="#FFFFFF", corner_radius=8)
            container.pack(fill="both", expand=True, padx=16, pady=16)
            
            # Inner content frame with padding from container edges
            content = ctk.CTkFrame(container, fg_color="transparent")
            content.pack(fill="both", expand=True, padx=16, pady=16)
            
            header = ctk.CTkFrame(content, fg_color="transparent")
            header.pack(fill="x", pady=(0, 12))
            title = ctk.CTkLabel(header, text="Connect to Database", font=("Inter Bold", 16))
            title.pack(side="left")
            self._make_window_draggable(win, header)

            form = ctk.CTkFrame(content, fg_color="transparent")
            form.pack(fill="x", pady=(0, 12))
            engines = ["PostgreSQL", "MySQL", "SQLite", "SQL Server", "Oracle", "MariaDB"]
            engine_var = tk.StringVar(value="PostgreSQL")
            ctk.CTkLabel(form, text="Engine", font=("Inter", 12)).pack(anchor="w", pady=(0, 2))
            engine_combo = ctk.CTkComboBox(form, values=engines, variable=engine_var)
            engine_combo.pack(fill="x", pady=(0, 6))

            # Saved connections selection
            saved_items = []
            saved_labels = []
            saved_map = {}
            try:
                saved_items = self.database_handler.list_credentials() or []
                saved_labels = [it.get('label') for it in saved_items]
                saved_map = {it.get('label'): it.get('id') for it in saved_items}
            except Exception:
                pass
            ctk.CTkLabel(form, text="Saved connections", font=("Inter", 12)).pack(anchor="w", pady=(0, 2))
            saved_var = tk.StringVar(value=(saved_labels[0] if saved_labels else ""))
            saved_combo = ctk.CTkComboBox(form, values=(saved_labels or [""]), variable=saved_var)
            saved_combo.pack(fill="x", pady=(0, 6))
            def add_entry(label, placeholder=""):
                ctk.CTkLabel(form, text=label, font=("Inter", 12)).pack(anchor="w", pady=(0, 2))
                e = ctk.CTkEntry(form, placeholder_text=placeholder)
                e.pack(fill="x", pady=(0, 6))
                return e
            host_entry = add_entry("Host", "localhost")
            port_entry = add_entry("Port", "5432")
            db_entry   = add_entry("Database", "postgres")
            user_entry = add_entry("User", "postgres")
            pass_entry = add_entry("Password", "••••••••")
            try: pass_entry.configure(show="*")
            except Exception: pass
            ssl_var = tk.BooleanVar(value=False)
            ctk.CTkCheckBox(form, text="Use SSL", variable=ssl_var).pack(anchor="w", pady=(4, 0))

            # Save credentials toggle
            save_creds_var = tk.BooleanVar(value=False)
            ctk.CTkCheckBox(form, text="Save credentials", variable=save_creds_var).pack(anchor="w", pady=(4, 0))
            
            status = ctk.CTkLabel(content, text="", font=("Inter", 11), text_color="#666666")
            status.pack(fill="x", pady=(8, 8))

            # Hook: selecting a saved connection will populate form fields
            def on_saved_selected(choice):
                try:
                    cred_id = saved_map.get(choice)
                    if not cred_id:
                        return
                    row = self.database_handler.get_credentials_by_id(cred_id)
                    if not row:
                        return
                    try: engine_var.set(row.get('engine') or engine_var.get())
                    except Exception: pass
                    try: host_entry.delete(0, 'end'); host_entry.insert(0, row.get('host') or '')
                    except Exception: pass
                    try: port_entry.delete(0, 'end'); port_entry.insert(0, row.get('port') or '')
                    except Exception: pass
                    try: db_entry.delete(0, 'end'); db_entry.insert(0, row.get('database') or '')
                    except Exception: pass
                    try: user_entry.delete(0, 'end'); user_entry.insert(0, row.get('user') or '')
                    except Exception: pass
                    try: pass_entry.delete(0, 'end'); pass_entry.insert(0, row.get('password') or '')
                    except Exception: pass
                    try: ssl_var.set(bool(row.get('ssl')))
                    except Exception: pass
                except Exception:
                    pass

            try:
                saved_combo.configure(command=on_saved_selected)
            except Exception:
                pass

            # Prefill from last saved credentials if available
            try:
                last = self.database_handler.load_last_credentials()
                if last:
                    try: engine_var.set(last.get('engine') or engine_var.get())
                    except Exception: pass
                    try: host_entry.delete(0, 'end'); host_entry.insert(0, last.get('host') or '')
                    except Exception: pass
                    try: port_entry.delete(0, 'end'); port_entry.insert(0, last.get('port') or '')
                    except Exception: pass
                    try: db_entry.delete(0, 'end'); db_entry.insert(0, last.get('database') or '')
                    except Exception: pass
                    try: user_entry.delete(0, 'end'); user_entry.insert(0, last.get('user') or '')
                    except Exception: pass
                    try: pass_entry.delete(0, 'end'); pass_entry.insert(0, last.get('password') or '')
                    except Exception: pass
                    try: ssl_var.set(bool(last.get('ssl')))
                    except Exception: pass
            except Exception:
                pass

            def build_sqlalchemy_url():
                return self.database_handler.build_sqlalchemy_url(
                    engine_var.get(),
                    host_entry.get(),
                    port_entry.get(),
                    db_entry.get(),
                    user_entry.get(),
                    pass_entry.get()
                )

            def show_table_selection_dialog(engine):
                """Show a separate dialog to select a table from all schemas"""
                try:
                    table_win = ctk.CTkToplevel(win)
                    try: table_win.overrideredirect(True)
                    except Exception: pass
                    try: table_win.attributes('-topmost', 1)
                    except Exception: pass
                    table_width, table_height = 600, 500
                    sw, sh = table_win.winfo_screenwidth(), table_win.winfo_screenheight()
                    tx, ty = (sw - table_width) // 2, (sh - table_height) // 2
                    table_win.geometry(f"{table_width}x{table_height}+{tx}+{ty}")
                    table_win.lift(); table_win.focus()

                    table_container = ctk.CTkFrame(table_win, fg_color="#FFFFFF", corner_radius=8)
                    table_container.pack(fill="both", expand=True, padx=16, pady=16)
                    
                    table_content = ctk.CTkFrame(table_container, fg_color="transparent")
                    table_content.pack(fill="both", expand=True, padx=16, pady=16)
                    
                    table_header = ctk.CTkFrame(table_content, fg_color="transparent")
                    table_header.pack(fill="x", pady=(0, 12))
                    table_title = ctk.CTkLabel(table_header, text="Select Table", font=("Inter Bold", 16))
                    table_title.pack(side="left")
                    self._make_window_draggable(table_win, table_header)

                    try:
                        schemas = self.database_handler.get_schema_names(engine)
                        preferred = 'public' if 'public' in schemas else (schemas[0] if schemas else '')
                        
                        schema_frame = ctk.CTkFrame(table_content, fg_color="transparent")
                        schema_frame.pack(fill="x", pady=(0, 12))
                        ctk.CTkLabel(schema_frame, text="Schema", font=("Inter", 12)).pack(anchor="w", pady=(0, 4))
                        schema_var = tk.StringVar(value=preferred)
                        schema_combo = ctk.CTkComboBox(schema_frame, values=schemas or [preferred] if preferred else [""], variable=schema_var)
                        schema_combo.pack(fill="x")
                        
                        list_frame = ctk.CTkFrame(table_content, fg_color="#F8FAF9", corner_radius=8)
                        list_frame.pack(fill="both", expand=True, pady=(0, 12))
                        
                        list_inner = ctk.CTkFrame(list_frame, fg_color="transparent")
                        list_inner.pack(fill="both", expand=True, padx=12, pady=12)
                        
                        # Use CTkListbox for table listing (falls back to tkinter.Listbox if not available)
                        tbl_list = CTkListbox(list_inner, height=15)
                        try:
                            tbl_list.pack(fill="both", expand=True)
                        except Exception:
                            # Some CTkListbox implementations use grid; ensure it appears
                            tbl_list.pack(fill="both", expand=True)
                        
                        def refresh_tables():
                            try:
                                sch = schema_var.get() or None
                                tbls = self.database_handler.get_table_names(engine, schema=sch)
                            except Exception:
                                tbls = []
                            tbl_list.delete(0, 'end')
                            for t in tbls:
                                tbl_list.insert('end', t)
                        
                        schema_combo.configure(command=lambda *_: refresh_tables())
                        refresh_tables()
                        
                        table_status = ctk.CTkLabel(table_content, text="", font=("Inter", 11), text_color="#666666")
                        table_status.pack(fill="x", pady=(0, 12))
                        
                        def import_table():
                            try:
                                sel = tbl_list.curselection()
                                # Normalize selection for both tkinter.Listbox (tuple) and CTkListbox (int)
                                if sel is None or (isinstance(sel, (tuple, list)) and len(sel) == 0):
                                    table_status.configure(text="Select a table to import.")
                                    return
                                idx = sel[0] if isinstance(sel, (tuple, list)) else int(sel)
                                name = tbl_list.get(idx)
                                sch = schema_var.get() or None
                                tmp_path, error = self.database_handler.import_table(engine, name, sch)
                                if error:
                                    table_status.configure(text=error)
                                    return
                                # Track DB source for update
                                try:
                                    self._source_type = 'db'
                                    self._source_db = {
                                        'url': build_sqlalchemy_url(),
                                        'schema': sch,
                                        'table': name
                                    }
                                    self._source_path = None
                                except Exception:
                                    pass
                                self.data_handler.dispose_db()
                                self._offset = 0
                                self.table_plot_handler.clear_table()
                                self.table_plot_handler.clear_chart()
                                self.table_plot_handler.show_import_feedback(os.path.basename(tmp_path))
                                self._start_background_load(tmp_path)
                                table_status.configure(text=f"Imported table '{name}'.")
                                table_win.after(500, table_win.destroy)
                                win.after(100, win.destroy)
                            except Exception as e:
                                table_status.configure(text=f"Import error: {e}")
                        
                        table_btns = ctk.CTkFrame(table_content, fg_color="transparent")
                        table_btns.pack(fill="x", pady=(0, 0))
                        try:
                            table_btns.grid_columnconfigure(0, weight=1)
                            table_btns.grid_columnconfigure(1, weight=0)
                            table_btns.grid_columnconfigure(2, weight=1)
                        except Exception:
                            pass
                        import_btn = ctk.CTkButton(table_btns, text="Import", fg_color="#16C49A", hover_color="#12a784", command=import_table)
                        close_table_btn = ctk.CTkButton(table_btns, text="Close", fg_color="#E0ECE9", text_color="#333333", hover_color="#CFE7E2", command=table_win.destroy)
                        import_btn.grid(row=0, column=1, padx=6)
                        close_table_btn.grid(row=0, column=2, padx=6)
                    except Exception as e:
                        error_frame = ctk.CTkFrame(table_content, fg_color="transparent")
                        error_frame.pack(fill="both", expand=True)
                        ctk.CTkLabel(error_frame, text=f"Error: {e}", font=("Inter", 11), text_color="#FF0000").pack(expand=True)
                        close_error_btn = ctk.CTkButton(error_frame, text="Close", fg_color="#E0ECE9", text_color="#333333", hover_color="#CFE7E2", command=table_win.destroy)
                        close_error_btn.pack(pady=(12, 0))
                except Exception as e:
                    status.configure(text=f"Error opening table selection: {e}")

            def on_connect():
                try:
                    url = build_sqlalchemy_url()
                    extra = "?sslmode=require" if ssl_var.get() and ("postgresql" in url) else ""
                    full_url = url + extra
                    status.configure(text=f"Connecting...")
                    success, error = self.database_handler.test_connection(full_url)
                    if success:
                        # Save credentials if requested
                        try:
                            if bool(save_creds_var.get()):
                                ok, err = self.database_handler.save_credentials(
                                    engine_var.get(),
                                    host_entry.get(),
                                    port_entry.get(),
                                    db_entry.get(),
                                    user_entry.get(),
                                    pass_entry.get(),
                                    ssl_var.get(),
                                )
                                if not ok and err:
                                    status.configure(text=f"Connected. Save failed: {err}")
                                else:
                                    status.configure(text="Connected successfully. Credentials saved.")
                            else:
                                status.configure(text="Connected successfully.")
                        except Exception:
                            status.configure(text="Connected successfully.")
                        engine = self.database_handler.get_engine(full_url)
                        win.after(300, lambda: show_table_selection_dialog(engine))
                    else:
                        status.configure(text=f"Connection failed: {error}")
                except Exception as e:
                    status.configure(text=f"Error: {e}")

            btns = ctk.CTkFrame(content, fg_color="transparent")
            btns.pack(fill="x", pady=(0, 0))
            try:
                btns.grid_columnconfigure(0, weight=1)
                btns.grid_columnconfigure(1, weight=0)
                btns.grid_columnconfigure(2, weight=1)
            except Exception:
                pass
            connect_btn = ctk.CTkButton(btns, text="Connect", fg_color="#16C49A", hover_color="#12a784", command=on_connect)
            close_btn = ctk.CTkButton(btns, text="Close", fg_color="#E0ECE9", text_color="#333333", hover_color="#CFE7E2", command=win.destroy)
            connect_btn.grid(row=0, column=1, padx=6)
            close_btn.grid(row=0, column=2, padx=6)
        except Exception:
            pass

    def _infer_fields_from_last_import(self):
        """Delegate to data handler"""
        return self.data_handler.infer_fields_from_last_import()

    def _apply_filter(self, expression):
        # Apply filter to SQLite and reload table
        try:
            self._active_filter = (expression or '').strip()
            try:
                self.data_handler.apply_filter(self._active_filter, self._fields or [])
            except Exception:
                pass
            # Recount and reload first page
            try:
                self._total_rows = self.data_handler.count_total()
            except Exception:
                pass
            self._offset = 0
            page = self._query_page(self._offset, self._page_size)
            self.table_plot_handler.populate_records(self._fields, page)
            self.table_plot_handler.update_pager()
        except Exception:
            self._active_filter = None

    def _populate_records(self, fields, records):
        self.table_plot_handler.populate_records(fields, records)

    def _dispose_db(self):
        """Delegate to data handler"""
        self.data_handler.dispose_db()

    def _load_into_sqlite(self, path):
        """Delegate to data handler"""
        return self.data_handler.load_into_sqlite(path)

    def _query_page(self, offset, limit):
        """Delegate to data handler"""
        return self.data_handler.query_page(offset, limit)

    def _on_change_page_size(self):
        self.table_plot_handler.on_change_page_size()

    def _next_page(self):
        self.table_plot_handler.next_page()

    def _prev_page(self):
        self.table_plot_handler.prev_page()

    def _update_pager(self):
        self.table_plot_handler.update_pager()

    def _sort_tree_by(self, column_name):
        self.table_plot_handler.sort_tree_by(column_name)

    def _autosize_tree_columns(self, columns, rows, max_width=360):
        self.table_plot_handler.autosize_tree_columns(columns, rows, max_width)

    def _clear_table(self):
        self.table_plot_handler.clear_table()

    def _clear_chart(self):
        self.table_plot_handler.clear_chart()

    def _on_tree_select(self, event):
        self.table_plot_handler.on_tree_select(event)

    def _on_multi_toggle(self):
        self.table_plot_handler.on_multi_toggle()

    def _on_plot_mode_change(self):
        self.table_plot_handler.on_plot_mode_change()

    def _on_trend_analysis_toggle(self):
        try:
            # Enable/disable component selector
            try:
                self.trend_component_combo.configure(state=("normal" if self.trend_analysis_enabled.get() else "disabled"))
                self.trend_raw_chk.configure(state=("normal" if self.trend_analysis_enabled.get() else "disabled"))
            except Exception:
                pass
            # When enabling, compute trend and default to showing all components
            if bool(self.trend_analysis_enabled.get()):
                try:
                    self.trend_component_var.set('All')
                    self._on_trend_component_change()
                except Exception:
                    pass
                try:
                    self.stats_handler.calculate_trend_analysis()
                except Exception:
                    pass
                # Auto-select first row if nothing selected so overlays can render
                try:
                    if hasattr(self, '_tree') and self._tree is not None:
                        if not self._tree.selection():
                            kids = self._tree.get_children()
                            if kids:
                                self._tree.selection_set(kids[0])
                except Exception:
                    pass
            else:
                # Disabled: clear stored trend data
                try:
                    if hasattr(self, '_trend_data'):
                        self._trend_data = {}
                except Exception:
                    pass
            # Trigger redraw if there is a selection
            try:
                self.table_plot_handler.on_tree_select(None)
            except Exception:
                pass
        except Exception:
            pass

    def _on_trend_component_change(self):
        """Exclusive toggle: selecting a mode turns others off; selecting again turns it off."""
        try:
            sel = self.trend_component_var.get()
            # Deterministic selection from combo: always set exactly what's chosen
            self.show_trend_var.set(False)
            self.show_seasonal_var.set(False)
            self.show_residual_var.set(False)
            self.show_trendplus_var.set(False)

            if sel == "Trend":
                self.show_trend_var.set(True)
            elif sel == "Seasonal":
                self.show_seasonal_var.set(True)
            elif sel == "Residual":
                self.show_residual_var.set(True)
            elif sel == "Trend+Seasonal":
                self.show_trendplus_var.set(True)
            elif sel == "All":
                self.show_trend_var.set(True)
                self.show_seasonal_var.set(True)
                self.show_residual_var.set(True)
                self.show_trendplus_var.set(True)

            try:
                self.table_plot_handler.on_tree_select(None)
            except Exception:
                pass
        except Exception:
            pass

    def _calculate_trend_analysis(self):
        """Delegate to statistics handler"""
        self.stats_handler.calculate_trend_analysis()

    def _on_tree_click_toggle(self, event):
        self.table_plot_handler.on_tree_click_toggle(event)

    def _render_plot_for_active(self):
        self.table_plot_handler.render_plot_for_active()

    def _smooth_series(self, values, window=3):
        return self.table_plot_handler.smooth_series(values, window)

    def _spline_smooth(self, x, y, points=300):
        return self.table_plot_handler.spline_smooth(x, y, points)

    def _draw_series_with_replicas(self, ax, xs, ys, color, orig_x=None, orig_y=None, label=None):
        return self.table_plot_handler.draw_series_with_replicas(ax, xs, ys, color, orig_x, orig_y, label)

    def _draw_trend_components(self, ax, iid, comp_colors):
        self.table_plot_handler.draw_trend_components(ax, iid, comp_colors)

    def _update_pie_chart(self, iid):
        self.stats_handler.update_statistics(iid)

    def _enable_hover(self, ax, d_cols, dates, line_to_iid):
        # Hover functionality - can be added to table_plot_handler if needed
        pass

    # ==== Background loading helpers ====
    def _start_background_load(self, path):
        if self._loading:
            return
        self._loading = True
        self._progress_label.configure(text="Loading data…")
        def worker():
            try:
                fields, total = self._load_into_sqlite(path)
                self._bg_result = (fields, total, None)
            except Exception as e:
                self._bg_result = ([], 0, e)
            finally:
                self._loading = False
        self._bg_result = None
        self._loader_thread = threading.Thread(target=worker, daemon=True)
        self._loader_thread.start()
        self.after(100, self._poll_loader)

    def _poll_loader(self):
        if self._loading:
            # animate dots
            text = self._progress_label.cget("text")
            text = "Loading data" + "." * (((len(text) - len("Loading data")) % 3) + 1)
            self._progress_label.configure(text=text)
            self.after(250, self._poll_loader)
            return
        # Finished
        self._progress_label.configure(text="")
        if not self._bg_result:
            return
        fields, total, err = self._bg_result
        if err is None:
            self._fields = fields
            self._total_rows = total
            self._offset = 0
            page = self._query_page(self._offset, self._page_size)
            self.table_plot_handler.populate_records(self._fields, page)
            self.table_plot_handler.update_pager()
        else:
            try:
                self._records_count_label.configure(text="Load failed")
            except Exception:
                pass

        # Process any queued import
        if self._queued_path:
            next_path = self._queued_path
            self._queued_path = None
            self.data_handler.dispose_db()
            self._offset = 0
            self.table_plot_handler.clear_table()
            self.table_plot_handler.clear_chart()
            self.table_plot_handler.show_import_feedback(os.path.basename(next_path))
            self._start_background_load(next_path)


