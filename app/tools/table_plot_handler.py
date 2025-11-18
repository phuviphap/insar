"""
Table and plot handler for time-series analysis.
Handles table display, pagination, sorting, and plot rendering.
"""
import customtkinter as ctk
import tkinter as tk
from tkinter import ttk
import tkinter.font as tkfont
import numpy as np
import time
from datetime import datetime
try:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
except Exception:
    Figure = None
    FigureCanvasTkAgg = None


class TablePlotHandler:
    """Handles table display and plot rendering for time-series data"""
    
    def __init__(self, parent_component):
        """
        Initialize the table and plot handler.
        
        Args:
            parent_component: The TimeSeriesBoard component instance
        """
        self.parent = parent_component
    
    # ========== Table Methods ==========
    
    def populate_records(self, fields, records):
        """Populate the table with records"""
        try:
            columns = fields if fields else []
            rows = records
            # Create Treeview lazily
            if self.parent._tree is None:
                # Style (once)
                if not self.parent._tree_style_created:
                    try:
                        style = ttk.Style()
                        style.theme_use(style.theme_use())
                        style.configure(
                            "Records.Treeview",
                            background="#FFFFFF",
                            fieldbackground="#FFFFFF",
                            foreground="#000000",
                            rowheight=24,
                            borderwidth=0
                        )
                        style.map("Records.Treeview",
                                   background=[('selected', '#D0F0E7')],
                                   foreground=[('selected', '#000000')])
                        style.configure(
                            "Records.Treeview.Heading",
                            background="#F0F3F2",
                            foreground="#333333",
                            font=("Inter", 10, "bold")
                        )
                        self.parent._tree_style_created = True
                    except Exception:
                        pass

                self.parent._tree = ttk.Treeview(self.parent._table_container, show="headings", style="Records.Treeview")
                vsb = ttk.Scrollbar(self.parent._table_container, orient="vertical", command=self.parent._tree.yview)
                hsb = ttk.Scrollbar(self.parent._table_container, orient="horizontal", command=self.parent._tree.xview)
                self.parent._tree.configure(yscroll=vsb.set, xscroll=hsb.set)
                self.parent._tree.grid(row=0, column=0, sticky="nsew")
                vsb.grid(row=0, column=1, sticky="ns")
                hsb.grid(row=1, column=0, sticky="ew")
                self.parent._table_container.grid_rowconfigure(0, weight=1)
                self.parent._table_container.grid_columnconfigure(0, weight=1)

            # Reset columns
            self.parent._current_columns = columns
            view_columns = ['#'] + columns if columns else []
            self.parent._tree.configure(columns=view_columns)

            # Detect numeric columns from samples for alignment
            def is_numeric_col(col_name):
                if col_name == '#':
                    return False
                sample_vals = [r.get(col_name, None) for r in rows[:200]]
                num_cnt = 0; tot = 0
                for v in sample_vals:
                    if v is None or v == "":
                        continue
                    tot += 1
                    try:
                        float(v)
                        num_cnt += 1
                    except Exception:
                        pass
                return (tot > 0 and (num_cnt / max(1, tot)) >= 0.7)

            for col in view_columns:
                self.parent._tree.heading(col, text=col)
                anchor = "e" if is_numeric_col(col) else "w"
                base_width = max(90 if col != '#' else 48, len(col) * 12)
                # Do not stretch so columns don't shrink; allow horizontal scroll
                self.parent._tree.column(col, width=base_width, anchor=anchor, stretch=False)
            # Click-to-sort (current page)
            for col in view_columns:
                self.parent._tree.heading(col, command=lambda c=col: self.sort_tree_by(c))
            # Clear and insert rows
            self.parent._tree.delete(*self.parent._tree.get_children())
            self.parent._row_by_iid = {}
            start_index = self.parent._offset + 1
            for i, rec in enumerate(rows):
                row_num = start_index + i
                vals = [row_num] + [rec.get(col, "") for col in columns]
                tag = 'odd' if (i % 2) else 'even'
                iid = self.parent._tree.insert("", "end", values=vals, tags=(tag,))
                self.parent._row_by_iid[iid] = rec
            # Zebra striping tags
            try:
                self.parent._tree.tag_configure('even', background="#FFFFFF")
                self.parent._tree.tag_configure('odd', background="#F8FAF9")
            except Exception:
                pass
            # Bind selection
            try:
                self.parent._tree.unbind("<<TreeviewSelect>>")
                self.parent._tree.unbind("<ButtonRelease-1>")
            except Exception:
                pass
            # In single mode use select event; in multi use click-to-toggle
            if self.parent.multi_select_var.get():
                self.parent._tree.bind("<ButtonRelease-1>", self.on_tree_click_toggle)
            else:
                self.parent._tree.bind("<<TreeviewSelect>>", self.on_tree_select)

            # Auto-size columns from headers and sample rows
            self.autosize_tree_columns(columns, rows)

            total = self.parent._total_rows if self.parent._total_rows else len(records)
            count_text = f"{total} rows"
            self.parent._records_count_label.configure(text=count_text)
        except Exception:
            try:
                self.parent._records_count_label.configure(text="0 rows")
            except Exception:
                pass
    
    def sort_tree_by(self, column_name):
        """Sort the tree by column"""
        if self.parent._tree is None:
            return
        if not hasattr(self.parent, '_sort_state'):
            self.parent._sort_state = {}
        asc = self.parent._sort_state.get(column_name, True)
        items = [(self.parent._tree.set(k, column_name), k) for k in self.parent._tree.get_children("")]
        def to_num(v):
            try:
                return float(v)
            except Exception:
                return v
        items.sort(key=lambda x: to_num(x[0]), reverse=not asc)
        for index, (_, k) in enumerate(items):
            self.parent._tree.move(k, '', index)
        self.parent._sort_state[column_name] = not asc
    
    def autosize_tree_columns(self, columns, rows, max_width=720):
        """Auto-size tree columns"""
        try:
            tree_font = tkfont.nametofont("TkDefaultFont")
        except Exception:
            tree_font = None
        samples = rows[:300]
        col_list = ['#'] + columns
        for col in col_list:
            texts = [col]
            if col == '#':
                texts += [str(self.parent._offset + 1 + i) for i in range(len(samples))]
            else:
                texts += [str(r.get(col, "")) for r in samples]
            if tree_font:
                widths = [tree_font.measure(t) for t in texts]
                width_px = min(int(max(widths) * 1.15) + 28, max_width)
            else:
                width_px = min(int(max(len(t) for t in texts) * 9) + 28, max_width)
            # Ensure minimums for readability
            if col == '#':
                width_px = max(width_px, 48)
            else:
                width_px = max(width_px, 80)
            try:
                # Keep stretch disabled to avoid squeezing when many columns
                self.parent._tree.column(col, width=width_px, stretch=False)
            except Exception:
                pass
    
    def clear_table(self):
        """Clear the table"""
        try:
            if self.parent._tree is not None:
                self.parent._tree.delete(*self.parent._tree.get_children())
        except Exception:
            pass
    
    def on_tree_select(self, event):
        """Handle tree selection event"""
        try:
            if Figure is None or FigureCanvasTkAgg is None:
                return
            sel = self.parent._tree.selection()
            if not sel:
                return
            # Gather records (multi vs single)
            recs = []
            if self.parent.multi_select_var.get():
                for iid in sel:
                    r = self.parent._row_by_iid.get(iid)
                    if r is not None:
                        recs.append((iid, r))
            else:
                iid = sel[0]
                rec = self.parent._row_by_iid.get(iid)
                if rec is None:
                    return
                recs = [(iid, rec)]

            # Build time-series from 'D*' columns
            d_cols = [c for c in (self.parent._current_columns or []) if isinstance(c, str) and c.upper().startswith('D')]
            d_cols.sort()
            dates = []
            for c in d_cols:
                dc = ''.join(ch for ch in c if ch.isdigit())
                try:
                    dt = datetime.strptime(dc[:8], '%Y%m%d')
                except Exception:
                    dt = None
                dates.append(dt)
            # Clear only plot host; keep pie area
            host = getattr(self.parent, '_plot_host', None)
            target = host if host is not None else self.parent._chart_area
            for child in target.winfo_children():
                try:
                    child.destroy()
                except Exception:
                    pass
            fig = Figure(figsize=(6, 2.4), dpi=100, facecolor='#FFFFFF')
            ax = fig.add_subplot(111)
            colors = ['#5BD7AA', '#3B82F6', '#F59E0B', '#EF4444', '#8B5CF6', '#10B981']
            self.parent._line_iid = {}
            min_y, max_y = None, None
            self.parent._legend_added = set()
            comp_colors = {
                'trend': '#10B981',
                'seasonal': '#0EA5E9',
                'residual': '#F97316',
                'trendplus': '#10B981',
            }
            for idx, (iid, rec) in enumerate(recs):
                ys = []
                for col in d_cols:
                    val = rec.get(col, None)
                    try:
                        num = float(val)
                    except Exception:
                        num = None
                    ys.append(num)
                x_idx = [i for i, dt in enumerate(dates) if dt is not None and ys[i] is not None]
                y_vals = [ys[i] for i in x_idx]
                if not y_vals:
                    continue
                # Spline-based smooth
                xs_s, ys_s = self.spline_smooth(x_idx, y_vals)
                # derive a readable label from record
                lbl = None
                try:
                    name_keys = ("ID","Id","id","Name","name","Station","station")
                    for k in name_keys:
                        if isinstance(rec, dict) and k in rec and str(rec.get(k)):
                            lbl = str(rec.get(k)); break
                except Exception:
                    lbl = None
                if not lbl:
                    lbl = f"Series {idx+1}"
                # Use black for raw series when trend mode is enabled
                try:
                    is_trend_on = bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get())
                except Exception:
                    is_trend_on = False
                if not (is_trend_on and hasattr(self.parent, 'show_raw_var') and not bool(self.parent.show_raw_var.get())):
                    raw_color = '#000000' if is_trend_on else colors[idx % len(colors)]
                    raw_label = lbl if not is_trend_on else f"Raw - {lbl}"
                    ln = self.draw_series_with_replicas(ax, xs_s, ys_s, raw_color, orig_x=x_idx, orig_y=y_vals, label=raw_label)
                    self.parent._line_iid[ln] = iid
                else:
                    ln = None
                try:
                    if len(ys_s) > 0:
                        cur_min, cur_max = min(ys_s), max(ys_s)
                        min_y = cur_min if min_y is None else min(min_y, cur_min)
                        max_y = cur_max if max_y is None else max(max_y, cur_max)
                except Exception:
                    pass
                # Trend overlays per record
                try:
                    self.draw_trend_components(ax, iid, comp_colors)
                except Exception:
                    pass

            # Modern styling
            for spine in ['top','right','left','bottom']:
                ax.spines[spine].set_visible(False)
            ax.grid(True, axis='y', alpha=0.25)

            # X ticks as dates
            if any(d is not None for d in dates):
                valid_pairs = [(i, d) for i, d in enumerate(dates) if d is not None]
                if valid_pairs:
                    x_idx = [i for i, _ in valid_pairs]
                    x_dates = [d for _, d in valid_pairs]
                    step = max(1, len(x_idx)//10)
                    ax.set_xticks(x_idx[::step])
                    ax.set_xticklabels([dt.strftime('%Y-%m-%d') for dt in x_dates[::step]], rotation=45, ha='right', fontsize=8)

            # Y-axis autoscale
            try:
                if min_y is not None and max_y is not None:
                    ax.set_ylim(min_y - 30, max_y + 30)
            except Exception:
                pass
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel("Displacements (mm)", fontsize=9)
            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=target)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            try:
                toolbar = NavigationToolbar2Tk(canvas, target)
                toolbar.update()
            except Exception:
                pass
            # Update statistics for the first record
            try:
                first_iid = recs[0][0]
                if hasattr(self.parent, 'stats_handler'):
                    if bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get()):
                        self.parent.stats_handler.update_statistics(first_iid)
                    else:
                        self.parent.stats_handler.update_statistics(None)
            except Exception:
                pass
        except Exception:
            pass
    
    def on_tree_click_toggle(self, event):
        """Handle tree click toggle for multi-select"""
        try:
            iid = self.parent._tree.identify_row(event.y)
            if not iid:
                return
            if iid in self.parent._active_iids:
                self.parent._active_iids.remove(iid)
                try:
                    self.parent._tree.item(iid, tags=tuple(t for t in self.parent._tree.item(iid, 'tags') if t != 'active'))
                except Exception:
                    pass
            else:
                self.parent._active_iids.add(iid)
                cur_tags = set(self.parent._tree.item(iid, 'tags'))
                cur_tags.add('active')
                self.parent._tree.item(iid, tags=tuple(cur_tags))
            try:
                self.parent._tree.tag_configure('active', background="#D0F0E7")
            except Exception:
                pass
            # Render plot for active set
            if self.parent.plot_mode_var.get() == 'mean' and len(self.parent._active_iids) == 0:
                self.clear_chart()
            else:
                self.render_plot_for_active()
        except Exception:
            pass
    
    def on_multi_toggle(self):
        """Handle multi-select toggle"""
        try:
            if self.parent._tree is not None:
                if self.parent.multi_select_var.get():
                    self.parent._active_iids = set()
                    self.parent._tree.configure(selectmode='none')
                    try:
                        self.parent._tree.unbind("<<TreeviewSelect>>")
                    except Exception:
                        pass
                    self.parent._tree.bind("<ButtonRelease-1>", self.on_tree_click_toggle)
                    try:
                        mean_radio = getattr(self.parent, 'mean_radio2', None) or getattr(self.parent, 'mean_radio', None)
                        if mean_radio:
                            mean_radio.configure(state="normal")
                    except Exception:
                        pass
                else:
                    self.parent._active_iids = set()
                    self.parent._tree.configure(selectmode='browse')
                    try:
                        self.parent._tree.unbind("<ButtonRelease-1>")
                    except Exception:
                        pass
                    self.parent._tree.bind("<<TreeviewSelect>>", self.on_tree_select)
                    try:
                        self.parent.plot_mode_var.set("single")
                        mean_radio = getattr(self.parent, 'mean_radio2', None) or getattr(self.parent, 'mean_radio', None)
                        if mean_radio:
                            mean_radio.configure(state="disabled")
                    except Exception:
                        pass
        except Exception:
            pass
    
    def on_change_page_size(self):
        """Handle page size change"""
        try:
            val = int(self.parent._page_size_combo.get())
            self.parent._page_size = max(1, val)
            self.parent._offset = 0
            page = self.parent._query_page(self.parent._offset, self.parent._page_size)
            self.populate_records(self.parent._fields, page)
            self.update_pager()
            # Ensure selection and re-render according to current mode
            try:
                # Recompute trend analysis for new page if enabled
                try:
                    if bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get()):
                        if hasattr(self.parent, 'stats_handler'):
                            self.parent.stats_handler.calculate_trend_analysis()
                except Exception:
                    pass
                kids = self.parent._tree.get_children()
                if kids:
                    self.parent._tree.selection_set(kids[0])
                    self.on_tree_select(None)
            except Exception:
                pass
        except Exception:
            pass
    
    def next_page(self):
        """Go to next page"""
        if self.parent._offset + self.parent._page_size >= (self.parent._total_rows or 0):
            return
        self.parent._offset += self.parent._page_size
        page = self.parent._query_page(self.parent._offset, self.parent._page_size)
        self.populate_records(self.parent._fields, page)
        self.update_pager()
        # Auto-select first row and re-render
        try:
            # Recompute trend analysis for new page if enabled
            try:
                if bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get()):
                    if hasattr(self.parent, 'stats_handler'):
                        self.parent.stats_handler.calculate_trend_analysis()
            except Exception:
                pass
            kids = self.parent._tree.get_children()
            if kids:
                self.parent._tree.selection_set(kids[0])
                self.on_tree_select(None)
        except Exception:
            pass
    
    def prev_page(self):
        """Go to previous page"""
        if self.parent._offset == 0:
            return
        self.parent._offset = max(0, self.parent._offset - self.parent._page_size)
        page = self.parent._query_page(self.parent._offset, self.parent._page_size)
        self.populate_records(self.parent._fields, page)
        self.update_pager()
        # Auto-select first row and re-render
        try:
            # Recompute trend analysis for new page if enabled
            try:
                if bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get()):
                    if hasattr(self.parent, 'stats_handler'):
                        self.parent.stats_handler.calculate_trend_analysis()
            except Exception:
                pass
            kids = self.parent._tree.get_children()
            if kids:
                self.parent._tree.selection_set(kids[0])
                self.on_tree_select(None)
        except Exception:
            pass
    
    def update_pager(self):
        """Update pager display"""
        try:
            start = (self.parent._offset + 1) if self.parent._total_rows else 0
            end = min(self.parent._offset + self.parent._page_size, self.parent._total_rows) if self.parent._total_rows else 0
            self.parent._pager_label.configure(text=f"{start}–{end} / {self.parent._total_rows}")
            self.parent._records_count_label.configure(text=f"{self.parent._total_rows} rows")
        except Exception:
            pass
    
    # ========== Plot Methods ==========
    
    def clear_chart(self):
        """Clear the chart"""
        try:
            host = getattr(self.parent, '_plot_host', None)
            target = host if host is not None else self.parent._chart_area
            for child in target.winfo_children():
                child.destroy()
            self.parent._progress_label = ctk.CTkLabel(target, text="", font=("Inter", 12), text_color="#888888")
            self.parent._progress_label.pack(pady=(4,0))
        except Exception:
            pass
    
    def render_plot_for_active(self):
        """Render plot for active selections"""
        recs = []
        for iid in list(self.parent._active_iids):
            r = self.parent._row_by_iid.get(iid)
            if r is not None:
                recs.append((iid, r))
        if not recs:
            self.clear_chart()
            return
        try:
            d_cols = [c for c in (self.parent._current_columns or []) if isinstance(c, str) and c.upper().startswith('D')]
            d_cols.sort()
            dates = []
            for c in d_cols:
                dc = ''.join(ch for ch in c if ch.isdigit())
                try:
                    dt = datetime.strptime(dc[:8], '%Y%m%d')
                except Exception:
                    dt = None
                dates.append(dt)
            host = getattr(self.parent, '_plot_host', None)
            target = host if host is not None else self.parent._chart_area
            for child in target.winfo_children():
                try:
                    child.destroy()
                except Exception:
                    pass
            fig = Figure(figsize=(6, 2.4), dpi=100, facecolor='#FFFFFF')
            ax = fig.add_subplot(111)
            colors = ['#5BD7AA', '#3B82F6', '#F59E0B', '#EF4444', '#8B5CF6', '#10B981']
            self.parent._line_iid = {}
            min_y, max_y = None, None
            comp_colors = {
                'trend': '#10B981',
                'seasonal': '#0EA5E9',
                'residual': '#F97316',
                'trendplus': '#10B981',
            }
            mode = self.parent.plot_mode_var.get()
            if mode == 'mean' and len(recs) >= 1:
                # Compute mean across selected recs
                series_matrix = []
                for (iid, rec) in recs:
                    ys = []
                    for col in d_cols:
                        val = rec.get(col, None)
                        try:
                            num = float(val)
                        except Exception:
                            num = None
                        ys.append(num)
                    series_matrix.append(ys)
                y_mean = []
                x_idx = []
                for i in range(len(dates)):
                    vals = [row[i] for row in series_matrix if i < len(row) and row[i] is not None]
                    if len(vals) == 0 or dates[i] is None:
                        continue
                    x_idx.append(i)
                    y_mean.append(float(np.mean(vals)))
                if y_mean:
                    xs_s, ys_s = self.spline_smooth(x_idx, y_mean)
                    try:
                        is_trend_on = bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get())
                    except Exception:
                        is_trend_on = False
                    draw_raw = not (is_trend_on and hasattr(self.parent, 'show_raw_var') and not bool(self.parent.show_raw_var.get()))
                    if draw_raw:
                        mean_color = '#000000' if is_trend_on else colors[0]
                        ln = self.draw_series_with_replicas(ax, xs_s, ys_s, mean_color, orig_x=x_idx, orig_y=y_mean, label=('Mean' if not is_trend_on else 'Raw Mean'))
                        self.parent._line_iid[ln] = None
                    try:
                        cur_min, cur_max = min(ys_s), max(ys_s)
                        min_y = cur_min if min_y is None else min(min_y, cur_min)
                        max_y = cur_max if max_y is None else max(max_y, cur_max)
                    except Exception:
                        pass
                    try:
                        first_iid = recs[0][0]
                        self.draw_trend_components(ax, first_iid, comp_colors)
                    except Exception:
                        pass
            else:
                # Single mode overlays all active lines
                for idx, (iid, rec) in enumerate(recs):
                    ys = []
                    for col in d_cols:
                        val = rec.get(col, None)
                        try:
                            num = float(val)
                        except Exception:
                            num = None
                        ys.append(num)
                    x_idx = [i for i, dt in enumerate(dates) if dt is not None and ys[i] is not None]
                    y_vals = [ys[i] for i in x_idx]
                    if not y_vals:
                        continue
                    xs_s, ys_s = self.spline_smooth(x_idx, y_vals)
                    lbl = None
                    try:
                        name_keys = ("ID","Id","id","Name","name","Station","station")
                        for k in name_keys:
                            if isinstance(rec, dict) and k in rec and str(rec.get(k)):
                                lbl = str(rec.get(k)); break
                    except Exception:
                        lbl = None
                    if not lbl:
                        lbl = f"Series {idx+1}"
                    try:
                        is_trend_on = bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get())
                    except Exception:
                        is_trend_on = False
                    if not (is_trend_on and hasattr(self.parent, 'show_raw_var') and not bool(self.parent.show_raw_var.get())):
                        raw_color = '#000000' if is_trend_on else colors[idx % len(colors)]
                        raw_label = lbl if not is_trend_on else f"Raw - {lbl}"
                        ln = self.draw_series_with_replicas(ax, xs_s, ys_s, raw_color, orig_x=x_idx, orig_y=y_vals, label=raw_label)
                        self.parent._line_iid[ln] = iid
                    try:
                        cur_min, cur_max = min(ys_s), max(ys_s)
                        min_y = cur_min if min_y is None else min(min_y, cur_min)
                        max_y = cur_max if max_y is None else max(max_y, cur_max)
                    except Exception:
                        pass
                    try:
                        self.draw_trend_components(ax, iid, comp_colors)
                    except Exception:
                        pass
            for spine in ['top','right','left','bottom']:
                ax.spines[spine].set_visible(False)
            ax.grid(True, axis='y', alpha=0.25)
            if any(d is not None for d in dates):
                valid_pairs = [(i, d) for i, d in enumerate(dates) if d is not None]
                if valid_pairs:
                    x_idx = [i for i, _ in valid_pairs]
                    x_dates = [d for _, d in valid_pairs]
                    step = max(1, len(x_idx)//10)
                    ax.set_xticks(x_idx[::step])
                    ax.set_xticklabels([dt.strftime('%Y-%m-%d') for dt in x_dates[::step]], rotation=45, ha='right', fontsize=8)
            try:
                if min_y is not None and max_y is not None:
                    ax.set_ylim(min_y - 30, max_y + 30)
            except Exception:
                pass
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel("Displacements (mm)", fontsize=9)
            fig.tight_layout()
            try:
                ax.legend(loc='upper left', fontsize=8, frameon=False)
            except Exception:
                pass
            canvas = FigureCanvasTkAgg(fig, master=target)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            try:
                toolbar = NavigationToolbar2Tk(canvas, target)
                toolbar.update()
            except Exception:
                pass
            try:
                first_iid = recs[0][0]
                if hasattr(self.parent, 'stats_handler'):
                    if bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get()):
                        self.parent.stats_handler.update_statistics(first_iid)
                    else:
                        self.parent.stats_handler.update_statistics(None)
            except Exception:
                pass
        except Exception:
            pass
    
    def on_plot_mode_change(self):
        """Handle plot mode change"""
        try:
            if self.parent.multi_select_var.get():
                self.render_plot_for_active()
            else:
                try:
                    self.on_tree_select(None)
                except Exception:
                    pass
        except Exception:
            pass
    
    def on_replica_change(self):
        """Handle replica change"""
        try:
            if self.parent.multi_select_var.get():
                self.render_plot_for_active()
            else:
                self.on_tree_select(None)
        except Exception:
            pass
    
    def show_import_feedback(self, filename):
        """Show import feedback"""
        try:
            if hasattr(self.parent, "_load_label") and self.parent._load_label is not None:
                self.parent._load_label.configure(text=f"Loaded: {filename}")
            else:
                self.parent._load_label = ctk.CTkLabel(self.parent._chart_area, text=f"Loaded: {filename}", font=("Inter", 14))
                self.parent._load_label.pack(pady=10)
        except Exception:
            pass
    
    # ========== Plot Helper Methods ==========
    
    def smooth_series(self, values, window=3):
        """Smooth series using moving average"""
        if not values or window <= 1:
            return values
        w = max(2, int(window))
        out = []
        for i in range(len(values)):
            a = max(0, i - w//2)
            b = min(len(values), i + w//2 + 1)
            seg = [v for v in values[a:b] if v is not None]
            if seg:
                out.append(sum(seg) / len(seg))
            else:
                out.append(values[i])
        return out
    
    def spline_smooth(self, x, y, points=300):
        """Smooth using spline interpolation"""
        try:
            if len(x) < 3:
                return x, y
            try:
                from scipy.interpolate import make_interp_spline as spline
            except Exception:
                spline = None
            if spline is None:
                return x, self.smooth_series(y, window=5)
            x_np = np.asarray(x, dtype=float)
            y_np = np.asarray(y, dtype=float)
            order = np.argsort(x_np)
            x_sorted = x_np[order]
            y_sorted = y_np[order]
            uniq_x, uniq_idx = np.unique(x_sorted, return_index=True)
            y_sorted = y_sorted[uniq_idx]
            x_sorted = uniq_x
            if len(x_sorted) < 3:
                return x.tolist() if hasattr(x, 'tolist') else x, self.smooth_series(y, 3)
            x_new = np.linspace(x_sorted.min(), x_sorted.max(), min(points, max(50, len(x_sorted) * 3)))
            spl = spline(x_sorted, y_sorted, k=min(3, len(x_sorted) - 1))
            y_new = spl(x_new)
            return x_new.tolist(), y_new.tolist()
        except Exception:
            return x, self.smooth_series(y, window=5)
    
    def draw_series_with_replicas(self, ax, xs, ys, color, orig_x=None, orig_y=None, label=None):
        """Draw series with replica bands"""
        try:
            if label is not None:
                ln, = ax.plot(xs, ys, color=color, linewidth=1.6, alpha=0.95, label=label)
            else:
                ln, = ax.plot(xs, ys, color=color, linewidth=1.6, alpha=0.95)
            try:
                if orig_x is not None and orig_y is not None and len(orig_x) == len(orig_y):
                    orig_set = set(int(x) for x in orig_x)
                    inter_x = []
                    inter_y = []
                    for xi, yi in zip(xs, ys):
                        nearest = int(round(xi))
                        if nearest in orig_set and abs(xi - nearest) < 1e-6:
                            continue
                        inter_x.append(xi)
                        inter_y.append(yi)
                    if inter_x:
                        ax.scatter(inter_x, inter_y, s=16, color=color, edgecolors='none', zorder=4)
            except Exception:
                pass
            if orig_x is not None and orig_y is not None and len(orig_x) == len(orig_y):
                try:
                    ax.scatter(orig_x, orig_y, s=36, color=color, edgecolors='#333333', linewidths=0.4, zorder=6)
                except Exception:
                    pass
            # Replica logic
            try:
                delta = float(self.parent.replica_size_var.get().strip())
            except Exception:
                delta = 0.0
            up = self.parent.replica_up_var.get()
            down = self.parent.replica_down_var.get()
            if delta > 0 and (up or down):
                y_up = [v + (delta if up else 0) for v in ys]
                y_dn = [v - (delta if down else 0) for v in ys]
                if up:
                    ax.plot(xs, y_up, color=color, linewidth=1.0, alpha=0.5, linestyle='--')
                if down:
                    ax.plot(xs, y_dn, color=color, linewidth=1.0, alpha=0.5, linestyle='--')
                if up and down:
                    ax.fill_between(xs, y_dn, y_up, color=color, alpha=0.12)
            return ln
        except Exception:
            if label is not None:
                return ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.95, label=label)[0]
            return ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.95)[0]
    
    def draw_trend_components(self, ax, iid, comp_colors):
        """Draw trend analysis components"""
        try:
            if not bool(getattr(self.parent, 'trend_analysis_enabled', tk.BooleanVar(value=False)).get()):
                return
            data = getattr(self.parent, '_trend_data', {}).get(iid)
            if not data:
                return
            x_idx = data.get('x_idx') or []
            import numpy as _np
            trend = _np.array(data.get('trend'), dtype=float)
            seasonal = _np.array(data.get('seasonal'), dtype=float)
            residual = _np.array(data.get('residual'), dtype=float)
            # Optional residual threshold masking (preview consistent with update)
            try:
                s = getattr(self.parent, 'trend_settings', {})
                rth = float(s.get('residual_threshold', 0) or 0)
            except Exception:
                rth = 0.0
            if rth > 0 and residual is not None and len(residual) == len(trend):
                try:
                    mask = _np.abs(residual) > rth
                    trend = _np.where(mask, _np.nan, trend)
                    seasonal = _np.where(mask, _np.nan, seasonal)
                    residual = _np.where(mask, _np.nan, residual)
                except Exception:
                    pass
            # Zero-baseline preview: subtract first value of the reconstructed signals
            try:
                if trend.size:
                    t0 = trend[0]
                    if _np.isfinite(t0):
                        trend = trend - t0
            except Exception:
                pass
            try:
                if seasonal.size:
                    s0 = seasonal[0]
                    if _np.isfinite(s0):
                        seasonal = seasonal - s0
            except Exception:
                pass
            try:
                if residual.size:
                    r0 = residual[0]
                    if _np.isfinite(r0):
                        residual = residual - r0
            except Exception:
                pass
            legend_added = getattr(self.parent, '_legend_added', set())
            if bool(self.parent.show_trend_var.get()):
                ax.plot(x_idx, trend.tolist(), color=comp_colors.get('trend', '#111111'), linewidth=1.6, linestyle='-',
                        label=('Trend' if 'trend' not in legend_added else '_nolegend_'))
                legend_added.add('trend')
            if bool(self.parent.show_seasonal_var.get()):
                ax.plot(x_idx, seasonal.tolist(), color=comp_colors.get('seasonal', '#0EA5E9'), linewidth=1.4, linestyle='--', alpha=0.9,
                        label=('Seasonal' if 'seasonal' not in legend_added else '_nolegend_'))
                legend_added.add('seasonal')
            if bool(self.parent.show_residual_var.get()):
                ax.plot(x_idx, residual.tolist(), color=comp_colors.get('residual', '#F97316'), linewidth=1.2, linestyle=':', alpha=0.9,
                        label=('Residual' if 'residual' not in legend_added else '_nolegend_'))
                legend_added.add('residual')
            if bool(self.parent.show_trendplus_var.get()):
                try:
                    ts_arr = trend + seasonal
                    if ts_arr.size:
                        ts0 = ts_arr[0]
                        if _np.isfinite(ts0):
                            ts_arr = ts_arr - ts0
                    ts = ts_arr.tolist()
                except Exception:
                    ts = None
                if ts is not None:
                    ax.plot(x_idx, ts, color=comp_colors.get('trendplus', '#10B981'), linewidth=1.6, linestyle='-',
                            label=('Trend+Seasonal' if 'trendplus' not in legend_added else '_nolegend_'))
                    legend_added.add('trendplus')
        except Exception:
            pass

