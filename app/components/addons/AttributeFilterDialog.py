import customtkinter as ctk
import tkinter as tk


class AttributeFilterDialog(ctk.CTkToplevel):
    def __init__(self, parent, fields=None, on_apply=None):
        super().__init__(parent)
        # Borderless, draggable dialog
        try:
            self.overrideredirect(True)
        except Exception:
            pass
        self.attributes('-topmost', 1)
        self.after(10, lambda: self.attributes('-topmost', 0))

        self._on_apply = on_apply
        self._fields = fields or []
        self.geometry(self._center_geometry(parent, 560, 360))
        self._make_draggable(self)

        container = ctk.CTkFrame(self, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        container.pack(fill="both", expand=True, padx=8, pady=8)

        body = ctk.CTkFrame(container, fg_color="#F8FAF9")
        body.pack(fill="both", expand=True, padx=12, pady=12)

        # Row: Field / Operator / Value
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x", pady=(8, 8))

        ctk.CTkLabel(row, text="Field", width=80).pack(side="left")
        self.field_combo = ctk.CTkComboBox(row, values=self._fields, width=180)
        if self._fields:
            self.field_combo.set(self._fields[0])
        self.field_combo.pack(side="left", padx=(8, 16))

        # Operator select (no label)
        self.operator_combo = ctk.CTkComboBox(row, values=["=", "!=", ">", ">=", "<", "<=", "LIKE", "IN"], width=120)
        self.operator_combo.set("=")
        self.operator_combo.pack(side="left", padx=(0, 16))

        # Value entry (no label)
        try:
            self.value_entry = ctk.CTkEntry(row, width=180, placeholder_text="Value")
        except Exception:
            self.value_entry = ctk.CTkEntry(row, width=180)
        self.value_entry.pack(side="left", padx=(0, 0))

        # Where preview text area
        preview = ctk.CTkFrame(body, fg_color="transparent")
        preview.pack(fill="both", expand=True, pady=(12, 8))
        ctk.CTkLabel(preview, text="Expression (preview)").pack(anchor="w")
        self.expr_text = ctk.CTkTextbox(preview, height=6, wrap="word")
        self.expr_text.pack(fill="both", expand=True)

        # Buttons
        btns = ctk.CTkFrame(container, fg_color="transparent")
        btns.pack(pady=(0, 8))
        ctk.CTkButton(btns, text="Apply", fg_color="#16C49A", command=self._apply).pack(side="left", padx=(0, 8))
        ctk.CTkButton(btns, text="Cancel", fg_color="#DD5353", command=self.destroy).pack(side="left")

        # Update preview as user types
        self.field_combo.bind("<<ComboboxSelected>>", lambda e: self._update_expr())
        self.operator_combo.bind("<<ComboboxSelected>>", lambda e: self._update_expr())
        self.value_entry.bind("<KeyRelease>", lambda e: self._update_expr())
        self._update_expr()

    def _center_geometry(self, parent, w, h):
        try:
            parent.update_idletasks()
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            pw = parent.winfo_width()
            ph = parent.winfo_height()
            x = px + (pw - w) // 2
            y = py + (ph - h) // 2
            return f"{w}x{h}+{x}+{y}"
        except Exception:
            return f"{w}x{h}+200+200"

    def _make_draggable(self, window):
        start = {"x": 0, "y": 0}
        def start_move(event):
            start["x"] = event.x
            start["y"] = event.y
        def do_move(event):
            try:
                x = event.x_root - start["x"]
                y = event.y_root - start["y"]
                window.geometry(f"+{x}+{y}")
            except Exception:
                pass
        window.bind("<Button-1>", start_move)
        window.bind("<B1-Motion>", do_move)

    def _update_expr(self):
        field = self.field_combo.get().strip()
        op = self.operator_combo.get().strip().upper()
        val = self.value_entry.get().strip()
        if op == "IN" and val and not (val.startswith("(") and val.endswith(")")):
            val_fmt = f"({val})"
        elif op == "LIKE" and val and not (val.startswith("'") and val.endswith("'")):
            val_fmt = f"'{val}'"
        elif val and not val.replace('.', '', 1).isdigit():
            val_fmt = f"'{val}'"
        else:
            val_fmt = val
        expr = f"{field} {op} {val_fmt}" if field else ""
        self.expr_text.delete("1.0", tk.END)
        self.expr_text.insert("1.0", expr)

    def _apply(self):
        expr = self.expr_text.get("1.0", tk.END).strip()
        if callable(self._on_apply):
            try:
                self._on_apply(expr)
            except Exception:
                pass
        self.destroy()


