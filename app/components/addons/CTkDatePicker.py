import tkinter as tk
import customtkinter as ctk
from datetime import datetime
import calendar

class CTkDatePicker(ctk.CTkFrame):
    def __init__(self, master=None, **kwargs):
        """
        Initialize the CTkDatePicker instance.
        
        Parameters:
        - master: The parent widget.
        - **kwargs: Additional keyword arguments passed to the CTkFrame constructor.
        
        Initializes the date entry, calendar button, popup, and other related components.
        """

        super().__init__(master, **kwargs)

        self.date_entry = ctk.CTkEntry(self)
        self.date_entry.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        self.calendar_button = ctk.CTkButton(self, text="▼", width=20, command=self.toggle_calendar)
        self.calendar_button.grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        self.popup = None
        self.selected_date = None
        self.selected_start = None
        self.selected_end = None
        self.range_mode = False
        self.date_format = "%m/%d/%Y"
        self.allow_manual_input = True
        self.allow_change_month = True
        self.add_months = 0
        self.subtract_months = 0

    def set_date_format(self, date_format):
        """
        Set the date format to be used in the date entry.

        Parameters:
        - date_format (str): The desired date format string, e.g., "%m/%d/%Y".
        
        Sets the format in which the selected date will be displayed.
        """
        self.date_format = date_format

    def set_localization(self, localization):
        """
        Set the localization for month and day names.

        Parameters:
        - localization (str): The desired localization string, e.g., "en_EN".

        Sets the language that month and day names will be displayed.
        """
        import locale
        locale.setlocale(locale.LC_ALL, localization)
        locale.setlocale(locale.LC_NUMERIC, "C")

    def toggle_calendar(self):
        """Open if closed; close if open (second click hides)."""
        if self.popup is not None:
            try:
                self.popup.destroy()
            except Exception:
                pass
            self.popup = None
            return
        self.open_calendar()

    def open_calendar(self):
        """
        Open the calendar popup for date selection.
        
        Creates and displays a calendar widget allowing the user to select a date.
        The calendar appears just below the date entry field.
        """

        if self.popup is not None:
            try:
                self.popup.destroy()
            except Exception:
                pass
        self.popup = ctk.CTkToplevel(self)
        # No title bar; draggable surface
        try:
            self.popup.overrideredirect(True)
        except Exception:
            pass
        self.popup.geometry("+%d+%d" % (self.winfo_rootx(), self.winfo_rooty() + self.winfo_height()))
        self.popup.resizable(False, False)

        self._make_draggable(self.popup)
        self.popup.after(10, lambda: self.popup.focus())

        self.current_year = datetime.now().year
        self.current_month = datetime.now().month
        self.build_calendar()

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

    def build_calendar(self):
        """
        Build and display the calendar in the popup.

        Constructs the calendar UI for the currently selected month and year.
        Includes navigation buttons for previous and next months if enabled.
        """

        if hasattr(self, 'calendar_frame'):
            self.calendar_frame.destroy()

        self.calendar_frame = ctk.CTkFrame(self.popup)
        self.calendar_frame.grid(row=0, column=0)

        # Add months
        if self.add_months < 0:
            raise ValueError("add_months cannot be negative")
        for i in range(self.add_months):
            if self.current_month == 12:
                self.current_month = 1
                self.current_year += 1
            else:
                self.current_month += 1

        # Subtract months
        if self.subtract_months < 0:
            raise ValueError("subtract_months cannot be negative")
        for i in range(self.subtract_months):
            if self.current_month == 1:
                self.current_month = 12
                self.current_year -= 1
            else:
                self.current_month -= 1

        # Month and Year Selector
        month_label = ctk.CTkLabel(self.calendar_frame, text=f"{calendar.month_name[self.current_month].capitalize()}, {self.current_year}")
        month_label.grid(row=0, column=1, columnspan=5)

        if self.allow_change_month:
            prev_month_button = ctk.CTkButton(self.calendar_frame, text="<", width=5, command=self.prev_month)
            prev_month_button.grid(row=0, column=0)

            next_month_button = ctk.CTkButton(self.calendar_frame, text=">", width=5, command=self.next_month)
            next_month_button.grid(row=0, column=6)

        # Days of the week header
        days = [calendar.day_name[i][:3].capitalize() for i in range(7)]
        for i, day in enumerate(days):
            lbl = ctk.CTkLabel(self.calendar_frame, text=day)
            lbl.grid(row=1, column=i)

        # Days in month
        month_days = calendar.monthrange(self.current_year, self.current_month)[1]
        start_day = calendar.monthrange(self.current_year, self.current_month)[0]
        day = 1
        for week in range(2, 8):
            for day_col in range(7):
                if week == 2 and day_col < start_day:
                    lbl = ctk.CTkLabel(self.calendar_frame, text="")
                    lbl.grid(row=week, column=day_col)
                elif day > month_days:
                    lbl = ctk.CTkLabel(self.calendar_frame, text="")
                    lbl.grid(row=week, column=day_col)
                else:
                    if ctk.get_appearance_mode() == "Light":
                        btn = ctk.CTkButton(self.calendar_frame, text=str(day), width=3, command=lambda day=day: self.select_date(day), fg_color="transparent", text_color="black", hover_color="#3b8ed0")
                    else:
                        btn = ctk.CTkButton(self.calendar_frame, text=str(day), width=3, command=lambda day=day: self.select_date(day), fg_color="transparent")
                    btn.grid(row=week, column=day_col)
                    day += 1

    def prev_month(self):
        """
        Navigate to the previous month in the calendar.

        Updates the calendar display to show the previous month's days.
        Adjusts the year if necessary.
        """

        if self.current_month == 1:
            self.current_month = 12
            self.current_year -= 1
        else:
            self.current_month -= 1
        self.build_calendar()

    def next_month(self):
        """
        Navigate to the next month in the calendar.

        Updates the calendar display to show the next month's days.
        Adjusts the year if necessary.
        """

        if self.current_month == 12:
            self.current_month = 1
            self.current_year += 1
        else:
            self.current_month += 1
        self.build_calendar()

    def select_date(self, day):
        """
        Select a date from the calendar.

        Parameters:
        - day (int): The day of the month selected by the user.
        
        Sets the selected date in the date entry field and closes the calendar popup.
        """

        picked = datetime(self.current_year, self.current_month, day)
        if self.range_mode:
            if self.selected_start is None or (self.selected_start is not None and self.selected_end is not None):
                self.selected_start = picked
                self.selected_end = None
                # keep popup open for end selection
                self._update_entry_text()
                return
            else:
                if picked < self.selected_start:
                    # swap
                    self.selected_end = self.selected_start
                    self.selected_start = picked
                else:
                    self.selected_end = picked
                self._update_entry_text()
                try:
                    self.popup.destroy()
                except Exception:
                    pass
                self.popup = None
        else:
            self.selected_date = picked
            self._update_entry_text(single=True)
            try:
                self.popup.destroy()
            except Exception:
                pass
            self.popup = None

    def _update_entry_text(self, single=False):
        self.date_entry.configure(state='normal')
        self.date_entry.delete(0, tk.END)
        if self.range_mode and not single:
            start_str = self.selected_start.strftime(self.date_format) if self.selected_start else ""
            end_str = self.selected_end.strftime(self.date_format) if self.selected_end else ""
            disp = f"{start_str} - {end_str}" if end_str else f"{start_str} - "
            self.date_entry.insert(0, disp)
        else:
            val = self.selected_date.strftime(self.date_format) if self.selected_date else ""
            self.date_entry.insert(0, val)
        if not self.allow_manual_input:
            self.date_entry.configure(state='disabled')

    def get_date(self):
        """
        Get the currently selected date as a string.

        Returns:
        - str: The date string in the format specified by self.date_format.
        """

        return self.date_entry.get()

    def get_range(self):
        """Return (start_str, end_str) if range_mode else (val, None)."""
        if self.range_mode:
            s = self.selected_start.strftime(self.date_format) if self.selected_start else None
            e = self.selected_end.strftime(self.date_format) if self.selected_end else None
            return s, e
        else:
            return self.get_date(), None

    def set_allow_manual_input(self, value):
        """
        Enable or disable manual date input.

        Parameters:
        - value (bool): If True, manual input in the date entry is allowed; otherwise, it is disabled.
        
        Allows the user to manually enter a date if set to True; otherwise, restricts input to selection via the calendar.
        """

        self.allow_manual_input = value
        if not value:
            self.date_entry.configure(state='disabled')
        else:
            self.date_entry.configure(state='normal')

    def set_allow_change_month(self, value):
        """
        Enable or disable change month.

        Parameters:
        - value (bool): If False, user cannot change month in the calendar.

        Allows the user to change month if set to True; otherwise, removes the arrows to change month.
        """

        self.allow_change_month = value

    def set_range_mode(self, value):
        self.range_mode = bool(value)

    def set_change_months(self, add_or_sub, value):
        """
        Add or subract number of months when opening the calendar.

        Parameters:
        - add_or_sub (str): Either "add" or "sub".
        - value (int): Number of months.

        Set a number of months to add or subract when opening the calendar.
        """

        if add_or_sub == "add":
            self.add_months = value
        elif add_or_sub == "sub":
            self.subtract_months = value
        else:
            raise ValueError("Invalid value for add_or_sub. Must be 'add' or 'sub'")
