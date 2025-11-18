"""
Tools View - Handles the Geometry Conversion Tools panel
"""
import customtkinter as ctk
import tkinter as tk
import os
import sys
from PIL import Image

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
        return None
    if widget is None:
        return None
    
    tooltip_instance = None
    try:
        # Check if widget still exists before creating tooltip
        if hasattr(widget, 'winfo_exists'):
            if not widget.winfo_exists():
                return None
        
        # Additional check: try to access widget property to ensure it's valid
        try:
            widget.cget('text')
        except (tk.TclError, AttributeError):
            # Widget is invalid or destroyed
            return None
        
        # Check if tooltip already exists for this widget to avoid duplicates
        if hasattr(widget, '_ctk_tooltips') and len(widget._ctk_tooltips) > 0:
            # Tooltip already exists, don't create another one
            return widget._ctk_tooltips[0]
        
        # Create tooltip with comprehensive error handling
        tooltip_instance = CTkToolTip(widget, message=message, delay=delay)
        
        # Store reference on widget to prevent garbage collection and track tooltips
        if not hasattr(widget, '_ctk_tooltips'):
            widget._ctk_tooltips = []
        widget._ctk_tooltips.append(tooltip_instance)
        
        return tooltip_instance
    except (tk.TclError, AttributeError, RuntimeError, Exception) as e:
        # CTkToolTip may not be compatible with CustomTkinter's scaling tracker
        # or widget may have been destroyed - silently ignore
        # Don't print error to avoid console spam
        return None

# Ensure project root is in sys.path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Tool system will be imported lazily to avoid circular imports
TOOLS_AVAILABLE = None
get_available_tools = None


class ToolsView:
    """Manages the Tools panel view"""
    
    def __init__(self, dashboard):
        """
        Initialize Tools View
        
        Args:
            dashboard: Reference to Dashboard instance
        """
        self.dashboard = dashboard
        
    def show(self):
        """Show tools view with left sidebar (tool list) and right panel (tool UI)"""
        # Load tools lazily on first access
        self._load_tools()
        
        if not TOOLS_AVAILABLE or len(self.dashboard.available_tools) == 0:
            # No tools available
            no_tools_label = ctk.CTkLabel(
                self.dashboard.content_frame,
                text="No tools available. Add tool modules to app/tools/ directory.",
                font=("Inter", 14),
                text_color="#666666"
            )
            no_tools_label.pack(expand=True)
            return
        
        # Create main container with split layout (matching Control panel style)
        main_container = ctk.CTkFrame(self.dashboard.content_frame, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Load tool30.png icon
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        icons_path = os.path.join(project_root, 'app', 'assets', 'icon')
        tool_icon_path = os.path.join(icons_path, 'tool30.png')
        tool_icon_image = None
        if os.path.exists(tool_icon_path):
            tool_icon_image = ctk.CTkImage(light_image=Image.open(tool_icon_path), size=(24, 24))
        
        # Left sidebar: Tool list (white card like Control panel)
        sidebar_width = 400
        sidebar = ctk.CTkFrame(
            main_container, 
            width=sidebar_width, 
            corner_radius=10,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF"
        )
        sidebar.pack(side="left", fill="y", padx=(0, 15))
        sidebar.pack_propagate(False)
        
        # Sidebar header (matching Control panel header style)
        sidebar_header = ctk.CTkFrame(sidebar, fg_color="#F8FAF9", corner_radius=9)
        sidebar_header.pack(fill="x", padx=1, pady=(1, 0))
        ctk.CTkLabel(
            sidebar_header,
            text="Available Tools",
            font=("Inter Bold", 14),
            bg_color="transparent"
        ).pack(pady=12, padx=15)
        
        # Scrollable tool list
        self.dashboard.tool_list_scroll = ctk.CTkScrollableFrame(sidebar, fg_color="transparent")
        self.dashboard.tool_list_scroll.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Store tool buttons and track selected tool/sub-tool
        self.dashboard.tool_buttons = {}
        self.dashboard.sub_tool_buttons = {}
        self.dashboard.selected_tool_button = None
        self.dashboard.selected_sub_tool_button = None
        self.dashboard.current_tool_class = None
        self.dashboard.current_sub_tools = {}
        
        # Create button for each tool
        for tool_name, tool_class in sorted(self.dashboard.available_tools.items()):
            tool_instance = tool_class()
            tool_icon = tool_instance.get_icon()
            tool_desc = tool_instance.get_description()
            sub_tools = tool_instance.get_sub_tools() if hasattr(tool_instance, 'get_sub_tools') else []
            
            # Store sub-tools for this tool
            self.dashboard.current_sub_tools[tool_name] = sub_tools
            
            # Create tool button with proper closure
            def make_tool_command(name, cls):
                return lambda: self.select_tool(name, cls)
            
            tool_btn = ctk.CTkButton(
                self.dashboard.tool_list_scroll,
                text=tool_name,
                image=tool_icon_image,
                font=("Inter", 14),
                fg_color="#E8F5F1",
                text_color="#333333",
                hover_color="#5BD7AA",
                height=45,
                anchor="w",
                command=make_tool_command(tool_name, tool_class),
                compound="left"
            )
            tool_btn.pack(fill="x", pady=3, padx=5)
            self.dashboard.tool_buttons[tool_name] = tool_btn
        
        # Right panel: Tool UI (white card like Control panel)
        right_panel = ctk.CTkFrame(
            main_container,
            corner_radius=10,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF"
        )
        right_panel.pack(side="left", fill="both", expand=True)
        
        # Right panel header (matching Control panel header style)
        self.dashboard.tool_header_frame = ctk.CTkFrame(right_panel, fg_color="#F8FAF9", corner_radius=9)
        self.dashboard.tool_header_frame.pack(fill="x", padx=1, pady=(1, 0))
        self.dashboard.tool_header_label = ctk.CTkLabel(
            self.dashboard.tool_header_frame,
            text="Select a tool from the sidebar",
            font=("Inter Bold", 14),
            bg_color="transparent"
        )
        self.dashboard.tool_header_label.pack(pady=15, padx=20)
        
        # Map frame (above tool content, as subframe of right panel)
        try:
            from .map_widget import MapWidget
            self.dashboard.map_frame = MapWidget(right_panel, height=400)
            self.dashboard.map_frame.pack(fill="x", padx=1, pady=(0, 1))
            # Ensure the map widget has a fixed height and is visible
            try:
                self.dashboard.map_frame.configure(height=400)
            except:
                pass
        except Exception as e:
            print(f"Warning: Could not create map widget: {e}")
            import traceback
            traceback.print_exc()
            self.dashboard.map_frame = None
        
        # Tool content area (fills remaining right panel, transparent like Control panel)
        self.dashboard.tool_content_frame = ctk.CTkFrame(right_panel, fg_color="transparent")
        self.dashboard.tool_content_frame.pack(fill="both", expand=True)
        
        # Auto-select first tool if available
        if len(self.dashboard.available_tools) > 0:
            first_tool_name = sorted(self.dashboard.available_tools.keys())[0]
            first_tool_class = self.dashboard.available_tools[first_tool_name]
            self.select_tool(first_tool_name, first_tool_class)
    
    def select_tool(self, tool_name, tool_class):
        """Select and display a tool, or show its sub-tools if available"""
        # Update button states
        if hasattr(self.dashboard, 'selected_tool_button') and self.dashboard.selected_tool_button:
            try:
                self.dashboard.selected_tool_button.configure(fg_color="#E8F5F1", text_color="#333333")
            except:
                pass
        if hasattr(self.dashboard, 'selected_sub_tool_button') and self.dashboard.selected_sub_tool_button:
            try:
                self.dashboard.selected_sub_tool_button.configure(fg_color="#E8F5F1", text_color="#333333")
            except:
                pass
        
        # Clear sub-tool buttons and their tooltips
        for btn in list(self.dashboard.sub_tool_buttons.values()):
            try:
                # Clean up any tooltips attached to this button
                if hasattr(btn, '_ctk_tooltips'):
                    for tooltip in btn._ctk_tooltips:
                        try:
                            if hasattr(tooltip, 'destroy'):
                                tooltip.destroy()
                        except:
                            pass
                    btn._ctk_tooltips = []
                
                if btn.winfo_exists():
                    btn.destroy()
            except (tk.TclError, AttributeError, Exception):
                pass
        self.dashboard.sub_tool_buttons.clear()
        # Clear reference since buttons were destroyed
        if hasattr(self.dashboard, 'selected_sub_tool_button'):
            self.dashboard.selected_sub_tool_button = None
        
        # Highlight selected tool button
        if tool_name in self.dashboard.tool_buttons:
            self.dashboard.tool_buttons[tool_name].configure(fg_color="#5BD7AA", text_color="#FFFFFF")
            self.dashboard.selected_tool_button = self.dashboard.tool_buttons[tool_name]
        
        # Clear previous tool UI
        for widget in self.dashboard.tool_content_frame.winfo_children():
            widget.destroy()
        
        # Clear previous tool instance
        if self.dashboard.current_tool_instance:
            try:
                self.dashboard.current_tool_instance.on_deselected()
            except:
                pass
        
        self.dashboard.current_tool_class = tool_class
        self.dashboard.current_tool_name = tool_name  # Store tool name for sub-tool selection
        
        # Check if tool has sub-tools
        try:
            tool_instance = tool_class()
            if hasattr(tool_instance, 'set_project_path'):
                tool_instance.set_project_path(self.dashboard.project_path)
            # Provide map widget reference if available
            if hasattr(tool_instance, 'set_map_widget') and hasattr(self.dashboard, 'map_frame'):
                tool_instance.set_map_widget(self.dashboard.map_frame)
            
            sub_tools = tool_instance.get_sub_tools() if hasattr(tool_instance, 'get_sub_tools') else []
            
            if sub_tools and len(sub_tools) > 0:
                # Show sub-tools in left panel
                self._show_sub_tools(sub_tools, tool_instance)
                # Update header to show tool name
                # Load tool icon image for header
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
                icons_path = os.path.join(project_root, 'app', 'assets', 'icon')
                tool_icon_path = os.path.join(icons_path, 'tool30.png')
                header_tool_icon = None
                if os.path.exists(tool_icon_path):
                    header_tool_icon = ctk.CTkImage(light_image=Image.open(tool_icon_path), size=(24, 24))
                if header_tool_icon:
                    self.dashboard.tool_header_label.configure(text=tool_name, image=header_tool_icon, compound="left")
                else:
                    self.dashboard.tool_header_label.configure(text=tool_name)
            else:
                # No sub-tools, show tool UI directly
                self._show_tool_ui(tool_name, tool_instance)
        except Exception as e:
            error_label = ctk.CTkLabel(
                self.dashboard.tool_content_frame,
                text=f"Error loading tool: {str(e)}",
                font=("Inter", 14),
                text_color="#FF0000"
            )
            error_label.pack(expand=True, padx=20, pady=20)
            print(f"Error loading tool {tool_name}: {e}")
    
    def _show_sub_tools(self, sub_tools, tool_instance):
        """Display sub-tools in the left panel"""
        # Load tool icon image
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        icons_path = os.path.join(project_root, 'app', 'assets', 'icon')
        tool_icon_path = os.path.join(icons_path, 'tool30.png')
        tool_icon_image = None
        if os.path.exists(tool_icon_path):
            tool_icon_image = ctk.CTkImage(light_image=Image.open(tool_icon_path), size=(24, 24))
        
        # Create sub-tool buttons in the scrollable frame
        for sub_tool in sub_tools:
            sub_name = sub_tool.get('name', 'Unknown')
            sub_icon = sub_tool.get('icon', '🔧')
            sub_desc = sub_tool.get('description', '')
            
            def make_sub_tool_command(name):
                return lambda: self.select_sub_tool(name, tool_instance)
            
            sub_btn = ctk.CTkButton(
                self.dashboard.tool_list_scroll,
                text=f"  {sub_name}",
                image=tool_icon_image,
                font=("Inter", 14),
                fg_color="#F0F8F5",
                text_color="#333333",
                hover_color="#5BD7AA",
                height=40,
                anchor="w",
                command=make_sub_tool_command(sub_name),
                compound="left"
            )
            sub_btn.pack(fill="x", pady=2, padx=(20, 5))  # Indented
            self.dashboard.sub_tool_buttons[sub_name] = sub_btn
    
    def select_sub_tool(self, sub_tool_name, tool_instance=None):
        """Select and display a sub-tool"""
        # Update button states - check if button exists and is still valid
        if hasattr(self.dashboard, 'selected_sub_tool_button') and self.dashboard.selected_sub_tool_button:
            try:
                # Check if widget still exists by trying to access its winfo_exists
                if self.dashboard.selected_sub_tool_button.winfo_exists():
                    self.dashboard.selected_sub_tool_button.configure(fg_color="#F0F8F5", text_color="#333333")
            except tk.TclError:
                # Widget was destroyed, just ignore
                pass
            except Exception:
                # Any other error, ignore
                pass
        
        # Highlight selected sub-tool button
        if sub_tool_name in self.dashboard.sub_tool_buttons:
            self.dashboard.sub_tool_buttons[sub_tool_name].configure(
                fg_color="#5BD7AA", 
                text_color="#FFFFFF"
            )
            self.dashboard.selected_sub_tool_button = self.dashboard.sub_tool_buttons[sub_tool_name]
        
        # Clear previous tool UI
        for widget in self.dashboard.tool_content_frame.winfo_children():
            widget.destroy()
        
        # Get or create tool instance
        if tool_instance is None:
            if self.dashboard.current_tool_class:
                tool_instance = self.dashboard.current_tool_class()
                if hasattr(tool_instance, 'set_project_path'):
                    tool_instance.set_project_path(self.dashboard.project_path)
                # Provide map widget reference if available
                if hasattr(tool_instance, 'set_map_widget') and hasattr(self.dashboard, 'map_frame'):
                    tool_instance.set_map_widget(self.dashboard.map_frame)
            else:
                return
        
        # Show sub-tool UI
        self._show_tool_ui(None, tool_instance, sub_tool_name)
    
    def _show_tool_ui(self, tool_name, tool_instance, sub_tool_name=None):
        """Display the tool UI in the right panel"""
        try:
            # Create tool UI (with sub_tool_name if provided)
            tool_ui = tool_instance.create_ui(self.dashboard.tool_content_frame, sub_tool_name)
            tool_ui.pack(fill="both", expand=True)
            
            # Make map widget accessible to tool instance if it needs GeoJSON
            if hasattr(self.dashboard, 'map_frame') and self.dashboard.map_frame:
                if hasattr(tool_instance, 'set_map_widget'):
                    tool_instance.set_map_widget(self.dashboard.map_frame)
            
            # Load tool icon image for header
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
            icons_path = os.path.join(project_root, 'app', 'assets', 'icon')
            tool_icon_path = os.path.join(icons_path, 'tool30.png')
            header_tool_icon = None
            if os.path.exists(tool_icon_path):
                header_tool_icon = ctk.CTkImage(light_image=Image.open(tool_icon_path), size=(24, 24))
            
            # Update header - show only tool name (sub-tool name if available, otherwise main tool name)
            if sub_tool_name:
                if header_tool_icon:
                    self.dashboard.tool_header_label.configure(text=sub_tool_name, image=header_tool_icon, compound="left")
                else:
                    self.dashboard.tool_header_label.configure(text=sub_tool_name)
            else:
                display_name = tool_name if tool_name else self.dashboard.current_tool_name
                if header_tool_icon:
                    self.dashboard.tool_header_label.configure(text=display_name, image=header_tool_icon, compound="left")
                else:
                    self.dashboard.tool_header_label.configure(text=display_name)
            
            # Store tool instance
            self.dashboard.current_tool_instance = tool_instance
            if tool_name:
                self.dashboard.current_tool_name = tool_name
            
            # Call on_selected callback
            try:
                tool_instance.on_selected()
            except:
                pass
        except Exception as e:
            error_label = ctk.CTkLabel(
                self.dashboard.tool_content_frame,
                text=f"Error creating tool UI: {str(e)}",
                font=("Inter", 14),
                text_color="#FF0000"
            )
            error_label.pack(expand=True, padx=20, pady=20)
            print(f"Error creating tool UI: {e}")
    
    def _load_tools(self):
        """Lazily load the tools system to avoid circular imports"""
        global TOOLS_AVAILABLE, get_available_tools
        
        if self.dashboard._tools_loaded:
            return
        
        if TOOLS_AVAILABLE is None:
            global get_available_tools
            try:
                # Ensure project root is in sys.path (re-check in case it wasn't set at module load)
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
                if project_root not in sys.path:
                    sys.path.insert(0, project_root)
                
                # Import the tools module directly
                import app.tools as tools_module
                
                # Check if the module has the function
                if not hasattr(tools_module, 'get_available_tools'):
                    raise ImportError("app.tools module does not have 'get_available_tools' function")
                
                get_available_tools = tools_module.get_available_tools
                
                # Verify the function was imported
                if get_available_tools is None or not callable(get_available_tools):
                    raise ImportError("get_available_tools is not callable or not found in app.tools")
                
                TOOLS_AVAILABLE = True
            except Exception as e:
                print(f"Warning: Tools system not available: {e}")
                print(f"Project root: {os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))}")
                print(f"Sys.path (first 3): {sys.path[:3]}")
                import traceback
                traceback.print_exc()
                TOOLS_AVAILABLE = False
                get_available_tools = None
        
        if TOOLS_AVAILABLE and get_available_tools:
            try:
                self.dashboard.available_tools = get_available_tools()
            except Exception as e:
                print(f"Error loading tools: {e}")
                import traceback
                traceback.print_exc()
                self.dashboard.available_tools = {}
        
        self.dashboard._tools_loaded = True
    
    def switch_to(self):
        """Switch to tools view"""
        if self.dashboard.current_view == "tools":
            # Already in tools view, just update button state
            self.dashboard._update_top_button_states()
            return
        else:
            self.dashboard.current_view = "tools"
            self.dashboard._update_top_button_states()
            self.dashboard.clear_content()
            self.show()

