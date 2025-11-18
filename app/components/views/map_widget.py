"""
Map Widget for Geometry Tools View
Supports drawing bbox, polygon, line, and adding markers using tkintermapview
"""
import customtkinter as ctk
import tkinter as tk
import os
import sys
import json
from PIL import Image

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    # Import from local app/modules/tkintermapview
    from app.modules import tkintermapview
    MAPVIEW_AVAILABLE = True
except ImportError:
    # Fallback to package installation
    try:
        import tkintermapview
        MAPVIEW_AVAILABLE = True
    except ImportError:
        MAPVIEW_AVAILABLE = False
        print("Warning: tkintermapview not available in app/modules or as installed package")


class MapWidget(ctk.CTkFrame):
    """Interactive map widget with drawing capabilities"""
    
    def __init__(self, parent, height=400, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.height = height
        self.map_widget = None
        
        # Configure frame appearance and ensure visibility
        self.configure(fg_color="#FFFFFF", height=height)
        
        # Store drawn features
        self.drawn_features = {
            'bbox': [],
            'polygon': [],
            'line': [],
            'markers': []
        }
        
        # Store GeoJSON strings for drawn features
        self.geojson_data = {
            'bbox': [],
            'polygon': [],
            'line': [],
            'markers': [],
            'all': []  # Combined GeoJSON FeatureCollection
        }
        
        # Store references to drawn map elements
        self.map_markers = []
        self.map_polygons = []
        self.map_paths = []
        self.map_rectangles = []
        
        # Current drawing mode
        self.drawing_mode = None  # 'marker', 'polygon', 'path', 'rectangle'
        self.current_polygon_points = []
        self.current_path_points = []
        self.temp_polygon = None
        self.temp_polygon_path = None  # Path connecting polygon points sequentially
        self.temp_path = None
        self.temp_rectangle = None
        self.rectangle_start_pos = None
        
        # Tool button references (initialized in _create_ui)
        self.marker_btn = None
        self.polygon_btn = None
        self.path_btn = None
        self.rect_btn = None
        # Temporary markers for polygon/path/rectangle vertices (blue points for polygon, red for path, orange for rectangle)
        self.temp_polygon_markers = []  # Blue point markers at each polygon vertex (canvas circles)
        self.temp_path_markers = []  # Red point markers at each path vertex
        self.temp_rectangle_markers = []  # Canvas circles for rectangle vertices (during drawing only)
        self.rectangle_corners = []  # Store rectangle corners when complete
        # Preview line/path that follows mouse cursor
        self.preview_line = None  # Preview line from last point to mouse cursor
        self.preview_path = None  # Preview path from last point to mouse cursor
        
        # Map state tracking for vertex marker updates
        self.last_map_state = None
        
        # Track double-click to prevent adding duplicate point
        self.last_click_time = 0
        self.pending_double_click = False
        
        # Callback function called when features are drawn/updated
        self.on_feature_drawn_callback = None
        
        # Basemap selection is now handled by tkintermapview widget
        
        # Initialize map
        self._create_ui()
    
    
    def _get_canvas_position(self, lat, lng):
        """Convert lat/lng coordinates to canvas x,y coordinates"""
        if not self.map_widget:
            return None, None
        
        try:
            # Use the map widget's method to convert coordinates
            # This is similar to how markers do it internally
            from app.modules.tkintermapview.utility_functions import decimal_to_osm
            
            tile_position = decimal_to_osm(lat, lng, round(self.map_widget.zoom))
            
            widget_tile_width = self.map_widget.lower_right_tile_pos[0] - self.map_widget.upper_left_tile_pos[0]
            widget_tile_height = self.map_widget.lower_right_tile_pos[1] - self.map_widget.upper_left_tile_pos[1]
            
            canvas_pos_x = ((tile_position[0] - self.map_widget.upper_left_tile_pos[0]) / widget_tile_width) * self.map_widget.width
            canvas_pos_y = ((tile_position[1] - self.map_widget.upper_left_tile_pos[1]) / widget_tile_height) * self.map_widget.height
            
            return canvas_pos_x, canvas_pos_y
        except Exception as e:
            print(f"Error converting to canvas position: {e}")
            return None, None
    
    def _point_to_geojson(self, lat, lng):
        """Convert a point to GeoJSON"""
        return {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [lng, lat]
            },
            "properties": {}
        }
    
    def _polygon_to_geojson(self, points):
        """Convert polygon points to GeoJSON"""
        # points are tuples (lat, lng)
        coords = [[lng, lat] for lat, lng in points]
        # Close the polygon if not already closed
        if len(coords) > 0 and coords[0] != coords[-1]:
            coords.append(coords[0])
        return {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coords]
            },
            "properties": {}
        }
    
    def _path_to_geojson(self, points):
        """Convert path points to GeoJSON LineString"""
        # points are tuples (lat, lng)
        coords = [[lng, lat] for lat, lng in points]
        return {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": coords
            },
            "properties": {}
        }
    
    def _bbox_to_geojson(self, corner1, corner2):
        """Convert bounding box corners to GeoJSON Polygon"""
        # corners are tuples (lat, lng)
        lat1, lng1 = corner1
        lat2, lng2 = corner2
        min_lng = min(lng1, lng2)
        max_lng = max(lng1, lng2)
        min_lat = min(lat1, lat2)
        max_lat = max(lat1, lat2)
        
        coords = [
            [min_lng, min_lat],
            [max_lng, min_lat],
            [max_lng, max_lat],
            [min_lng, max_lat],
            [min_lng, min_lat]  # Close the polygon
        ]
        return {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coords]
            },
            "properties": {}
        }
    
    def _add_feature_to_geojson(self, geojson_feature, feature_type):
        """Add a feature to the GeoJSON data storage"""
        self.geojson_data[feature_type].append(geojson_feature)
        self.geojson_data['all'].append(geojson_feature)
        
        # Call callback if set
        if self.on_feature_drawn_callback:
            try:
                self.on_feature_drawn_callback(json.dumps(geojson_feature), feature_type)
            except:
                pass
    
    def set_feature_drawn_callback(self, callback):
        """Set a callback function to be called when features are drawn
        
        Args:
            callback: Function that takes (geojson_str, feature_type) as arguments
        """
        self.on_feature_drawn_callback = callback
    
    def _create_ui(self):
        """Create the map UI with controls"""
        # Map controls frame
        controls_frame = ctk.CTkFrame(self, fg_color="#F8FAF9", height=40)
        controls_frame.pack(fill="x", padx=1, pady=(1, 0))
        controls_frame.pack_propagate(False)
        
        # Title
        title_label = ctk.CTkLabel(
            controls_frame,
            text="Map",
            font=("Inter Bold", 14),
            bg_color="transparent"
        )
        title_label.pack(side="left", padx=15, pady=10)
        
        # Control buttons frame
        btn_frame = ctk.CTkFrame(controls_frame, fg_color="transparent")
        btn_frame.pack(side="right", padx=10, pady=5)
        
        # Drawing mode buttons
        draw_btn_frame = ctk.CTkFrame(controls_frame, fg_color="transparent")
        draw_btn_frame.pack(side="left", padx=10, pady=5)
        
        # Load icon images
        icons_path = os.path.join(project_root, 'app', 'assets', 'icon')
        marker_icon_path = os.path.join(icons_path, 'marker96.png')
        polygon_icon_path = os.path.join(icons_path, 'polygon90.png')
        line_icon_path = os.path.join(icons_path, 'line100.png')
        rectangle_icon_path = os.path.join(icons_path, 'rectangle96.png')
        clear_icon_path = os.path.join(icons_path, 'clear96.png')
        
        # Marker button (icon only)
        marker_icon = None
        if os.path.exists(marker_icon_path):
            marker_icon = ctk.CTkImage(light_image=Image.open(marker_icon_path), size=(24, 24))
        self.marker_btn = ctk.CTkButton(
            draw_btn_frame,
            text="",
            image=marker_icon,
            width=32,
            height=32,
            fg_color="#E0E0E0",
            hover_color="#D0D0D0",
            command=lambda: self._set_drawing_mode('marker')
        )
        self.marker_btn.pack(side="left", padx=2)
        
        # Polygon button (icon only)
        polygon_icon = None
        if os.path.exists(polygon_icon_path):
            polygon_icon = ctk.CTkImage(light_image=Image.open(polygon_icon_path), size=(24, 24))
        self.polygon_btn = ctk.CTkButton(
            draw_btn_frame,
            text="",
            image=polygon_icon,
            width=32,
            height=32,
            fg_color="#E0E0E0",
            hover_color="#D0D0D0",
            command=lambda: self._set_drawing_mode('polygon')
        )
        self.polygon_btn.pack(side="left", padx=2)
        
        # Path/Line button (icon only)
        line_icon = None
        if os.path.exists(line_icon_path):
            line_icon = ctk.CTkImage(light_image=Image.open(line_icon_path), size=(24, 24))
        self.path_btn = ctk.CTkButton(
            draw_btn_frame,
            text="",
            image=line_icon,
            width=32,
            height=32,
            fg_color="#E0E0E0",
            hover_color="#D0D0D0",
            command=lambda: self._set_drawing_mode('path')
        )
        self.path_btn.pack(side="left", padx=2)
        
        # Rectangle/BBox button (icon only)
        rectangle_icon = None
        if os.path.exists(rectangle_icon_path):
            rectangle_icon = ctk.CTkImage(light_image=Image.open(rectangle_icon_path), size=(24, 24))
        self.rect_btn = ctk.CTkButton(
            draw_btn_frame,
            text="",
            image=rectangle_icon,
            width=32,
            height=32,
            fg_color="#E0E0E0",
            hover_color="#D0D0D0",
            command=lambda: self._set_drawing_mode('rectangle')
        )
        self.rect_btn.pack(side="left", padx=2)
        
        # Clear button (icon only)
        clear_icon = None
        if os.path.exists(clear_icon_path):
            clear_icon = ctk.CTkImage(light_image=Image.open(clear_icon_path), size=(24, 24))
        clear_btn = ctk.CTkButton(
            btn_frame,
            text="",
            image=clear_icon,
            width=32,
            height=32,
            fg_color="#DD5353",
            hover_color="#C04444",
            command=self.clear_all_features
        )
        clear_btn.pack(side="left", padx=2)
        
        # Map display area
        if MAPVIEW_AVAILABLE:
            self._create_map_widget()
        else:
            # Fallback: show message if tkintermapview not available
            error_label = ctk.CTkLabel(
                self,
                text="Map unavailable. Please install tkintermapview: pip install tkintermapview",
                font=("Inter", 12),
                text_color="#FF0000"
            )
            error_label.pack(expand=True, pady=50)
    
    def _create_map_widget(self):
        """Create tkintermapview widget"""
        if not MAPVIEW_AVAILABLE:
            return
        
        map_height = max(self.height - 50, 350)  # Subtract controls height
        
        # Create a regular Tkinter frame for the map (tkintermapview works better with tk.Frame)
        map_container = tk.Frame(self, bg="#FFFFFF")
        map_container.pack(fill="both", expand=True, padx=1, pady=(0, 1))
        
        try:
            # Create the map widget - set tile server to CartoDB Positron-like appearance
            # Using OpenStreetMap as default (can be changed to other providers)
            self.map_widget = tkintermapview.TkinterMapView(
                map_container,
                width=self.winfo_width() if self.winfo_width() > 1 else 800,
                height=map_height,
                corner_radius=0
            )
            
            # Set map position (center of world)
            self.map_widget.set_position(20.0, 0.0)
            self.map_widget.set_zoom(2)
            
            # Set tile server - using CartoDB Positron (light, neutral basemap)
            # Basemap is now managed by tkintermapview widget with built-in button
            self.map_widget.set_tile_server(self.map_widget.basemap_options["CartoDB Positron"])
            
            self.map_widget.pack(fill="both", expand=True)
            
            # Override right-click to use CustomTkinter-styled menu
            # Store original right-click menu commands
            self.right_click_commands = [
                {"label": "Add Marker", "command": self._on_right_click_add_marker, "pass_coords": True},
                {"label": "Finish Polygon", "command": self._finish_current_polygon, "pass_coords": False},
                {"label": "Finish Path", "command": self._finish_current_path, "pass_coords": False}
            ]
            
            # Unbind tkintermapview's default right-click handler and use our custom menu
            # We need to do this after the map widget is fully initialized
            self.after(100, self._setup_custom_right_click_menu)
            
            # Bind left click for drawing
            self.map_widget.add_left_click_map_command(self._on_map_click)
            
            # Bind double-click to finish polygon drawing
            self.map_widget.canvas.bind("<Double-Button-1>", self._on_map_double_click)
            
            # Hook into map move/zoom events to update vertex markers
            self._setup_map_update_hooks()
            
            # Set up custom basemap menu (CustomTkinter styled)
            self.map_widget.set_basemap_menu_callback(self._show_custom_basemap_menu)
            
            print("Map widget created successfully using tkintermapview")
        except Exception as e:
            print(f"Error creating map widget: {e}")
            import traceback
            traceback.print_exc()
    
    def _set_drawing_mode(self, mode):
        """Set the drawing mode"""
        self.drawing_mode = mode
        print(f"Drawing mode set to: {mode}")
        
        # Reset temporary shapes
        self._clear_temp_shapes()
        self.current_polygon_points = []
        self.current_path_points = []
        self.rectangle_start_pos = None
        self.rectangle_corners = []
        
        # Update button highlights to show active tool
        self._update_tool_button_states(mode)
        
        # Setup mouse tracking for preview lines if in polygon, path, or rectangle mode
        if mode in ['polygon', 'path', 'rectangle']:
            self._setup_mouse_tracking()
        else:
            self._remove_mouse_tracking()
    
    def _update_tool_button_states(self, active_mode):
        """Update tool button colors to highlight the active drawing mode
        
        Args:
            active_mode: 'marker', 'polygon', 'path', 'rectangle', or None (no tool active)
        """
        # Default inactive state
        inactive_color = "#E0E0E0"
        inactive_hover = "#D0D0D0"
        # Active state
        active_color = "#5BD7AA"
        active_hover = "#4AC39A"
        
        # Update all buttons
        buttons = {
            'marker': self.marker_btn,
            'polygon': self.polygon_btn,
            'path': self.path_btn,
            'rectangle': self.rect_btn
        }
        
        for mode, btn in buttons.items():
            if btn:
                try:
                    if active_mode is not None and mode == active_mode:
                        btn.configure(fg_color=active_color, hover_color=active_hover)
                    else:
                        btn.configure(fg_color=inactive_color, hover_color=inactive_hover)
                except:
                    pass
    
    def _clear_temp_shapes(self):
        """Clear temporary drawing shapes and markers"""
        if self.temp_polygon:
            try:
                self.map_widget.delete(self.temp_polygon)
            except:
                pass
            self.temp_polygon = None
        
        if self.temp_polygon_path:
            try:
                self.map_widget.delete(self.temp_polygon_path)
            except:
                pass
            self.temp_polygon_path = None
        
        if self.temp_path:
            try:
                self.map_widget.delete(self.temp_path)
            except:
                pass
            self.temp_path = None
        
        if self.temp_rectangle:
            try:
                self.map_widget.delete(self.temp_rectangle)
            except:
                pass
            self.temp_rectangle = None
        
        # Clear temporary polygon markers
        for marker in self.temp_polygon_markers:
            try:
                if isinstance(marker, tuple) and marker[0] == 'canvas_circle':
                    # Delete canvas circle directly
                    _, circle_id, _ = marker
                    self.map_widget.canvas.delete(circle_id)
                else:
                    # Delete marker object (old format)
                    self.map_widget.delete(marker)
            except:
                pass
        self.temp_polygon_markers = []
        
        # Clear temporary path markers
        for marker in self.temp_path_markers:
            try:
                self.map_widget.delete(marker)
            except:
                pass
        self.temp_path_markers = []
        
        # Clear temporary rectangle markers
        for marker in self.temp_rectangle_markers:
            try:
                if isinstance(marker, tuple) and marker[0] == 'canvas_circle':
                    # Delete canvas circle directly
                    _, circle_id, _ = marker
                    self.map_widget.canvas.delete(circle_id)
                else:
                    # Delete marker object (old format)
                    self.map_widget.delete(marker)
            except:
                pass
        self.temp_rectangle_markers = []
        
        # Clear preview lines
        if self.preview_line:
            try:
                self.map_widget.delete(self.preview_line)
            except:
                pass
            self.preview_line = None
        
        if self.preview_path:
            try:
                self.map_widget.delete(self.preview_path)
            except:
                pass
            self.preview_path = None
    
    def _setup_mouse_tracking(self):
        """Setup mouse move tracking for preview lines"""
        if not self.map_widget:
            return
        
        # Bind mouse motion to canvas (tkintermapview uses underlying canvas)
        try:
            # Get the underlying canvas widget
            canvas = self.map_widget.canvas
            if canvas:
                canvas.bind("<Motion>", self._on_mouse_move)
        except AttributeError:
            # If canvas is not directly accessible, try alternative approach
            try:
                # tkintermapview might expose the canvas differently
                self.map_widget.canvas.bind("<Motion>", self._on_mouse_move)
            except:
                pass
    
    def _remove_mouse_tracking(self):
        """Remove mouse move tracking"""
        if not self.map_widget:
            return
        
        try:
            canvas = self.map_widget.canvas
            if canvas:
                canvas.unbind("<Motion>")
        except AttributeError:
            try:
                self.map_widget.canvas.unbind("<Motion>")
            except:
                pass
    
    def _on_mouse_move(self, event):
        """Handle mouse movement to update preview line"""
        if not self.map_widget or not self.drawing_mode:
            return
        
        try:
            # Convert screen coordinates to map coordinates using tkintermapview method
            x, y = event.x, event.y
            lat, lng = self.map_widget.convert_canvas_coords_to_decimal_coords(x, y)
            
            if self.drawing_mode == 'polygon' and len(self.current_polygon_points) > 0:
                # Update preview line from last polygon point to mouse cursor
                last_point = self.current_polygon_points[-1]
                preview_points = [last_point, (lat, lng)]
                
                # Delete old preview line
                if self.preview_line:
                    try:
                        self.map_widget.delete(self.preview_line)
                    except:
                        pass
                
                # Create new preview line
                try:
                    self.preview_line = self.map_widget.set_path(
                        preview_points,
                        color="blue",
                        width=2
                    )
                except:
                    pass
                    
            elif self.drawing_mode == 'path' and len(self.current_path_points) > 0:
                # Update preview line from last path point to mouse cursor
                last_point = self.current_path_points[-1]
                preview_points = [last_point, (lat, lng)]
                
                # Delete old preview path
                if self.preview_path:
                    try:
                        self.map_widget.delete(self.preview_path)
                    except:
                        pass
                
                # Create new preview path
                try:
                    self.preview_path = self.map_widget.set_path(
                        preview_points,
                        color="red",
                        width=2
                    )
                except:
                    pass
                    
            elif self.drawing_mode == 'rectangle' and self.rectangle_start_pos is not None:
                # Update preview rectangle from start position to mouse cursor
                start_lat, start_lng = self.rectangle_start_pos
                end_lat, end_lng = lat, lng
                
                # Calculate rectangle corners
                corners = [
                    (start_lat, start_lng),  # Top-left
                    (start_lat, end_lng),    # Top-right
                    (end_lat, end_lng),      # Bottom-right
                    (end_lat, start_lng)     # Bottom-left
                ]
                
                # Delete old preview rectangle
                if self.temp_rectangle:
                    try:
                        self.map_widget.delete(self.temp_rectangle)
                    except:
                        pass
                
                # Create new preview rectangle
                try:
                    self.temp_rectangle = self.map_widget.set_polygon(
                        corners,
                        fill_color="yellow",
                        outline_color="orange",
                        border_width=2
                    )
                except:
                    pass
        except Exception:
            # Silently ignore errors in mouse tracking
            pass
    
    def _on_map_click(self, coords):
        """Handle map click events for drawing"""
        if not self.map_widget or not self.drawing_mode:
            return
        
        # For polygon mode, check if this might be part of a double-click
        # If we just finished handling a double-click, skip adding this point
        if self.drawing_mode == 'polygon' and self.pending_double_click:
            self.pending_double_click = False
            return
        
        lat, lng = coords
        
        if self.drawing_mode == 'marker':
            self._add_marker(lat, lng)
        elif self.drawing_mode == 'polygon':
            self._add_polygon_point(lat, lng)
        elif self.drawing_mode == 'path':
            self._add_path_point(lat, lng)
        elif self.drawing_mode == 'rectangle':
            self._handle_rectangle_click(lat, lng)
    
    def _on_map_double_click(self, event):
        """Handle double-click to finish polygon drawing"""
        if not self.map_widget or not self.drawing_mode:
            return
        
        # Only handle double-click for polygon drawing mode
        if self.drawing_mode == 'polygon' and len(self.current_polygon_points) >= 3:
            # Mark that we're handling a double-click to prevent the second click from adding a point
            self.pending_double_click = True
            
            # Remove the last point if it was just added by the second click of the double-click
            # (Double-click fires after both clicks, so the second click may have added a point)
            if len(self.current_polygon_points) > 0:
                # Remove the last added point and its marker
                self.current_polygon_points.pop()
                if self.temp_polygon_markers:
                    last_marker = self.temp_polygon_markers.pop()
                    try:
                        if isinstance(last_marker, tuple) and last_marker[0] == 'canvas_circle':
                            _, circle_id, _ = last_marker
                            self.map_widget.canvas.delete(circle_id)
                    except:
                        pass
                
                # Update temporary polygon shapes (path and filled polygon)
                # Remove and recreate path if there are still 2+ points
                if len(self.current_polygon_points) >= 2:
                    if self.temp_polygon_path:
                        try:
                            self.map_widget.delete(self.temp_polygon_path)
                        except:
                            pass
                        path_points = list(self.current_polygon_points)
                        try:
                            self.temp_polygon_path = self.map_widget.set_path(
                                path_points,
                                color="blue",
                                width=2
                            )
                        except:
                            pass
                
                # Remove and recreate filled polygon if there are still 3+ points
                if len(self.current_polygon_points) >= 3:
                    if self.temp_polygon:
                        try:
                            self.map_widget.delete(self.temp_polygon)
                        except:
                            pass
                        polygon_points = list(self.current_polygon_points)
                        try:
                            self.temp_polygon = self.map_widget.set_polygon(
                                polygon_points,
                                fill_color="#87CEEB",
                                outline_color="blue",
                                border_width=2,
                                command=self._finish_polygon
                            )
                        except:
                            pass
                elif self.temp_polygon:
                    # Remove polygon if less than 3 points
                    try:
                        self.map_widget.delete(self.temp_polygon)
                    except:
                        pass
                    self.temp_polygon = None
            
            # Finish the current polygon
            self._finish_current_polygon()
    
    def _setup_map_update_hooks(self):
        """Setup hooks to update vertex markers when map moves/zooms"""
        if not self.map_widget:
            return
        
        # Store last map state to detect changes (as tuple for efficient comparison)
        self.last_map_state = (
            self.map_widget.upper_left_tile_pos,
            self.map_widget.lower_right_tile_pos,
            round(self.map_widget.zoom)
        )
        
        # Periodically check for map updates and redraw markers
        self._check_map_updates()
    
    def _check_map_updates(self):
        """Check if map has moved/zoomed and update vertex markers"""
        if not self.map_widget:
            return
        
        try:
            current_state = (
                self.map_widget.upper_left_tile_pos,
                self.map_widget.lower_right_tile_pos,
                round(self.map_widget.zoom)
            )
            
            # Check if map state changed (or if this is first check)
            if self.last_map_state is None or current_state != self.last_map_state:
                # Map moved or zoomed - redraw vertex markers
                self._redraw_vertex_markers()
                self.last_map_state = current_state
        except Exception as e:
            pass  # Silently ignore errors
        
        # Check again after 100ms
        self.after(100, self._check_map_updates)
    
    def _redraw_vertex_markers(self):
        """Redraw all vertex markers based on their stored lat/lng coordinates"""
        if not self.map_widget:
            return
        
        # Redraw polygon vertex markers (canvas circles that need manual updating)
        for i, marker in enumerate(self.temp_polygon_markers):
            if isinstance(marker, tuple) and marker[0] == 'canvas_circle':
                _, circle_id, (lat, lng) = marker
                try:
                    canvas_x, canvas_y = self._get_canvas_position(lat, lng)
                    if canvas_x is not None and canvas_y is not None:
                        point_radius = 4
                        self.map_widget.canvas.coords(
                            circle_id,
                            canvas_x - point_radius, canvas_y - point_radius,
                            canvas_x + point_radius, canvas_y + point_radius
                        )
                except Exception:
                    pass
        
        # Note: Rectangle (bbox) is converted to polygon after drawing - no vertex markers shown
    
    def _show_custom_basemap_menu(self, button_x, button_y):
        """Show CustomTkinter-styled basemap selection menu"""
        # Destroy any existing basemap menu
        if hasattr(self, '_basemap_menu_window') and self._basemap_menu_window:
            try:
                self._basemap_menu_window.destroy()
            except:
                pass
        
        # Calculate menu position first (before creating window)
        # button_x and button_y are already in absolute screen coordinates
        menu_width = 180
        menu_x = button_x - menu_width - 5  # 5px gap to the left of button
        menu_y = button_y  # Align top with button top
        
        # Create CustomTkinter-styled menu window
        # For multi-monitor support, create with root window as parent
        root_window = self.winfo_toplevel()
        menu_window = ctk.CTkToplevel(root_window)
        menu_window.overrideredirect(True)
        menu_window.attributes("-topmost", True)
        menu_window.configure(fg_color="#FFFFFF")
        
        # Set initial position immediately to ensure correct monitor context
        # Use a temporary size first, then update after content is packed
        menu_window.geometry(f"1x1+{int(menu_x)}+{int(menu_y)}")
        menu_window.update_idletasks()
        
        # Menu container
        menu_frame = ctk.CTkFrame(
            menu_window,
            corner_radius=6,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF"
        )
        menu_frame.pack(fill="both", expand=True, padx=0, pady=0)
        
        # Set fixed width (compact)
        menu_frame.configure(width=180)
        menu_frame.pack_propagate(False)
        
        # Title
        title_label = ctk.CTkLabel(
            menu_frame,
            text="Basemap",
            font=("Inter Bold", 11),
            text_color="#333333",
            fg_color="transparent"
        )
        title_label.pack(fill="x", padx=8, pady=(8, 4))
        
        # Separator
        separator = ctk.CTkFrame(menu_frame, height=1, fg_color="#E0ECE9")
        separator.pack(fill="x", padx=6, pady=2)
        
        # Basemap options
        for basemap_name in self.map_widget.basemap_options.keys():
            def make_command(name=basemap_name):
                return lambda: self._change_basemap(name, menu_window)
            
            # Highlight current basemap
            if basemap_name == self.map_widget.current_basemap:
                btn_fg = "#5BD7AA"
                btn_hover = "#4AC39A"
                btn_text = f"✓ {basemap_name}"
                btn_text_color = "#FFFFFF"
            else:
                btn_fg = "transparent"
                btn_hover = "#F0F0F0"
                btn_text = basemap_name
                btn_text_color = "#333333"
            
            btn = ctk.CTkButton(
                menu_frame,
                text=btn_text,
                font=("Inter", 10),
                height=26,
                fg_color=btn_fg,
                hover_color=btn_hover,
                text_color=btn_text_color,
                anchor="w",
                command=make_command()
            )
            btn.pack(fill="x", padx=4, pady=1)
        
        # Update menu size and final position
        menu_window.update_idletasks()
        menu_height = menu_frame.winfo_reqheight()
        
        # Update to final size and position (menu_x and menu_y already calculated above)
        menu_window.geometry(f"{menu_width}x{menu_height}+{int(menu_x)}+{int(menu_y)}")
        menu_window.update_idletasks()
        
        # Close menu when clicking outside
        def close_on_focus_out(event):
            if event.widget == menu_window or str(event.widget).startswith(str(menu_window)):
                return
            try:
                menu_window.destroy()
            except:
                pass
            self._basemap_menu_window = None
        
        def close_on_map_click(event):
            """Close menu when clicking on the map"""
            try:
                menu_window.destroy()
            except:
                pass
            self._basemap_menu_window = None
        
        menu_window.bind("<FocusOut>", close_on_focus_out)
        menu_window.bind("<Escape>", lambda e: (menu_window.destroy(), setattr(self, '_basemap_menu_window', None)))
        
        # Bind map canvas click to close menu (but check it's not the basemap button)
        if self.map_widget:
            def handle_map_click(event):
                # Check if click was on basemap button (within button bounds)
                button_x = self.map_widget.width - 50
                button_y = self.map_widget.height - 50
                button_size = 32
                
                # Convert canvas coords to widget coords
                canvas_x = event.x
                canvas_y = event.y
                
                # If click is outside basemap button area, close menu
                if not (button_x <= canvas_x <= button_x + button_size and 
                        button_y <= canvas_y <= button_y + button_size):
                    close_on_map_click(event)
            
            # Bind to canvas click with low priority (after other handlers)
            self.map_widget.canvas.bind("<Button-1>", handle_map_click, add="+")
            
            # Store the handler so we can unbind it later
            menu_window._map_click_handler = handle_map_click
        
        self._basemap_menu_window = menu_window
        
        # Unbind handler when menu is destroyed
        def on_menu_destroy():
            if hasattr(menu_window, '_map_click_handler') and self.map_widget:
                try:
                    self.map_widget.canvas.unbind("<Button-1>", menu_window._map_click_handler)
                except:
                    pass
        
        menu_window.bind("<Destroy>", lambda e: on_menu_destroy())
    
    def _change_basemap(self, basemap_name, menu_window):
        """Change the basemap"""
        if basemap_name == self.map_widget.current_basemap:
            # Already selected
            menu_window.destroy()
            self._basemap_menu_window = None
            return
        
        # Update current basemap
        self.map_widget.current_basemap = basemap_name
        
        # Change tile server
        if self.map_widget and basemap_name in self.map_widget.basemap_options:
            self.map_widget.set_tile_server(self.map_widget.basemap_options[basemap_name])
        
        # Close menu
        menu_window.destroy()
        self._basemap_menu_window = None
    
    def _setup_custom_right_click_menu(self):
        """Setup custom right-click menu by overriding tkintermapview's default handler"""
        if not self.map_widget:
            return
        
        # Unbind tkintermapview's default right-click handlers
        self.map_widget.canvas.unbind("<Button-3>")
        self.map_widget.canvas.unbind("<Button-2>")
        
        # Bind our custom handler
        self.map_widget.canvas.bind("<Button-3>", self._on_right_click_custom_menu, add="+")  # Right-click
        if sys.platform == "darwin":
            self.map_widget.canvas.bind("<Button-2>", self._on_right_click_custom_menu, add="+")  # Control+click on Mac
    
    def _on_right_click_custom_menu(self, event):
        """Handle right-click to show CustomTkinter-styled context menu"""
        # Stop event propagation to prevent default tkintermapview menu
        # Return "break" to prevent other handlers from executing
        
        # Get coordinates from click position
        coordinate_mouse_pos = self.map_widget.convert_canvas_coords_to_decimal_coords(event.x, event.y)
        lat, lng = coordinate_mouse_pos
        
        # Destroy any existing menu
        if hasattr(self, '_context_menu') and self._context_menu:
            try:
                self._context_menu.destroy()
            except:
                pass
        
        # Create CustomTkinter-styled menu window
        menu_window = ctk.CTkToplevel(self)
        menu_window.overrideredirect(True)  # Remove window decorations
        menu_window.attributes("-topmost", True)  # Keep on top
        menu_window.configure(fg_color="#FFFFFF")
        
        # Calculate menu position (screen coordinates)
        menu_window.update_idletasks()
        root_x = self.winfo_rootx()
        root_y = self.winfo_rooty()
        canvas_x = self.map_widget.canvas.winfo_x()
        canvas_y = self.map_widget.canvas.winfo_y()
        
        menu_x = root_x + canvas_x + event.x
        menu_y = root_y + canvas_y + event.y
        
        # Menu container with rounded corners (more compact)
        menu_frame = ctk.CTkFrame(
            menu_window,
            corner_radius=6,
            border_width=1,
            border_color="#E0ECE9",
            fg_color="#FFFFFF"
        )
        menu_frame.pack(fill="both", expand=True, padx=0, pady=0)
        
        # Set fixed width for compact menu (narrower)
        menu_frame.configure(width=140)
        menu_frame.pack_propagate(False)
        
        # Coordinates display at top (compact - shorter format)
        coord_label = ctk.CTkLabel(
            menu_frame,
            text=f"{lat:.5f}, {lng:.5f}",  # Reduced precision for shorter display
            font=("Inter", 9),
            text_color="#666666",
            anchor="w",
            fg_color="transparent",
            wraplength=130
        )
        coord_label.pack(fill="x", padx=6, pady=(5, 2))
        
        # Copy coordinates button (compact - shorter text)
        def copy_coordinates():
            try:
                import pyperclip
                pyperclip.copy(f"{lat:.7f} {lng:.7f}")
                menu_window.destroy()
            except Exception as e:
                print(f"Error copying coordinates: {e}")
                menu_window.destroy()
        
        copy_btn = ctk.CTkButton(
            menu_frame,
            text="Copy",
            font=("Inter", 10),
            height=22,
            fg_color="transparent",
            text_color="#333333",
            hover_color="#F0F0F0",
            anchor="w",
            command=copy_coordinates
        )
        copy_btn.pack(fill="x", padx=4, pady=1)
        
        # Separator (compact)
        separator = ctk.CTkFrame(menu_frame, height=1, fg_color="#E0ECE9")
        separator.pack(fill="x", padx=4, pady=1)
        
        # Menu items from right_click_commands (compact - shorter text)
        menu_buttons = []
        for cmd in self.right_click_commands:
            # Filter commands based on drawing mode
            if cmd["label"] == "Finish Polygon" and self.drawing_mode != 'polygon':
                continue
            if cmd["label"] == "Finish Path" and self.drawing_mode != 'path':
                continue
            
            # Shorten button text for compact display
            text = cmd["label"]
            if text == "Add Marker":
                text = "Add Marker"
            elif text == "Finish Polygon":
                text = "Finish"
            elif text == "Finish Path":
                text = "Finish"
            
            def make_command(command, pass_coords, coords=(lat, lng)):
                if pass_coords:
                    return lambda: (command(coords), menu_window.destroy())
                else:
                    return lambda: (command(), menu_window.destroy())
            
            btn = ctk.CTkButton(
                menu_frame,
                text=text,
                font=("Inter", 10),
                height=24,
                fg_color="transparent",
                text_color="#333333",
                hover_color="#F0F0F0",
                anchor="w",
                command=make_command(cmd["command"], cmd["pass_coords"])
            )
            btn.pack(fill="x", padx=4, pady=1)
            menu_buttons.append(btn)
        
        # Update menu size (with fixed width)
        menu_window.update_idletasks()
        menu_width = 140  # Fixed width
        menu_height = menu_frame.winfo_reqheight()
        
        # Position menu (adjust if it would go off-screen)
        screen_width = menu_window.winfo_screenwidth()
        screen_height = menu_window.winfo_screenheight()
        
        if menu_x + menu_width > screen_width:
            menu_x = screen_width - menu_width - 10
        if menu_y + menu_height > screen_height:
            menu_y = screen_height - menu_height - 10
        
        menu_window.geometry(f"{menu_width}x{menu_height}+{int(menu_x)}+{int(menu_y)}")
        
        # Close menu when clicking outside
        def close_on_focus_out(event):
            if event.widget == menu_window or str(event.widget).startswith(str(menu_window)):
                return
            menu_window.destroy()
        
        menu_window.bind("<FocusOut>", close_on_focus_out)
        
        # Close menu on Escape key
        def close_on_escape(event):
            menu_window.destroy()
        
        menu_window.bind("<Escape>", close_on_escape)
        menu_window.focus_set()
        
        # Store reference
        self._context_menu = menu_window
        
        # Return "break" to prevent event from propagating to default handler
        return "break"
    
    def _on_right_click_add_marker(self, coords):
        """Add marker on right click"""
        lat, lng = coords
        self._add_marker(lat, lng)
    
    def _add_marker(self, lat, lng):
        """Add a marker to the map (blue point)"""
        if not self.map_widget:
            return
        
        # Create a blue marker point
        marker = self.map_widget.set_marker(lat, lng, text="", marker_color_circle="blue")
        self.map_markers.append(marker)
        
        # Add to GeoJSON
        geojson = self._point_to_geojson(lat, lng)
        self._add_feature_to_geojson(geojson, 'markers')
        
        # Keep drawing mode active for markers (allow multiple markers)
        # Drawing mode stays active so user can click again
    
    def _add_polygon_point(self, lat, lng):
        """Add a point to the current polygon - show blue point marker at vertex"""
        # tkintermapview accepts tuples (lat, lng) for positions
        pos = (lat, lng)
        
        # Remove preview line when a point is clicked (do this first to avoid confusion)
        if self.preview_line:
            try:
                self.map_widget.delete(self.preview_line)
            except:
                pass
            self.preview_line = None
        
        # Add the clicked point to our list (in order)
        self.current_polygon_points.append(pos)
        
        # Add a small blue point marker at this vertex to visualize the polygon vertex
        # Draw directly on canvas as a small circle instead of using set_marker (which creates pin icons)
        try:
            # Convert lat/lng to canvas coordinates
            canvas_x, canvas_y = self._get_canvas_position(lat, lng)
            if canvas_x is not None and canvas_y is not None:
                # Create a small blue circle (point) - radius of 4 pixels
                point_radius = 4
                circle_id = self.map_widget.canvas.create_oval(
                    canvas_x - point_radius, canvas_y - point_radius,
                    canvas_x + point_radius, canvas_y + point_radius,
                    fill="blue",
                    outline="blue",
                    width=1,
                    tag="polygon_vertex"
                )
                # Store canvas item ID for cleanup
                self.temp_polygon_markers.append(('canvas_circle', circle_id, (lat, lng)))
        except Exception as e:
            print(f"Error creating vertex marker: {e}")
        
        # Create a path connecting all points sequentially (starting from 2 points)
        # This shows the outline as points are added
        if len(self.current_polygon_points) >= 2:
            # Delete old polygon path if it exists
            if self.temp_polygon_path:
                try:
                    self.map_widget.delete(self.temp_polygon_path)
                except:
                    pass
            
            # Create temporary path showing sequential connections between all points
            # Use a copy to ensure points stay in click order
            path_points = list(self.current_polygon_points)
            
            try:
                self.temp_polygon_path = self.map_widget.set_path(
                    path_points,
                    color="blue",
                    width=2
                )
            except Exception as e:
                print(f"Error creating polygon path: {e}")
        
        # Update temporary polygon shape in real-time (filled shape for 3+ points)
        # Only create polygon with 3+ points to avoid weird shapes with 2 points
        if len(self.current_polygon_points) >= 3:
            if self.temp_polygon:
                try:
                    self.map_widget.delete(self.temp_polygon)
                except:
                    pass
            
            # Create temporary polygon showing the shape so far
            # Use a copy to ensure points stay in click order
            polygon_points = list(self.current_polygon_points)
            
            # Create polygon - tkintermapview will connect points sequentially and auto-close
            try:
                self.temp_polygon = self.map_widget.set_polygon(
                    polygon_points,
                    fill_color="#87CEEB",  # Light blue (SkyBlue) - Tkinter compatible hex color
                    outline_color="blue",
                    border_width=2,
                    command=self._finish_polygon
                )
            except Exception as e:
                print(f"Error creating polygon: {e}")
        
        # Re-enable mouse tracking for preview line from this point
        if self.drawing_mode == 'polygon':
            self._setup_mouse_tracking()
    
    def _finish_current_polygon(self):
        """Manually finish the current polygon being drawn"""
        if self.drawing_mode == 'polygon' and len(self.current_polygon_points) >= 3:
            self._complete_polygon()
    
    def _finish_polygon(self, polygon):
        """Callback when polygon is created - complete it"""
        self._complete_polygon()
    
    def _complete_polygon(self):
        """Complete the current polygon"""
        if len(self.current_polygon_points) >= 3:
            # Create a copy of points to avoid modification issues
            # Ensure polygon points are in the order they were clicked
            polygon_points = list(self.current_polygon_points)
            
            # Ensure polygon is closed (first point = last point) for proper rendering
            # tkintermapview may handle this, but let's be explicit
            if len(polygon_points) > 0 and polygon_points[0] != polygon_points[-1]:
                # Don't add duplicate - tkintermapview should handle closing
                pass
            
            # Create final polygon with points in click order
            final_polygon = self.map_widget.set_polygon(
                polygon_points,
                fill_color="lightblue",
                outline_color="blue",
                border_width=2
            )
            self.map_polygons.append(final_polygon)
            
            # Add to GeoJSON
            geojson = self._polygon_to_geojson(self.current_polygon_points)
            self._add_feature_to_geojson(geojson, 'polygon')
            
            # Reset for next polygon (keep drawing mode active to allow multiple polygons)
            self._clear_temp_shapes()
            self.current_polygon_points = []
            # Drawing mode stays active so user can draw another polygon
    
    def _add_path_point(self, lat, lng):
        """Add a point to the current path - no markers, just show connecting lines"""
        # tkintermapview accepts tuples (lat, lng) for positions
        pos = (lat, lng)
        self.current_path_points.append(pos)
        
        # Remove preview line when a point is clicked
        if self.preview_path:
            try:
                self.map_widget.delete(self.preview_path)
            except:
                pass
            self.preview_path = None
        
        # Update temporary path line in real-time
        if len(self.current_path_points) >= 2:
            if self.temp_path:
                try:
                    self.map_widget.delete(self.temp_path)
                except:
                    pass
            
            # Create temporary path showing the line so far
            self.temp_path = self.map_widget.set_path(
                self.current_path_points,
                color="red",
                width=3,
                command=self._finish_path
            )
        
        # Re-enable mouse tracking for preview line from this point
        if self.drawing_mode == 'path':
            self._setup_mouse_tracking()
    
    def _finish_current_path(self):
        """Manually finish the current path being drawn"""
        if self.drawing_mode == 'path' and len(self.current_path_points) >= 2:
            self._complete_path()
    
    def _finish_path(self, path):
        """Callback when path is created - complete it"""
        self._complete_path()
    
    def _complete_path(self):
        """Complete the current path"""
        if len(self.current_path_points) >= 2:
            # Create final path
            final_path = self.map_widget.set_path(
                self.current_path_points,
                color="red",
                width=3
            )
            self.map_paths.append(final_path)
            
            # Add to GeoJSON
            geojson = self._path_to_geojson(self.current_path_points)
            self._add_feature_to_geojson(geojson, 'line')
            
            # Reset for next path (keep drawing mode active to allow multiple paths)
            self._clear_temp_shapes()
            self.current_path_points = []
            # Drawing mode stays active so user can draw another path
    
    def _handle_rectangle_click(self, lat, lng):
        """Handle rectangle drawing (bbox) - only one bbox allowed at a time"""
        # tkintermapview accepts tuples (lat, lng) for positions
        pos = (lat, lng)
        
        if self.rectangle_start_pos is None:
            # Start rectangle - clear any existing bbox first
            if len(self.map_rectangles) > 0:
                # Delete all existing rectangles (only one bbox allowed)
                for rect in self.map_rectangles:
                    try:
                        self.map_widget.delete(rect)
                    except:
                        pass
                self.map_rectangles.clear()
                
                # Remove from GeoJSON data
                self.geojson_data['bbox'] = []
                # Remove bbox features from 'all' list
                self.geojson_data['all'] = [
                    f for f in self.geojson_data['all'] 
                    if f.get('geometry', {}).get('type') != 'Polygon' or 
                       f not in [g for g in self.geojson_data['bbox']]
                ]
            
            # Clear any previous rectangle markers (temporary canvas circles during drawing)
            for marker in self.temp_rectangle_markers:
                try:
                    if isinstance(marker, tuple) and marker[0] == 'canvas_circle':
                        _, circle_id, _ = marker
                        self.map_widget.canvas.delete(circle_id)
                    else:
                        self.map_widget.delete(marker)
                except:
                    pass
            self.temp_rectangle_markers = []
            self.rectangle_corners = []
            
            # Start rectangle - show marker at starting point
            self.rectangle_start_pos = pos
            
            # Add a marker at the starting vertex
            try:
                canvas_x, canvas_y = self._get_canvas_position(lat, lng)
                if canvas_x is not None and canvas_y is not None:
                    point_radius = 4
                    circle_id = self.map_widget.canvas.create_oval(
                        canvas_x - point_radius, canvas_y - point_radius,
                        canvas_x + point_radius, canvas_y + point_radius,
                        fill="orange",
                        outline="orange",
                        width=1,
                        tag="rectangle_vertex"
                    )
                    self.temp_rectangle_markers.append(('canvas_circle', circle_id, (lat, lng)))
            except Exception as e:
                print(f"Error creating rectangle vertex marker: {e}")
                
        else:
            # Finish rectangle
            # Remove preview rectangle
            if self.temp_rectangle:
                try:
                    self.map_widget.delete(self.temp_rectangle)
                    self.temp_rectangle = None
                except:
                    pass
            
            # Create rectangle as a polygon with 4 corners
            start_lat, start_lng = self.rectangle_start_pos
            end_lat, end_lng = pos
            corners = [
                (start_lat, start_lng),  # Top-left
                (start_lat, end_lng),    # Top-right
                (end_lat, end_lng),      # Bottom-right
                (end_lat, start_lng)     # Bottom-left
            ]
            
            # Store corners for displaying vertices
            self.rectangle_corners = corners
            
            # Clear temporary markers (canvas circles used during drawing)
            for marker in self.temp_rectangle_markers:
                try:
                    if isinstance(marker, tuple) and marker[0] == 'canvas_circle':
                        _, circle_id, _ = marker
                        self.map_widget.canvas.delete(circle_id)
                    else:
                        self.map_widget.delete(marker)
                except:
                    pass
            self.temp_rectangle_markers = []
            
            # Create final rectangle as a polygon (moves automatically with map)
            # No vertex markers - just the polygon itself
            rectangle = self.map_widget.set_polygon(
                corners,
                fill_color="yellow",
                outline_color="orange",
                border_width=2
            )
            self.map_rectangles.append(rectangle)
            
            # Add to GeoJSON
            geojson = self._bbox_to_geojson(self.rectangle_start_pos, pos)
            self._add_feature_to_geojson(geojson, 'bbox')
            
            # Reset for next rectangle (keep drawing mode active to allow drawing again)
            self.rectangle_start_pos = None
            self.rectangle_corners = []
            # Drawing mode stays active so user can draw another rectangle
    
    def get_all_geojson(self):
        """Get all drawn features as a GeoJSON FeatureCollection string
        
        Returns:
            str: GeoJSON FeatureCollection as JSON string
        """
        # Return stored GeoJSON
        features = []
        for feature_type in ['bbox', 'polygon', 'line', 'markers']:
            features.extend(self.geojson_data.get(feature_type, []))
        
        feature_collection = {
            "type": "FeatureCollection",
            "features": features
        }
        return json.dumps(feature_collection)
    
    def get_geojson_by_type(self, feature_type):
        """Get GeoJSON for a specific feature type
        
        Args:
            feature_type: One of 'bbox', 'polygon', 'line', 'markers'
            
        Returns:
            str: GeoJSON FeatureCollection as JSON string for the specified type
        """
        # Return stored GeoJSON for type
        features = self.geojson_data.get(feature_type, [])
        feature_collection = {
            "type": "FeatureCollection",
            "features": features
        }
        return json.dumps(feature_collection)
    
    def clear_all_features(self):
        """Clear all drawn features from the map"""
        if not self.map_widget:
            return
        
        # Delete all markers
        for marker in self.map_markers:
            try:
                self.map_widget.delete(marker)
            except:
                pass
        self.map_markers = []
        
        # Delete all polygons
        for polygon in self.map_polygons:
            try:
                self.map_widget.delete(polygon)
            except:
                pass
        self.map_polygons = []
        
        # Delete all paths
        for path in self.map_paths:
            try:
                self.map_widget.delete(path)
            except:
                pass
        self.map_paths = []
        
        # Delete all rectangles
        for rect in self.map_rectangles:
            try:
                self.map_widget.delete(rect)
            except:
                pass
        self.map_rectangles = []
        
        # Clear temporary shapes
        self._clear_temp_shapes()
        
        # Clear stored features and GeoJSON
        self.drawn_features = {
            'bbox': [],
            'polygon': [],
            'line': [],
            'markers': []
        }
        self.geojson_data = {
            'bbox': [],
            'polygon': [],
            'line': [],
            'markers': [],
            'all': []
        }
        
        # Reset drawing state
        self.current_polygon_points = []
        self.current_path_points = []
        self.rectangle_start_pos = None
        self.rectangle_corners = []
        self.drawing_mode = None
        
        # Update button states (no tool active after clearing)
        self._update_tool_button_states(None)
    
    def set_center(self, lat, lon, zoom=10):
        """Set map center and zoom level"""
        if self.map_widget:
            self.map_widget.set_position(lat, lon)
            self.map_widget.set_zoom(zoom)
    
    def get_drawn_features(self):
        """Get all drawn features (bbox, polygon, line, markers)"""
        return self.drawn_features.copy()
    
    def get_geojson_string(self):
        """Get all drawn features as GeoJSON string (alias for get_all_geojson)"""
        return self.get_all_geojson()
    
    def get_latest_feature_geojson(self):
        """Get the most recently drawn feature as GeoJSON string
        
        Returns:
            str: GeoJSON Feature as JSON string, or empty string if none
        """
        if not self.geojson_data['all']:
            return ""
        
        # Get the last feature
        latest_feature = self.geojson_data['all'][-1]
        return json.dumps(latest_feature)
    
    def destroy(self):
        """Clean up resources"""
        # Clear all features
        self.clear_all_features()
        super().destroy()

