"""
Geometry Conversion Tool
Provides UI for converting between WKT, Shapefiles, and Bounding Boxes
"""
import customtkinter as ctk
import tkinter as tk
import os
import sys
import threading
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Import BaseTool - try relative first, fallback to absolute
try:
    from .base_tool import BaseTool
except ImportError:
    from app.tools.base_tool import BaseTool

# Import GeomConverter
try:
    from modules.utils.togeom import GeomConverter
    GEOM_CONVERTER_AVAILABLE = True
except Exception as e:
    print(f"Warning: GeomConverter not available: {e}")
    GEOM_CONVERTER_AVAILABLE = False
    GeomConverter = None

class GeometryConversionTool(BaseTool):
    """Geometry Conversion Tool for WKT, Shapefiles, and Bounding Boxes"""
    
    def __init__(self):
        super().__init__()
        try:
            self.geom_converter = GeomConverter() if GEOM_CONVERTER_AVAILABLE else None
        except:
            self.geom_converter = None
        self.project_path = None  # Will be set by dashboard
        self.map_widget = None  # Will be set by tools_view
    
    def get_name(self) -> str:
        return "Geometry Conversion"
    
    def get_description(self) -> str:
        return "Convert between WKT, Shapefiles, and Bounding Boxes"
    
    def get_icon(self) -> str:
        return "📍"
    
    def set_project_path(self, project_path: str):
        """Set the project path for saving files"""
        self.project_path = project_path
    
    def get_sub_tools(self) -> list:
        """Return list of sub-tools (individual conversion functions)"""
        return [
            {"name": "WKT to Shapefile", "description": "Convert WKT string to Shapefile", "icon": "📄"},
            {"name": "Shapefile to BBox", "description": "Extract bounding box from Shapefile", "icon": "📦"},
            {"name": "WKT to BBox", "description": "Convert WKT string to bounding box", "icon": "📐"},
            {"name": "BBox to WKT", "description": "Convert bounding box to WKT string", "icon": "📝"}
        ]
    
    def create_ui(self, parent: ctk.CTkFrame, sub_tool_name: str = None) -> ctk.CTkFrame:
        """Create the geometry conversion tool UI for a specific sub-tool"""
        # Main container that fills the entire parent (transparent like Control panel)
        main_frame = ctk.CTkFrame(parent, fg_color="transparent")
        main_frame.pack(fill="both", expand=True)
        
        # If no sub_tool specified, show message
        if not sub_tool_name:
            label = ctk.CTkLabel(
                main_frame,
                text="Please select a conversion tool from the left panel",
                font=("Inter", 14),
                text_color="#666666"
            )
            label.pack(expand=True, pady=50)
            return main_frame
        
        # Create UI for the specific sub-tool (directly in main_frame, fills entire space)
        if sub_tool_name == "WKT to Shapefile":
            self._create_wkt_to_shp_card(main_frame)
        elif sub_tool_name == "Shapefile to BBox":
            self._create_shp_to_bbox_card(main_frame)
        elif sub_tool_name == "WKT to BBox":
            self._create_wkt_to_bbox_card(main_frame)
        elif sub_tool_name == "BBox to WKT":
            self._create_bbox_to_wkt_card(main_frame)
        else:
            label = ctk.CTkLabel(
                main_frame,
                text=f"Unknown tool: {sub_tool_name}",
                font=("Inter", 14),
                text_color="#FF0000"
            )
            label.pack(expand=True, pady=50)
        
        return main_frame
    
    def _create_wkt_to_shp_card(self, parent):
        """Create WKT to Shapefile conversion card"""
        card = ctk.CTkFrame(parent, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        card.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Content (no header - header is in outer panel)
        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        ctk.CTkLabel(content, text="WKT String:", font=("Inter", 14), text_color="#666666").pack(anchor="w", pady=(0, 5))
        wkt_text = ctk.CTkTextbox(content, height=60, font=("Courier", 14))
        wkt_text.pack(fill="x", pady=(0, 8))
        
        filename_frame = ctk.CTkFrame(content, fg_color="transparent")
        filename_frame.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(filename_frame, text="Filename:", font=("Inter", 14), text_color="#666666").pack(side="left", padx=(0, 5))
        filename_var = tk.StringVar(value="output.shp")
        filename_entry = ctk.CTkEntry(filename_frame, textvariable=filename_var, font=("Inter", 14), height=28)
        filename_entry.pack(side="left", fill="x", expand=True)
        
        output_label = ctk.CTkLabel(content, text="", font=("Inter", 14), text_color="#666666", wraplength=300)
        output_label.pack(anchor="w", pady=(0, 8))
        
        convert_btn = ctk.CTkButton(content, text="Convert", font=("Inter Bold", 14), fg_color="#5BD7AA", 
                     text_color="#FFFFFF", hover_color="#4AC39A", height=30)
        convert_btn.pack(fill="x")
        
        def convert():
            if not self.geom_converter:
                output_label.configure(text="Error: GeomConverter not available", text_color="#FF0000")
                return
            wkt_string = wkt_text.get("1.0", "end-1c").strip()
            filename = filename_var.get().strip()
            if not wkt_string or not filename:
                output_label.configure(text="Error: Please fill all fields", text_color="#FF0000")
                return
            
            # Disable button and show processing state
            convert_btn.configure(text="Converting...", fg_color="#FF4444", state="disabled")
            output_label.configure(text="Processing...", text_color="#666666")
            
            def run_conversion():
                try:
                    if not filename.endswith('.shp'):
                        filename_final = filename + '.shp'
                    else:
                        filename_final = filename
                    base_dir = self.project_path if self.project_path else os.getcwd()
                    geom_dir = os.path.join(base_dir, 'geom')
                    os.makedirs(geom_dir, exist_ok=True)
                    original_cwd = os.getcwd()
                    try:
                        os.chdir(base_dir)
                        self.geom_converter.wkttoshp(wkt_string, filename_final)
                        output_path = os.path.join(geom_dir, filename_final)
                        
                        # Update UI on main thread
                        def update_success():
                            convert_btn.configure(text="Convert", fg_color="#5BD7AA", state="normal")
                            output_label.configure(text=f"✓ Saved: {os.path.basename(output_path)}", text_color="#4AC39A")
                        
                        content.after(0, update_success)
                    finally:
                        os.chdir(original_cwd)
                except Exception as e:
                    # Update UI on main thread
                    def update_error():
                        convert_btn.configure(text="Convert", fg_color="#5BD7AA", state="normal")
                        output_label.configure(text=f"Error: {str(e)}", text_color="#FF0000")
                    
                    content.after(0, update_error)
            
            # Run conversion in background thread
            thread = threading.Thread(target=run_conversion, daemon=True)
            thread.start()
        
        convert_btn.configure(command=convert)
    
    def _create_shp_to_bbox_card(self, parent):
        """Create Shapefile to BBox conversion card"""
        card = ctk.CTkFrame(parent, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        card.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Content (no header - header is in outer panel)
        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        file_frame = ctk.CTkFrame(content, fg_color="transparent")
        file_frame.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(file_frame, text="Shapefile:", font=("Inter", 14), text_color="#666666").pack(side="left", padx=(0, 5))
        shp_file_var = tk.StringVar()
        shp_file_entry = ctk.CTkEntry(file_frame, textvariable=shp_file_var, font=("Inter", 14))
        shp_file_entry.pack(side="left", fill="x", expand=True, padx=(0, 5))
        
        def browse():
            from tkinter import filedialog
            file_path = filedialog.askopenfilename(title="Select Shapefile", filetypes=[("Shapefile", "*.shp"), ("All Files", "*.*")])
            if file_path:
                shp_file_var.set(file_path)
        
        ctk.CTkButton(file_frame, text="Browse", font=("Inter", 14), fg_color="#E0E0E0", text_color="#333333",
                     hover_color="#D0D0D0", height=28, width=70, command=browse).pack(side="left")
        
        ctk.CTkLabel(content, text="Bounding Box:", font=("Inter", 14), text_color="#666666").pack(anchor="w", pady=(5, 5))
        bbox_output = ctk.CTkTextbox(content, height=50, font=("Courier", 14))
        bbox_output.pack(fill="x", pady=(0, 8))
        
        status_label = ctk.CTkLabel(content, text="", font=("Inter", 14), text_color="#666666", wraplength=300)
        status_label.pack(anchor="w", pady=(0, 8))
        
        extract_btn = ctk.CTkButton(content, text="Extract BBox", font=("Inter Bold", 14), fg_color="#5BD7AA",
                     text_color="#FFFFFF", hover_color="#4AC39A", height=30)
        extract_btn.pack(fill="x")
        
        def convert():
            if not self.geom_converter:
                status_label.configure(text="Error: GeomConverter not available", text_color="#FF0000")
                return
            shp_file = shp_file_var.get().strip()
            if not shp_file or not os.path.exists(shp_file):
                status_label.configure(text="Error: Please select a valid shapefile", text_color="#FF0000")
                return
            
            # Disable button and show processing state (red with "Extracting...")
            extract_btn.configure(text="Extracting...", fg_color="#FF4444", state="disabled")
            status_label.configure(text="Processing...", text_color="#666666")
            
            def run_extraction():
                try:
                    bbox = self.geom_converter.shptobbox(shp_file)
                    
                    # Update UI on main thread
                    def update_success():
                        extract_btn.configure(text="Extract BBox", fg_color="#5BD7AA", state="normal")
                        bbox_output.delete("1.0", "end")
                        bbox_output.insert("1.0", str(bbox))
                        status_label.configure(text="✓ Success!", text_color="#4AC39A")
                    
                    content.after(0, update_success)
                except Exception as e:
                    # Update UI on main thread
                    def update_error():
                        extract_btn.configure(text="Extract BBox", fg_color="#5BD7AA", state="normal")
                        status_label.configure(text=f"Error: {str(e)}", text_color="#FF0000")
                    
                    content.after(0, update_error)
            
            # Run extraction in background thread
            thread = threading.Thread(target=run_extraction, daemon=True)
            thread.start()
        
        extract_btn.configure(command=convert)
    
    def _create_wkt_to_bbox_card(self, parent):
        """Create WKT to BBox conversion card"""
        card = ctk.CTkFrame(parent, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        card.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Content (no header - header is in outer panel)
        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        ctk.CTkLabel(content, text="WKT String:", font=("Inter", 14), text_color="#666666").pack(anchor="w", pady=(0, 5))
        wkt_text = ctk.CTkTextbox(content, height=60, font=("Courier", 14))
        wkt_text.pack(fill="x", pady=(0, 8))
        
        ctk.CTkLabel(content, text="Bounding Box:", font=("Inter", 14), text_color="#666666").pack(anchor="w", pady=(5, 5))
        bbox_output = ctk.CTkTextbox(content, height=50, font=("Courier", 14))
        bbox_output.pack(fill="x", pady=(0, 8))
        
        status_label = ctk.CTkLabel(content, text="", font=("Inter", 14), text_color="#666666", wraplength=300)
        status_label.pack(anchor="w", pady=(0, 8))
        
        convert_btn = ctk.CTkButton(content, text="Convert to BBox", font=("Inter Bold", 14), fg_color="#5BD7AA",
                     text_color="#FFFFFF", hover_color="#4AC39A", height=30)
        convert_btn.pack(fill="x")
        
        def convert():
            if not self.geom_converter:
                status_label.configure(text="Error: GeomConverter not available", text_color="#FF0000")
                return
            wkt_string = wkt_text.get("1.0", "end-1c").strip()
            if not wkt_string:
                status_label.configure(text="Error: Please enter a WKT string", text_color="#FF0000")
                return
            
            # Disable button and show processing state
            convert_btn.configure(text="Converting...", fg_color="#FF4444", state="disabled")
            status_label.configure(text="Processing...", text_color="#666666")
            
            def run_conversion():
                try:
                    bbox = self.geom_converter.wkt_to_bbox(wkt_string)
                    
                    # Update UI on main thread
                    def update_result():
                        if bbox:
                            convert_btn.configure(text="Convert to BBox", fg_color="#5BD7AA", state="normal")
                            bbox_output.delete("1.0", "end")
                            bbox_output.insert("1.0", str(bbox))
                            status_label.configure(text="✓ Success!", text_color="#4AC39A")
                        else:
                            convert_btn.configure(text="Convert to BBox", fg_color="#5BD7AA", state="normal")
                            status_label.configure(text="Error: Failed to convert", text_color="#FF0000")
                    
                    content.after(0, update_result)
                except Exception as e:
                    # Update UI on main thread
                    def update_error():
                        convert_btn.configure(text="Convert to BBox", fg_color="#5BD7AA", state="normal")
                        status_label.configure(text=f"Error: {str(e)}", text_color="#FF0000")
                    
                    content.after(0, update_error)
            
            # Run conversion in background thread
            thread = threading.Thread(target=run_conversion, daemon=True)
            thread.start()
        
        convert_btn.configure(command=convert)
    
    def _create_bbox_to_wkt_card(self, parent):
        """Create BBox to WKT conversion card"""
        card = ctk.CTkFrame(parent, corner_radius=10, border_width=1, border_color="#E0ECE9", fg_color="#FFFFFF")
        card.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Content (no header - header is in outer panel)
        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Status label (needs to be created before load_from_map function)
        status_label = ctk.CTkLabel(content, text="", font=("Inter", 14), text_color="#666666", wraplength=300)
        
        bbox_header_frame = ctk.CTkFrame(content, fg_color="transparent")
        bbox_header_frame.pack(fill="x", pady=(0, 5))
        ctk.CTkLabel(bbox_header_frame, text="BBox [min_lon, min_lat, max_lon, max_lat]:", font=("Inter", 14), text_color="#666666").pack(side="left")
        # Button to load from map
        def load_from_map():
            if not self.map_widget:
                status_label.configure(text="Error: Map widget not available", text_color="#FF0000")
                return
            try:
                bbox_geojson = self.map_widget.get_geojson_by_type('bbox')
                if not bbox_geojson or bbox_geojson == '{"type":"FeatureCollection","features":[]}':
                    status_label.configure(text="No bounding box drawn on map. Draw a rectangle on the map first.", text_color="#FF8800")
                    return
                
                import json
                data = json.loads(bbox_geojson)
                if not data.get('features') or len(data['features']) == 0:
                    status_label.configure(text="No bounding box found. Draw a rectangle on the map first.", text_color="#FF8800")
                    return
                
                # Get the first (or latest) bbox feature
                feature = data['features'][0]  # Use first bbox, or get latest
                geom = feature.get('geometry', {})
                coords = geom.get('coordinates', [])
                
                if geom.get('type') == 'Polygon' and len(coords) > 0:
                    # Polygon coordinates are [[lon, lat], ...]
                    ring = coords[0]  # First ring of polygon
                    lons = [c[0] for c in ring]
                    lats = [c[1] for c in ring]
                    min_lon = min(lons)
                    max_lon = max(lons)
                    min_lat = min(lats)
                    max_lat = max(lats)
                    
                    # Populate fields
                    bbox_list_entry.delete("1.0", "end")
                    bbox_list_entry.insert("1.0", f"[{min_lon}, {min_lat}, {max_lon}, {max_lat}]")
                    min_lon_var.set(str(min_lon))
                    min_lat_var.set(str(min_lat))
                    max_lon_var.set(str(max_lon))
                    max_lat_var.set(str(max_lat))
                    
                    status_label.configure(text="✓ BBox loaded from map!", text_color="#4AC39A")
                else:
                    status_label.configure(text="Error: Invalid bounding box format", text_color="#FF0000")
            except Exception as e:
                status_label.configure(text=f"Error: {str(e)}", text_color="#FF0000")
        
        if self.map_widget:
            # Load import icon for the button
            # Calculate project root: from app/tools/geometry_conversion.py, go up 2 levels to project root
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            icons_path = os.path.join(project_root, 'app', 'assets', 'icon')
            import_icon_path = os.path.join(icons_path, 'import96.png')
            
            import_icon = None
            if os.path.exists(import_icon_path):
                try:
                    import_icon = ctk.CTkImage(light_image=Image.open(import_icon_path), size=(24, 24))
                except Exception as e:
                    print(f"Warning: Could not load import icon: {e}")
                    import_icon = None
            
            load_btn = ctk.CTkButton(
                bbox_header_frame,
                text="📥" if import_icon is None else "",
                image=import_icon,
                fg_color="#E0E0E0",
                hover_color="#D0D0D0",
                width=32,
                height=32,
                command=load_from_map
            )
            # Keep reference to icon to prevent garbage collection
            if import_icon:
                load_btn.import_icon = import_icon
            load_btn.pack(side="right", padx=(5, 0))
        
        bbox_list_entry = ctk.CTkTextbox(content, height=35, font=("Courier", 14))
        bbox_list_entry.pack(fill="x", pady=(0, 8))
        
        manual_label = ctk.CTkLabel(content, text="Or enter individually:", font=("Inter", 14), text_color="#999999")
        manual_label.pack(anchor="w", pady=(0, 3))
        
        manual_grid = ctk.CTkFrame(content, fg_color="transparent")
        manual_grid.pack(fill="x", pady=(0, 8))
        
        row1 = ctk.CTkFrame(manual_grid, fg_color="transparent")
        row1.pack(fill="x", pady=(0, 3))
        ctk.CTkLabel(row1, text="Min Lon:", font=("Inter", 14), text_color="#666666", width=70, anchor="w").pack(side="left", padx=(0, 5))
        min_lon_var = tk.StringVar()
        min_lon_entry = ctk.CTkEntry(row1, textvariable=min_lon_var, font=("Inter", 14), height=24)
        min_lon_entry.pack(side="left", fill="x", expand=True, padx=(0, 5))
        ctk.CTkLabel(row1, text="Min Lat:", font=("Inter", 14), text_color="#666666", width=70, anchor="w").pack(side="left", padx=(0, 5))
        min_lat_var = tk.StringVar()
        min_lat_entry = ctk.CTkEntry(row1, textvariable=min_lat_var, font=("Inter", 14), height=24)
        min_lat_entry.pack(side="left", fill="x", expand=True)
        
        row2 = ctk.CTkFrame(manual_grid, fg_color="transparent")
        row2.pack(fill="x", pady=(0, 0))
        ctk.CTkLabel(row2, text="Max Lon:", font=("Inter", 14), text_color="#666666", width=70, anchor="w").pack(side="left", padx=(0, 5))
        max_lon_var = tk.StringVar()
        max_lon_entry = ctk.CTkEntry(row2, textvariable=max_lon_var, font=("Inter", 14), height=24)
        max_lon_entry.pack(side="left", fill="x", expand=True, padx=(0, 5))
        ctk.CTkLabel(row2, text="Max Lat:", font=("Inter", 14), text_color="#666666", width=70, anchor="w").pack(side="left", padx=(0, 5))
        max_lat_var = tk.StringVar()
        max_lat_entry = ctk.CTkEntry(row2, textvariable=max_lat_var, font=("Inter", 14), height=24)
        max_lat_entry.pack(side="left", fill="x", expand=True)
        
        ctk.CTkLabel(content, text="WKT String:", font=("Inter", 14), text_color="#666666").pack(anchor="w", pady=(5, 5))
        wkt_output = ctk.CTkTextbox(content, height=60, font=("Courier", 14))
        wkt_output.pack(fill="x", pady=(0, 8))
        
        # Status label is already created above, just pack it now
        status_label.pack(anchor="w", pady=(0, 8))
        
        convert_btn = ctk.CTkButton(content, text="Convert to WKT", font=("Inter Bold", 14), fg_color="#5BD7AA",
                     text_color="#FFFFFF", hover_color="#4AC39A", height=30)
        convert_btn.pack(fill="x")
        
        def convert():
            if not self.geom_converter:
                status_label.configure(text="Error: GeomConverter not available", text_color="#FF0000")
                return
            bbox_list_text = bbox_list_entry.get("1.0", "end-1c").strip()
            bbox = None
            if bbox_list_text:
                try:
                    import ast
                    bbox = ast.literal_eval(bbox_list_text)
                    if not isinstance(bbox, list) or len(bbox) != 4:
                        raise ValueError("Bounding box must be a list of 4 numbers")
                except:
                    status_label.configure(text="Error: Invalid format", text_color="#FF0000")
                    return
            else:
                try:
                    min_lon = float(min_lon_var.get().strip())
                    min_lat = float(min_lat_var.get().strip())
                    max_lon = float(max_lon_var.get().strip())
                    max_lat = float(max_lat_var.get().strip())
                    bbox = [min_lon, min_lat, max_lon, max_lat]
                except:
                    status_label.configure(text="Error: Please enter valid numbers", text_color="#FF0000")
                    return
            
            # Disable button and show processing state
            convert_btn.configure(text="Converting...", fg_color="#FF4444", state="disabled")
            status_label.configure(text="Processing...", text_color="#666666")
            
            def run_conversion():
                try:
                    wkt_string = self.geom_converter.bboxtowkt(bbox)
                    
                    # Update UI on main thread
                    def update_success():
                        convert_btn.configure(text="Convert to WKT", fg_color="#5BD7AA", state="normal")
                        wkt_output.delete("1.0", "end")
                        wkt_output.insert("1.0", wkt_string)
                        status_label.configure(text="✓ Success!", text_color="#4AC39A")
                    
                    content.after(0, update_success)
                except Exception as e:
                    # Update UI on main thread
                    def update_error():
                        convert_btn.configure(text="Convert to WKT", fg_color="#5BD7AA", state="normal")
                        status_label.configure(text=f"Error: {str(e)}", text_color="#FF0000")
                    
                    content.after(0, update_error)
            
            # Run conversion in background thread
            thread = threading.Thread(target=run_conversion, daemon=True)
            thread.start()
        
        convert_btn.configure(command=convert)

