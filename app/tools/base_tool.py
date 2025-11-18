"""
Base class for all UI tools in the dashboard.
All tools should inherit from this class and implement the required methods.
"""
import customtkinter as ctk
from abc import ABC, abstractmethod
from typing import List, Dict, Any

class BaseTool(ABC):
    """Base class for dashboard tools"""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return the display name of the tool"""
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Return a brief description of the tool"""
        pass
    
    @abstractmethod
    def get_icon(self) -> str:
        """Return icon identifier or emoji for the tool (optional)"""
        return "🔧"
    
    @abstractmethod
    def create_ui(self, parent: ctk.CTkFrame, sub_tool_name: str = None) -> ctk.CTkFrame:
        """
        Create and return the UI component for this tool.
        
        Args:
            parent: The parent frame to attach the UI to
            sub_tool_name: Optional name of sub-tool to create UI for
            
        Returns:
            The root frame containing the tool's UI
        """
        pass
    
    def get_sub_tools(self) -> List[Dict[str, str]]:
        """
        Return a list of sub-tools/items for this tool.
        Each sub-tool should be a dict with keys: 'name', 'description', 'icon' (optional)
        If empty list or None, the tool has no sub-tools and create_ui() will be called directly.
        """
        return []
    
    def on_selected(self):
        """Called when the tool is selected in the left panel"""
        pass
    
    def on_deselected(self):
        """Called when the tool is deselected"""
        pass
    
    def set_map_widget(self, map_widget):
        """
        Set the map widget reference so tools can access drawn GeoJSON data.
        
        Args:
            map_widget: The MapWidget instance (or None if not available)
        """
        self.map_widget = map_widget

