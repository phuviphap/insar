"""
Tools module for dashboard UI tools.
Tools should be registered here for auto-discovery.
"""
import os
import sys
import importlib
from typing import List, Dict, Type

# Ensure project root is in sys.path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
print(project_root)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Base tool class that all tools should inherit from
# Try relative import first, fallback to absolute
try:
    from .base_tool import BaseTool
except ImportError:
    from app.tools.base_tool import BaseTool

# Auto-discover all tools in this directory
_tools: Dict[str, Type[BaseTool]] = {}

def discover_tools():
    """Discover all tool modules in this directory"""
    tools_dir = os.path.dirname(__file__)
    for filename in os.listdir(tools_dir):
        if filename.endswith('.py') and filename not in ['__init__.py', 'base_tool.py']:
            module_name = filename[:-3]  # Remove .py extension
            try:
                # Try multiple import strategies
                module = None
                
                # Strategy 1: Try relative import from app.tools package
                try:
                    module = importlib.import_module(f'.{module_name}', package='app.tools')
                except (ImportError, ValueError):
                    pass
                
                # Strategy 2: Try absolute import with app.tools prefix
                if module is None:
                    try:
                        module = importlib.import_module(f'app.tools.{module_name}')
                    except ImportError:
                        pass
                
                # Strategy 3: Direct file import (fallback)
                if module is None:
                    import importlib.util as importlib_util
                    file_path = os.path.join(tools_dir, filename)
                    spec = importlib_util.spec_from_file_location(f'app.tools.{module_name}', file_path)
                    if spec and spec.loader:
                        module = importlib_util.module_from_spec(spec)
                        sys.modules[f'app.tools.{module_name}'] = module
                        spec.loader.exec_module(module)
                
                if module is None:
                    raise ImportError(f"Could not import {module_name} using any strategy")
                
                # Look for tool classes that inherit from BaseTool
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (isinstance(attr, type) and 
                        issubclass(attr, BaseTool) and 
                        attr != BaseTool):
                        tool_instance = attr()
                        _tools[tool_instance.get_name()] = attr
            except Exception as e:
                print(f"Warning: Could not load tool module {module_name}: {e}")
                import traceback
                traceback.print_exc()
    
    return _tools

def get_available_tools() -> Dict[str, Type[BaseTool]]:
    """Get all available tools"""
    if not _tools:
        discover_tools()
    return _tools

