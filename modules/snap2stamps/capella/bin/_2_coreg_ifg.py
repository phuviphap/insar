# type: ignore
import os
import sys
import json
import glob
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import time

import numpy as np
import cv2
import shutil
from osgeo import gdal, osr

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser
from modules.utils._data_detector import *


class CoregIFG:
    # ---------- Heuristic thresholds ----------
    COHERENCE_HIGH = 0.60
    COHERENCE_LOW  = 0.30
    DOPPLER_RMS_THRESH = 1e-3
    SQUINT_DEG_THRESH = 0.5
    INCIDENCE_DEG_THRESH = 1.0
    TILE_SIZE = 64
    
    def __init__(self, project_name="default"):
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        
        self.master_folder = self.config["project_definition"]["master_folder"]
        self.slaves_folder = self.config["project_definition"]["slaves_folder"]
        
        # Setup alignment tracking file path (in data folder)
        data_folder = self.config["project_definition"].get("data_folder", os.path.join(project_path, "data"))
        self.align_track_file = os.path.join(data_folder, "align_track.txt")
    
    # ---------- Cleanup Methods ----------
    def _cleanup_incomplete_dimap(self, dim_path):
        """
        Delete incomplete .dim and .data files if they exist.
        
        Args:
            dim_path: Path to .dim file (or output folder + filename without extension)
        """
        try:
            # Handle both full path and folder+filename cases
            if dim_path.endswith('.dim'):
                dim_file = dim_path
                data_folder = dim_path.replace('.dim', '.data')
            else:
                # Assume it's a folder path, construct .dim path
                dim_file = dim_path + '.dim' if not dim_path.endswith('.dim') else dim_path
                data_folder = dim_file.replace('.dim', '.data')
            
            # Delete .dim file if exists
            if os.path.exists(dim_file):
                try:
                    os.remove(dim_file)
                    print(f"   -> Cleaned up incomplete .dim file: {os.path.basename(dim_file)}")
                except Exception as e:
                    print(f"   -> Warning: Failed to delete .dim file {dim_file}: {e}")
            
            # Delete .data folder if exists
            if os.path.exists(data_folder):
                try:
                    shutil.rmtree(data_folder)
                    print(f"   -> Cleaned up incomplete .data folder: {os.path.basename(data_folder)}")
                except Exception as e:
                    print(f"   -> Warning: Failed to delete .data folder {data_folder}: {e}")
        except Exception as e:
            print(f"   -> Warning: Error during cleanup: {e}")

    def _run_coreg_stack_graph(self, master_dim_path, slave_dim_path, output_folder, output_filename):
        """
        Run coreg_stack.xml graph using SNAP GPT.
        
        Args:
            master_dim_path: Path to master .dim file
            slave_dim_path: Path to slave .dim file
            output_folder: Output folder for coregistered data
            output_filename: Output filename (without extension)
            
        Returns:
            str: Path to output .dim file or None if failed
        """
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Read graph template
        graph_template_path = os.path.join(project_path, "modules", "snap2stamps", "graphs", "coreg_stack.xml")
        if not os.path.exists(graph_template_path):
            raise RuntimeError(f"Graph template not found: {graph_template_path}")
        
        with open(graph_template_path, 'r') as f:
            graph_content = f.read()
        
        # Replace placeholders
        graph_content = graph_content.replace("MASTER", master_dim_path.replace("\\", "/"))
        graph_content = graph_content.replace("SLAVE", slave_dim_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTCOREGFOLDER", output_folder.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTFILE", output_filename)
        
        # Create output folder if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)
        
        # Create temporary graph file
        temp_graph = None
        try:
            temp_dir = os.path.dirname(master_dim_path)
            temp_fd, temp_graph = tempfile.mkstemp(suffix='.xml', dir=temp_dir)
            with os.fdopen(temp_fd, 'w') as f:
                f.write(graph_content)
            
            # Get cache and CPU settings from config
            cache_size = self.config.get("computing_resources", {}).get("cache", "24G")
            cpu_count = str(self.config.get("computing_resources", {}).get("cpu", 4))
            
            # Change to GPT directory to avoid path issues
            gpt_dir = os.path.dirname(gpt_path)
            original_cwd = os.getcwd()
            
            try:
                if os.path.exists(gpt_dir):
                    os.chdir(gpt_dir)
                
                # Use absolute paths
                abs_graph = os.path.abspath(temp_graph)
                abs_gpt = os.path.abspath(gpt_path)
                
                result = subprocess.run(
                    [abs_gpt, abs_graph, '-c', str(cache_size), '-q', cpu_count],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=7200  # 2 hour timeout
                )
                
                # Determine output path
                output_dim_path = os.path.join(output_folder, output_filename + ".dim")
                
                if result.returncode != 0:
                    print(f"   -> GPT coreg_stack failed: {result.stdout}")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                
                # Verify output was created
                if os.path.exists(output_dim_path) and os.path.exists(output_dim_path.replace('.dim', '.data')):
                    print(f"   -> Successfully ran coreg_stack: {output_dim_path}")
                    return output_dim_path
                else:
                    print(f"   -> Warning: Output files not found after coreg_stack")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                    
            finally:
                os.chdir(original_cwd)
                
        finally:
            if temp_graph and os.path.exists(temp_graph):
                os.remove(temp_graph)
    
    def _run_ifg_stack_graph(self, coreg_dim_path, output_folder, output_filename):
        """
        Run ifg_stack.xml graph using SNAP GPT to create interferogram.
        
        Args:
            coreg_dim_path: Path to coregistered .dim file (input)
            output_folder: Output folder for interferogram
            output_filename: Output filename (without extension)
            
        Returns:
            Path to output .dim file if successful, None otherwise
        """
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Get graph template path
        graph_template_path = os.path.join(self.config['project_definition']['graphs_folder'], "ifg_stack.xml")
        if not os.path.exists(graph_template_path):
            raise RuntimeError(f"Graph template not found: {graph_template_path}")
        
        with open(graph_template_path, 'r') as f:
            graph_content = f.read()
        
        # Replace placeholders
        # Note: OUTPUTIFGFOLDER/OUTPUTFILE should form a complete path
        graph_content = graph_content.replace("COREGFILE", coreg_dim_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTIFGFOLDER", output_folder.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTFILE", output_filename)
        
        # Create output folder if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)
        
        # Create temporary graph file
        temp_graph = None
        try:
            temp_dir = os.path.dirname(coreg_dim_path)
            temp_fd, temp_graph = tempfile.mkstemp(suffix='.xml', dir=temp_dir)
            with os.fdopen(temp_fd, 'w') as f:
                f.write(graph_content)
            
            # Get cache and CPU settings from config
            cache_size = self.config.get("computing_resources", {}).get("cache", "24G")
            cpu_count = str(self.config.get("computing_resources", {}).get("cpu", 4))
            
            # Change to GPT directory to avoid path issues
            gpt_dir = os.path.dirname(gpt_path)
            original_cwd = os.getcwd()
            
            try:
                if os.path.exists(gpt_dir):
                    os.chdir(gpt_dir)
                
                # Use absolute paths
                abs_graph = os.path.abspath(temp_graph)
                abs_gpt = os.path.abspath(gpt_path)
                
                result = subprocess.run(
                    [abs_gpt, abs_graph, '-c', str(cache_size), '-q', cpu_count],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=7200  # 2 hour timeout
                )
                
                # Determine output path
                output_dim_path = os.path.join(output_folder, output_filename + ".dim")
                
                if result.returncode != 0:
                    print(f"   -> GPT ifg_stack failed: {result.stdout}")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                
                # Verify output was created
                if os.path.exists(output_dim_path) and os.path.exists(output_dim_path.replace('.dim', '.data')):
                    print(f"   -> Successfully ran ifg_stack: {output_dim_path}")
                    return output_dim_path
                else:
                    print(f"   -> Warning: Output files not found after ifg_stack")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                    
            finally:
                os.chdir(original_cwd)
                
        finally:
            if temp_graph and os.path.exists(temp_graph):
                os.remove(temp_graph)
    
    def _run_coreg_tc_graph(self, coreg_dim_path, output_folder, output_filename):
        """
        Run coreg_tc.xml graph using SNAP GPT for terrain correction.
        
        Args:
            coreg_dim_path: Path to coregistered .dim file (input)
            output_folder: Output folder for terrain-corrected coreg
            output_filename: Output filename (without extension, will have _TC suffix)
            
        Returns:
            Path to output .dim file if successful, None otherwise
        """
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Get graph template path
        graph_template_path = os.path.join(self.config['project_definition']['graphs_folder'], "coreg_tc.xml")
        if not os.path.exists(graph_template_path):
            raise RuntimeError(f"Graph template not found: {graph_template_path}")
        
        with open(graph_template_path, 'r') as f:
            graph_content = f.read()
        
        # Replace placeholders
        graph_content = graph_content.replace("COREGFILE", coreg_dim_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTCOREGFOLDER", output_folder.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTFILE", output_filename + "_TC")
        
        # Create output folder if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)
        
        # Create temporary graph file
        temp_graph = None
        try:
            temp_dir = os.path.dirname(coreg_dim_path)
            temp_fd, temp_graph = tempfile.mkstemp(suffix='.xml', dir=temp_dir)
            with os.fdopen(temp_fd, 'w') as f:
                f.write(graph_content)
            
            # Get cache and CPU settings from config
            cache_size = self.config.get("computing_resources", {}).get("cache", "24G")
            cpu_count = str(self.config.get("computing_resources", {}).get("cpu", 4))
            
            # Change to GPT directory to avoid path issues
            gpt_dir = os.path.dirname(gpt_path)
            original_cwd = os.getcwd()
            
            try:
                if os.path.exists(gpt_dir):
                    os.chdir(gpt_dir)
                
                # Use absolute paths
                abs_graph = os.path.abspath(temp_graph)
                abs_gpt = os.path.abspath(gpt_path)
                
                result = subprocess.run(
                    [abs_gpt, abs_graph, '-c', str(cache_size), '-q', cpu_count],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=7200  # 2 hour timeout
                )
                
                # Determine output path
                output_dim_path = os.path.join(output_folder, output_filename + "_TC.dim")
                
                if result.returncode != 0:
                    print(f"   -> GPT coreg_tc failed: {result.stdout}")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                
                # Verify output was created
                if os.path.exists(output_dim_path) and os.path.exists(output_dim_path.replace('.dim', '.data')):
                    print(f"   -> Successfully ran coreg_tc: {output_dim_path}")
                    return output_dim_path
                else:
                    print(f"   -> Warning: Output files not found after coreg_tc")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                    
            finally:
                os.chdir(original_cwd)
                
        finally:
            if temp_graph and os.path.exists(temp_graph):
                os.remove(temp_graph)
    
    def _run_ifg_tc_graph(self, ifg_dim_path, output_folder, output_filename):
        """
        Run ifg_tc.xml graph using SNAP GPT for terrain correction.
        
        Args:
            ifg_dim_path: Path to interferogram .dim file (input)
            output_folder: Output folder for terrain-corrected ifg
            output_filename: Output filename (without extension, will have _TC suffix)
            
        Returns:
            Path to output .dim file if successful, None otherwise
        """
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Get graph template path
        graph_template_path = os.path.join(self.config['project_definition']['graphs_folder'], "ifg_tc.xml")
        if not os.path.exists(graph_template_path):
            raise RuntimeError(f"Graph template not found: {graph_template_path}")
        
        with open(graph_template_path, 'r') as f:
            graph_content = f.read()
        
        # Replace placeholders
        graph_content = graph_content.replace("IFGFILE", ifg_dim_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTIFGFOLDER", output_folder.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTFILE", output_filename + "_TC")
        
        # Create output folder if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)
        
        # Create temporary graph file
        temp_graph = None
        try:
            temp_dir = os.path.dirname(ifg_dim_path)
            temp_fd, temp_graph = tempfile.mkstemp(suffix='.xml', dir=temp_dir)
            with os.fdopen(temp_fd, 'w') as f:
                f.write(graph_content)
            
            # Get cache and CPU settings from config
            cache_size = self.config.get("computing_resources", {}).get("cache", "24G")
            cpu_count = str(self.config.get("computing_resources", {}).get("cpu", 4))
            
            # Change to GPT directory to avoid path issues
            gpt_dir = os.path.dirname(gpt_path)
            original_cwd = os.getcwd()
            
            try:
                if os.path.exists(gpt_dir):
                    os.chdir(gpt_dir)
                
                # Use absolute paths
                abs_graph = os.path.abspath(temp_graph)
                abs_gpt = os.path.abspath(gpt_path)
                
                result = subprocess.run(
                    [abs_gpt, abs_graph, '-c', str(cache_size), '-q', cpu_count],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=7200  # 2 hour timeout
                )
                
                # Determine output path
                output_dim_path = os.path.join(output_folder, output_filename + "_TC.dim")
                
                if result.returncode != 0:
                    print(f"   -> GPT ifg_tc failed: {result.stdout}")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                
                # Verify output was created
                if os.path.exists(output_dim_path) and os.path.exists(output_dim_path.replace('.dim', '.data')):
                    print(f"   -> Successfully ran ifg_tc: {output_dim_path}")
                    return output_dim_path
                else:
                    print(f"   -> Warning: Output files not found after ifg_tc")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                    
            finally:
                os.chdir(original_cwd)
                
        finally:
            if temp_graph and os.path.exists(temp_graph):
                os.remove(temp_graph)
    
    def _add_phase_virtual_band_to_ifg_tc(self, ifg_tc_dim_path):
        """
        Add a Phase virtual band to the terrain-corrected interferogram .dim file.
        The Phase band name is derived from the Intensity band name by replacing "Intensity" with "Phase".
        
        Args:
            ifg_tc_dim_path: Path to the terrain-corrected interferogram .dim file
            
        Returns:
            bool: True if successful, False otherwise
        """
        if not os.path.exists(ifg_tc_dim_path):
            print(f"   -> Warning: .dim file not found: {ifg_tc_dim_path}")
            return False
        
        try:
            # Parse the .dim XML file
            tree = ET.parse(ifg_tc_dim_path)
            root = tree.getroot()
            
            # Find Image_Interpretation section
            image_interpretation = root.find('.//Image_Interpretation')
            if image_interpretation is None:
                print(f"   -> Warning: Image_Interpretation section not found in .dim file")
                return False
            
            # Find all Spectral_Band_Info elements
            band_infos = image_interpretation.findall('.//Spectral_Band_Info')
            
            # Find Intensity band to derive Phase band name
            intensity_band_name = None
            intensity_band_info = None
            max_band_index = -1
            
            for band_info in band_infos:
                band_name_elem = band_info.find('BAND_NAME')
                band_index_elem = band_info.find('BAND_INDEX')
                
                if band_index_elem is not None:
                    try:
                        idx = int(band_index_elem.text)
                        if idx > max_band_index:
                            max_band_index = idx
                    except:
                        pass
                
                if band_name_elem is not None and 'Intensity' in band_name_elem.text:
                    intensity_band_name = band_name_elem.text
                    intensity_band_info = band_info
                    break
            
            if not intensity_band_name:
                print(f"   -> Warning: Intensity band not found in .dim file")
                return False
            
            # Create Phase band name by replacing "Intensity" with "Phase"
            phase_band_name = intensity_band_name.replace("Intensity", "Phase")
            
            # Check if Phase band already exists
            for band_info in band_infos:
                band_name_elem = band_info.find('BAND_NAME')
                if band_name_elem is not None and band_name_elem.text == phase_band_name:
                    print(f"   -> Phase band already exists: {phase_band_name}")
                    return True
            
            # Get band properties from Intensity band
            band_raster_width = intensity_band_info.find('BAND_RASTER_WIDTH')
            band_raster_height = intensity_band_info.find('BAND_RASTER_HEIGHT')
            data_type = intensity_band_info.find('DATA_TYPE')
            no_data_value_used = intensity_band_info.find('NO_DATA_VALUE_USED')
            no_data_value = intensity_band_info.find('NO_DATA_VALUE')
            
            # Create new Spectral_Band_Info for Phase virtual band
            new_band_info = ET.SubElement(image_interpretation, 'Spectral_Band_Info')
            
            # Set BAND_INDEX (next available index)
            new_band_index = ET.SubElement(new_band_info, 'BAND_INDEX')
            new_band_index.text = str(max_band_index + 1)
            
            # Set BAND_DESCRIPTION
            band_desc = ET.SubElement(new_band_info, 'BAND_DESCRIPTION')
            band_desc.text = 'Phase from complex interferogram'
            
            # Set BAND_NAME
            band_name = ET.SubElement(new_band_info, 'BAND_NAME')
            band_name.text = phase_band_name
            
            # Copy raster dimensions
            if band_raster_width is not None:
                new_width = ET.SubElement(new_band_info, 'BAND_RASTER_WIDTH')
                new_width.text = band_raster_width.text
            
            if band_raster_height is not None:
                new_height = ET.SubElement(new_band_info, 'BAND_RASTER_HEIGHT')
                new_height.text = band_raster_height.text
            
            # Set DATA_TYPE
            if data_type is not None:
                new_data_type = ET.SubElement(new_band_info, 'DATA_TYPE')
                new_data_type.text = data_type.text
            
            # Set PHYSICAL_UNIT
            physical_unit = ET.SubElement(new_band_info, 'PHYSICAL_UNIT')
            physical_unit.text = 'phase'
            
            # Set other required fields
            solar_flux = ET.SubElement(new_band_info, 'SOLAR_FLUX')
            solar_flux.text = '0.0'
            
            band_wavelen = ET.SubElement(new_band_info, 'BAND_WAVELEN')
            band_wavelen.text = '0.0'
            
            bandwidth = ET.SubElement(new_band_info, 'BANDWIDTH')
            bandwidth.text = '0.0'
            
            scaling_factor = ET.SubElement(new_band_info, 'SCALING_FACTOR')
            scaling_factor.text = '1.0'
            
            scaling_offset = ET.SubElement(new_band_info, 'SCALING_OFFSET')
            scaling_offset.text = '0.0'
            
            log10_scaled = ET.SubElement(new_band_info, 'LOG10_SCALED')
            log10_scaled.text = 'false'
            
            # Copy NO_DATA_VALUE settings
            if no_data_value_used is not None:
                new_no_data_used = ET.SubElement(new_band_info, 'NO_DATA_VALUE_USED')
                new_no_data_used.text = no_data_value_used.text
            
            if no_data_value is not None:
                new_no_data = ET.SubElement(new_band_info, 'NO_DATA_VALUE')
                new_no_data.text = no_data_value.text
            
            # Set VIRTUAL_BAND flag
            virtual_band = ET.SubElement(new_band_info, 'VIRTUAL_BAND')
            virtual_band.text = 'true'
            
            # Set EXPRESSION for phase calculation
            # Phase = atan2(imaginary_part, real_part) from complex interferogram
            # Assuming the interferogram has real and imaginary bands, or I and Q bands
            # We need to find the complex band names
            # Common pattern: ifg has bands like "i_*" and "q_*" or "real_*" and "imag_*"
            # Expression: atan2(q_band, i_band) or atan2(imag_band, real_band)
            
            # Try to find I and Q bands or real/imag bands
            i_band_name = None
            q_band_name = None
            real_band_name = None
            imag_band_name = None
            
            for band_info_check in band_infos:
                band_name_elem_check = band_info_check.find('BAND_NAME')
                if band_name_elem_check is not None:
                    band_name_text = band_name_elem_check.text
                    if band_name_text.startswith('i_') or band_name_text.startswith('I_'):
                        i_band_name = band_name_text
                    elif band_name_text.startswith('q_') or band_name_text.startswith('Q_'):
                        q_band_name = band_name_text
                    elif 'real' in band_name_text.lower():
                        real_band_name = band_name_text
                    elif 'imag' in band_name_text.lower() or 'imaginary' in band_name_text.lower():
                        imag_band_name = band_name_text
            
            # Create expression based on available bands
            if i_band_name and q_band_name:
                expression = f'{i_band_name} == 0.0 ? 0.0 : atan2({q_band_name}, {i_band_name})'
            elif real_band_name and imag_band_name:
                expression = f'{real_band_name} == 0.0 ? 0.0 : atan2({imag_band_name}, {real_band_name})'
            else:
                # Fallback: try to use the interferogram band directly if it's complex
                # For complex bands, phase can be computed as atan2(imag(band), real(band))
                # But we need to know the band name - use the first complex band we find
                ifg_band_name = None
                for band_info_check in band_infos:
                    band_name_elem_check = band_info_check.find('BAND_NAME')
                    if band_name_elem_check is not None:
                        band_name_text = band_name_elem_check.text
                        # Skip intensity and coherence bands
                        if 'Intensity' not in band_name_text and 'Coherence' not in band_name_text:
                            ifg_band_name = band_name_text
                            break
                
                if ifg_band_name:
                    # Use atan2 with imag() and real() functions
                    expression = f'{ifg_band_name} == 0.0 ? 0.0 : atan2(imag({ifg_band_name}), real({ifg_band_name}))'
                else:
                    print(f"   -> Warning: Could not determine complex band names for phase calculation")
                    return False
            
            expression_elem = ET.SubElement(new_band_info, 'EXPRESSION')
            expression_elem.text = expression
            
            # Write updated XML back to file
            tree.write(ifg_tc_dim_path, encoding='ISO-8859-1', xml_declaration=True)
            
            print(f"   -> Added Phase virtual band '{phase_band_name}' with expression: {expression}")
            return True
            
        except Exception as e:
            print(f"   -> Error adding Phase virtual band: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _rename_orthorectified_files(self, ifg_tc_dim_path):
        """
        Rename orthorectifiedLat_HH and orthorectifiedLon_HH files to remove _HH suffix,
        and update all references in .hdr and .dim files.
        
        Args:
            ifg_tc_dim_path: Path to the terrain-corrected interferogram .dim file
            
        Returns:
            bool: True if successful, False otherwise
        """
        if not os.path.exists(ifg_tc_dim_path):
            print(f"   -> Warning: .dim file not found: {ifg_tc_dim_path}")
            return False
        
        try:
            data_folder = os.path.join(os.path.dirname(ifg_tc_dim_path), os.path.basename(ifg_tc_dim_path).replace('.dim', '.data'))
            
            if not os.path.exists(data_folder):
                print(f"   -> Warning: .data folder not found: {data_folder}")
                return False
            
            # Files to rename
            files_to_rename = [
                ('orthorectifiedLat_HH.hdr', 'orthorectifiedLat.hdr'),
                ('orthorectifiedLat_HH.img', 'orthorectifiedLat.img'),
                ('orthorectifiedLon_HH.hdr', 'orthorectifiedLon.hdr'),
                ('orthorectifiedLon_HH.img', 'orthorectifiedLon.img')
            ]
            
            # Rename files
            for old_name, new_name in files_to_rename:
                old_path = os.path.join(data_folder, old_name)
                new_path = os.path.join(data_folder, new_name)
                
                if os.path.exists(old_path):
                    if os.path.exists(new_path):
                        print(f"   -> Warning: Target file already exists, removing: {new_path}")
                        os.remove(new_path)
                    os.rename(old_path, new_path)
                    print(f"   -> Renamed: {old_name} -> {new_name}")
                else:
                    print(f"   -> Warning: Source file not found: {old_path}")
            
            # Update .hdr files
            for hdr_file in ['orthorectifiedLat.hdr', 'orthorectifiedLon.hdr']:
                hdr_path = os.path.join(data_folder, hdr_file)
                if os.path.exists(hdr_path):
                    with open(hdr_path, 'r') as f:
                        content = f.read()
                    
                    # Replace band names in .hdr file
                    content = content.replace('orthorectifiedLat_HH', 'orthorectifiedLat')
                    content = content.replace('orthorectifiedLon_HH', 'orthorectifiedLon')
                    
                    with open(hdr_path, 'w') as f:
                        f.write(content)
                    print(f"   -> Updated band names in: {hdr_file}")
            
            # Update .dim file
            with open(ifg_tc_dim_path, 'r', encoding='ISO-8859-1') as f:
                dim_content = f.read()
            
            # Replace all occurrences in .dim file
            dim_content = dim_content.replace('orthorectifiedLat_HH', 'orthorectifiedLat')
            dim_content = dim_content.replace('orthorectifiedLon_HH', 'orthorectifiedLon')
            
            with open(ifg_tc_dim_path, 'w', encoding='ISO-8859-1') as f:
                f.write(dim_content)
            
            print(f"   -> Updated all references in .dim file")
            return True
            
        except Exception as e:
            print(f"   -> Error renaming orthorectified files: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _convert_tif_to_dimap(self, json_path):
        """
        Convert aligned TIF file to BEAM-DIMAP format using SNAP GPT.
        Creates a temporary graph XML, runs GPT, and outputs .dim/.data files with same base name.
        
        Args:
            tif_path: Path to the input TIF file
            
        Returns:
            str: Path to the output .dim file, or None if conversion failed
        """
        if not os.path.exists(json_path):
            raise RuntimeError(f"TIF file does not exist: {json_path}")
        
        # Get output path (same name, different extension)
        base_name = os.path.splitext(json_path)[0].replace("_extended", "")
        output_dim_path = base_name + ".dim"
        
        # Check if output already exists
        if os.path.exists(output_dim_path) and os.path.exists(base_name + ".data"):
            print(f"   -> BEAM-DIMAP file already exists: {output_dim_path}")
            return output_dim_path
        
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Create temporary graph XML - simple Read and Write
        # Note: GCPs are handled properly in save_aligned_cint16_preserve_tiepoints_capella
        # If GCPs cause issues, they will be handled when updating the .dim file
        graph_template = """<graph id="Graph">
                                <version>1.0</version>
                                <node id="Read">
                                    <operator>Read</operator>
                                    <sources/>
                                    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
                                    <file>INPUT_TIF</file>
                                    </parameters>
                                </node>
                                <node id="Write">
                                    <operator>Write</operator>
                                    <sources>
                                    <sourceProduct refid="Read"/>
                                    </sources>
                                    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
                                    <file>OUTPUT_DIM</file>
                                    <formatName>BEAM-DIMAP</formatName>
                                    </parameters>
                                </node>
                                <applicationData id="Presentation">
                                    <Description/>
                                    <node id="Read">
                                    <displayPosition x="37.0" y="134.0"/>
                                    </node>
                                    <node id="Write">
                                    <displayPosition x="455.0" y="135.0"/>
                                    </node>
                                </applicationData>
                                </graph>
                        """
        
        # Replace placeholders
        graph_content = graph_template.replace("INPUT_TIF", json_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUT_DIM", output_dim_path.replace("\\", "/"))
        
        # Create temporary graph file
        temp_graph = None
        try:
            # Create temp file in the same directory as the TIF to avoid path issues
            temp_dir = os.path.dirname(json_path)
            temp_fd, temp_graph = tempfile.mkstemp(suffix='.xml', dir=temp_dir)
            with os.fdopen(temp_fd, 'w') as f:
                f.write(graph_content)
            
            # Get cache and CPU settings from config
            cache_size = self.config.get("computing_resources", {}).get("cache", "24G")
            cpu_count = str(self.config.get("computing_resources", {}).get("cpu", 4))
            
            # Run SNAP GPT
            print(f"   -> Converting {os.path.basename(json_path)} to BEAM-DIMAP format...")
            
            # Change to GPT directory to avoid path issues
            gpt_dir = os.path.dirname(gpt_path)
            original_cwd = os.getcwd()
            
            try:
                if os.path.exists(gpt_dir):
                    os.chdir(gpt_dir)
                
                # Use absolute paths for graph and files
                abs_graph = os.path.abspath(temp_graph)
                abs_gpt = os.path.abspath(gpt_path)
                
                result = subprocess.run(
                    [abs_gpt, abs_graph, '-c', str(cache_size), '-q', cpu_count],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=3600  # 1 hour timeout
                )
                
                if result.returncode != 0:
                    print(f"   -> GPT conversion failed: {result.stdout}")
                    return None
                
                # Verify output was created
                if os.path.exists(output_dim_path) and os.path.exists(base_name + ".data"):
                    print(f"   -> Successfully converted to BEAM-DIMAP: {output_dim_path}")
                    return output_dim_path
                else:
                    print(f"   -> Warning: GPT completed but output files not found")
                    return None
                    
            finally:
                os.chdir(original_cwd)
                
        except subprocess.TimeoutExpired:
            print(f"   -> GPT conversion timed out for {json_path}")
            return None
        except Exception as e:
            print(f"   -> Error running GPT conversion: {e}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            # Clean up temporary graph file
            if temp_graph and os.path.exists(temp_graph):
                try:
                    os.remove(temp_graph)
                except Exception:
                    pass
    
    def _update_doppler_coefficients(self, dim_path, extended_json_path):
        """
        Update Doppler_Centroid_Coefficients in .dim file using coefficients from extended.json.
        Computes coefficients from frequency_doppler_centroid_polynomial in extended.json.
        Format matches Sentinel-1 style with 3 coefficients per dop_coef_list and multiple lists.
        
        Args:
            dim_path: Path to the .dim file
            extended_json_path: Path to the _extended.json file
            
        Returns:
            bool: True if update was successful, False otherwise
        """
        if not os.path.exists(dim_path):
            print(f"   -> Warning: .dim file not found: {dim_path}")
            return False
        
        if not os.path.exists(extended_json_path):
            print(f"   -> Warning: Extended JSON not found: {extended_json_path}")
            return False
        
        try:
            # Load extended JSON
            with open(extended_json_path, 'r') as f:
                ext_json = json.load(f)
            
            # Extract Doppler coefficients from extended.json - use ALL content
            freq_dop_poly = ext_json.get('collect', {}).get('image', {}).get('frequency_doppler_centroid_polynomial', {})
            coefficients_2d = freq_dop_poly.get('coefficients', [])
            poly_type = freq_dop_poly.get('type', 'standard')
            poly_dimension = freq_dop_poly.get('dimension', 2)
            poly_degree = freq_dop_poly.get('degree', 3)
            
            if not coefficients_2d or len(coefficients_2d) == 0:
                print(f"   -> Warning: No Doppler coefficients found in extended.json")
                return False
            
            # Convert to numpy array and ensure float64 precision
            coefficients_2d = np.array(coefficients_2d, dtype=np.float64)
            
            # Verify we have the expected 4x4 matrix (degree 3 = 4 coefficients per dimension)
            if coefficients_2d.shape[0] != 4 or coefficients_2d.shape[1] != 4:
                print(f"   -> Warning: Expected 4x4 coefficient matrix (degree 3), got {coefficients_2d.shape}")
                # Pad or truncate to ensure 4x4
                new_coeffs = np.zeros((4, 4), dtype=np.float64)
                rows = min(4, coefficients_2d.shape[0])
                cols = min(4, coefficients_2d.shape[1])
                new_coeffs[:rows, :cols] = coefficients_2d[:rows, :cols]
                coefficients_2d = new_coeffs
            
            # Convert back to list for processing
            coefficients_2d = coefficients_2d.tolist()
            
            # Extract timing and geometry information
            first_line_time_str = ext_json.get('collect', {}).get('image', {}).get('image_geometry', {}).get('first_line_time')
            stop_timestamp_str = ext_json.get('collect', {}).get('stop_timestamp')
            delta_line_time = ext_json.get('collect', {}).get('image', {}).get('image_geometry', {}).get('delta_line_time', 0.0)
            range_to_first_sample = ext_json.get('collect', {}).get('image', {}).get('image_geometry', {}).get('range_to_first_sample', 0.0)
            num_rows = ext_json.get('collect', {}).get('image', {}).get('rows', 0)
            
            # Compute slant_range_time in nanoseconds: range (meters) / speed_of_light (m/s) * 1e9
            SPEED_OF_LIGHT = 299792458.0  # m/s
            slant_range_time_ns = (range_to_first_sample / SPEED_OF_LIGHT) * 1e9 if range_to_first_sample > 0 else 0.0
            
            # Parse start and stop times
            try:
                if first_line_time_str:
                    time_str_clean = first_line_time_str.replace('Z', '+00:00')
                    start_time = datetime.fromisoformat(time_str_clean)
                else:
                    start_time = None
                
                if stop_timestamp_str:
                    time_str_clean = stop_timestamp_str.replace('Z', '+00:00')
                    stop_time = datetime.fromisoformat(time_str_clean)
                else:
                    stop_time = None
            except Exception as e:
                print(f"   -> Warning: Could not parse timestamps: {e}")
                start_time = None
                stop_time = None
            
            # Use the number of rows in coefficients_2d as the number of entries
            # Each row represents one set of coefficients (4 coefficients per row)
            num_entries = len(coefficients_2d)
            
            # Compute time spacing based on acquisition duration
            time_spacing_seconds = None
            duration_seconds = None
            if start_time and stop_time:
                duration_seconds = (stop_time - start_time).total_seconds()
                # Distribute entries evenly across the acquisition duration
                if num_entries > 1:
                    time_spacing_seconds = duration_seconds / (num_entries - 1)
                else:
                    time_spacing_seconds = 0.0
                print(f"   -> Using {num_entries} coefficient sets from extended.json, spacing: {time_spacing_seconds:.6f}s over {duration_seconds:.3f}s duration")
            elif delta_line_time > 0 and num_rows > 0:
                # Use line timing if available
                duration_seconds = delta_line_time * num_rows
                if num_entries > 1:
                    time_spacing_seconds = duration_seconds / (num_entries - 1)
                else:
                    time_spacing_seconds = 0.0
                print(f"   -> Using {num_entries} coefficient sets from extended.json, spacing: {time_spacing_seconds:.6f}s (computed from line timing)")
            else:
                # Fallback: use a default spacing
                time_spacing_seconds = 0.25  # Default 0.25s spacing
                print(f"   -> Using {num_entries} coefficient sets from extended.json, default spacing: {time_spacing_seconds:.6f}s")
            
            # Check if .dim file exists and has content
            if os.path.getsize(dim_path) == 0:
                print(f"   -> Warning: .dim file is empty: {dim_path}")
                return False
            
            # Parse the .dim XML file
            try:
                tree = ET.parse(dim_path)
                root = tree.getroot()
            except ET.ParseError as e:
                print(f"   -> Warning: Failed to parse .dim file {dim_path}: {e}")
                # Try to read first few lines for debugging
                try:
                    with open(dim_path, 'r', encoding='ISO-8859-1') as f:
                        first_lines = ''.join(f.readlines()[:5])
                        print(f"   -> First lines of file: {first_lines[:200]}")
                except:
                    pass
                return False
            
            # Find Doppler_Centroid_Coefficients element
            # First try to find existing element
            dop_coef_elements = root.findall('.//MDElem[@name="Doppler_Centroid_Coefficients"]')
            
            # If not found, try to find Metadata_Attributes or similar parent and create it
            if not dop_coef_elements:
                # Look for Metadata_Attributes or similar structure
                metadata_attrs = root.findall('.//Metadata_Attributes')
                if metadata_attrs:
                    for meta_attr in metadata_attrs:
                        dop_elem = ET.SubElement(meta_attr, 'MDElem')
                        dop_elem.set('name', 'Doppler_Centroid_Coefficients')
                        dop_coef_elements = [dop_elem]
                        print(f"   -> Created Doppler_Centroid_Coefficients element in Metadata_Attributes")
                        break
            
            if not dop_coef_elements:
                print(f"   -> Warning: Could not find or create Doppler_Centroid_Coefficients element in .dim file")
                # Debug: print XML structure
                print(f"   -> Debug: Root tag = {root.tag}, Root attrib = {root.attrib}")
                return False
            
            # Update each Doppler_Centroid_Coefficients element
            for dop_elem in dop_coef_elements:
                # Handle self-closing elements (convert to regular element)
                if len(dop_elem) == 0 and dop_elem.text is None:
                    # It's a self-closing element, we can just add children to it
                    pass
                
                # Remove existing dop_coef_list elements
                for child in list(dop_elem):
                    if child.tag == 'MDElem' and child.get('name', '').startswith('dop_coef_list'):
                        dop_elem.remove(child)
                
                # Create dop_coef_list entries - one for each row of coefficients
                # Each row has 4 coefficients, use them directly without interpolation
                for entry_idx in range(1, num_entries + 1):
                    # Get coefficients directly from the row (preserve all 4 coefficients)
                    row_coeffs = coefficients_2d[entry_idx - 1]  # 0-indexed
                    
                    # Ensure we have exactly 4 coefficients
                    if len(row_coeffs) < 4:
                        # Pad with zeros if needed
                        row_coeffs = list(row_coeffs) + [0.0] * (4 - len(row_coeffs))
                    elif len(row_coeffs) > 4:
                        # Truncate if more than 4
                        row_coeffs = row_coeffs[:4]
                    
                    # Compute time for this entry
                    if start_time and time_spacing_seconds is not None:
                        entry_time = start_time + timedelta(seconds=(entry_idx - 1) * time_spacing_seconds)
                        # Format: DD-MMM-YYYY HH:MM:SS.microseconds with uppercase month (e.g., "27-JUN-2025 22:51:04.778704")
                        zero_dop_time_formatted = entry_time.strftime('%d-%b-%Y %H:%M:%S.%f').upper()
                    else:
                        zero_dop_time_formatted = datetime.now().strftime('%d-%b-%Y %H:%M:%S.%f').upper()
                    
                    # Create dop_coef_list.N element
                    dop_list_elem = ET.SubElement(dop_elem, 'MDElem')
                    dop_list_elem.set('name', f'dop_coef_list.{entry_idx}')
                    
                    # Add zero_doppler_time
                    zero_dop_attr = ET.SubElement(dop_list_elem, 'MDATTR')
                    zero_dop_attr.set('name', 'zero_doppler_time')
                    zero_dop_attr.set('type', 'utc')
                    zero_dop_attr.set('mode', 'rw')
                    zero_dop_attr.text = zero_dop_time_formatted
                    
                    # Add slant_range_time (computed from range_to_first_sample)
                    slant_range_attr = ET.SubElement(dop_list_elem, 'MDATTR')
                    slant_range_attr.set('name', 'slant_range_time')
                    slant_range_attr.set('desc', 'Slant Range Time')
                    slant_range_attr.set('unit', 'ns')
                    slant_range_attr.set('type', 'float64')
                    slant_range_attr.set('mode', 'rw')
                    slant_range_attr.text = f'{slant_range_time_ns:.15f}'
                    
                    # Add all 4 coefficients from the row (preserve all content from extended.json)
                    for i, coeff_value in enumerate(row_coeffs, start=1):
                        coeff_elem = ET.SubElement(dop_list_elem, 'MDElem')
                        coeff_elem.set('name', f'coefficient.{i}')
                        
                        coeff_attr = ET.SubElement(coeff_elem, 'MDATTR')
                        coeff_attr.set('name', 'dop_coef')
                        coeff_attr.set('desc', 'Doppler Centroid Coefficient')
                        coeff_attr.set('unit', '')
                        coeff_attr.set('type', 'float64')
                        coeff_attr.set('mode', 'rw')
                        # Format coefficient using scientific notation for small values to preserve precision
                        # Use scientific notation if absolute value < 1e-6, otherwise use decimal format
                        if abs(coeff_value) < 1e-6 and coeff_value != 0.0:
                            coeff_attr.text = f'{coeff_value:.15e}'
                        else:
                            coeff_attr.text = f'{coeff_value:.15f}'
            
            # Write updated XML back to file
            # Preserve XML declaration and encoding
            tree.write(dim_path, encoding='ISO-8859-1', xml_declaration=True)
            
            print(f"   -> Successfully updated Doppler coefficients in {os.path.basename(dim_path)} ({num_entries} entries)")
            return True
            
        except Exception as e:
            print(f"   -> Error updating Doppler coefficients: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _update_abstracted_metadata(self, dim_path, extended_json_path, regular_json_path=None):
        """
        Update Abstracted_Metadata MDATTR elements in .dim file using data from extended.json.
        Updates fields like first_line_time, last_line_time, PASS, SAMPLE_TYPE, etc.
        
        Args:
            dim_path: Path to the .dim file
            extended_json_path: Path to the _extended.json file
            regular_json_path: Optional path to regular .json file (for corner coordinates)
            
        Returns:
            bool: True if update was successful, False otherwise
        """
        if not os.path.exists(dim_path):
            print(f"   -> Warning: .dim file not found: {dim_path}")
            return False
        
        if not os.path.exists(extended_json_path):
            print(f"   -> Warning: Extended JSON not found: {extended_json_path}")
            return False
        
        try:
            # Load extended JSON
            with open(extended_json_path, 'r') as f:
                ext_json = json.load(f)
            
            # Load regular JSON if available (for corner coordinates)
            regular_json = None
            if regular_json_path and os.path.exists(regular_json_path):
                try:
                    with open(regular_json_path, 'r') as f:
                        regular_json = json.load(f)
                except Exception as e:
                    print(f"   -> Warning: Could not load regular JSON: {e}")
            
            # Extract fields from extended JSON
            collect = ext_json.get('collect', {})
            image = collect.get('image', {})
            image_geometry = image.get('image_geometry', {})
            state = collect.get('state', {})
            
            # Extract timing information
            first_line_time_str = image_geometry.get('first_line_time')
            delta_line_time = image_geometry.get('delta_line_time', 0.0)
            num_rows = image.get('rows', 0)
            
            # Compute last_line_time
            last_line_time_str = None
            if first_line_time_str and delta_line_time > 0 and num_rows > 0:
                try:
                    time_str_clean = first_line_time_str.replace('Z', '+00:00')
                    first_time = datetime.fromisoformat(time_str_clean)
                    last_time = first_time + timedelta(seconds=delta_line_time * (num_rows - 1))
                    last_line_time_str = last_time.strftime('%d-%b-%Y %H:%M:%S.%f')[:-3]  # Format: DD-MMM-YYYY HH:MM:SS.mmm
                except Exception as e:
                    print(f"   -> Warning: Could not compute last_line_time: {e}")
            
            # Format first_line_time
            formatted_first_line_time = None
            if first_line_time_str:
                try:
                    time_str_clean = first_line_time_str.replace('Z', '+00:00')
                    first_time = datetime.fromisoformat(time_str_clean)
                    formatted_first_line_time = first_time.strftime('%d-%b-%Y %H:%M:%S.%f')[:-3]
                except Exception as e:
                    print(f"   -> Warning: Could not format first_line_time: {e}")
            
            # Extract PASS (ASCENDING/DESCENDING)
            direction = state.get('direction', '').upper()
            pass_value = 'ASCENDING' if direction == 'ASCENDING' else 'DESCENDING'
            
            # Extract SAMPLE_TYPE (COMPLEX or DETECTED)
            data_type = image.get('data_type', '')
            sample_type = 'COMPLEX' if data_type.startswith('C') else 'DETECTED'
            
            # Extract corner coordinates from geometry if available
            corner_coords = {}
            if regular_json and 'geometry' in regular_json:
                try:
                    geometry = regular_json.get('geometry', {})
                    coordinates = geometry.get('coordinates', [])
                    if coordinates and len(coordinates) > 0:
                        polygon = coordinates[0]  # First ring of polygon
                        if len(polygon) >= 4:
                            # Assuming: [first_near, first_far, last_far, last_near, ...]
                            # First point (first_near)
                            if len(polygon) > 0:
                                corner_coords['first_near_long'] = polygon[0][0]
                                corner_coords['first_near_lat'] = polygon[0][1]
                            # Second point (first_far)
                            if len(polygon) > 1:
                                corner_coords['first_far_long'] = polygon[1][0]
                                corner_coords['first_far_lat'] = polygon[1][1]
                            # Third point (last_far)
                            if len(polygon) > 2:
                                corner_coords['last_far_long'] = polygon[2][0]
                                corner_coords['last_far_lat'] = polygon[2][1]
                            # Fourth point (last_near)
                            if len(polygon) > 3:
                                corner_coords['last_near_long'] = polygon[3][0]
                                corner_coords['last_near_lat'] = polygon[3][1]
                except Exception as e:
                    print(f"   -> Warning: Could not extract corner coordinates: {e}")
            
            # Parse the .dim XML file
            try:
                tree = ET.parse(dim_path)
                root = tree.getroot()
            except ET.ParseError as e:
                print(f"   -> Warning: Failed to parse .dim file {dim_path}: {e}")
                return False
            
            # Find Abstracted_Metadata element
            abstracted_metadata = root.findall('.//MDElem[@name="Abstracted_Metadata"]')
            
            if not abstracted_metadata:
                print(f"   -> Warning: Abstracted_Metadata element not found in .dim file")
                return False
            
            # Update MDATTR elements
            updated_count = 0
            for md_elem in abstracted_metadata:
                # Update first_line_time
                if formatted_first_line_time:
                    mdattr = md_elem.find('.//MDATTR[@name="first_line_time"]')
                    if mdattr is not None:
                        mdattr.text = formatted_first_line_time
                        updated_count += 1
                
                # Update last_line_time
                if last_line_time_str:
                    mdattr = md_elem.find('.//MDATTR[@name="last_line_time"]')
                    if mdattr is not None:
                        mdattr.text = last_line_time_str
                        updated_count += 1
                
                # Update PASS
                mdattr = md_elem.find('.//MDATTR[@name="PASS"]')
                if mdattr is not None:
                    mdattr.text = pass_value
                    updated_count += 1
                
                # Update SAMPLE_TYPE
                mdattr = md_elem.find('.//MDATTR[@name="SAMPLE_TYPE"]')
                if mdattr is not None:
                    mdattr.text = sample_type
                    updated_count += 1
                
                # Update corner coordinates
                for corner_name, corner_value in corner_coords.items():
                    mdattr = md_elem.find(f'.//MDATTR[@name="{corner_name}"]')
                    if mdattr is not None:
                        mdattr.text = str(corner_value)
                        updated_count += 1
            
            # Write updated XML back to file
            tree.write(dim_path, encoding='ISO-8859-1', xml_declaration=True)
            
            if updated_count > 0:
                print(f"   -> Updated {updated_count} Abstracted_Metadata MDATTR fields in .dim file")
            else:
                print(f"   -> Warning: No MDATTR fields were updated")
            
            return updated_count > 0
            
        except Exception as e:
            print(f"   -> Error updating Abstracted_Metadata: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _find_files_in_folder(self, folder_path, patterns):
        """
        Find files matching patterns in a folder.
        Returns a dictionary with pattern keys and matching file paths.
        """
        found_files = {}
        if not os.path.exists(folder_path):
            return found_files
        
        for pattern in patterns:
            matches = glob.glob(os.path.join(folder_path, pattern))
            if matches:
                found_files[pattern] = matches[0]  # Take first match
        
        return found_files
    
    def _get_master_files(self):
        """Get master files (json, tif, slc) from master folder."""
        # Master folder should contain a date subfolder
        master_date_folders = [f for f in os.listdir(self.master_folder) 
                              if os.path.isdir(os.path.join(self.master_folder, f)) and re.match(r'^\d{8}$', f)]
        
        if not master_date_folders:
            raise RuntimeError(f"No date folders found in master folder: {self.master_folder}")
        
        master_date_folder = os.path.join(self.master_folder, master_date_folders[0])
        
        # Find files
        patterns = ['*_extended.json', '*.json', '*.tif']
        master_files = self._find_files_in_folder(master_date_folder, patterns)
        
        # For SLC, use the same .tif file (as in test.py example)
        master_json = master_files.get('*_extended.json')
        master_json_regular = master_files.get('*.json')
        # Exclude extended JSON from regular JSON if they're the same file
        if master_json_regular and master_json:
            if os.path.basename(master_json_regular) == os.path.basename(master_json) or '_extended' in master_json_regular:
                master_json_regular = None
        master_tif = master_files.get('*.tif')
        
        if not master_json or not master_tif:
            raise RuntimeError(f"Missing master files in {master_date_folder}. Found: {master_files}")
        
        return master_json, master_tif, master_tif, master_json_regular  # json, img, slc, regular_json
    
    def _get_slave_files(self, slave_date_folder):
        """Get slave files (json, tif, slc) from a slave date folder."""
        patterns = ['*_extended.json', '*.json', '*.tif']
        slave_files = self._find_files_in_folder(slave_date_folder, patterns)
        
        slave_json = slave_files.get('*_extended.json')
        slave_json_regular = slave_files.get('*.json')
        # Exclude extended JSON from regular JSON if they're the same file
        if slave_json_regular and slave_json:
            if os.path.basename(slave_json_regular) == os.path.basename(slave_json) or '_extended' in slave_json_regular:
                slave_json_regular = None
        slave_tif = slave_files.get('*.tif')
        
        if not slave_json or not slave_tif:
            return None, None, None, None
        
        return slave_json, slave_tif, slave_tif, slave_json_regular  # json, img, slc, regular_json
    
    def process(self):
        """Process alignment for all slaves."""
        print("=" * 60)
        print("Starting Data Alignment")
        print("=" * 60)
        
        # Get master files
        try:
            master_json, master_img, master_slc, master_json_regular = self._get_master_files()
            print(f"Master JSON: {master_json}")
            print(f"Master Image/SLC: {master_img}")
            
            # Convert master TIF to BEAM-DIMAP format FIRST
            print(f"\n-> Converting master TIF to BEAM-DIMAP format...")
            master_dim_path = self._convert_tif_to_dimap(master_json)
            if master_dim_path:
                # Update Doppler coefficients in .dim file
                print(f"   -> Updating Doppler coefficients in master .dim file...")
                self._update_doppler_coefficients(master_dim_path, master_json)
                # Update Abstracted_Metadata MDATTR fields
                print(f"   -> Updating Abstracted_Metadata in master .dim file...")
                self._update_abstracted_metadata(master_dim_path, master_json, master_json_regular)
            else:
                print(f"⚠️  Warning: Master TIF to BEAM-DIMAP conversion failed")
                return False
        except Exception as e:
            print(f"❌ Error getting master files: {e}")
            return False
        
        # Get all slave date folders
        if not os.path.exists(self.slaves_folder):
            print(f"   -> Slaves folder does not exist: {self.slaves_folder}")
            return False
        
        slave_date_folders = [f for f in os.listdir(self.slaves_folder) 
                             if os.path.isdir(os.path.join(self.slaves_folder, f)) and re.match(r'^\d{8}$', f)]
        
        if not slave_date_folders:
            print(f"   -> No slave date folders found in: {self.slaves_folder}")
            return False
        
        print(f"Found {len(slave_date_folders)} slave date folders")
        print("-" * 60)
        
        # Process each slave
        success_count = 0
        fail_count = 0
        
        for slave_date in sorted(slave_date_folders):
            slave_date_folder = os.path.join(self.slaves_folder, slave_date)
            print(f"\n[{sorted(slave_date_folders).index(slave_date) + 1}] Processing slave: {slave_date}")
            
            # Initialize variables for cleanup
            output_filename = None
            output_folder = None
            
            try:
                # Get slave files
                slave_json, slave_img, slave_slc, slave_json_regular = self._get_slave_files(slave_date_folder)
                
                if not slave_json or not slave_img:
                    print(f"   -> Skipping {slave_date}: Missing required files")
                    fail_count += 1
                    continue
                
                print(f"   Slave JSON: {slave_json}")
                print(f"   Slave Image/SLC: {slave_img}")
                
                # Convert slave TIF to BEAM-DIMAP format FIRST
                slave_dim_path = self._convert_tif_to_dimap(slave_json)
                if not slave_dim_path:
                    print(f"⚠️  Warning: Slave TIF to BEAM-DIMAP conversion failed for {slave_date}")
                    fail_count += 1
                    continue
                
                # Update Doppler coefficients in slave .dim file
                self._update_doppler_coefficients(slave_dim_path, slave_json)
                # Update Abstracted_Metadata MDATTR fields
                self._update_abstracted_metadata(slave_dim_path, slave_json, slave_json_regular)
                time.sleep(1)
                
                # Determine output paths
                output_folder = self.config['project_definition']['coreg_folder']  # Output in slave date folder
                output_filename = os.path.basename(master_dim_path).split('_')[-2][:8] + '_' + os.path.basename(slave_dim_path).split('_')[-2][:8]
                coreg_dim_path = os.path.join(output_folder, output_filename + ".dim")
                
                # Check if coreg output already exists
                if os.path.exists(coreg_dim_path) and os.path.exists(coreg_dim_path.replace('.dim', '.data')):
                    print(f"   -> Coreg output already exists: {output_filename}. Skipping coreg_stack...")
                else:
                    # Run coreg_stack graph
                    print(f"   -> Running coreg_stack graph...")
                    coreg_dim_path = self._run_coreg_stack_graph(
                        master_dim_path=master_dim_path,
                        slave_dim_path=slave_dim_path,
                        output_folder=output_folder,
                        output_filename=output_filename
                    )
                    
                    if not coreg_dim_path:
                        print(f"   ⚠️  Warning: coreg_stack graph failed")
                        # Cleanup already handled in _run_coreg_stack_graph
                        fail_count += 1
                        continue
                time.sleep(1)
                
                # Run ifg_stack graph to create interferogram
                ifg_output_folder = self.config['project_definition'].get('ifg_folder', output_folder)  # Use ifg_folder if available, else use coreg_folder
                ifg_output_filename = output_filename  # Use same filename as coreg output
                ifg_dim_path = os.path.join(ifg_output_folder, ifg_output_filename + ".dim")
                
                # Check if ifg output already exists
                if os.path.exists(ifg_dim_path) and os.path.exists(ifg_dim_path.replace('.dim', '.data')):
                    print(f"   -> IFG output already exists: {ifg_output_filename}. Skipping ifg_stack...")
                else:
                    print(f"   -> Running ifg_stack graph...")
                    try:
                        ifg_dim_path = self._run_ifg_stack_graph(
                            coreg_dim_path=coreg_dim_path,
                            output_folder=ifg_output_folder,
                            output_filename=ifg_output_filename
                        )
                        
                        if not ifg_dim_path:
                            print(f"   ⚠️  Warning: ifg_stack graph failed")
                            self._cleanup_incomplete_dimap(coreg_dim_path)
                            fail_count += 1
                            continue
                    except Exception as e:
                        print(f"   ⚠️  Warning: ifg_stack graph error: {e}")
                        self._cleanup_incomplete_dimap(ifg_dim_path)
                        fail_count += 1
                        continue
                
                # Run terrain correction for coregistered data
                coreg_tc_output_folder = output_folder  # Use same folder as coreg
                coreg_tc_output_filename = output_filename
                coreg_tc_dim_path = os.path.join(coreg_tc_output_folder, coreg_tc_output_filename + "_TC.dim")
                
                # Check if coreg_tc output already exists
                if os.path.exists(coreg_tc_dim_path) and os.path.exists(coreg_tc_dim_path.replace('.dim', '.data')):
                    print(f"   -> Coreg TC output already exists: {coreg_tc_output_filename}_TC. Skipping coreg_tc...")
                else:
                    print(f"   -> Running coreg_tc graph...")
                    try:
                        coreg_tc_dim_path = self._run_coreg_tc_graph(
                            coreg_dim_path=coreg_dim_path,
                            output_folder=coreg_tc_output_folder,
                            output_filename=coreg_tc_output_filename
                        )
                        
                        if not coreg_tc_dim_path:
                            print(f"   ⚠️  Warning: coreg_tc graph failed")
                            # Don't fail the whole process, just warn
                        else:
                            print(f"   -> Successfully completed coreg terrain correction")
                    except Exception as e:
                        print(f"   ⚠️  Warning: coreg_tc graph error: {e}")
                        # Don't fail the whole process, just warn
                
                # Run terrain correction for interferogram
                ifg_tc_output_folder = ifg_output_folder  # Use same folder as ifg
                ifg_tc_output_filename = ifg_output_filename
                ifg_tc_dim_path = os.path.join(ifg_tc_output_folder, ifg_tc_output_filename + "_TC.dim")
                
                # Check if ifg_tc output already exists
                if os.path.exists(ifg_tc_dim_path) and os.path.exists(ifg_tc_dim_path.replace('.dim', '.data')):
                    print(f"   -> IFG TC output already exists: {ifg_tc_output_filename}_TC. Skipping ifg_tc...")
                    # Still check if Phase virtual band needs to be added
                    print(f"   -> Checking Phase virtual band in ifg_tc...")
                    self._add_phase_virtual_band_to_ifg_tc(ifg_tc_dim_path)
                    # Rename orthorectified files to remove _HH suffix
                    print(f"   -> Renaming orthorectified files...")
                    self._rename_orthorectified_files(ifg_tc_dim_path)
                else:
                    print(f"   -> Running ifg_tc graph...")
                    try:
                        ifg_tc_dim_path = self._run_ifg_tc_graph(
                            ifg_dim_path=ifg_dim_path,
                            output_folder=ifg_tc_output_folder,
                            output_filename=ifg_tc_output_filename
                        )
                        
                        if not ifg_tc_dim_path:
                            print(f"   ⚠️  Warning: ifg_tc graph failed")
                            # Don't fail the whole process, just warn
                        else:
                            print(f"   -> Successfully completed ifg terrain correction")
                            
                            # Add Phase virtual band to ifg_tc output
                            print(f"   -> Adding Phase virtual band to ifg_tc...")
                            self._add_phase_virtual_band_to_ifg_tc(ifg_tc_dim_path)
                            # Rename orthorectified files to remove _HH suffix
                            print(f"   -> Renaming orthorectified files...")
                            self._rename_orthorectified_files(ifg_tc_dim_path)
                            
                    except Exception as e:
                        print(f"   ⚠️  Warning: ifg_tc graph error: {e}")
                        # Don't fail the whole process, just warn
                
                success_count += 1
            except Exception as e:
                print(f"   ❌ Error processing slave {slave_date}: {e}")
                import traceback
                traceback.print_exc()
                
                # Clean up any incomplete files that might have been created
                if output_filename and output_folder:
                    try:
                        # Clean up coreg files if they exist
                        coreg_output_path = os.path.join(output_folder, output_filename + ".dim")
                        self._cleanup_incomplete_dimap(coreg_output_path)
                        
                        # Clean up ifg files if they exist
                        ifg_output_folder = self.config['project_definition'].get('ifg_folder', output_folder)
                        ifg_output_path = os.path.join(ifg_output_folder, output_filename + ".dim")
                        self._cleanup_incomplete_dimap(ifg_output_path)
                    except Exception as cleanup_error:
                        print(f"   -> Warning: Failed to cleanup incomplete files: {cleanup_error}")
                
                fail_count += 1
        
        print("\n" + "=" * 60)
        print(f"Data alignment Summary: {success_count} succeeded, {fail_count} failed")
        print("=" * 60)
        
        return fail_count == 0


if __name__ == "__main__":
    try:
        coreg_ifg = CoregIFG("default")
        coreg_ifg.process()
    except Exception as e:
        print(f"CoregIFG fails due to\n{e}")
        import traceback
        traceback.print_exc()
