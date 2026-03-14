# type: ignore
import os
import sys
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import time
import shutil

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser


class CoregIFG:
    def __init__(self, project_name="default"):
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        
        self.master_folder = self.config["project_definition"]["master_folder"]
        self.slaves_folder = self.config["project_definition"]["slaves_folder"]
    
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

    def _run_coreg_stack_graph(self, master_xml_path, slave_xml_path, output_folder, output_filename):
        """
        Run coreg_stack.xml graph using SNAP GPT.
        
        Args:
            master_xml_path: Path to master TerraSAR-X product XML
            slave_xml_path: Path to slave TerraSAR-X product XML
            output_folder: Output folder for coregistered data
            output_filename: Output filename (without extension)
            
        Returns:
            str: Path to output .dim file or None if failed
        """
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Read graph template (TerrSarX reader)
        graph_template_path = os.path.join(project_path, "modules", "snap2stamps", "graphs", "coreg_stack.xml")
        if not os.path.exists(graph_template_path):
            raise RuntimeError(f"Graph template not found: {graph_template_path}")
        
        with open(graph_template_path, 'r') as f:
            graph_content = f.read()
        
        # Replace placeholders
        graph_content = graph_content.replace("MASTER", master_xml_path.replace("\\", "/"))
        graph_content = graph_content.replace("SLAVE", slave_xml_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTCOREGFOLDER", output_folder.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTFILE", output_filename)
        
        # Create output folder if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)
        
        # Create temporary graph file
        temp_graph = None
        try:
            temp_dir = os.path.dirname(master_xml_path)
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
    
    def _run_tc_stack_graph(self, coreg_dim_path, output_folder, output_filename):
        """
        Run tc_stack.xml graph using SNAP GPT for terrain correction.
        
        Args:
            coreg_dim_path: Path to coregistered .dim file (input)
            output_folder: Output folder for terrain-corrected data
            output_filename: Output filename (without extension)
            
        Returns:
            Path to output .dim file if successful, None otherwise
        """
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Get graph template path
        graph_template_path = os.path.join(self.config['project_definition']['graphs_folder'], "tc_stack.xml")
        if not os.path.exists(graph_template_path):
            raise RuntimeError(f"Graph template not found: {graph_template_path}")
        
        with open(graph_template_path, 'r') as f:
            graph_content = f.read()
        
        # Replace placeholders
        graph_content = graph_content.replace("COREGFILE", coreg_dim_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTCOREGFOLDER", output_folder.replace("\\", "/"))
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
                    print(f"   -> GPT tc_stack failed: {result.stdout}")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                
                # Verify output was created
                if os.path.exists(output_dim_path) and os.path.exists(output_dim_path.replace('.dim', '.data')):
                    print(f"   -> Successfully ran tc_stack: {output_dim_path}")
                    return output_dim_path
                else:
                    print(f"   -> Warning: Output files not found after tc_stack")
                    # Clean up any incomplete files
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                    
            finally:
                os.chdir(original_cwd)
                
        finally:
            if temp_graph and os.path.exists(temp_graph):
                os.remove(temp_graph)
    
    def _run_ifg_stack_graph(self, tc_dim_path, output_folder, output_filename):
        """
        Run ifg_stack.xml graph using SNAP GPT to create interferogram.
        
        Args:
            tc_dim_path: Path to terrain-corrected .dim file (input)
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
        # Note: ifg_stack.xml now expects TCFILE (terrain-corrected input)
        graph_content = graph_content.replace("TCFILE", tc_dim_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTIFGFOLDER", output_folder.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUTFILE", output_filename)
        
        # Create output folder if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)
        
        # Create temporary graph file
        temp_graph = None
        try:
            temp_dir = os.path.dirname(tc_dim_path)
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
    
    # Note: terrain-correction (coreg_tc / ifg_tc) graphs are no longer
    # used in this workflow. We keep only coreg_stack and ifg_stack runs
    # to simplify processing and rely on downstream tooling for TC.
    
    # Note: Phase-band and orthorectified filename post-processing helpers
    # have been removed to keep this module focused on running SNAP graphs
    # (coreg_stack/ifg_stack and their terrain-correction variants).
    
    def _get_master_files(self):
        """
        Legacy helper kept for backward compatibility.

        The new TSX/standard SNAP workflow does **not** use any GeoTIFFs in the
        coreg/ifg step. Instead, we work directly with existing SNAP
        BEAM-DIMAP products (.dim) as inputs to the graph XMLs.

        This function is no longer used in the main `process()` flow.
        """
        raise RuntimeError(
            "Deprecated: _get_master_files() should not be used in the new "
            "coreg/ifg flow (no TIF conversion)."
        )
    
    def _get_slave_files(self, slave_date_folder):
        """
        Legacy helper kept for backward compatibility.

        The new TSX/standard SNAP workflow does **not** use any GeoTIFFs in the
        coreg/ifg step. Instead, we work directly with existing SNAP
        BEAM-DIMAP products (.dim) as inputs to the graph XMLs.

        This function is no longer used in the main `process()` flow.
        """
        raise RuntimeError(
            "Deprecated: _get_slave_files() should not be used in the new "
            "coreg/ifg flow (no TIF conversion)."
        )

    # ------------------------------------------------------------------
    # Helpers for direct TerraSAR-X XML-based coreg/ifg
    # ------------------------------------------------------------------
    def _find_first_tsx_xml(self, root_folder):
        """
        Recursively find the first TerraSAR-X / TanDEM-X product XML
        under a root folder.

        This is used for TSX/standard SNAP products where the original
        TerrSarX XML products are stored in date subfolders.
        """
        if not os.path.exists(root_folder):
            return None

        for dirpath, _, filenames in os.walk(root_folder):
            for fname in filenames:
                if fname.lower().endswith(".xml") and (
                    fname.startswith("TSX1_SAR__") or fname.startswith("TDX1_SAR__")
                ):
                    return os.path.join(dirpath, fname)
        return None

    def _get_master_xml_for_graph(self):
        """
        Get master TerraSAR-X XML path to be used directly by the
        SNAP coreg_stack graph (TerrSarX reader).

        Priority:
        1. Use explicit master path from project_definition.master if it ends with .xml
        2. Otherwise, search recursively under master_folder for the first TSX/TDX XML
        """
        # 1) Try explicit master path from config
        master_cfg_path = self.config["project_definition"].get("master")
        if master_cfg_path and str(master_cfg_path).lower().endswith(".xml"):
            if os.path.exists(master_cfg_path):
                return master_cfg_path

        # 2) Fallback: search inside master_folder
        xml_path = self._find_first_tsx_xml(self.master_folder)
        if not xml_path:
            raise RuntimeError(
                f"No TerraSAR-X master XML product found. Checked master='{master_cfg_path}' "
                f"and searched under '{self.master_folder}'."
            )
        return xml_path

    def _get_slave_xml_for_graph(self, slave_date_folder):
        """
        Get slave TerraSAR-X XML path inside a given slave date folder.

        We assume each date folder contains a single TSX/TDX product
        TerrSarX XML to be used as the slave.
        """
        xml_path = self._find_first_tsx_xml(slave_date_folder)
        return xml_path
    
    def _read_bbox_from_in_json(self):
        """
        Read BBOX from in.json.
        Expected format in in.json: "BBOX": [x, y, w, h]
        Returns: string "x,y,w,h" for SNAP Subset operator
        """
        in_json_path = os.path.join(project_path, "in.json")
        if not os.path.exists(in_json_path):
            print(f"   -> Warning: in.json not found at {in_json_path}. Skipping subsetting.")
            return None
        
        try:
            import json
            with open(in_json_path, 'r') as f:
                data = json.load(f)
            
            bbox = data.get("BBOX")
            if not bbox or len(bbox) != 4:
                print(f"   -> Warning: Invalid or missing BBOX in in.json: {bbox}. Skipping subsetting.")
                return None
            
            # Format: x,y,w,h
            return f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"
        except Exception as e:
            print(f"   -> Warning: Error reading in.json: {e}. Skipping subsetting.")
            return None

    def _run_subset_graph(self, input_path, output_folder, output_filename, region):
        """
        Run tosubset.xml graph using SNAP GPT.
        
        Args:
            input_path: Path to input .dim file or XML product
            output_folder: Output folder for subsetted data
            output_filename: Output filename (without extension)
            region: Subset region string "x,y,w,h"
            
        Returns:
            str: Path to output .dim file or None if failed
        """
        # Get GPT path from config
        gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path")
        if not gpt_path or not os.path.exists(gpt_path):
            raise RuntimeError(f"GPT executable not found: {gpt_path}")
        
        # Read graph template
        graph_template_path = os.path.join(project_path, "modules", "snap2stamps", "graphs", "tosubset.xml")
        if not os.path.exists(graph_template_path):
            raise RuntimeError(f"Graph template not found: {graph_template_path}")
        
        with open(graph_template_path, 'r') as f:
            graph_content = f.read()
        
        # Replace placeholders
        graph_content = graph_content.replace("INPUT", input_path.replace("\\", "/"))
        graph_content = graph_content.replace("OUTPUT", os.path.join(output_folder, output_filename).replace("\\", "/"))
        graph_content = graph_content.replace("SUBSETREGION", region)
        
        # Create output folder if it doesn't exist
        os.makedirs(output_folder, exist_ok=True)
        
        # Create temporary graph file
        temp_graph = None
        try:
            temp_dir = os.path.dirname(input_path) if os.path.exists(os.path.dirname(input_path)) else output_folder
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
                    print(f"   -> GPT subset failed: {result.stdout}")
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                
                # Verify output was created
                if os.path.exists(output_dim_path) and os.path.exists(output_dim_path.replace('.dim', '.data')):
                    print(f"   -> Successfully ran subset: {output_dim_path}")
                    return output_dim_path
                else:
                    print(f"   -> Warning: Output files not found after subset")
                    self._cleanup_incomplete_dimap(output_dim_path)
                    return None
                    
            finally:
                os.chdir(original_cwd)
                
        finally:
            if temp_graph and os.path.exists(temp_graph):
                os.remove(temp_graph)

    def process(self):
        """
        Process coregistration and interferogram generation for all slaves.
        Includes subsetting step if BBOX is provided in in.json.
        """
        print("=" * 60)
        print("Starting Data Alignment")
        print("=" * 60)
        
        # Read BBOX for subsetting
        bbox_region = self._read_bbox_from_in_json()
        subset_folder = os.path.join(self.config['project_definition']['coreg_folder'], "subset")
        if bbox_region:
            print(f"Subsetting enabled with region: {bbox_region}")
            print(f"Subset output folder: {subset_folder}")
        else:
            print("No BBOX found or valid in in.json. Proceeding without subsetting.")

        # Helper to extract date (YYYYMMDD)
        def extract_date(path):
            # Try to find 8 digit date
            match = re.search(r'(\d{8})', os.path.basename(path))
            if match:
                return match.group(1)
            return "unknown"

        # Get master TerraSAR-X XML
        try:
            master_xml_path = self._get_master_xml_for_graph()
            print(f"Master TerraSAR-X XML product: {master_xml_path}")
            
            # Subset Master if needed
            if bbox_region:
                m_date = extract_date(master_xml_path)
                master_subset_filename = f"{m_date}_SUBSET"
                master_subset_path = os.path.join(subset_folder, master_subset_filename + ".dim")
                
                if os.path.exists(master_subset_path) and os.path.exists(master_subset_path.replace('.dim', '.data')):
                     print(f"   -> Master subset already exists: {master_subset_path}")
                     master_xml_path = master_subset_path
                else:
                    print(f"   -> Subsetting Master...")
                    subset_result = self._run_subset_graph(master_xml_path, subset_folder, master_subset_filename, bbox_region)
                    if subset_result:
                        master_xml_path = subset_result
                    else:
                        print("   ❌ Failed to subset Master. Aborting.")
                        return False

        except Exception as e:
            print(f"❌ Error locating master .dim product: {e}")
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
            base_filename = None
            output_folder = None
            coreg_succeeded = False
            tc_succeeded = False
            
            try:
                # Get slave TerraSAR-X XML directly
                slave_xml_path = self._get_slave_xml_for_graph(slave_date_folder)
                if not slave_xml_path:
                    print(f"   -> Skipping {slave_date}: No TerraSAR-X XML product found in {slave_date_folder}")
                    fail_count += 1
                    continue

                print(f"   Slave TerraSAR-X XML product: {slave_xml_path}")
                
                # Subset Slave if needed
                if bbox_region:
                    s_date = extract_date(slave_xml_path)
                    slave_subset_filename = f"{s_date}_SUBSET"
                    slave_subset_path = os.path.join(subset_folder, slave_subset_filename + ".dim")
                    
                    if os.path.exists(slave_subset_path) and os.path.exists(slave_subset_path.replace('.dim', '.data')):
                        print(f"   -> Slave subset already exists: {slave_subset_path}")
                        slave_xml_path = slave_subset_path
                    else:
                        print(f"   -> Subsetting Slave...")
                        subset_result = self._run_subset_graph(slave_xml_path, subset_folder, slave_subset_filename, bbox_region)
                        if subset_result:
                            slave_xml_path = subset_result
                        else:
                            print(f"   ⚠️ Failed to subset Slave {slave_date}. Skipping.")
                            fail_count += 1
                            continue

                time.sleep(1)
                
                # Determine output paths
                output_folder = self.config['project_definition']['coreg_folder']
                
                # Extract dates again (in case they weren't extracted or paths changed)
                # If subsetted, path is .../YYYYMMDD_SUBSET.dim. extract_date should still work if it looks for 8 digits.
                m_date = extract_date(master_xml_path)
                s_date = extract_date(slave_xml_path)
                
                base_filename = f"{m_date}_{s_date}"
                
                # Coreg output: masterdate_slavedate_COREG.dim
                coreg_output_filename = base_filename + "_COREG"
                coreg_dim_path = os.path.join(output_folder, coreg_output_filename + ".dim")
                
                # Check if coreg output already exists
                if os.path.exists(coreg_dim_path) and os.path.exists(coreg_dim_path.replace('.dim', '.data')):
                    print(f"   -> Coreg output already exists: {coreg_output_filename}. Skipping coreg_stack...")
                    coreg_succeeded = True  # Mark as succeeded since it exists
                else:
                    # Run coreg_stack graph
                    print(f"   -> Running coreg_stack graph (TerrSarX -> BEAM-DIMAP)...")
                    coreg_dim_path = self._run_coreg_stack_graph(
                        master_xml_path=master_xml_path,
                        slave_xml_path=slave_xml_path,
                        output_folder=output_folder,
                        output_filename=coreg_output_filename
                    )
                    
                    if not coreg_dim_path:
                        print(f"   ⚠️  Warning: coreg_stack graph failed")
                        # Cleanup already handled in _run_coreg_stack_graph
                        fail_count += 1
                        continue
                    else:
                        coreg_succeeded = True  # Mark as succeeded
                time.sleep(1)
                
                # Run terrain correction (tc_stack) on coregistered data
                tc_output_folder = output_folder  # Use same folder as coreg
                # TC output: masterdate_slavedate.dim (no suffix)
                tc_output_filename = base_filename
                tc_dim_path = os.path.join(tc_output_folder, tc_output_filename + ".dim")
                
                # Check if tc output already exists
                if os.path.exists(tc_dim_path) and os.path.exists(tc_dim_path.replace('.dim', '.data')):
                    print(f"   -> TC output already exists: {tc_output_filename}. Skipping tc_stack...")
                    tc_succeeded = True  # Mark as succeeded since it exists
                else:
                    print(f"   -> Running tc_stack graph (terrain correction)...")
                    try:
                        tc_dim_path = self._run_tc_stack_graph(
                            coreg_dim_path=coreg_dim_path,
                            output_folder=tc_output_folder,
                            output_filename=tc_output_filename
                        )
                        
                        if not tc_dim_path:
                            print(f"   ⚠️  Warning: tc_stack graph failed, but keeping COREG output")
                            # Keep COREG output even if TC fails - don't clean it up
                            fail_count += 1
                            continue
                        else:
                            tc_succeeded = True  # Mark as succeeded
                    except Exception as e:
                        print(f"   ⚠️  Warning: tc_stack graph error: {e}, but keeping COREG output")
                        # Only clean up incomplete TC output, keep COREG
                        self._cleanup_incomplete_dimap(tc_dim_path)
                        fail_count += 1
                #         continue
                
                # TEMPORARY: Skip TC, use Coreg output as input for IFG
                # print("   -> Skipping TC step as requested. Using Coreg output for IFG.")
                # tc_dim_path = coreg_dim_path
                tc_succeeded = True # Treat as succeeded to avoid cleanup issues

                time.sleep(1)
                
                # Run ifg_stack graph to create interferogram (now takes TC file as input)
                ifg_output_folder = self.config['project_definition'].get('ifg_folder', output_folder)  # Use ifg_folder if available, else use coreg_folder
                # IFG output: masterdate_slavedate.dim (same as TC, no suffix)
                ifg_output_filename = base_filename
                ifg_dim_path = os.path.join(ifg_output_folder, ifg_output_filename + ".dim")
                
                # Check if ifg output already exists
                if os.path.exists(ifg_dim_path) and os.path.exists(ifg_dim_path.replace('.dim', '.data')):
                    print(f"   -> IFG output already exists: {ifg_output_filename}. Skipping ifg_stack...")
                else:
                    print(f"   -> Running ifg_stack graph (from TC input)...")
                    try:
                        ifg_dim_path = self._run_ifg_stack_graph(
                            tc_dim_path=tc_dim_path,
                            output_folder=ifg_output_folder,
                            output_filename=ifg_output_filename
                        )
                        
                        if not ifg_dim_path:
                            print(f"   ⚠️  Warning: ifg_stack graph failed, but keeping COREG and TC outputs")
                            # Keep COREG and TC outputs even if IFG fails - don't clean them up
                            fail_count += 1
                            continue

                    except Exception as e:
                        print(f"   ⚠️  Warning: ifg_stack graph error: {e}, but keeping COREG and TC outputs")
                        # Only clean up incomplete IFG output, keep COREG and TC
                        ifg_output_path = os.path.join(ifg_output_folder, ifg_output_filename + ".dim")
                        self._cleanup_incomplete_dimap(ifg_output_path)
                        fail_count += 1
                        continue
                
                success_count += 1
            except Exception as e:
                print(f"   ❌ Error processing slave {slave_date}: {e}")
                import traceback
                traceback.print_exc()
                
                # Clean up any incomplete files that might have been created
                # Only clean up outputs that failed, not ones that succeeded
                if base_filename and output_folder:
                    try:
                        # Only clean up if the step didn't succeed
                        if not coreg_succeeded:
                            coreg_output_path = os.path.join(output_folder, base_filename + "_COREG.dim")
                            self._cleanup_incomplete_dimap(coreg_output_path)
                        
                        # if not tc_succeeded:
                        #     tc_output_path = os.path.join(output_folder, base_filename + ".dim")
                        #     self._cleanup_incomplete_dimap(tc_output_path)
                        
                        # Always clean up incomplete IFG (since we don't track IFG success in outer exception)
                        ifg_output_folder = self.config['project_definition'].get('ifg_folder', output_folder)
                        ifg_output_path = os.path.join(ifg_output_folder, base_filename + ".dim")
                        self._cleanup_incomplete_dimap(ifg_output_path)
                    except Exception as cleanup_error:
                        print(f"   -> Warning: Failed to cleanup incomplete files: {cleanup_error}")
                
                fail_count += 1

            # Remove BAND 6 from TC output (which is coreg output in this case)
            # User requested: "after run ifg, remove all BAND 6 from .dim of tc output"
            self._remove_band_6(tc_dim_path)
        
        print("\n" + "=" * 60)
        print(f"Data alignment Summary: {success_count} succeeded, {fail_count} failed")
        print("=" * 60)
        
        return fail_count == 0

    def _remove_band_6(self, dim_path):
        """
        Remove Spectral_Band_Info and Data_File with BAND_INDEX 6 from the .dim file.
        """
        try:
            if not os.path.exists(dim_path):
                print(f"   -> Warning: Cannot remove BAND 6, file not found: {dim_path}")
                return

            tree = ET.parse(dim_path)
            root = tree.getroot()
            
            changed = False
            
            # 1. Remove from Image_Interpretation -> Spectral_Band_Info
            image_interpretation = root.find('Image_Interpretation')
            if image_interpretation is not None:
                bands_to_remove = []
                for band_info in image_interpretation.findall('Spectral_Band_Info'):
                    band_index = band_info.find('BAND_INDEX')
                    if band_index is not None and band_index.text == '6':
                        bands_to_remove.append(band_info)
                
                for band in bands_to_remove:
                    image_interpretation.remove(band)
                    changed = True
                    print(f"   -> Removed Spectral_Band_Info for BAND 6 from {os.path.basename(dim_path)}")
            
            # 2. Remove from Data_Access -> Data_File
            data_access = root.find('Data_Access')
            if data_access is not None:
                files_to_remove = []
                for data_file in data_access.findall('Data_File'):
                    band_index = data_file.find('BAND_INDEX')
                    if band_index is not None and band_index.text == '6':
                        files_to_remove.append(data_file)
                
                for dfile in files_to_remove:
                    data_access.remove(dfile)
                    changed = True
                    print(f"   -> Removed Data_File for BAND 6 from {os.path.basename(dim_path)}")
            
            if changed:
                tree.write(dim_path)
                
        except Exception as e:
            print(f"   -> Warning: Failed to remove BAND 6 from {dim_path}: {e}")


if __name__ == "__main__":
    try:
        coreg_ifg = CoregIFG("default")
        coreg_ifg.process()
    except Exception as e:
        print(f"CoregIFG fails due to\n{e}")
        import traceback
        traceback.print_exc()
