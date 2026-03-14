import os
import sys
import json
import time
import psutil
import subprocess
import threading
import uuid
from datetime import datetime
from flask import Flask, jsonify, request, Response
from flask_cors import CORS
import pandas as pd
import re

app = Flask(__name__)
CORS(app)

# Configuration
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
IN_JSON_PATH = os.path.join(BASE_DIR, 'in.json')
CONTROL_JSON_PATH = os.path.join(BASE_DIR, 'control.json')
VINSAR_SCRIPT = os.path.join(BASE_DIR, 'vinsar.py')
CACHE_DIR = os.path.join(os.path.dirname(__file__), 'cache')
TASKS_FILE = os.path.join(CACHE_DIR, 'tasks.json')

if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)

# Global State
process = None
log_lines = []
task_queue = [] # List of {"id": str, "config": dict, "status": str, ...}
queue_running = False
worker_thread = None
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Status Constants
STATUS_PENDING = "PENDING"
STATUS_RUNNING = "RUNNING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"
STATUS_STOPPED = "STOPPED"

# Global state for streaming
log_listeners = [] 

def save_tasks():
    try:
        # Create a summary of tasks to save
        summary = []
        for t in task_queue:
            t_copy = t.copy()
            if 'logs' in t_copy: del t_copy['logs']
            summary.append(t_copy)
        with open(TASKS_FILE, 'w') as f:
            json.dump(summary, f, indent=4)
    except Exception as e:
        print(f"Error saving tasks: {e}")

def load_tasks():
    global task_queue
    try:
        if os.path.exists(TASKS_FILE):
            with open(TASKS_FILE, 'r') as f:
                task_queue = json.load(f)
            print(f"Loaded {len(task_queue)} tasks from cache")
    except Exception as e:
        print(f"Error loading tasks: {e}")

def append_task_log(task_id, line):
    log_file = os.path.join(CACHE_DIR, f"{task_id}.log")
    try:
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(line + "\n")
    except Exception as e:
        print(f"Error writing log for {task_id}: {e}")

def read_task_logs(task_id):
    log_file = os.path.join(CACHE_DIR, f"{task_id}.log")
    if os.path.exists(log_file):
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                return f.readlines()
        except:
            return []
    return []

def parse_vector(val):
    """
    Robustly parses strings like '[1.2 3.4]', '[1.2, nan, 3.4]', or '[np.float64(1.2) ...]'
    into a list of floats.
    """
    if pd.isna(val): return []
    if isinstance(val, (int, float)): return [float(val)]
    raw_str = str(val).strip()
    if not (raw_str.startswith('[') or raw_str.startswith('{')):
        try: return [float(raw_str)]
        except: return []
    
    # 1. Remove numpy type wrappers like np.float64(...)
    clean_str = re.sub(r"np\.\w+\((.*?)\)", r"\1", raw_str)
    # 2. Extract all numbers (including scientific, NaNs, and infinity)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?|nan|NaN|inf|Inf", clean_str)
    
    res = []
    for n in nums:
        try:
            v_lower = n.lower()
            if v_lower == 'nan': res.append(float('nan'))
            elif v_lower == 'inf': res.append(float('inf'))
            else: res.append(float(n))
        except:
            res.append(float('nan'))
    return res

def pick_best_val(nums, preferred_idx=3):
    """
    Picking logic: 
    1. If preferred index exists and is NOT nan, use it.
    2. Otherwise, if index 0 (Global) exists and is NOT nan, use it.
    3. Otherwise, use first non-nan value found.
    4. Default to 0.0
    """
    if not nums: return 0.0, "None"
    
    # Try preferred (usually Upward)
    if len(nums) > preferred_idx and not pd.isna(nums[preferred_idx]):
        return nums[preferred_idx], f"Component {preferred_idx}"
    
    # Try Global (index 0)
    if len(nums) > 0 and not pd.isna(nums[0]):
        return nums[0], "Global"
    
    # Try anything else
    for i, v in enumerate(nums):
        if not pd.isna(v):
            return v, f"Component {i}"
            
    return 0.0, "None"

def read_logs():
    """Reads stdout from the process and appends to log_lines and the current running task."""
    global process, task_queue, log_listeners
    if process:
        for line in iter(process.stdout.readline, ''):
            if line:
                line_stripped = line.strip()
                log_lines.append(line_stripped)
                
                # Broadcoast to all active stream listeners
                for listener in log_listeners[:]:
                    try:
                        listener(line_stripped)
                    except:
                        log_listeners.remove(listener)

                # Find currently running task and append log
                for task in task_queue:
                    if task['status'] == STATUS_RUNNING:
                        append_task_log(task['id'], line_stripped)
                        break
            else:
                break

def run_process_for_task(task):
    global process, log_lines

    # 1. Apply Configuration — merge with existing in.json to preserve fields not managed by UI
    try:
        existing_in = {}
        if os.path.exists(IN_JSON_PATH):
            with open(IN_JSON_PATH, 'r') as f:
                existing_in = json.load(f)
        # Merge: existing values are base, task config overrides them
        merged_in = {**existing_in, **task['config']['in']}
        with open(IN_JSON_PATH, 'w') as f:
            json.dump(merged_in, f, indent=4)
        with open(CONTROL_JSON_PATH, 'w') as f:
            json.dump(task['config']['control'], f, indent=4)
    except Exception as e:
        task['status'] = STATUS_FAILED
        task['error'] = f"Config Error: {str(e)}"
        task['ended_at'] = datetime.now().isoformat()
        return

    # 2. Start Process
    log_lines = [] 
    task['started_at'] = datetime.now().isoformat()
    task['status'] = STATUS_RUNNING
    
    try:
        process = subprocess.Popen(
            [sys.executable, "-u", VINSAR_SCRIPT], # ADDED -u for unbuffered
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1, # Line buffered
            universal_newlines=True
        )
        
        # Start log reader for this process
        t = threading.Thread(target=read_logs)
        t.daemon = True
        t.start()
        
        process.wait() # Wait for completion
        
        task['ended_at'] = datetime.now().isoformat()
        if process.returncode == 0:
            task['status'] = STATUS_COMPLETED
        else:
            task['status'] = STATUS_FAILED
            task['error'] = f"Process exited with code {process.returncode}"
        save_tasks()
            
    except Exception as e:
        task['status'] = STATUS_FAILED
        task['error'] = str(e)
        task['ended_at'] = datetime.now().isoformat()
        save_tasks()
    finally:
        process = None

def queue_worker():
    global queue_running, task_queue
    print("Queue worker started")
    while True:
        if not queue_running:
            time.sleep(1)
            continue
            
        # Find next pending task
        pending_task = next((t for t in task_queue if t['status'] == STATUS_PENDING), None)
        
        if pending_task:
            run_process_for_task(pending_task)
        else:
            # No tasks pending, just wait
            time.sleep(1)

# Start background worker
worker_thread = threading.Thread(target=queue_worker, daemon=True)
worker_thread.start()

@app.route('/api/status', methods=['GET'])
def get_status():
    try:
        global process, queue_running
        proc_status = "IDLE"
        if process and process.poll() is None:
            proc_status = "RUNNING"
        return jsonify({
            "status": proc_status,
            "queue_running": queue_running
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/stats/dashboard', methods=['GET'])
def get_dashboard_stats():
    try:
        completed_tasks = len([t for t in task_queue if t['status'] == STATUS_COMPLETED])
        failed_tasks = len([t for t in task_queue if t['status'] == STATUS_FAILED])
        total_tasks = len(task_queue)
        project_count = 0
        if os.path.exists(RESULTS_DIR):
            for root, _, files in os.walk(RESULTS_DIR):
                for f in files:
                    if f.endswith('.csv'):
                        project_count += 1
        return jsonify({
            "tasks": {"total": total_tasks, "completed": completed_tasks, "failed": failed_tasks},
            "projects_count": project_count,
            "system": {"cpu": psutil.cpu_percent(), "ram": psutil.virtual_memory().percent}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/queue', methods=['GET'])
def get_queue():
    try:
        start_date = request.args.get('start') # ISO 8601 YYYY-MM-DD
        end_date = request.args.get('end')
        
        # Use a copy to avoid modification during iteration
        tasks_to_return = list(task_queue)
        
        if start_date and str(start_date).strip():
            sd = str(start_date).strip()
            tasks_to_return = [t for t in tasks_to_return if t.get('created_at', '') >= sd]
        if end_date and str(end_date).strip():
            ed = str(end_date).strip()
            # End date is inclusive of the day
            tasks_to_return = [t for t in tasks_to_return if t.get('created_at', '') <= ed + "T23:59:59"]

        return jsonify({"tasks": tasks_to_return})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/queue/add', methods=['POST'])
def add_task():
    data = request.json
    task = {
        "id": str(uuid.uuid4()),
        "config": data['config'], # Expects {in: {}, control: {}}
        "status": STATUS_PENDING,
        "created_at": datetime.now().isoformat(),
    }
    task_queue.append(task)
    save_tasks()
    return jsonify({"success": True, "task_id": task["id"]})

@app.route('/api/queue/start', methods=['POST'])
def start_queue():
    global queue_running
    queue_running = True
    return jsonify({"success": True})

@app.route('/api/queue/run_task/<task_id>', methods=['POST'])
def run_specific_task(task_id):
    global queue_running
    task = next((t for t in task_queue if t['id'] == task_id), None)
    if not task:
        return jsonify({"error": "Task not found"}), 404
    
    # Reset status to PENDING so worker picks it up
    task['status'] = STATUS_PENDING
    task['started_at'] = None
    task['ended_at'] = None
    task['error'] = None
    
    # Clear log file
    log_file = os.path.join(CACHE_DIR, f"{task_id}.log")
    if os.path.exists(log_file): os.remove(log_file)
    
    save_tasks()
    # Auto-start queue if stopped
    queue_running = True
    
    return jsonify({"success": True})

@app.route('/api/queue/stop', methods=['POST'])
def stop_queue():
    global queue_running, process
    queue_running = False
    # If a process is running, we might want to kill it too, or let it finish.
    # User request implies "Stop" button usually kills running things.
    # Let's support immediate kill of current process if exists
    if process and process.poll() is None:
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children(recursive=True):
                child.terminate()
            parent.terminate()
        except:
            pass
    return jsonify({"success": True})

@app.route('/api/queue/cancel_task/<task_id>', methods=['POST'])
def cancel_task(task_id):
    global process
    task = next((t for t in task_queue if t['id'] == task_id), None)
    if not task:
        return jsonify({"error": "Task not found"}), 404
    
    if task['status'] == STATUS_PENDING:
        task['status'] = "CANCELLED"
    elif task['status'] == STATUS_RUNNING:
        # If it is the currently running task, kill the process
        if process and process.poll() is None:
            try:
                parent = psutil.Process(process.pid)
                for child in parent.children(recursive=True):
                    child.terminate()
                parent.terminate()
            except:
                pass
        task['status'] = "CANCELLED"
        task['error'] = "Cancelled by user"
        task['ended_at'] = datetime.now().isoformat()
    
    save_tasks()
    return jsonify({"success": True})

@app.route('/api/queue/delete_task/<task_id>', methods=['POST'])
def delete_task(task_id):
    global task_queue
    task = next((t for t in task_queue if t['id'] == task_id), None)
    if not task:
        return jsonify({"error": "Task not found"}), 404
    
    # If running, cancel it first implicitly
    if task['status'] == STATUS_RUNNING:
        cancel_task(task_id)

    task_queue = [t for t in task_queue if t['id'] != task_id]
    save_tasks()
    
    # Delete log file
    log_file = os.path.join(CACHE_DIR, f"{task_id}.log")
    if os.path.exists(log_file): os.remove(log_file)

    return jsonify({"success": True})

@app.route('/api/config', methods=['GET'])
def get_config():
    try:
        with open(IN_JSON_PATH, 'r') as f:
            in_config = json.load(f)
        with open(CONTROL_JSON_PATH, 'r') as f:
            control_config = json.load(f)
        return jsonify({"in": in_config, "control": control_config})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/config', methods=['POST'])
def update_config():
    # Just update the files, doesn't affect running queue tasks which carry their own config snapshot
    data = request.json
    try:
        if 'in' in data:
            with open(IN_JSON_PATH, 'w') as f:
                json.dump(data['in'], f, indent=4)
        if 'control' in data:
            with open(CONTROL_JSON_PATH, 'w') as f:
                json.dump(data['control'], f, indent=4)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
        
@app.route('/api/logs', methods=['GET'])
def get_logs():
    return jsonify({"logs": log_lines[-100:]}) # Global tail logs

@app.route('/api/logs/<task_id>', methods=['GET'])
def get_task_logs(task_id):
    logs = read_task_logs(task_id)
    return jsonify({"logs": [l.strip() for l in logs]})

@app.route('/api/logs/stream/<task_id>')
def stream_logs(task_id):
    def generate():
        import queue
        q = queue.Queue()
        
        def callback(msg):
            q.put(msg)
            
        global log_listeners
        log_listeners.append(callback)
        
        try:
            while True:
                msg = q.get()
                if msg is None: break
                yield f"data: {json.dumps({'log': msg})}\n\n"
        finally:
            if callback in log_listeners:
                log_listeners.remove(callback)
                
    return Response(generate(), mimetype='text/event-stream')


@app.route('/api/data/files', methods=['GET'])
def get_data_files():
    csv_files = []
    if not os.path.exists(RESULTS_DIR):
        return jsonify({"files": []})
    for root, dirs, files in os.walk(RESULTS_DIR):
        for file in files:
            if not file.endswith('.csv'):
                continue
            # Skip derivative files: _vector.csv and _interpolated.csv have different column structures
            if file.endswith('_vector.csv') or file.endswith('_interpolated.csv'):
                continue
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, BASE_DIR)
            # Detect XML metadata sidecar
            xml_path = full_path.replace('.csv', '.xml')
            has_metadata = os.path.exists(xml_path)
            csv_files.append({
                "name": file,
                "path": rel_path.replace('\\', '/'),
                "folder": os.path.basename(root),
                "has_metadata": has_metadata
            })
    return jsonify({"files": csv_files})

@app.route('/api/data/load', methods=['POST'])
def load_data():
    data = request.json
    file_path = os.path.join(BASE_DIR, data['path'])
    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404
        
    try:
        # For map display: only load LAT, LON, CODE, VLOS — date columns loaded on demand via /timeseries
        df = pd.read_csv(file_path, usecols=['LAT', 'LON', 'CODE', 'VLOS'])
        df['LAT'] = pd.to_numeric(df['LAT'], errors='coerce')
        df['LON'] = pd.to_numeric(df['LON'], errors='coerce')
        df = df.dropna(subset=['LAT', 'LON'])

        df['VLOS'] = df['VLOS'].apply(lambda v: pick_best_val(parse_vector(v), preferred_idx=3)[0])

        # Subsample if extremely large to prevent browser lag
        MAX_PTS = 100000
        if len(df) > MAX_PTS:
            df_display = df.iloc[::int(len(df) / MAX_PTS) or 1].copy()
        else:
            df_display = df.copy()

        anomalies_count = int((df['VLOS'].abs() > 20).sum())

        return jsonify({
            "points": df_display.to_dict(orient='records'),
            "total_points": len(df),
            "anomalies_found": anomalies_count
        })
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

# Simple global cache for the last loaded analysis dataframe
_cached_df = None
_cached_path = None

@app.route('/api/data/timeseries', methods=['POST'])
def get_timeseries():
    global _cached_df, _cached_path
    data = request.json or {}
    
    try:
        rel_path = data.get('path')
        code = data.get('code')
        
        if not rel_path or not code:
            return jsonify({"error": "Missing 'path' or 'code' parameter"}), 400
            
        file_path = os.path.join(BASE_DIR, rel_path)
        
        # Optimization: Cache the dataframe to avoid slow re-reads on every click
        if _cached_path != file_path or _cached_df is None:
            print(f"DEBUG: Loading CSV into cache: {file_path}")
            _cached_df = pd.read_csv(file_path)
            _cached_path = file_path
        
        df = _cached_df
        # Find exact row - ensure string comparison and clean data
        code_str = str(code).strip()
        row_mask = df['CODE'].astype(str).str.strip() == code_str
        
        if not row_mask.any():
            return jsonify({"error": f"Point {code_str} not found"}), 404
            
        point_data = df[row_mask].iloc[0]
        
        # Robust date detection: Columns starting with D
        date_cols = [c for c in df.columns if str(c).strip().startswith('D')]
        date_cols.sort()
        
        ts_data = []
        comp_name = "Unknown"
        
        for col in date_cols:
            col_name = str(col).strip()
            date_raw = col_name[1:] if col_name.startswith('D') else col_name
            
            nums = parse_vector(point_data[col])
            val, _ = pick_best_val(nums, preferred_idx=3)
            
            ts_data.append({
                "date": date_raw,
                "value": val
            })
            
        # Ensure sorting by date string
        ts_data.sort(key=lambda x: x['date'])
        
        # Consistent VLOS extraction
        nums_vlos = parse_vector(point_data.get('VLOS', 0))
        vlos_val, comp_picked = pick_best_val(nums_vlos, preferred_idx=3)
        
        return jsonify({
            "code": code_str,
            "timeseries": ts_data,
            "vlos": round(float(vlos_val), 4),
            "lat": float(point_data['LAT']),
            "lon": float(point_data['LON']),
            "total_epochs": len(ts_data),
            "component": comp_picked
        })
    except Exception as e:
        import traceback
        print(f"ERROR in get_timeseries: {str(e)}")
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    load_tasks()
    print(f"Server starting on port 8000...")
    print(f"Monitoring directory: {BASE_DIR}")
    app.run(host='0.0.0.0', port=8000, debug=True)
