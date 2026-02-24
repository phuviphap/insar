import os
import sqlite3
from datetime import datetime
from typing import Optional, Dict, Any, Tuple


class ImageryDB:
    """
    SQLite-backed index for preprocessed BEAM-DIMAP products.
    Tracks products by (project_name, direction, frame, orbit, date) and
    stores canonical filesystem locations so workflows can reuse data
    without re-downloading or re-splitting.
    """

    def __init__(self, imagery_root: str, project_name: Optional[str] = None):
        # Normalize and remember root; do not create folders here
        imagery_root = os.path.abspath(imagery_root).replace("\\", "/")
        self.imagery_root = imagery_root
        # Always store base project name (strip any _DESC/_ASC suffix)
        base_name = project_name or ""
        if base_name.endswith("_DESC") or base_name.endswith("_ASC"):
            base_name = base_name.rsplit("_", 1)[0]
        self.project_name = base_name or None

        # DB file lives directly under imagery_root
        os.makedirs(self.imagery_root, exist_ok=True)
        self.db_path = os.path.join(self.imagery_root, "imagery.db")
        self.db_path = os.path.abspath(self.db_path).replace("\\", "/")

        self._ensure_schema()

    # --- low level helpers -------------------------------------------------

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS imagery_products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_name TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    frame INTEGER,
                    orbit INTEGER,
                    date TEXT NOT NULL,
                    root_path TEXT NOT NULL,
                    dim_file TEXT NOT NULL,
                    data_file TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'READY',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(project_name, direction, frame, orbit, date)
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_imagery_lookup "
                "ON imagery_products(project_name, direction, frame, orbit, date)"
            )
            conn.commit()
        finally:
            conn.close()

    # --- path construction -------------------------------------------------

    def build_paths(
        self,
        project_name: str,
        direction: str,
        frame: Optional[int],
        orbit: Optional[int],
        date: str,
    ) -> Dict[str, str]:
        """
        Build canonical filesystem paths for a given acquisition.
        
        Layout (conceptual):
          imagery_root/
            project_name/
              year/
                direction/
                  frame/
                    date/
                      Data/
                        <BEAM-DIMAP *.dim/.data files>
        """
        project_name = project_name or self.project_name or "default"
        direction = (direction or "DESCENDING").upper()
        date_str = str(date)
        if len(date_str) != 8 or not date_str.isdigit():
            raise ValueError(f"Invalid date format for imagery DB: {date_str}")
        year = date_str[:4]

        frame_part = "unknown"
        if frame is not None:
            try:
                frame_part = str(int(frame))
            except Exception:
                frame_part = str(frame)

        base_dir = os.path.join(
            self.imagery_root,
            project_name,
            year,
            direction,
            frame_part,
            date_str,
        )
        base_dir = os.path.abspath(base_dir).replace("\\", "/")
        data_dir = os.path.join(base_dir, "Data").replace("\\", "/")

        return {
            "base_dir": base_dir,
            "data_dir": data_dir,
        }

    # --- lookup & registration ---------------------------------------------

    def find_product(
        self,
        project_name: str,
        direction: str,
        frame: Optional[int],
        orbit: Optional[int],
        date: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Look up an existing READY product and verify that the underlying
        files still exist on disk. Returns a dict with paths or None.
        """
        project_name = project_name or self.project_name or "default"
        direction = (direction or "DESCENDING").upper()
        date_str = str(date)

        conn = self._connect()
        row: Optional[Tuple[Any, ...]] = None
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT project_name, direction, frame, orbit,
                       date, root_path, dim_file, data_file, status
                FROM imagery_products
                WHERE project_name = ? AND direction = ?
                  AND date = ?
                  AND status = 'READY'
                  AND (frame IS NULL OR frame = ?)
                  AND (orbit IS NULL OR orbit = ?)
                """,
                (project_name, direction, date_str, frame, orbit),
            )
            row = cur.fetchone()
        finally:
            conn.close()

        if not row:
            # Fallback: Check filesystem directly via build_paths
            paths = self.build_paths(project_name, direction, frame, orbit, date_str)
            data_dir = paths["data_dir"]
            if os.path.exists(data_dir):
                for file in os.listdir(data_dir):
                    if file.endswith(".dim"):
                        dim_path = os.path.join(data_dir, file).replace("\\", "/")
                        data_folder = os.path.splitext(dim_path)[0] + ".data"
                        if os.path.exists(data_folder):
                            return {
                                "project_name": project_name,
                                "direction": direction,
                                "frame": frame,
                                "orbit": orbit,
                                "date": date_str,
                                "root_path": data_dir.replace("\\", "/"),
                                "dim_path": dim_path,
                                "data_path": data_folder.replace("\\", "/"),
                                "status": "READY",
                            }
            return None

        (
            proj,
            dir_val,
            frame_val,
            orbit_val,
            date_val,
            root_path,
            dim_file,
            data_file,
            status,
        ) = row

        root_path = os.path.abspath(root_path).replace("\\", "/")
        dim_path = os.path.join(root_path, dim_file).replace("\\", "/")
        data_path = os.path.join(root_path, data_file).replace("\\", "/")

        if not (os.path.exists(dim_path) and os.path.exists(data_path)):
            # Underlying files are gone or moved; treat as missing
            self._mark_incomplete(proj, dir_val, frame_val, orbit_val, date_val)
            return None

        return {
            "project_name": proj,
            "direction": dir_val,
            "frame": frame_val,
            "orbit": orbit_val,
            "date": date_val,
            "root_path": root_path,
            "dim_path": dim_path,
            "data_path": data_path,
            "status": status,
        }

    def list_ready_products(
        self,
        project_name: Optional[str] = None,
        direction: Optional[str] = None,
        frame: Optional[int] = None,
    ) -> list[Dict[str, Any]]:
        """
        List all READY products for a given project, direction, and frame.
        """
        project_name = project_name or self.project_name or "default"
        
        query = """
            SELECT project_name, direction, frame, orbit,
                   date, root_path, dim_file, data_file, status
            FROM imagery_products
            WHERE project_name = ? AND status = 'READY'
        """
        params = [project_name]
        
        if direction:
            query += " AND direction = ?"
            params.append(direction.upper())
        if frame is not None:
            query += " AND frame = ?"
            params.append(frame)
            
        query += " ORDER BY date ASC"
        
        conn = self._connect()
        results = []
        try:
            cur = conn.cursor()
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
            for row in rows:
                (
                    proj,
                    dir_val,
                    frame_val,
                    orbit_val,
                    date_val,
                    root_path,
                    dim_file,
                    data_file,
                    status,
                ) = row
                
                root_path = os.path.abspath(root_path).replace("\\", "/")
                dim_path = os.path.join(root_path, dim_file).replace("\\", "/")
                data_path = os.path.join(root_path, data_file).replace("\\", "/")
                
                if os.path.exists(dim_path) and os.path.exists(data_path):
                    results.append({
                        "project_name": proj,
                        "direction": dir_val,
                        "frame": frame_val,
                        "orbit": orbit_val,
                        "date": date_val,
                        "root_path": root_path,
                        "dim_path": dim_path,
                        "data_path": data_path,
                        "status": status,
                    })
        finally:
            conn.close()
            
        if not results:
            # Fallback: direct traversal of the imagery directory tree
            results = self._scan_imagery_tree(project_name, direction, frame)
            
        return results

    def _scan_imagery_tree(
        self,
        project_name: str,
        direction: Optional[str] = None,
        frame: Optional[int] = None,
    ) -> list[Dict[str, Any]]:
        """
        Manually scan the filesystem for products matching project, direction, and frame.
        Tree: imagery_root / project / year / direction / frame / date / Data / *.dim
        """
        results = []
        proj_dir = os.path.join(self.imagery_root, project_name)
        if not os.path.exists(proj_dir):
            return []

        # direction filter (DESCENDING/ASCENDING)
        target_directions = [direction.upper()] if direction else ["DESCENDING", "ASCENDING"]
        # frame filter
        target_frame_str = str(frame) if frame is not None else None

        for year in os.listdir(proj_dir):
            year_path = os.path.join(proj_dir, year)
            if not os.path.isdir(year_path) or not year.isdigit():
                continue
            
            for d_name in os.listdir(year_path):
                if d_name.upper() not in target_directions:
                    continue
                d_path = os.path.join(year_path, d_name)
                
                for f_name in os.listdir(d_path):
                    if target_frame_str and f_name != target_frame_str:
                        continue
                    f_path = os.path.join(d_path, f_name)
                    
                    for date_str in os.listdir(f_path):
                        if not (len(date_str) == 8 and date_str.isdigit()):
                            continue
                        date_path = os.path.join(f_path, date_str)
                        data_dir = os.path.join(date_path, "Data")
                        
                        if os.path.exists(data_dir):
                            # Look for .dim files
                            for file in os.listdir(data_dir):
                                if file.endswith(".dim"):
                                    dim_path = os.path.join(data_dir, file).replace("\\", "/")
                                    data_folder = os.path.splitext(dim_path)[0] + ".data"
                                    
                                    if os.path.exists(data_folder):
                                        results.append({
                                            "project_name": project_name,
                                            "direction": d_name.upper(),
                                            "frame": int(f_name) if f_name.isdigit() else f_name,
                                            "orbit": None,
                                            "date": date_str,
                                            "root_path": data_dir.replace("\\", "/"),
                                            "dim_path": dim_path,
                                            "data_path": data_folder.replace("\\", "/"),
                                            "status": "READY",
                                        })
                                        # Usually only one .dim per date/Data folder
                                        break
        
        # Sort by date
        return sorted(results, key=lambda x: x["date"])

    def _mark_incomplete(
        self,
        project_name: str,
        direction: str,
        frame: Optional[int],
        orbit: Optional[int],
        date: str,
    ) -> None:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                UPDATE imagery_products
                SET status = 'INCOMPLETE',
                    updated_at = ?
                WHERE project_name = ? AND direction = ? AND date = ?
                  AND (frame IS NULL OR frame = ?)
                  AND (orbit IS NULL OR orbit = ?)
                """,
                (
                    datetime.utcnow().isoformat(timespec="seconds"),
                    project_name,
                    direction,
                    str(date),
                    frame,
                    orbit,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def register_product(
        self,
        project_name: str,
        direction: str,
        frame: Optional[int],
        orbit: Optional[int],
        date: str,
        produced_dim_path: str,
        produced_data_path: str,
        move_files: bool = False,
    ) -> Dict[str, Any]:
        """
        Register a newly created BEAM-DIMAP product.

        - Ensures canonical folder under imagery_root exists.
        - Optionally moves produced files into that folder (or copies if move_files=False).
        - Upserts a READY record in the SQLite index.
        """
        paths = self.build_paths(project_name, direction, frame, orbit, date)
        os.makedirs(paths["data_dir"], exist_ok=True)

        produced_dim_path = os.path.abspath(produced_dim_path).replace("\\", "/")
        produced_data_path = os.path.abspath(produced_data_path).replace("\\", "/")

        # Target paths inside imagery tree.
        # Keep the original BEAM-DIMAP naming (e.g. YYYYMMDD_IW1.dim, YYYYMMDD_IW1.data)
        dim_basename = os.path.basename(produced_dim_path)
        target_dim = os.path.join(paths["data_dir"], dim_basename).replace("\\", "/")

        # For the .data sidecar we typically have a directory named like the .dim
        # (e.g. YYYYMMDD_IW1.data). Preserve that basename as well.
        data_basename = os.path.basename(produced_data_path.rstrip("/\\"))
        target_data = os.path.join(paths["data_dir"], data_basename).replace("\\", "/")

        # Copy or move files into canonical location
        if move_files:
            if produced_dim_path != target_dim:
                if os.path.exists(target_dim):
                    os.remove(target_dim)
                os.replace(produced_dim_path, target_dim)
            if produced_data_path != target_data:
                if os.path.isdir(produced_data_path):
                    # Move directory tree
                    if os.path.exists(target_data):
                        # best-effort cleanup
                        try:
                            import shutil

                            shutil.rmtree(target_data)
                        except Exception:
                            pass
                    os.replace(produced_data_path, target_data)
                else:
                    if os.path.exists(target_data):
                        os.remove(target_data)
                    os.replace(produced_data_path, target_data)
        else:
            import shutil

            if produced_dim_path != target_dim:
                shutil.copy2(produced_dim_path, target_dim)
            # For .data folder we generally expect a directory
            if os.path.isdir(produced_data_path):
                if not os.path.exists(target_data):
                    shutil.copytree(produced_data_path, target_data)
            else:
                if produced_data_path != target_data:
                    shutil.copy2(produced_data_path, target_data)

        # Upsert record
        conn = self._connect()
        now = datetime.utcnow().isoformat(timespec="seconds")
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO imagery_products (
                    project_name, direction, frame, orbit, date,
                    root_path, dim_file, data_file, status,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'READY', ?, ?)
                ON CONFLICT(project_name, direction, frame, orbit, date)
                DO UPDATE SET
                    root_path = excluded.root_path,
                    dim_file = excluded.dim_file,
                    data_file = excluded.data_file,
                    status = 'READY',
                    updated_at = excluded.updated_at
                """,
                (
                    project_name or self.project_name or "default",
                    (direction or "DESCENDING").upper(),
                    frame,
                    orbit,
                    str(date),
                    os.path.abspath(paths["data_dir"]).replace("\\", "/"),
                    os.path.basename(target_dim),
                    os.path.basename(target_data),
                    now,
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        return {
            "project_name": project_name,
            "direction": (direction or "DESCENDING").upper(),
            "frame": frame,
            "orbit": orbit,
            "date": str(date),
            "root_path": os.path.abspath(paths["data_dir"]).replace("\\", "/"),
            "dim_path": target_dim,
            "data_path": target_data,
        }

