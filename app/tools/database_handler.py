"""
Database handler for time-series analysis.
Handles database connections, table selection, and data import.
"""
import os
import tempfile
import tkinter as tk
import customtkinter as ctk
import sqlite3
from datetime import datetime


class DatabaseHandler:
    """Handles database connections and table imports"""
    
    def __init__(self, parent_component):
        """
        Initialize the database handler.
        
        Args:
            parent_component: The TimeSeriesBoard component instance
        """
        self.parent = parent_component
        # Prepare credentials database path
        self._app_dir = os.path.join(os.path.expanduser("~"), ".insar_app")
        self._creds_db_path = os.path.join(self._app_dir, "connections.db")
        try:
            os.makedirs(self._app_dir, exist_ok=True)
        except Exception:
            pass
        self._ensure_creds_db()

    def _ensure_creds_db(self):
        try:
            conn = sqlite3.connect(self._creds_db_path)
            cur = conn.cursor()
            cur.execute(
                "CREATE TABLE IF NOT EXISTS connections (\n"
                "  id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
                "  engine TEXT, host TEXT, port TEXT, database TEXT,\n"
                "  user TEXT, password TEXT, ssl INTEGER, saved_at TEXT\n"
                ")"
            )
            conn.commit(); conn.close()
        except Exception:
            pass

    def save_credentials(self, engine_name, host, port, database, user, password, ssl_enabled):
        """Persist database credentials locally for future use."""
        try:
            conn = sqlite3.connect(self._creds_db_path)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO connections(engine, host, port, database, user, password, ssl, saved_at)\n"
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    engine_name or "",
                    host or "",
                    port or "",
                    database or "",
                    user or "",
                    password or "",
                    1 if bool(ssl_enabled) else 0,
                    datetime.utcnow().isoformat(timespec='seconds')
                )
            )
            conn.commit(); conn.close()
            return True, None
        except Exception as e:
            return False, str(e)

    def load_last_credentials(self):
        """Load most recent saved credentials if available."""
        try:
            conn = sqlite3.connect(self._creds_db_path)
            cur = conn.cursor()
            cur.execute(
                "SELECT engine, host, port, database, user, password, ssl\n"
                "FROM connections ORDER BY id DESC LIMIT 1"
            )
            row = cur.fetchone()
            conn.close()
            if not row:
                return None
            return {
                "engine": row[0],
                "host": row[1],
                "port": row[2],
                "database": row[3],
                "user": row[4],
                "password": row[5],
                "ssl": bool(row[6]),
            }
        except Exception:
            return None

    def list_credentials(self):
        """Return a list of saved credentials for selection UI.
        Each item is a dict: {id, label, engine, host, port, database, user, ssl, saved_at}
        """
        try:
            conn = sqlite3.connect(self._creds_db_path)
            cur = conn.cursor()
            cur.execute(
                "SELECT id, engine, host, port, database, user, ssl, saved_at FROM connections ORDER BY id DESC"
            )
            rows = cur.fetchall(); conn.close()
            items = []
            for r in rows:
                cid, engine, host, port, database, user, ssl_flag, saved_at = r
                label = f"{engine}://{user}@{host}:{port}/{database} ({saved_at})"
                items.append({
                    "id": cid,
                    "label": label,
                    "engine": engine,
                    "host": host,
                    "port": port,
                    "database": database,
                    "user": user,
                    "ssl": bool(ssl_flag),
                    "saved_at": saved_at,
                })
            return items
        except Exception:
            return []

    def get_credentials_by_id(self, cred_id):
        """Fetch credentials by primary id."""
        try:
            conn = sqlite3.connect(self._creds_db_path)
            cur = conn.cursor()
            cur.execute(
                "SELECT engine, host, port, database, user, password, ssl, saved_at FROM connections WHERE id=?",
                (cred_id,)
            )
            row = cur.fetchone(); conn.close()
            if not row:
                return None
            return {
                "engine": row[0],
                "host": row[1],
                "port": row[2],
                "database": row[3],
                "user": row[4],
                "password": row[5],
                "ssl": bool(row[6]),
                "saved_at": row[7],
            }
        except Exception:
            return None
    
    def build_sqlalchemy_url(self, engine_name, host, port, database, user, password):
        """
        Build SQLAlchemy connection URL.
        
        Args:
            engine_name: Database engine name (PostgreSQL, MySQL, etc.)
            host: Database host
            port: Database port
            database: Database name
            user: Username
            password: Password
            
        Returns:
            SQLAlchemy connection URL string
        """
        eng = engine_name.lower()
        host = host.strip() if host else ""
        port = port.strip() if port else ""
        dbn = database.strip() if database else ""
        usr = user.strip() if user else ""
        pwd = password.strip() if password else ""
        
        if eng == "sqlite":
            return f"sqlite:///{dbn or ':memory:'}"
        
        driver = {
            "postgresql": "postgresql",
            "mysql": "mysql",
            "mariadb": "mariadb",
            "sql server": "mssql+pyodbc",
            "oracle": "oracle"
        }.get(eng, eng)
        
        auth = f"{usr}:{pwd}@" if usr else ""
        hp = f"{host}:{port}" if host and port else (host or "localhost")
        return f"{driver}://{auth}{hp}/{dbn}"
    
    def test_connection(self, url):
        """
        Test database connection.
        
        Args:
            url: SQLAlchemy connection URL
            
        Returns:
            tuple: (success: bool, error_message: str or None)
        """
        try:
            from sqlalchemy import create_engine, text
            engine = create_engine(url, pool_pre_ping=True)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, None
        except Exception as e:
            return False, str(e)
    
    def get_engine(self, url):
        """
        Create SQLAlchemy engine from URL.
        
        Args:
            url: SQLAlchemy connection URL
            
        Returns:
            SQLAlchemy engine object
        """
        from sqlalchemy import create_engine
        return create_engine(url, pool_pre_ping=True)
    
    def get_table_names(self, engine, schema=None):
        """
        Get list of table names from database.
        
        Args:
            engine: SQLAlchemy engine
            schema: Schema name (optional)
            
        Returns:
            List of table names
        """
        try:
            from sqlalchemy import inspect
            insp = inspect(engine)
            return insp.get_table_names(schema=schema)
        except Exception:
            return []
    
    def get_schema_names(self, engine):
        """
        Get list of schema names from database.
        
        Args:
            engine: SQLAlchemy engine
            
        Returns:
            List of schema names
        """
        try:
            from sqlalchemy import inspect
            insp = inspect(engine)
            return insp.get_schema_names()
        except Exception:
            return []
    
    def import_table(self, engine, table_name, schema=None):
        """
        Import table from database, excluding 'geom' and 'id' columns.
        
        Args:
            engine: SQLAlchemy engine
            table_name: Name of the table to import
            schema: Schema name (optional)
            
        Returns:
            tuple: (temp_csv_path: str, error_message: str or None)
        """
        try:
            import pandas as pd
        except Exception as e:
            return None, f"Pandas required: {e}"
        
        try:
            # Reflect column names, then build an explicit SELECT that
            # converts PostGIS geometry to text via ST_AsText(geom) AS geom_wkt.
            from sqlalchemy import inspect
            insp = inspect(engine)
            cols_info = insp.get_columns(table_name, schema=schema)
            all_cols = [c.get('name') for c in cols_info if c and c.get('name')]
            if not all_cols:
                return None, "No columns found for table."

            dialect = getattr(engine, 'dialect', None)
            dialect_name = getattr(dialect, 'name', '').lower() if dialect else ''

            # Compose SELECT list
            select_parts = []
            for col in all_cols:
                col_l = col.lower()
                if col_l == 'id':
                    # Exclude 'id' per requirement
                    continue
                if col_l == 'geom':
                    # Convert geometry to WKT for PostGIS/MySQL spatial
                    if dialect_name in ('postgresql', 'mysql', 'mariadb'):
                        # Keep a stable output column name
                        select_parts.append(f'ST_AsText("{col}") AS "geom_wkt"')
                    else:
                        # Fallback: include as-is (may be BLOB); users can ignore if not useful
                        select_parts.append(f'"{col}"')
                else:
                    select_parts.append(f'"{col}"')

            if not select_parts:
                return None, "No importable columns after applying rules."

            select_sql = ", ".join(select_parts)
            q_schema = f'"{schema}".' if schema else ''
            query = f'SELECT {select_sql} FROM {q_schema}"{table_name}"'
            df = pd.read_sql(query, engine)
            
            # Create temporary CSV file
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f'_{table_name}.csv')
            tmp_path = tmp.name
            tmp.close()
            df.to_csv(tmp_path, index=False)
            
            return tmp_path, None
        except Exception as e:
            return None, f"Import error: {e}"

    def update_time_series(self, parent, target):
        """Update backing store (file or db) with computed trend components and vlos reestimation.
        target: 'Trend' or 'Trend+Seasonal'
        """
        try:
            import pandas as pd
        except Exception as e:
            return False, f"Pandas required: {e}"

        # Ensure trend data exists
        try:
            parent.stats_handler.calculate_trend_analysis()
        except Exception:
            pass

        # Determine which rows to update: selected rows only
        try:
            tree = getattr(parent, '_tree', None)
            selected_iids = list(tree.selection()) if tree is not None else []
        except Exception:
            selected_iids = []

        # Prepare components map
        trend_map = getattr(parent, '_trend_data', {}) or {}
        d_cols = [c for c in (getattr(parent, '_current_columns', []) or []) if isinstance(c, str) and c.upper().startswith('D')]
        d_cols.sort()
        if not trend_map or not d_cols:
            return False, "Trend data or time-series columns not available."

        # Residual threshold
        s = getattr(parent, 'trend_settings', {})
        rth = float(s.get('residual_threshold', 0) or 0)

        # Persist
        try:
            if getattr(parent, '_source_type', None) == 'file' and getattr(parent, '_source_path', None):
                path = parent._source_path
                try:
                    # Merge with original file if possible
                    orig = pd.read_csv(path)
                    # Try id-based alignment
                    has_id = 'id' in orig.columns
                    # For each iid/record: reconstruct series and normalize to start at 0
                    all_rows = getattr(parent, '_row_by_iid', {})
                    iids_to_process = list(selected_iids) if selected_iids else list(all_rows.keys())
                    for iid in iids_to_process:
                        rec = all_rows.get(iid, {})
                        comps = trend_map.get(iid, {})
                        trend = comps.get('trend'); seasonal = comps.get('seasonal'); x_idx = comps.get('x_idx') or []
                        if trend is None:
                            continue
                        import numpy as np
                        series = np.array(trend)
                        if str(target).lower().startswith('trend+') and seasonal is not None:
                            series = series + np.array(seasonal)
                        # residual threshold masking
                        if rth > 0 and 'residual' in comps:
                            res = np.array(comps.get('residual'))
                            try:
                                series = np.where(np.abs(res) > rth, np.nan, series)
                            except Exception:
                                pass
                        # shift so first is 0
                        try:
                            s0 = series[0]
                            if np.isfinite(s0):
                                series = series - s0
                        except Exception:
                            pass
                        # Write back into D* columns for this row
                        if has_id and 'id' in rec:
                            mask = orig['id'] == rec.get('id')
                            if not mask.any():
                                continue
                            for j, pos in enumerate(x_idx):
                                if pos < len(d_cols):
                                    col = d_cols[pos]
                                    try:
                                        orig.loc[mask, col] = float(series[j]) if j < len(series) else orig.loc[mask, col]
                                    except Exception:
                                        pass
                        else:
                            # Fallback: assume same order
                            row_idx = list(all_rows.keys()).index(iid)
                            for j, pos in enumerate(x_idx):
                                if pos < len(d_cols) and row_idx < len(orig):
                                    col = d_cols[pos]
                                    try:
                                        orig.at[row_idx, col] = float(series[j]) if j < len(series) else orig.at[row_idx, col]
                                    except Exception:
                                        pass
                    orig.to_csv(path, index=False)
                except Exception:
                    return False, "Failed writing to file."
                return True, None

            if getattr(parent, '_source_type', None) == 'db' and getattr(parent, '_source_db', None):
                info = parent._source_db
                url = info.get('url'); schema = info.get('schema'); table = info.get('table')
                from sqlalchemy import create_engine, text
                engine = create_engine(url, pool_pre_ping=True)
                with engine.begin() as conn:
                    # Require id column to match rows
                    # For each selected iid/record: reconstruct series, normalize, and update D* columns
                    all_rows = getattr(parent, '_row_by_iid', {})
                    iids_to_process = list(selected_iids) if selected_iids else list(all_rows.keys())
                    for iid in iids_to_process:
                        rec = all_rows.get(iid, {})
                        if 'id' not in rec:
                            return False, "Cannot update DB: 'id' column not found in records."
                        comps = trend_map.get(iid, {})
                        trend = comps.get('trend'); seasonal = comps.get('seasonal'); x_idx = comps.get('x_idx') or []
                        if trend is None:
                            continue
                        import numpy as np
                        series = np.array(trend)
                        if str(target).lower().startswith('trend+') and seasonal is not None:
                            series = series + np.array(seasonal)
                        if rth > 0 and 'residual' in comps:
                            res = np.array(comps.get('residual'))
                            try:
                                series = np.where(np.abs(res) > rth, np.nan, series)
                            except Exception:
                                pass
                        try:
                            s0 = series[0]
                            if np.isfinite(s0):
                                series = series - s0
                        except Exception:
                            pass
                        # Build SET clause for D* columns
                        set_parts = []
                        params = {'id': rec.get('id')}
                        for j, pos in enumerate(x_idx):
                            if pos < len(d_cols):
                                col = d_cols[pos]
                                set_parts.append(f'"{col}" = :{col}')
                                params[col] = float(series[j]) if j < len(series) else None
                        if not set_parts:
                            continue
                        set_sql = ", ".join(set_parts)
                        q_schema = f'"{schema}".' if schema else ''
                        sql = text(f'UPDATE {q_schema}"{table}" SET {set_sql} WHERE "id" = :id')
                        conn.execute(sql, params)
                return True, None

            return False, "Unknown source to update."
        except Exception as e:
            return False, f"Update failed: {e}"

