"""
Data handler for time-series analysis.
Handles file loading, database operations, and data management.
"""
import os
import re
import sqlite3
import tempfile
import csv
import json
import threading


class DataHandler:
    """Handles data loading, database operations, and data management"""
    
    def __init__(self, parent_component):
        """
        Initialize the data handler.
        
        Args:
            parent_component: The TimeSeriesBoard component instance
        """
        self.parent = parent_component
        # Database connection managed here
        self._db_path = None
        self._db_conn = None
        self._db_table = getattr(parent_component, '_db_table', 'temp_data')
        self._db_lock = threading.Lock()
        self._filter_sql = None
        
        # Ensure parent has necessary attributes
        if not hasattr(parent_component, '_db_path'):
            parent_component._db_path = None
        if not hasattr(parent_component, '_db_conn'):
            parent_component._db_conn = None
        if not hasattr(parent_component, '_db_lock'):
            parent_component._db_lock = self._db_lock
        if not hasattr(parent_component, '_db_table'):
            parent_component._db_table = self._db_table
    
    def _sanitize(self, name):
        """
        Sanitize column/table names for SQLite.
        
        Args:
            name: Column or table name to sanitize
            
        Returns:
            Sanitized name safe for SQLite
        """
        safe = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in name)
        if safe and safe[0].isdigit():
            safe = '_' + safe
        return safe
    
    def load_into_sqlite(self, path):
        """
        Stream file into a temp SQLite DB.
        
        Args:
            path: Path to CSV or GeoJSON file
            
        Returns:
            tuple: (fields, total_rows)
        """
        lower = path.lower()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self._db_path = tmp.name
        tmp.close()
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._db_conn = conn
        
        # Update parent references
        self.parent._db_path = self._db_path
        self.parent._db_conn = self._db_conn
        
        cur = conn.cursor()
        # Speed up inserts (safe for temp data)
        cur.execute('PRAGMA synchronous=OFF')
        cur.execute('PRAGMA journal_mode=OFF')
        cur.execute('PRAGMA temp_store=MEMORY')
        cur.execute('PRAGMA cache_size=100000')

        fields = []
        total = 0

        if lower.endswith('.csv'):
            with open(path, 'r', encoding='utf-8', errors='ignore', newline='') as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames or []
                cols = ','.join(f'[{self._sanitize(c)}] TEXT' for c in fields)
                cur.execute(f'DROP TABLE IF EXISTS {self._db_table}')
                cur.execute(f'CREATE TABLE {self._db_table} ({cols})')
                placeholders = ','.join('?' for _ in fields)
                batch = []
                for row in reader:
                    batch.append([str(row.get(c, '')) for c in fields])
                    if len(batch) >= 5000:
                        cur.executemany(f'INSERT INTO {self._db_table} VALUES ({placeholders})', batch)
                        conn.commit()
                        total += len(batch)
                        batch = []
                if batch:
                    cur.executemany(f'INSERT INTO {self._db_table} VALUES ({placeholders})', batch)
                    conn.commit()
                    total += len(batch)
        elif lower.endswith('.geojson') or lower.endswith('.json') or lower.endswith('.shp') or lower.endswith('.gpkg'):
            # Use geopandas when available to read spatial files and flatten attributes
            gdf = None
            try:
                import geopandas as gpd
                gdf = gpd.read_file(path)
                # Convert geometry to WKT in 'geom_wkt', drop geometry column
                try:
                    if 'geometry' in gdf.columns:
                        gdf['geom_wkt'] = gdf.geometry.apply(lambda g: g.wkt if g is not None else '')
                        gdf = gdf.drop(columns=['geometry'])
                except Exception:
                    pass
                # Ensure all values are stringified for TEXT storage
                df = gdf
                fields = list(df.columns)
                cur.execute(f'DROP TABLE IF EXISTS {self._db_table}')
                cols = ','.join(f'[{self._sanitize(c)}] TEXT' for c in fields)
                cur.execute(f'CREATE TABLE {self._db_table} ({cols})')
                placeholders = ','.join('?' for _ in fields)
                batch = []
                for _, r in df.iterrows():
                    batch.append([str(r.get(c, '')) for c in fields])
                    if len(batch) >= 5000:
                        cur.executemany(f'INSERT INTO {self._db_table} VALUES ({placeholders})', batch)
                        conn.commit(); total += len(batch); batch = []
                if batch:
                    cur.executemany(f'INSERT INTO {self._db_table} VALUES ({placeholders})', batch)
                    conn.commit(); total += len(batch)
            except Exception:
                # Fallback for GeoJSON without geopandas
                try:
                    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                        gj = json.load(f)
                    feats = gj.get('features') or []
                    keyset = set()
                    for feat in feats:
                        props = feat.get('properties', {}) or {}
                        keyset.update(props.keys())
                    fields = list(keyset)
                    cur.execute(f'DROP TABLE IF EXISTS {self._db_table}')
                    cols = ','.join(f'[{self._sanitize(c)}] TEXT' for c in fields)
                    cur.execute(f'CREATE TABLE {self._db_table} ({cols})')
                    placeholders = ','.join('?' for _ in fields)
                    batch = []
                    for feat in feats:
                        props = feat.get('properties', {}) or {}
                        batch.append([str(props.get(c, '')) for c in fields])
                        if len(batch) >= 5000:
                            cur.executemany(f'INSERT INTO {self._db_table} VALUES ({placeholders})', batch)
                            conn.commit(); total += len(batch); batch = []
                    if batch:
                        cur.executemany(f'INSERT INTO {self._db_table} VALUES ({placeholders})', batch)
                        conn.commit(); total += len(batch)
                except Exception:
                    # Unsupported / invalid
                    cur.execute(f'DROP TABLE IF EXISTS {self._db_table}')
                    cur.execute(f'CREATE TABLE {self._db_table} (dummy TEXT)')
                    fields = []
                    total = 0
        else:
            # Unsupported types -> empty table
            cur.execute(f'DROP TABLE IF EXISTS {self._db_table}')
            cur.execute(f'CREATE TABLE {self._db_table} (dummy TEXT)')
            fields = []
            total = 0

        return fields, total
    
    def query_page(self, offset, limit):
        """
        Query a page of records from the database.
        
        Args:
            offset: Offset for pagination
            limit: Number of records to return
            
        Returns:
            List of dictionaries representing records
        """
        if self._db_conn is None or not hasattr(self.parent, '_fields') or not self.parent._fields:
            return []
        with self._db_lock:
            cur = self._db_conn.cursor()
            cols = ','.join(f'[{self._sanitize(c)}]' for c in self.parent._fields)
            where = f" WHERE {self._filter_sql} " if self._filter_sql else ""
            sql = f'SELECT {cols} FROM {self._db_table} {where}LIMIT ? OFFSET ?'
            cur.execute(sql, (limit, offset))
            rows = cur.fetchall()
        out = []
        for r in rows:
            out.append({col: (r[i] if r[i] is not None else '') for i, col in enumerate(self.parent._fields)})
        return out

    def count_total(self):
        """Return total rows considering current filter."""
        if self._db_conn is None:
            return 0
        with self._db_lock:
            cur = self._db_conn.cursor()
            where = f" WHERE {self._filter_sql} " if self._filter_sql else ""
            cur.execute(f'SELECT COUNT(*) FROM {self._db_table}{where}')
            row = cur.fetchone()
            return int(row[0]) if row and row[0] is not None else 0

    def apply_filter(self, expr, fields):
        """
        Translate a user expression to SQLite-safe SQL and store it.
        Empty/None clears the filter.
        """
        if not expr:
            self._filter_sql = None
            return
        sql = str(expr)
        # Replace field tokens with sanitized bracketed names using regex word boundaries
        if fields:
            # Sort by length to avoid partial replacements
            for fld in sorted(fields, key=lambda x: len(x or ''), reverse=True):
                if not fld:
                    continue
                safe = f'[{self._sanitize(fld)}]'
                try:
                    sql = re.sub(rf'\b{re.escape(fld)}\b', safe, sql)
                except Exception:
                    sql = sql.replace(fld, safe)
        self._filter_sql = sql
    
    def dispose_db(self):
        """Dispose of database connection and cleanup temp files."""
        try:
            if self._db_conn is not None:
                with self._db_lock:
                    self._db_conn.close()
        except Exception:
            pass
        self._db_conn = None
        self.parent._db_conn = None
        
        if self._db_path and os.path.exists(self._db_path):
            try:
                os.remove(self._db_path)
            except Exception:
                pass
        self._db_path = None
        self.parent._db_path = None
    
    def infer_fields_from_path(self, path):
        """
        Infer field names from a file path.
        
        Args:
            path: Path to CSV or GeoJSON file
            
        Returns:
            List of field names
        """
        fields = []
        if not path:
            return fields
        try:
            if path.lower().endswith('.csv'):
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    reader = csv.reader(f)
                    first = next(reader, [])
                    fields = [c.strip() for c in first]
            elif path.lower().endswith(('.geojson','.json','.shp','.gpkg')):
                try:
                    import geopandas as gpd
                    gdf = gpd.read_file(path)
                    cols = list(gdf.columns)
                    # Replace geometry column with geom_wkt if present
                    if 'geometry' in cols:
                        cols.remove('geometry')
                        cols.append('geom_wkt')
                    fields = cols
                except Exception:
                    try:
                        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                            gj = json.load(f)
                        feats = gj.get('features') or []
                        if feats:
                            props = feats[0].get('properties', {})
                            fields = list(props.keys())
                    except Exception:
                        fields = []
        except Exception:
            fields = []
        return fields
    
    def infer_fields_from_last_import(self):
        """
        Infer field names from the last imported file.
        
        Returns:
            List of field names
        """
        path = getattr(self.parent, "_last_import_path", None)
        return self.infer_fields_from_path(path)

