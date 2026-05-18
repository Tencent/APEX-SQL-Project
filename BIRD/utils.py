import os
import sqlite3
import pandas as pd
import json
import logging
import re
import sqlglot
from sqlglot.expressions import Table, Column, CTE
import sqlparse
import threading
from pathlib import Path
from typing import Dict, List, Any, Tuple


def extract_all_blocks(main_content, code_format):
    """Extract all code blocks of the given format from a string."""
    if main_content is None:
        return []

    sql_blocks = []
    start = 0

    while True:
        # Match ``` followed by optional whitespace and code_format
        pattern = f"```\\s*{re.escape(code_format)}"
        match = re.search(pattern, main_content[start:])
        if not match:
            break

        # Content starts after the opening fence (skip ```, whitespace, and code_format)
        content_start = start + match.end()
        sql_query_end = main_content.find("```", content_start)
        if sql_query_end == -1:
            break

        sql_block = main_content[content_start:sql_query_end].strip()
        sql_blocks.append(sql_block)
        start = sql_query_end + len("```")

    return sql_blocks


def hard_cut(str_e, length=0):
    """Truncate a string to the given length, appending '...' if truncated."""
    if length:
        if len(str_e) > length:
            str_e = str_e[:int(length)] + "...\n"
    return str_e


def initialize_logger(log_path, logger_name=None):
    """Initialize a file logger for the given path."""
    if logger_name is None:
        logger_name = threading.current_thread().name
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_path, mode='w')
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    logger.handlers.clear()
    logger.addHandler(file_handler)
    return logger


def compare_bird_table(df1, df2):
    """
    Compare two DataFrames for set-equality, mirroring:
        set(cursor.fetchall()) == set(cursor.fetchall())

    Rules:
    - Column names are ignored.
    - Row order is ignored.
    - Duplicate rows are ignored (set semantics).
    - Type differences are ignored (all values cast to string, resolving 1.0 vs 1).
    """
    # Column count must match
    if df1.shape[1] != df2.shape[1]:
        return False

    def normalize_to_set(df):
        # Fill NaN then cast to str so that None/NaN becomes "" rather than "nan"
        df_str = df.fillna("").astype(str)
        return set(tuple(x) for x in df_str.values)

    return normalize_to_set(df1) == normalize_to_set(df2)


def get_api_name(sql_data=None):
    """Return the API name for SQL execution. Only SQLite is supported for BIRD."""
    return "sqlite"


def get_sqlite_path(db_path="", sql_data=None, db_id=None, task=None):
    """
    Resolve the SQLite database file path for BIRD dataset.

    Args:
        db_path: Root directory of databases.
        sql_data: Instance ID (e.g. bird_0001). Used only as fallback when db_id is absent.
        db_id: Database ID. When provided, path is: db_path/db_id/db_id.sqlite
        task: Unused; kept for call-site compatibility.

    Returns:
        Absolute path to the .sqlite file, or None if not found.
    """
    if db_id:
        sqlite_path = os.path.join(db_path, db_id, f"{db_id}.sqlite")
        if os.path.exists(sqlite_path):
            return sqlite_path
        print(f"Warning: Database file not found: {sqlite_path}")
        return None

    # Fallback: scan sql_data directory for a .sqlite file
    if not db_path:
        return None

    if sql_data:
        sql_data_path = os.path.join(db_path, sql_data)
        try:
            for f in os.listdir(sql_data_path):
                if f.endswith(".sqlite"):
                    return os.path.join(sql_data_path, f)
        except OSError as e:
            print(f"Error listing directory {sql_data_path}: {e}")

    return None


def split_sql(sql: str):
    """Split a SQL script into individual statements using sqlparse."""
    return [stmt.strip() for stmt in sqlparse.split(sql) if stmt.strip()]


# =========================================================================
# Schema information extraction (used by preprocess.py and schema_linking.py)
# =========================================================================

def execute_sql_query(db_path: str, query: str) -> Tuple[bool, List[str], List[Tuple]]:
    """
    Execute a SQL query on a SQLite database.

    Args:
        db_path: Path to the SQLite database file.
        query: SQL query string.

    Returns:
        Tuple of (success, column_names, results).
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(query)
        column_names = [desc[0] for desc in cursor.description] if cursor.description else []
        results = cursor.fetchall()
        conn.close()
        return True, column_names, results
    except Exception as e:
        print(f"Error executing SQL query: {e}")
        return False, [], []


def load_table_names(db_id: str, database_root_dir: str = "data/dev_databases") -> List[str]:
    """
    Load all table names from a SQLite database.

    Args:
        db_id: Database ID.
        database_root_dir: Root directory containing all databases.

    Returns:
        List of table name strings.
    """
    db_path = Path(database_root_dir) / db_id / f"{db_id}.sqlite"
    if not db_path.exists():
        return []

    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        return tables
    except Exception as e:
        print(f"Error loading table names: {e}")
        return []


def get_table_schema_info(db_id: str, database_root_dir: str = "data/dev_databases") -> Dict[str, Dict[str, Any]]:
    """
    Get full schema information for all tables in a database, including
    column descriptions loaded from CSV files in the database_description directory.

    Args:
        db_id: Database ID.
        database_root_dir: Root directory containing all databases.

    Returns:
        Dict mapping table_name -> {
            "columns": {
                column_name: {
                    "column_type", "not_null", "default_value",
                    "primary_key", "column_description", "value_description"
                }
            }
        }
    """
    db_path = Path(database_root_dir) / db_id / f"{db_id}.sqlite"
    if not db_path.exists():
        return {}

    schema_info = {}
    table_names = load_table_names(db_id, database_root_dir)

    # Load column descriptions from CSV files if available
    csv_descriptions = {}
    desc_dir = Path(database_root_dir) / db_id / "database_description"
    if desc_dir.exists():
        for csv_file in desc_dir.glob("*.csv"):
            table_name_from_csv = csv_file.stem
            try:
                df = None
                for encoding in ['utf-8-sig', 'utf-8', 'latin-1', 'windows-1252', 'cp1252', 'iso-8859-1']:
                    try:
                        df = pd.read_csv(csv_file, encoding=encoding, dtype=str, keep_default_na=False)
                        break
                    except (UnicodeDecodeError, Exception):
                        continue

                if df is None:
                    print(f"Warning: Could not read CSV description file {csv_file}")
                    continue

                csv_descriptions[table_name_from_csv] = {}
                for _, row in df.iterrows():
                    orig_col_name = str(row.get('original_column_name', '')).strip()
                    if orig_col_name:
                        csv_descriptions[table_name_from_csv][orig_col_name] = {
                            "column_description": str(row.get('column_description', '')).strip(),
                            "value_description": str(row.get('value_description', '')).strip(),
                        }
            except Exception as e:
                print(f"Warning: Error reading CSV description file {csv_file}: {e}")

    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        for table_name in table_names:
            cursor.execute(f"PRAGMA table_info(`{table_name}`)")
            columns_info = cursor.fetchall()

            table_csv_desc = csv_descriptions.get(table_name, {})
            columns = {}
            for col_info in columns_info:
                col_id, col_name, col_type, not_null, default_val, pk = col_info

                # Try exact match first, then case-insensitive fallback
                csv_col_info = table_csv_desc.get(col_name, {})
                if not csv_col_info:
                    for csv_key, csv_info in table_csv_desc.items():
                        if csv_key.lower() == col_name.lower():
                            csv_col_info = csv_info
                            break

                columns[col_name] = {
                    "column_type": col_type or "TEXT",
                    "not_null": bool(not_null),
                    "default_value": default_val,
                    "primary_key": bool(pk),
                    "column_description": csv_col_info.get("column_description", ""),
                    "value_description": csv_col_info.get("value_description", "")
                }

            schema_info[table_name] = {"columns": columns}

        conn.close()
    except Exception as e:
        print(f"Error getting schema info: {e}")

    return schema_info
