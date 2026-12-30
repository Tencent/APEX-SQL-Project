import os
import pandas as pd
import json
import logging
import math
import re
import sqlglot
from pathlib import Path
from sqlglot.expressions import Table, Column, CTE
import numpy as np
import sqlparse
import random
import glob
from typing import Dict, Any, List, Tuple

def generate_tables_dict_from_db(db_id: str, database_root_dir: str = "./spider2-snow/resource/databases", max_sample_rows: int = 5) -> Dict[str, Dict[str, Any]]:
    """
    Load table schemas from Spider 2.0 file system structure instead of SQLite.
    Migrates the logic of 'generate_table_info' to work with JSON metadata.
    
    Args:
        db_id: The directory name of the database (e.g., 'ADVENTUREWORKS', 'AUSTIN')
        database_root_dir: Path to the databases root folder
        
    Returns:
        Dict: Key is table_fullname, Value is a dict matching the structure of original generate_table_info output.
    """
    db_root_path = Path(database_root_dir) / db_id
    if not db_root_path.exists():
        print(f"Error: Database path {db_root_path} does not exist.")
        return {}

    tables_dict = {}

    sub_dirs = sorted([p for p in db_root_path.iterdir() if p.is_dir()])

    for schema_dir in sub_dirs:
        ddl_path = schema_dir / "DDL.csv"
        
        if not ddl_path.exists():
            continue

        try:
            ddl_df = pd.read_csv(ddl_path)
            # Compatibility: strip column name whitespace and convert to lowercase
            ddl_df.columns = ddl_df.columns.str.strip().str.lower()
            
            if 'table_name' not in ddl_df.columns:
                print(f"Warning: 'table_name' column missing in {ddl_path}")
                continue
            
            # Get table name list
            ddl_df['table_name'] = ddl_df['table_name'].dropna().astype(str).apply(lambda x: x.split('.')[-1])
            table_names = ddl_df['table_name'].tolist()
            
            # Check if description column exists
            has_description_col = 'description' in ddl_df.columns

            
        except Exception as e:
            print(f"Error reading DDL.csv in {schema_dir}: {e}")
            continue

        # 3. Iterate and load JSON file for each table
        for table_name in table_names:
            json_file_path = schema_dir / f"{table_name}.json"
            
            # Only process tables with existing JSON files
            if not json_file_path.exists():
                continue

            try:

                with open(json_file_path, 'r', encoding='utf-8') as f:
                    table_json = json.load(f)
                
                # 4. Build data structure mimicking generate_table_info output
                
                # Get raw column list
                col_names = table_json.get("column_names", [])
                col_types = table_json.get("column_types", [])
                col_descs = table_json.get("description", [])
                
                if len(col_descs) < len(col_names):
                    print(f"Warning: DB {db_id}. Description list is shorter than column names list for table {table_name}")
                    col_descs.extend([None] * (len(col_names) - len(col_descs)))
                if len(col_types) < len(col_names):
                    print(f"Warning: DB {db_id}. Column types list is shorter than column names list for table {table_name}")
                    col_types.extend(["UNKNOWN"] * (len(col_names) - len(col_types)))

                formatted_columns = []
                
                for i, col_name in enumerate(col_names):
                    col_type = col_types[i]
                    raw_desc = col_descs[i]
                    
                    desc_str = str(raw_desc) if raw_desc else ""
                    
                    column_dict = {
                        "name": col_name,
                        "type": col_type,
                        "description": desc_str, 
                    }
                    formatted_columns.append(column_dict)

                sample_rows = table_json.get("sample_rows", [])
                
                # Get table description from DDL.csv (if available)
                table_description = ""
                if has_description_col:
                    table_row = ddl_df[ddl_df['table_name'] == table_name]
                    if not table_row.empty:
                        desc_value = table_row.iloc[0]['description']
                        if pd.notna(desc_value):
                            table_description = str(desc_value)

                table_info_dict = {
                    "table_name": table_json.get("table_name", f"{schema_dir.name}.{table_name}"),
                    "schema_name": schema_dir.name,
                    "table_description": table_description,
                    "columns": formatted_columns,
                    "sample_rows": sample_rows[:max_sample_rows],
                }


                full_name = table_json.get("table_fullname")
                if not full_name:
                    full_name = f"{db_id}.{schema_dir.name}.{table_name}"
                
                tables_dict[full_name] = table_info_dict

            except Exception as e:
                print(f"Error processing table {table_name}: {e}")

    return tables_dict

def extract_all_blocks(main_content, code_format):
    # Safety check: ensure main_content is not None
    if main_content is None:
        return []
    
    sql_blocks = []
    start = 0
    
    while True:
        # Use regex to match, allowing whitespace between ``` and code_format
        pattern = f"```\\s*{re.escape(code_format)}"
        match = re.search(pattern, main_content[start:])
        if not match:
            break
        
        # Code block content starts from the end of the match (skipping ```, whitespace, and code_format)
        content_start = start + match.end()

        sql_query_end = main_content.find("```", content_start)
        if sql_query_end == -1:
            break 

        sql_block = main_content[content_start:sql_query_end].strip()
        sql_blocks.append(sql_block)

        start = sql_query_end + len("```")
    
    return sql_blocks

def hard_cut(str_e, length=0):
    if length:
        if len(str_e) > length:
            str_e = str_e[:int(length)]+"...\n"
    return str_e

def get_values_from_table(csv_data_str):
    return '\n'.join(csv_data_str.split('\n')[1:])

def search_file(directory, target_file):
    result = []
    for root, dirs, files in os.walk(directory):
        if target_file in files:
            result.append(os.path.join(root, target_file))
    return result

import threading
def initialize_logger(log_path, logger_name=None):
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


def compare_pandas_table(pred, gold, condition_cols=[], ignore_order=False, tolerance=0.001):
    """_summary_

    Args:
        pred (Dataframe): _description_
        gold (Dataframe): _description_
        condition_cols (list, optional): _description_. Defaults to [].
        ignore_order (bool, optional): _description_. Defaults to True.

    """
    # print('condition_cols', condition_cols)

    def vectors_match(v1, v2, tol=tolerance, ignore_order_=False):
        if ignore_order_:
            v1, v2 = (sorted(v1, key=lambda x: (x is None, str(x), isinstance(x, (int, float)))),
                    sorted(v2, key=lambda x: (x is None, str(x), isinstance(x, (int, float)))))
        if len(v1) != len(v2):
            return False
        for a, b in zip(v1, v2):
            if pd.isna(a) and pd.isna(b):
                continue
            elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not math.isclose(float(a), float(b), abs_tol=tol):
                    return False
            elif a != b:
                return False
        return True
    
    if condition_cols != []:
        gold_cols = gold.iloc[:, condition_cols]
    else:
        gold_cols = gold
    pred_cols = pred

    t_gold_list = gold_cols.transpose().values.tolist()
    t_pred_list = pred_cols.transpose().values.tolist()
    score = 1
    for _, gold in enumerate(t_gold_list):
        if not any(vectors_match(gold, pred, ignore_order_=ignore_order) for pred in t_pred_list):
            score = 0
        else:
            for j, pred in enumerate(t_pred_list):
                if vectors_match(gold, pred, ignore_order_=ignore_order):
                    break

    return score

def get_table_info(test_path, sql_data, full_tb_info=None):
    if full_tb_info:
        return full_tb_info[sql_data]
    else:
        table_info = ''
        txt_path = search_file(os.path.join(test_path, sql_data), "prompts.txt")
        for path in txt_path:
            with open(path) as f:
                table_info += f.read()
        return table_info

def get_api_name(sql_data):
    if sql_data.startswith("sf"):
        return "snowflake"
    else:
        raise NotImplementedError("Invalid file name.")

def get_dictionary(json_path, db_path):
    task_dict = {}
    with open(json_path) as f:
        for line in f:
            line_js = json.loads(line)
            task_dict[line_js['instance_id']] = line_js

    dictionaries = [entry for entry in os.listdir(db_path) if os.path.isdir(os.path.join(db_path, entry)) and entry in task_dict.keys()]
    return dictionaries, task_dict

def get_sqlite_path(db_path="", sql_data=None, db_id=None):
    if not db_path:
        return ""
    sql_data_path = os.path.join(db_path, sql_data)
    sqlite_path = None
    try:
        dir_files = os.listdir(sql_data_path)
    except OSError as e:
        print(f"Error listing directory {sql_data_path}: {e}")
        return None
    for sqlite in dir_files:
        if sqlite.endswith(".sqlite"):
            sqlite_path = os.path.join(sql_data_path, sqlite)
            break
    return sqlite_path

def split_sql(sql: str):
    return [stmt.strip() for stmt in sqlparse.split(sql) if stmt.strip()]

def is_valid_result(df_csv):
    df_csv = df_csv.fillna("")
    df_csv_str = df_csv.astype(str)
    nested_val = [(item) for i, row in enumerate(df_csv.values.tolist()) for j, item in enumerate(row) if isinstance(item, str) and '\n' in item in item]
    # print(df_csv_str)
    if nested_val:
        return False

    if ((df_csv_str == "0") | (df_csv_str == "")).all().any():
        return False

    return True

def filter_bijection_like_dict(d):
    keys = set(d.keys())
    new_d = {}

    for k, vs in d.items():
        filtered_values = [v for v in vs if v in keys]
        if filtered_values:
            new_d[k] = filtered_values

    return new_d

def extract_real_table_names(sql: str, dialect: str = "bigquery"):
    expr = sqlglot.parse_one(sql, read=dialect)

    cte_names = {cte.alias for cte in expr.find_all(CTE)}
    cte_names_upper = {name.upper() for name in cte_names}

    full_table_names = {
        table.sql(dialect=dialect)
        for table in expr.find_all(Table)
        if table.name.upper() not in cte_names_upper
    }

    return full_table_names, {column.name for column in expr.find_all(Column)}

def extract_code_blocks(text: str, tag: str):
    pattern = rf"```{tag}\s*\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
    return [match.strip() for match in matches]

def get_random_snowflake_credential(credentials_dir=None):
    """
    Randomly select and load a Snowflake credential file.
    
    Args:
        credentials_dir: Directory containing credential files, defaults to the 'credentials' subdirectory of the current file's directory
    
    Returns:
        dict: Dictionary containing Snowflake credentials
    """
    if credentials_dir is None:
        # Get the directory of the current file, then locate the credentials directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        credentials_dir = os.path.join(current_dir, 'credentials')
    
    # Find all *_snowflake_credential.json files
    pattern = os.path.join(credentials_dir, '*_snowflake_credential.json')
    credential_files = glob.glob(pattern)
    
    if not credential_files:
        # If not found, try the legacy path (backward compatibility)
        fallback_path = os.path.join(os.path.dirname(credentials_dir), 'snowflake_credential.json')
        if os.path.exists(fallback_path):
            with open(fallback_path, 'r') as f:
                return json.load(f)
        raise FileNotFoundError(f"No snowflake credential files found in {credentials_dir} or fallback path")
    
    # Randomly select a credential file
    selected_file = random.choice(credential_files)
    
    with open(selected_file, 'r') as f:
        credential = json.load(f)
    
    return credential


def merge_similar_tables(tables_dict: Dict[str, Dict[str, Any]]) -> Dict[Tuple[str, ...], List[str]]:
    """
    Group tables with identical column structures.
    
    Args:
        tables_dict: Dictionary of table information
    
    Returns:
        Dict mapping column_key (tuple of sorted column names) to list of table full names
    """
    import collections
    similar_table_dict = collections.defaultdict(list)
    for full_name, info in tables_dict.items():
        column_names = [c['name'] for c in info['columns']]
        column_key = tuple(sorted(column_names))
        similar_table_dict[column_key].append(full_name)
    
    # Sort table lists for consistency
    return {k: sorted(v) for k, v in similar_table_dict.items()}


def format_tables_to_string(table_dict: Dict[str, Dict[str, Any]], sample_val_limit: int = 200, auto_merge: bool = True) -> str:

    """
    Format a dictionary of tables into a human-readable string representation.
    
    This function can automatically merge tables with identical column structures and format them.
    It includes column information (name, type, and description) and sample rows with value truncation.
    
    Args:
        table_dict: Dictionary where keys are table full names and values are table info dicts.
                   Each table info dict should contain:
                   - 'table_name': short table name (e.g., 'SCHEMA.TABLE')
                   - 'table_description': optional table description
                   - 'columns': list of column dicts with 'name', 'type', and optional 'description'
                   - 'sample_rows': list of row dicts (optional)
        sample_val_limit: Maximum character length for sample row values (default: 200)
        auto_merge: Whether to automatically merge tables with identical columns (default: True)
    
    Returns:
        str: Formatted string representation of the tables
    
    Example:
        >>> table_dict = {
        ...     'DB.SCHEMA.TABLE1': {
        ...         'table_name': 'SCHEMA.TABLE1',
        ...         'table_description': 'User information',
        ...         'columns': [
        ...             {'name': 'id', 'type': 'INTEGER', 'description': 'Primary key'},
        ...             {'name': 'name', 'type': 'VARCHAR', 'description': 'User name'}
        ...         ],
        ...         'sample_rows': [{'id': 1, 'name': 'Alice'}]
        ...     }
        ... }
        >>> print(format_tables_to_string(table_dict))
    """
    if not table_dict:
        return ""
    
    # Auto-merge similar tables if enabled
    if auto_merge:
        similar_table_dict = merge_similar_tables(table_dict)
        
        # Format each group
        result_str = ""
        for _, table_list in similar_table_dict.items():
            group_table_dict = {full_name: table_dict[full_name] for full_name in table_list}
            result_str += _format_single_group(group_table_dict, sample_val_limit)
        return result_str
    else:
        return "".join(
            _format_single_group({name: table_dict[name]}, sample_val_limit)
            for name in sorted(table_dict)
        )



def _format_single_group(table_dict: Dict[str, Dict[str, Any]], sample_val_limit: int = 50) -> str:
    """
    Format a single group of tables (with identical columns) into a string.
    
    Args:
        table_dict: Dictionary of tables with identical column structures
        sample_val_limit: Maximum character length for sample row values
    
    Returns:
        str: Formatted string representation
    """
    if not table_dict:
        return ""
    
    schema_str = ""
    full_names_list = sorted(list(table_dict.keys()))
    short_names = [table_dict[fn]['table_name'] for fn in full_names_list]
    newline = '\n'
    
    # Handle multiple tables with same columns
    if len(short_names) > 1:
        schema_str += f"The following tables have the same columns:\n{newline.join(short_names)}\n\n"
        
        # Compute column union across all tables in the group
        # This handles cases where pruning removed different columns from different tables
        column_union = {}  # column_name -> (type, description)
        for fn in full_names_list:
            info = table_dict[fn]
            for c in info['columns']:
                col_name = c['name']
                if col_name not in column_union:
                    column_union[col_name] = (c.get('type', 'UNKNOWN'), c.get('description', ''))
        
        # Add table description if available (use first table's description)
        first_full_name = full_names_list[0]
        table_desc = table_dict[first_full_name].get('table_description', '')
        if table_desc:
            schema_str += f"Table description for {short_names[0]}: {json.dumps(table_desc)}\n\n"
        
        # Format columns from union
        col_list = []
        for col_name, (col_type, desc) in sorted(column_union.items()):
            col_str = f"Column name: {col_name}. Type: {col_type}"
            if desc:
                col_str += f". Description: {desc}"
            col_list.append(col_str)
        schema_str += f"The structure for these tables:\n{newline.join(col_list)}\n\n"

    else:
        # Handle single table
        full_name = full_names_list[0]
        short_name = short_names[0]
        info = table_dict[full_name]
        
        # Add table description if available
        table_desc = info.get('table_description', '')
        if table_desc:
            schema_str += f"Table full name: {short_name}\nTable description: {json.dumps(table_desc)}\n"
        else:
            schema_str += f"Table full name: {short_name}\n"
        
        col_list = []
        for c in info['columns']:
            desc = c.get('description', '')
            col_type = c.get('type', 'UNKNOWN')
            col_str = f"Column name: {c['name']}. Type: {col_type}"
            if desc:
                col_str += f". Description: {desc}"
            col_list.append(col_str)
        schema_str += f"\nColumn Details:\n{newline.join(col_list)}\n"

    
    # Add sample rows with value truncation - compact list format
    if info.get('sample_rows', []):
        formatted_rows = []
        for row in info['sample_rows']:
            truncated_row = {}
            for k, v in row.items():
                val_str = str(v)
                if len(val_str) > sample_val_limit:
                    truncated_row[k] = val_str[:sample_val_limit] + "...(truncated)"
                else:
                    truncated_row[k] = v
            formatted_rows.append(truncated_row)
        
        # Format as a compact list
        schema_str += f"\nSample rows:\n{json.dumps(formatted_rows)}\n"
    
    schema_str += '\n' + '-' * 30 + '\n\n'
    return schema_str
