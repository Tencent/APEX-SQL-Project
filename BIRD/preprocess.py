#!/usr/bin/env python3
"""
Preprocess script to generate schema prompts for all cases.
Each case will have a schema prompt following the format:
- Table information with full name, columns, and sample rows
- External knowledge (evidence)
- Table structure information

Supports filtering based on pre-computed Schema Linking results.
"""

import json, os
import math
from pathlib import Path
from typing import Dict, List, Any, Optional
import argparse
from tqdm import tqdm

from utils import (
    get_table_schema_info,
    execute_sql_query,
    load_table_names
)


def format_value_for_output(value: Any) -> str:
    """
    Format a value for output in Python dict format.
    """
    if value is None:
        return "None"
    elif isinstance(value, float) and math.isnan(value):
        return "nan"
    elif isinstance(value, str):
        # Escape single quotes in strings
        escaped = value.replace("'", "\\'")
        return f"'{escaped}'"
    elif isinstance(value, (int, float)):
        return str(value)
    elif isinstance(value, bool):
        return "True" if value else "False"
    else:
        # For other types, convert to string and quote
        escaped = str(value).replace("'", "\\'")
        return f"'{escaped}'"


def get_sample_rows(db_path: str, table_name: str, num_samples: int = 5, return_type: str = "str", linked_columns: List[str] = []) -> Any:
    """
    Get sample rows from a table.
    """
    # Always quote table name for safety
    safe_table_name = f'"{table_name}"'
    
    query = f"SELECT * FROM {safe_table_name} LIMIT {num_samples}"
    success, result_cols, result = execute_sql_query(db_path, query)
    
    if not success or not result or not result_cols:
        return "[]" if return_type == "str" else []
    
    # Convert results to list of dicts
    sample_rows = []
    for row in result:
        row_dict = dict(zip(result_cols, row))
        if linked_columns:
            row_dict = {k: v for k, v in row_dict.items() if k in linked_columns}
        sample_rows.append(row_dict)

    if return_type == "dict":
        return sample_rows
    else:
        # repr handles escaping and types like None/bool correctly
        return repr(sample_rows)


# Global cache for column_meaning.json
_column_meaning_cache = None

def load_column_meaning(column_meaning_path: str = "./data/descriptions") -> Dict[str, str]:
    """Load column_meaning.json with caching."""
    global _column_meaning_cache
    if _column_meaning_cache is None:
        _column_meaning_cache = {}
        for file in os.listdir(column_meaning_path):
            if file.endswith('.json'):
                with open(os.path.join(column_meaning_path, file), 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    db_id = data['database_id']
                    for table_name, columns in data['columns'].items():
                        for column_name, column_data in columns.items():
                            key = f"{db_id}|{table_name}|{column_name}"
                            value = column_data['meaning_description']
                            _column_meaning_cache[key] = value
    return _column_meaning_cache

def get_column_description_from_meaning(db_id: str, table_name: str, column_name: str, column_meaning_dict: Dict[str, str]) -> Optional[str]:
    """Get column description from column_meaning.json if available."""
    key = f"{db_id}|{table_name}|{column_name}"
    description = column_meaning_dict.get(key)
    if description:
        description = description.lstrip('#').strip()
        if description.startswith("'") and description.endswith("'"):
            description = description[1:-1]
        elif description.startswith('"') and description.endswith('"'):
            description = description[1:-1]
        if description:
            return description
    return None

def _extract_table_summary(db_id: str, table_name: str, schema_linking_result: Optional[Dict[str, Any]]) -> str:
    """Extract table_summary from schema linking result for a specific table."""
    if not schema_linking_result:
        return ""
    
    # Support golden_schema.json format (no table_summary field)
    # Also support old format with result.table_judgments
    if "result" in schema_linking_result:
        # Old format: has result.table_judgments
        result = schema_linking_result.get("result", {})
        table_judgments = result.get("table_judgments", {})
        table_full_name = f"{db_id}.{table_name}"
        
        # Check table_judgments first (primary source for summary)
        if table_full_name in table_judgments:
            return table_judgments[table_full_name].get("table_summary", "")
        
        # Fallback: Check refined_schema
        refined_schema = result.get("refined_schema", {})
        
        # Try finding in refined schema with various key formats
        target_entry = None
        if table_full_name in refined_schema:
            target_entry = refined_schema[table_full_name]
        elif table_name in refined_schema:
            target_entry = refined_schema[table_name]
            
        if target_entry:
            return target_entry.get("table_summary", "")
    
    # golden_schema.json format doesn't have table_summary
    return ""

def _extract_linking_info_for_table(db_id: str, table_name: str, schema_linking_result: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """
    Extract schema linking information (relevance/observations) for a specific table.
    
    Supports two formats:
    1. golden_schema.json format: {question_id, db_id, schema: [{table_name, columns: [...]}]}
    2. Old format: {result: {refined_schema: {...}, table_judgments: {...}}}
    """
    if not schema_linking_result:
        return {}
    
    linking_info = {}
    
    # Check if it's golden_schema.json format (has 'schema' field directly)
    if "schema" in schema_linking_result:
        # golden_schema.json format
        schema_list = schema_linking_result.get("schema", [])
        for table_info in schema_list:
            if table_info.get("table_name") == table_name:
                # Found the table, extract columns
                columns = table_info.get("columns", [])
                for col_name in columns:
                    if col_name:
                        # golden_schema.json format doesn't have detailed metadata
                        linking_info[col_name] = {
                            "relevance_reason": "",
                            "observations": ""
                        }
                break
    elif "result" in schema_linking_result:
        # Old format: has result.refined_schema and result.table_judgments
        result = schema_linking_result.get("result", {})
        table_full_name = f"{db_id}.{table_name}"
        
        # 1. Pre-load rich info from table_judgments (Lookup Map)
        judgment_info_map = {}
        table_judgments = result.get("table_judgments", {})
        
        if table_full_name in table_judgments:
            judgment = table_judgments[table_full_name]
            # We look at relevant_columns in the judgment (which came from exploration)
            for col_info in judgment.get("relevant_columns", []):
                col_name = col_info.get("column_name")
                if col_name:
                    judgment_info_map[col_name] = {
                        "relevance_reason": col_info.get("relevance_reason", ""),
                        "observations": col_info.get("observations", "")
                    }
        
        # 2. Build result based on refined_schema (The Authority)
        refined_schema = result.get("refined_schema", {})
        target_refined_entry = None
        
        # Handle keys: refined_schema might use "db_id.table" or just "table"
        if table_full_name in refined_schema:
            target_refined_entry = refined_schema[table_full_name]
        elif table_name in refined_schema:
            target_refined_entry = refined_schema[table_name]
        
        if target_refined_entry:
            for col_info in target_refined_entry.get("relevant_columns", []):
                col_name = col_info.get("column_name")
                if not col_name:
                    continue
                    
                # Start with description from refined schema (this is the final polished thought)
                # Refined schema usually puts the reason in 'description' field
                final_reason = col_info.get("description", "")
                final_obs = ""
                
                # Enrich with exploration details if available
                if col_name in judgment_info_map:
                    # If judgment has specific observations, grab them
                    if judgment_info_map[col_name]["observations"]:
                        final_obs = judgment_info_map[col_name]["observations"]
                    
                    # Valid strategy: The refined description is often better/more concise,
                    # but if it's missing, fallback to judgment reason.
                    # Or, combine them? For now, let's assume refined description is the best 'reason'.
                    if not final_reason and judgment_info_map[col_name]["relevance_reason"]:
                        final_reason = judgment_info_map[col_name]["relevance_reason"]
                
                linking_info[col_name] = {
                    "relevance_reason": final_reason,
                    "observations": final_obs
                }
            
    return linking_info


def generate_table_info(
    db_id: str, 
    database_root_dir: str, 
    table_name: str, 
    schema_info: Dict[str, Any], 
    column_meaning_path: str = "./data/descriptions", 
    return_type: str = "str", 
    schema_linking_result: Optional[Dict[str, Any]] = None,
    use_short_description: bool = False
) -> Any:
    """
    Generate table information string or dict.
    Applies column filtering if schema_linking_result is provided.
    """

    db_path = Path(database_root_dir) / db_id / f"{db_id}.sqlite"
    if not db_path.exists():
        return "" if return_type == "str" else None
    
    if table_name not in schema_info:
        return "" if return_type == "str" else None
    
    table_info = schema_info[table_name]
    column_meaning_dict = load_column_meaning(column_meaning_path)
    
    # Get Context from Schema Linking
    # linking_info now contains columns from refined_schema, enriched with judgment details
    linking_info = _extract_linking_info_for_table(db_id, table_name, schema_linking_result)
    table_summary = _extract_table_summary(db_id, table_name, schema_linking_result)
    
    table_full_name = f"{db_id}.{table_name}"
    short_name = table_name
    
    columns = []
    lines = []
    
    # # Include Table Summary in Prompt
    # if return_type == "str" and table_summary:
    #     lines.append(f"*** TABLE RELEVANCE ANALYSIS: {table_summary} ***\n")
    
    has_any_column = False
    
    for column_name, column_data in table_info["columns"].items():
        is_relevant = column_name in linking_info
        
        # --- COLUMN FILTERING LOGIC ---
        # If we have linking results, ONLY keep columns that are in linking_info
        # This means we only keep columns from refined_schema
        if schema_linking_result and not is_relevant:
            continue
        
        has_any_column = True

        
        # Get Descriptions
        detailed_description = get_column_description_from_meaning(db_id, table_name, column_name, column_meaning_dict)
        short_description = column_data["column_description"]
        
        if not detailed_description:
            detailed_description = short_description
        
        # Add Linking Annotations
        enhanced_description = detailed_description or ""
        if is_relevant:
            # relevance_reason = linking_info[column_name].get("relevance_reason", "")
            # observations = linking_info[column_name].get("observations", "")
            
            linking_parts = []
            # if relevance_reason
                # linking_parts.append(f"[Relevance Reason]: {relevance_reason}")
            
            if linking_parts:
                enhanced_description += "\n" + "\n".join(linking_parts) + '\n'
        
        value_description = column_data.get("value_description", "")
        column_dict = {
            "name": column_name,
            "type": column_data.get('column_type', None),
            "description": enhanced_description,
            "short_description": short_description,
            "value_description": value_description,
            "is_relevant": is_relevant,
            "not_null": column_data.get('not_null', None),
            "default_value": column_data.get('default_value', None),
            "primary_key": column_data.get('primary_key', None),
        }
        columns.append(column_dict)
        
        if return_type == "str":
            column_line_str = f"Column Name: {column_name}"
            if column_dict['type'] is not None:
                column_line_str += f". Type: {column_dict['type']}"
            desc = short_description if use_short_description else enhanced_description
            if desc is not None and desc.strip():
                column_line_str += f". Column Description: {desc}"
            lines.append(column_line_str)
    
    # If filtering resulted in 0 columns, return empty to avoid noise
    if not has_any_column and schema_linking_result:
        return "" if return_type == "str" else None


    # Get sample rows
    if return_type == "dict":
        sample_rows = get_sample_rows(str(db_path), table_name, num_samples=3, return_type="dict", linked_columns=list(linking_info.keys()))
    else:
        sample_rows_str = get_sample_rows(str(db_path), table_name, num_samples=3, return_type="str", linked_columns=list(linking_info.keys()))
        if sample_rows_str and sample_rows_str != "[]":
            lines.append("Sample rows:")
            lines.append(sample_rows_str)
        sample_rows = []
    
    if return_type == "dict":
        result_dict = {
            "table_name": short_name,
            "columns": columns,
            "sample_rows": sample_rows,
        }
        if table_summary:
            result_dict["table_summary"] = table_summary
        return result_dict
    else:
        lines.insert(0, f"Table full name: {table_name}")
        lines.append("--------------------------------------------------")
        return "\n".join(lines)


def _get_relevant_tables_from_linking(db_id: str, schema_linking_result: Optional[Dict[str, Any]]) -> set:
    """
    Extract relevant table names from schema linking result.
    
    Supports two formats:
    1. golden_schema.json format: {question_id, db_id, schema: [{table_name, columns: [...]}]}
    2. Old format: {result: {refined_schema: {db_id.table_name: {...}}}}
    
    Returns:
        Set of table names (short names without db_id prefix)
    """
    if not schema_linking_result:
        return set()
    
    relevant_tables = set()
    
    # Check if it's golden_schema.json format (has 'schema' field directly)
    if "schema" in schema_linking_result:
        # golden_schema.json format
        schema_list = schema_linking_result.get("schema", [])
        for table_info in schema_list:
            table_name = table_info.get("table_name")
            if table_name:
                relevant_tables.add(table_name)
    
    elif "result" in schema_linking_result:
        # Old format: has result.refined_schema
        result = schema_linking_result.get("result", {})
        refined_schema = result.get("refined_schema", {})
        
        for table_key in refined_schema.keys():
            # Handle both formats: "db_id.table_name" or just "table_name"
            if '.' in table_key:
                # Extract table name from "db_id.table_name"
                table_name = table_key.split('.', 1)[-1]
            else:
                # Already a short name
                table_name = table_key
            
            if table_name:
                relevant_tables.add(table_name)
    
    return relevant_tables


def generate_schema_prompt_for_case(
    case: Dict[str, Any],
    database_root_dir: str,
    schema_linking_result: Optional[Dict[str, Any]] = None,
    use_short_description: bool = True
) -> str:
    """
    Generate the complete schema prompt for a case.
    Applies table and column filtering if schema_linking_result is provided.
    """

    db_id = case["db_id"]
    evidence = case.get("evidence", "")
    
    # 1. Load Full Schema
    schema_info = get_table_schema_info(db_id, database_root_dir)
    
    # 2. Filter Tables based on SL Result
    if schema_linking_result:
        relevant_tables = _get_relevant_tables_from_linking(db_id, schema_linking_result)
        schema_info = {k: v for k, v in schema_info.items() if k in relevant_tables}

    # 3. Generate Info for each filtered table

    table_info_parts = []
    for table_name in sorted(schema_info.keys()):
        table_info = generate_table_info(
            db_id, 
            database_root_dir, 
            table_name, 
            schema_info,
            schema_linking_result=schema_linking_result,
            use_short_description=use_short_description
        )
        if table_info:
            table_info_parts.append(table_info)

    
    # 4. Assemble Final String
    schema_prompt = "\n".join(table_info_parts)
    
    return schema_prompt


def main():
    parser = argparse.ArgumentParser(description="Generate schema prompts for all cases")
    parser.add_argument("--data_file_path", type=str, default='./data/dev.json',
                        help="Path to the data file (JSON format)")
    parser.add_argument("--database_root_dir", type=str, default='./data/dev_databases/',
                        help="Root directory of databases")
    parser.add_argument("--output_file", type=str, default='./data/prompts.json',
                        help="Output JSON file path to save all prompts")
    parser.add_argument("--schema_linking_file", type=str, default='./schema_linking/deepseek-v3.2_v5/results_deepseek-v3.2.json',
                        help="Path to schema linking results JSON. If provided, tables/columns will be filtered.")
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="Maximum number of samples to process (-1 for all)")
    parser.add_argument("--use_short_description", action="store_true",
                        help="Use short descriptions instead of full descriptions")

    args = parser.parse_args()
    
    # 1. Load Data
    print(f"Loading data from {args.data_file_path}...")
    with open(args.data_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # 2. Load Schema Linking Results (Critical Step)
    schema_linking_results = {}
    if args.schema_linking_file:
        sl_path = Path(args.schema_linking_file)
        if sl_path.exists():
            print(f"Loading schema linking results from {sl_path}...")
            with open(sl_path, "r", encoding="utf-8") as f:
                sl_data = json.load(f)
            
            # Handle both formats:
            # 1. golden_schema.json format: list of {question_id, db_id, schema}
            # 2. Old format: dict with question_id as key
            if isinstance(sl_data, list):
                # Convert list to dict indexed by question_id (as string)
                for item in sl_data:
                    question_id = str(item.get("question_id"))
                    schema_linking_results[question_id] = item
                print(f"Loaded {len(schema_linking_results)} schema linking results (list format)")
            elif isinstance(sl_data, dict):
                # Already in dict format
                schema_linking_results = sl_data
                print(f"Loaded {len(schema_linking_results)} schema linking results (dict format)")
            else:
                print(f"Warning: Unexpected schema linking file format")
        else:
            raise FileNotFoundError(f"Warning: Schema linking file provided but not found: {sl_path}")

    if args.max_samples > 0:
        data = data[:args.max_samples]
    
    print(f"Processing {len(data)} cases...")

    # 3. Generate Prompts
    prompts_dict = {}
    
    for case in tqdm(data, desc="Generating schema prompts"):
        question_id = case.get("question_id", None)
        if question_id is None:
            question_id = data.index(case)
        
        if str(question_id) not in schema_linking_results:
            continue

        # Verify database
        db_id = case["db_id"]
        db_path = Path(args.database_root_dir) / db_id / f"{db_id}.sqlite"
        
        if not db_path.exists():
            print(f"Warning: Database {db_id} not found at {db_path}")
            continue
        
        # Verify table access
        table_names = load_table_names(db_id, args.database_root_dir)
        all_tables_accessible = True
        
        # Retrieve specific SL result for this case
        sl_result = schema_linking_results.get(str(question_id))
        # Generate prompt
        prompt = generate_schema_prompt_for_case(
            case, 
            args.database_root_dir,
            schema_linking_result=sl_result,
            use_short_description=args.use_short_description
        )
        prompts_dict[str(question_id)] = prompt

    
    # 4. Save
    print(f"Saving prompts to {args.output_file}...")
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(prompts_dict, f, ensure_ascii=False, indent=2)

    print(f"Successfully generated {len(prompts_dict)} schema prompts!")
    print(f"Output saved to {args.output_file}")


if __name__ == "__main__":
    main()
