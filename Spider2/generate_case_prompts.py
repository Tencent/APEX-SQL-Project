#!/usr/bin/env python3
"""
Generate case directories with schema prompts from schema linking results.

This script:
1. Reads schema linking results from subset_results_gpt-4.1.json
2. Extracts refined_schema for each case
3. Formats schema info using utils.py functions
4. Adds external knowledge from spider2-snow_linked_evidence.jsonl
5. Creates directory structure with prompts.txt for each case
6. Copies database files to each case directory
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, Any

# Import utility functions
from utils import generate_tables_dict_from_db, format_tables_to_string


def load_schema_linking_results(results_path: str) -> Dict[str, Any]:
    """Load schema linking results from JSON file."""
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_external_knowledge(evidence_path: str) -> Dict[str, str]:
    """Load external knowledge from JSONL file."""
    evidence_dict = {}
    with open(evidence_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                instance_id = data.get('instance_id')
                evidence = data.get('evidence', '')
                
                # Only store evidence if it exists
                if evidence:
                    evidence_dict[instance_id] = evidence.strip()
    return evidence_dict


def preprocess_schema_linking_results(
    schema_results: Dict[str, Any],
    database_root: str,
    output_path: str
) -> Dict[str, Any]:
    """
    Preprocess schema linking results to fix case sensitivity issues and remove non-existent tables/columns.
    
    Args:
        schema_results: Original schema linking results
        database_root: Root directory for databases
        output_path: Path to save the preprocessed results
    
    Returns:
        Preprocessed schema linking results
    """
    print("\n=== Preprocessing Schema Linking Results ===")
    print("Fixing case sensitivity and removing non-existent tables/columns...\n")
    
    preprocessed_results = {}
    stats = {
        'total_cases': len(schema_results),
        'tables_removed': 0,
        'columns_removed': 0,
        'tables_fixed': 0,
        'columns_fixed': 0
    }
    
    for case_id, case_data in schema_results.items():
        db_id = case_data.get('db_id', '')
        refined_schema = case_data.get('result', {}).get('refined_schema', {})
        
        if not refined_schema:
            preprocessed_results[case_id] = case_data
            continue
        
        # Load full database schema
        full_db_schema = generate_tables_dict_from_db(db_id, database_root)
        
        # Create case-insensitive mapping for tables
        table_name_mapping = {}  # uppercase -> actual name
        for db_table_name in full_db_schema.keys():
            table_name_mapping[db_table_name.upper()] = db_table_name
        
        # Process each table in refined_schema
        new_refined_schema = {}
        
        for table_fullname, table_info in refined_schema.items():
            table_fullname_upper = table_fullname.upper()
            
            # Check if table exists (case-insensitive)
            if table_fullname_upper not in table_name_mapping:
                print(f"  [{case_id}] Removing non-existent table: {table_fullname}")
                stats['tables_removed'] += 1
                continue
            
            # Get actual table name from database
            actual_table_name = table_name_mapping[table_fullname_upper]
            full_table_info = full_db_schema[actual_table_name]
            
            # Create case-insensitive mapping for columns
            col_name_mapping = {}  # uppercase -> actual column info
            for col in full_table_info['columns']:
                col_name_mapping[col['name'].upper()] = col
            
            # Process columns
            relevant_columns = table_info.get('relevant_columns', [])
            new_relevant_columns = []
            
            for col_info in relevant_columns:
                col_name = col_info.get('column_name', '')
                
                # Remove table prefix if present
                if '.' in col_name:
                    col_name = col_name.split('.')[-1]
                
                col_name_upper = col_name.upper()
                
                # Check if column exists (case-insensitive)
                if col_name_upper not in col_name_mapping:
                    print(f"  [{case_id}] Removing non-existent column: {table_fullname}.{col_name}")
                    stats['columns_removed'] += 1
                    continue
                
                # Get actual column name from database
                actual_col_info = col_name_mapping[col_name_upper]
                actual_col_name = actual_col_info['name']
                
                # Track if we fixed the case
                if col_name != actual_col_name:
                    stats['columns_fixed'] += 1
                
                # Update column info with actual name
                new_col_info = col_info.copy()
                new_col_info['column_name'] = actual_col_name
                new_relevant_columns.append(new_col_info)
            
            # Only keep table if it has at least one valid column
            if new_relevant_columns:
                # Track if we fixed the table name case
                if table_fullname != actual_table_name:
                    stats['tables_fixed'] += 1
                
                # Use actual table name from database
                new_table_info = table_info.copy()
                new_table_info['relevant_columns'] = new_relevant_columns
                new_refined_schema[actual_table_name] = new_table_info
            else:
                print(f"  [{case_id}] Removing table with no valid columns: {table_fullname}")
                stats['tables_removed'] += 1
        
        # Update case data with preprocessed schema
        new_case_data = case_data.copy()
        new_result = case_data.get('result', {}).copy()
        new_result['refined_schema'] = new_refined_schema
        new_case_data['result'] = new_result
        
        preprocessed_results[case_id] = new_case_data
    
    # Save preprocessed results
    print(f"\nSaving preprocessed results to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(preprocessed_results, f, indent=2, ensure_ascii=False)
    
    # Print statistics
    print("\n=== Preprocessing Statistics ===")
    print(f"Total cases processed: {stats['total_cases']}")
    print(f"Tables removed (non-existent): {stats['tables_removed']}")
    print(f"Columns removed (non-existent): {stats['columns_removed']}")
    print(f"Tables fixed (case corrected): {stats['tables_fixed']}")
    print(f"Columns fixed (case corrected): {stats['columns_fixed']}")
    print("\n✓ Preprocessing completed!\n")
    
    return preprocessed_results




def format_schema_prompt(refined_schema: Dict[str, Any], db_id: str, database_root: str) -> tuple:
    """
    Format refined schema into a prompt string.
    
    Note: This function now expects preprocessed refined_schema with correct case.
    
    Args:
        refined_schema: Dictionary with table names as keys and column info as values (preprocessed)
        db_id: Database ID
        database_root: Root directory for databases
    
    Returns:
        Tuple of (formatted schema string, table structure dict)
    """
    # Load full database schema to get real column descriptions
    full_db_schema = generate_tables_dict_from_db(db_id, database_root)

    
    # Build table_dict from refined_schema
    table_dict = {}
    table_structure = {}  # For the table structure information
    
    for table_fullname, table_info in refined_schema.items():
        # Parse table fullname: DB.SCHEMA.TABLE
        parts = table_fullname.split('.')
        if len(parts) == 3:
            db_name, schema_name, table_name = parts
        else:
            print(f"Warning: Unexpected table name format: {table_fullname}")
            continue
        
        # Track table structure
        if db_name not in table_structure:
            table_structure[db_name] = {}
        if schema_name not in table_structure[db_name]:
            table_structure[db_name][schema_name] = []
        if table_name not in table_structure[db_name][schema_name]:
            table_structure[db_name][schema_name].append(table_name)
        
        # Get relevant columns from schema linking
        relevant_columns = table_info.get('relevant_columns', [])
        
        # Get column names (deduplicated)
        seen_column_names = set()
        relevant_column_names = []
        for col_info in relevant_columns:
            col_name = col_info.get('column_name', '')
            # Remove table prefix if present (e.g., "PATENTS.PUBLICATIONS.cpc" -> "cpc")
            if '.' in col_name:
                col_name = col_name.split('.')[-1]
            
            if col_name not in seen_column_names:
                seen_column_names.add(col_name)
                relevant_column_names.append(col_name)
        
        # Get column info from full database schema
        # After preprocessing, table_fullname should already have correct case
        columns = []
        
        if table_fullname in full_db_schema:
            full_table_info = full_db_schema[table_fullname]
            # Create a mapping of column names to their info (exact match now)
            col_name_to_info = {col['name']: col for col in full_table_info['columns']}
            
            # Only include relevant columns with their real descriptions
            for col_name in relevant_column_names:
                if col_name in col_name_to_info:
                    # Use the actual column info from database
                    columns.append(col_name_to_info[col_name])
                else:
                    # This should not happen after preprocessing
                    print(f"Warning: Column {col_name} not found in table {table_fullname}")
                    columns.append({
                        'name': col_name,
                        'type': 'TEXT',
                        'description': ''
                    })
        else:
            # This should not happen after preprocessing
            print(f"Warning: Table {table_fullname} not found in full database schema")
            for col_name in relevant_column_names:
                columns.append({
                    'name': col_name,
                    'type': 'TEXT',
                    'description': ''
                })
        
        # Add to table_dict - use full name as table_name
        # Get sample rows from database schema, but only include relevant columns
        sample_rows = []
        if table_fullname in full_db_schema:
            full_sample_rows = full_db_schema[table_fullname].get('sample_rows', [])
            # Filter to only include relevant columns
            relevant_col_names = set(relevant_column_names)
            for row in full_sample_rows:
                filtered_row = {k: v for k, v in row.items() if k in relevant_col_names}
                if filtered_row:  # Only add if there are relevant columns
                    sample_rows.append(filtered_row)
        
        table_dict[table_fullname] = {
            'table_name': table_fullname,  # Already has correct case from preprocessing
            'schema_name': schema_name,
            'table_description': full_db_schema.get(table_fullname, {}).get('table_description', ''),
            'columns': columns,
            'sample_rows': sample_rows  # Include filtered sample rows
        }

    # Format using utils function
    schema_str = format_tables_to_string(table_dict, auto_merge=True)
    
    return schema_str, table_structure




def create_case_directory(
    case_id: str,
    db_id: str,
    schema_prompt: str,
    table_structure: Dict[str, Any],
    external_knowledge: str,
    output_root: str,
    database_root: str
):
    """
    Create directory structure for a single case.
    
    Args:
        case_id: Case identifier (e.g., 'sf_bq099')
        db_id: Database ID
        schema_prompt: Formatted schema information
        table_structure: Dictionary of database structure
        external_knowledge: External knowledge text
        output_root: Root directory for output
        database_root: Root directory for databases
    """
    # Create case directory
    case_dir = Path(output_root) / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    
    # Create prompts.txt
    prompts_path = case_dir / 'prompts.txt'
    with open(prompts_path, 'w', encoding='utf-8') as f:
        # Write schema info
        f.write(schema_prompt)
        # f.write('\n')
        
        # Write external knowledge only if it exists
        if external_knowledge:
            f.write('External knowledge that might be helpful: \n')
            f.write(json.dumps(external_knowledge))
            f.write('\n\n')
        
        # Write table structure info
        f.write('The table structure information is ({database name: {schema name: [table name]}}): \n')
        f.write(json.dumps(table_structure))
        f.write('\n')

    
    # Copy database directory
    db_src = Path(database_root) / db_id
    db_dst = case_dir / db_id
    
    if db_src.exists() and db_src.is_dir():
        if db_dst.exists():
            shutil.rmtree(db_dst)
        shutil.copytree(db_src, db_dst)
        print(f"  Copied database: {db_id}")
    else:
        print(f"  Warning: Database not found: {db_src}")



def main():
    # Paths
    schema_linking_results_path = './schema_linking/results_schema_linking.json'
    preprocessed_results_path = './schema_linking/results_schema_linking_preprocessed.json'
    evidence_path = './spider2-snow/spider2-snow_linked_evidence.jsonl'
    database_root = './spider2-snow/resource/databases'
    output_root = './examples/snow_linked'

    
    # Load data
    print("Loading schema linking results...")
    schema_results = load_schema_linking_results(schema_linking_results_path)
    
    # Preprocess schema linking results
    schema_results = preprocess_schema_linking_results(
        schema_results,
        database_root,
        preprocessed_results_path
    )

    
    print("Loading external knowledge...")
    external_knowledge_dict = load_external_knowledge(evidence_path)
    
    # Create output directory
    Path(output_root).mkdir(parents=True, exist_ok=True)
    
    # Process each case
    total_cases = len(schema_results)
    print(f"\nProcessing {total_cases} cases...")

    for idx, (case_id, case_data) in enumerate(schema_results.items(), 1):
        print(f"\n[{idx}/{total_cases}] Processing {case_id}...")
        if os.path.exists(Path(output_root) / case_id):
            # print(f"  Skipping {case_id} (already exists)")
            continue
        
        # Extract data
        db_id = case_data.get('db_id', '')
        refined_schema = case_data.get('result', {}).get('refined_schema', {})
        
        if not refined_schema:
            print(f"  Warning: No refined_schema found for {case_id}")
            continue
        
        # Format schema prompt
        schema_prompt, table_structure = format_schema_prompt(refined_schema, db_id, database_root)
        
        # Get external knowledge
        external_knowledge = external_knowledge_dict.get(case_id, '')
        
        # Create case directory
        create_case_directory(
            case_id=case_id,
            db_id=db_id,
            schema_prompt=schema_prompt,
            table_structure=table_structure,
            external_knowledge=external_knowledge,
            output_root=output_root,
            database_root=database_root
        )
        
        print(f"  ✓ Created directory and prompts.txt")
    
    print(f"\n✓ All done! Output directory: {output_root}")

if __name__ == '__main__':
    main()
