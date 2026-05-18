#!/usr/bin/env python3
"""
Evaluate Schema Linking Results

This script evaluates schema linking results by comparing them against golden schema references.
It calculates table-level and column-level recall and precision metrics.
"""

import json
import os
from typing import Dict, List, Set, Tuple, Optional
from pathlib import Path


def load_results(results_dir: str) -> Dict[str, Dict]:
    """Load model results from a single JSON file in the given directory."""
    # Support passing either a directory or a direct file path
    if os.path.isdir(results_dir):
        results_file = os.path.join(results_dir, "linked_results.json")
    else:
        results_file = results_dir

    with open(results_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def load_golden_schema(golden_file: str) -> Dict[str, Dict]:
    """Load golden schema references from JSON file."""
    with open(golden_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    golden = {}
    for item in data:
        question_id = item['question_id']
        golden[str(question_id)] = item

    return golden


def normalize_table_name(table_name: str, db_id: str) -> str:
    """
    Normalize table name to format "db_id.table_name".
    Handles cases where table_name might already contain db_id prefix.
    """
    if not db_id:
        return table_name

    prefix = f"{db_id}."
    if table_name.startswith(prefix):
        return table_name
    elif table_name.startswith(f"{db_id}.{db_id}."):
        return table_name[len(f"{db_id}."):]
    else:
        return f"{db_id}.{table_name}"


def extract_predicted_tables(result: Dict) -> Set[str]:
    """
    Extract predicted tables from model result (using refined_schema).

    Returns:
        Set of table names in format "db_id.table_name"
    """
    tables = set()
    refined_schema = result.get('result', {}).get('refined_schema', {})
    db_id = result.get('db_id', '')
    for table_name in refined_schema.keys():
        normalized = normalize_table_name(table_name, db_id)
        tables.add(normalized)
    return tables


def extract_predicted_columns(result: Dict) -> Set[str]:
    """
    Extract predicted columns from model result (using refined_schema).

    Returns:
        Set of column names in format "db_id.table_name.column_name"
    """
    columns = set()
    db_id = result.get('db_id', '')
    refined_schema = result.get('result', {}).get('refined_schema', {})
    for table_name, table_info in refined_schema.items():
        normalized_table = normalize_table_name(table_name, db_id)
        relevant_columns = table_info.get('relevant_columns', [])
        for column_name in relevant_columns:
            if isinstance(column_name, dict):
                column_name = column_name.get('column_name', '')
            if column_name:
                columns.add(f"{normalized_table}.{column_name}")
    return columns


def extract_golden_tables(golden_item: Dict) -> Set[str]:
    """
    Extract golden tables from reference.

    Returns:
        Set of table names in format "db_id.table_name"
    """
    tables = set()
    db_id = golden_item.get('db_id', '')
    schema = golden_item.get('schema', [])

    for table_info in schema:
        table_name = table_info.get('table_name', '')
        if table_name and db_id:
            tables.add(f"{db_id}.{table_name}")

    return tables


def extract_golden_columns(golden_item: Dict) -> Set[str]:
    """
    Extract golden columns from reference.

    Returns:
        Set of column names in format "db_id.table_name.column_name"
    """
    columns = set()
    db_id = golden_item.get('db_id', '')
    schema = golden_item.get('schema', [])

    for table_info in schema:
        table_name = table_info.get('table_name', '')
        table_columns = table_info.get('columns', [])

        if db_id and table_name:
            for col_name in table_columns:
                if col_name:
                    columns.add(f"{db_id}.{table_name}.{col_name}")

    return columns


def calculate_metrics(predicted: Set[str], golden: Set[str]) -> Tuple[float, float, float, float]:
    """
    Calculate precision, recall, F1 score, and coverage.

    Returns:
        (precision, recall, f1, coverage)
    """
    if len(predicted) == 0 and len(golden) == 0:
        return 1.0, 1.0, 1.0, 1.0

    if len(predicted) == 0:
        return 0.0, 0.0, 0.0, 0.0

    if len(golden) == 0:
        return 0.0, 0.0, 0.0, 0.0

    tp = len(predicted & golden)
    fp = len(predicted - golden)
    fn = len(golden - predicted)
    coverage = float(all(item in predicted for item in golden))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1, coverage


def evaluate(results: Dict, golden: Dict, subset: Optional[List[int]] = None, output_file: str = None):
    """Main evaluation function."""
    common_ids = set(results.keys()) & set(golden.keys())
    print(f"\nFound {len(common_ids)} common question_ids")

    if subset:
        common_ids = common_ids & set([str(x) for x in subset])
        print(f"Evaluating on subset of {len(common_ids)} questions")

    if len(common_ids) == 0:
        print("Error: No common question_ids found!")
        return

    table_precisions = []
    table_recalls = []
    table_f1s = []
    table_coverages = []
    column_precisions = []
    column_recalls = []
    column_f1s = []
    column_coverages = []
    column_num = []

    detailed_stats = []

    for question_id in sorted(common_ids):
        result = results[question_id]
        golden_item = golden[question_id]

        pred_tables = extract_predicted_tables(result)
        golden_tables = extract_golden_tables(golden_item)
        pred_columns = extract_predicted_columns(result)
        golden_columns = extract_golden_columns(golden_item)

        table_prec, table_rec, table_f1, table_cov = calculate_metrics(pred_tables, golden_tables)
        col_prec, col_rec, col_f1, col_cov = calculate_metrics(pred_columns, golden_columns)

        table_precisions.append(table_prec)
        table_recalls.append(table_rec)
        table_f1s.append(table_f1)
        table_coverages.append(table_cov)
        column_precisions.append(col_prec)
        column_recalls.append(col_rec)
        column_f1s.append(col_f1)
        column_coverages.append(col_cov)
        column_num.append(len(pred_columns))

        detailed_stats.append({
            'question_id': question_id,
            'table_precision': table_prec,
            'table_recall': table_rec,
            'table_f1': table_f1,
            'table_coverage': table_cov,
            'column_precision': col_prec,
            'column_recall': col_rec,
            'column_f1': col_f1,
            'column_coverage': col_cov,
            'pred_tables': sorted(pred_tables),
            'golden_tables': sorted(golden_tables),
            'pred_columns': sorted(pred_columns),
            'golden_columns': sorted(golden_columns),
            'missing_columns': sorted(golden_columns - pred_columns),
        })

    avg_table_prec = sum(table_precisions) / len(table_precisions) if table_precisions else 0.0
    avg_table_rec = sum(table_recalls) / len(table_recalls) if table_recalls else 0.0
    avg_table_f1 = sum(table_f1s) / len(table_f1s) if table_f1s else 0.0
    avg_table_cov = sum(table_coverages) / len(table_coverages) if table_coverages else 0.0
    avg_col_prec = sum(column_precisions) / len(column_precisions) if column_precisions else 0.0
    avg_col_rec = sum(column_recalls) / len(column_recalls) if column_recalls else 0.0
    avg_col_f1 = sum(column_f1s) / len(column_f1s) if column_f1s else 0.0
    avg_col_cov = sum(column_coverages) / len(column_coverages) if column_coverages else 0.0
    avg_col_num = sum(column_num) / len(column_num) if column_num else 0.0

    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)

    print(f"\nTable-Level Metrics (over {len(common_ids)} questions):")
    print(f"  SRR:       {avg_table_cov:.4f}")
    print(f"  Recall:    {avg_table_rec:.4f}")
    print(f"  Precision: {avg_table_prec:.4f}")
    print(f"  F1 Score:  {avg_table_f1:.4f}")

    print(f"\nColumn-Level Metrics (over {len(common_ids)} questions):")
    print(f"  SRR:       {avg_col_cov:.4f}")
    print(f"  Recall:    {avg_col_rec:.4f}")
    print(f"  Precision: {avg_col_prec:.4f}")
    print(f"  F1 Score:  {avg_col_f1:.4f}")
    print(f"  Average Column Number: {avg_col_num:.1f}")

    perfect_table_matches = sum(1 for f1 in table_f1s if f1 == 1.0)
    perfect_column_matches = sum(1 for f1 in column_f1s if f1 == 1.0)

    print(f"\nPerfect Matches:")
    print(f"  Table-level:  {perfect_table_matches}/{len(common_ids)} ({100*perfect_table_matches/len(common_ids):.2f}%)")
    print(f"  Column-level: {perfect_column_matches}/{len(common_ids)} ({100*perfect_column_matches/len(common_ids):.2f}%)")

    output_data = {
        'summary': {
            'num_questions': len(common_ids),
            'table_precision': avg_table_prec,
            'table_recall': avg_table_rec,
            'table_f1': avg_table_f1,
            'table_srr': avg_table_cov,
            'column_precision': avg_col_prec,
            'column_recall': avg_col_rec,
            'column_f1': avg_col_f1,
            'column_srr': avg_col_cov,
            'perfect_table_matches': perfect_table_matches,
            'perfect_column_matches': perfect_column_matches,
            'avg_column_number': avg_col_num,
        },
        'detailed_results': detailed_stats
    }

    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\nDetailed results saved to: {output_file}")

    return output_data


def evaluate_schema_linking():
    results_file = "./schema_linking/results_schema_linking.json"
    golden_file = "./data/golden_schema.json"

    subset = None
    # subset_file_path = './data/sub_sampled_bird_dev_set.json'
    # with open(subset_file_path, 'r') as f:
    #     subset = json.load(f)
    # subset = [item['question_id'] for item in subset]

    print(f"Loading results from: {results_file}")
    results = load_results(results_file)
    print(f"Loaded {len(results)} results")

    print(f"\nLoading golden schema from: {golden_file}")
    golden = load_golden_schema(golden_file)
    print(f"Loaded {len(golden)} golden references")

    output_file = results_file.replace('.json', '_eval.json')
    evaluate(results, golden, subset=subset, output_file=output_file)


if __name__ == "__main__":
    evaluate_schema_linking()
