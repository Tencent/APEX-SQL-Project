import os
import sys
import json
import argparse
import sqlite3
import multiprocessing as mp
from func_timeout import func_timeout, FunctionTimedOut
import time
import math
import numpy as np
from tqdm import tqdm

def load_json(file_path):
    with open(file_path, 'r') as f:
        return json.loads(f.read())

def clean_abnormal(input):
    input = np.asarray(input)
    # Avoid issues caused by empty list or single element
    if len(input) <= 1:
        return input.tolist()
    processed_list = []
    mean = np.mean(input, axis=0)
    std = np.std(input, axis=0)
    for x in input:
        if x < mean + 3 * std and x > mean - 3 * std:
            processed_list.append(x)
    return processed_list

def execute_sql_for_acc(predicted_sql, ground_truth, db_path):
    """Execute SQL and compare results, return whether correct (1 or 0)"""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(predicted_sql)
        predicted_res = cursor.fetchall()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
        conn.close()
        
        # BIRD official evaluation is mainly based on Set comparison (order-insensitive)
        if set(predicted_res) == set(ground_truth_res):
            return 1
        return 0
    except Exception as e:
        # print(f"Debug: Error executing SQL: {e}") # Uncomment for debugging
        return 0

def execute_sql(sql, db_path):
    """Execute SQL and return execution time"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    start_time = time.time()
    cursor.execute(sql)
    exec_time = time.time() - start_time
    conn.close()
    return exec_time

def iterated_execute_sql(predicted_sql, ground_truth, db_path, iterate_num):
    """Execute SQL and compute time ratio"""
    try:
        conn = sqlite3.connect(db_path)
        diff_list = []
        cursor = conn.cursor()
        cursor.execute(predicted_sql)
        predicted_res = cursor.fetchall()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
        conn.close()
        
        time_ratio = 0
        if set(predicted_res) == set(ground_truth_res):
            for i in range(iterate_num):
                predicted_time = execute_sql(predicted_sql, db_path)
                ground_truth_time = execute_sql(ground_truth, db_path)
                # Avoid division by zero
                if predicted_time == 0:
                    predicted_time = 1e-6
                diff_list.append(ground_truth_time / predicted_time)
            processed_diff_list = clean_abnormal(diff_list)
            time_ratio = sum(processed_diff_list) / len(processed_diff_list)
        return time_ratio
    except Exception:
        return 0

def evaluate_case_acc(predicted_sql, ground_truth, db_path, case_idx, meta_time_out):
    try:
        res = func_timeout(meta_time_out, execute_sql_for_acc,
                          args=(predicted_sql, ground_truth, db_path))
        return {'case_idx': case_idx, 'acc': res}
    except (FunctionTimedOut, Exception):
        print(f"Error evaluating case {case_idx} with SQL: {predicted_sql}")
        return {'case_idx': case_idx, 'acc': 0}

def evaluate_case_ves(predicted_sql, ground_truth, db_path, case_idx, iterate_num, meta_time_out):
    try:
        time_ratio = func_timeout(meta_time_out * iterate_num, iterated_execute_sql,
                                  args=(predicted_sql, ground_truth, db_path, iterate_num))
        return {'case_idx': case_idx, 'time_ratio': time_ratio}
    except KeyboardInterrupt:
        # Do not exit directly; return a specific marker for the main process to handle
        return {'case_idx': case_idx, 'time_ratio': 0}
    except (FunctionTimedOut, Exception):
        return {'case_idx': case_idx, 'time_ratio': 0}

def evaluate_case_passk(sample_sqls, ground_truth, db_path, case_idx, meta_time_out):
    try:
        for sql in sample_sqls:
            if not sql or sql.strip() == "":
                continue
            try:
                res = func_timeout(meta_time_out, execute_sql_for_acc,
                                  args=(sql, ground_truth, db_path))
                if res == 1:
                    return {'case_idx': case_idx, 'passk': 1}
            except (FunctionTimedOut, Exception):
                continue
        return {'case_idx': case_idx, 'passk': 0}
    except Exception:
        return {'case_idx': case_idx, 'passk': 0}

def load_case_results(output_dir, case_name, result_filename='result.sql'):
    case_dir = os.path.join(output_dir, case_name)
    
    result_file = os.path.join(case_dir, result_filename)
    final_sql = ""
    if os.path.exists(result_file):
        with open(result_file, 'r', encoding='utf-8') as f:
            final_sql = f.read().strip()
    
    sample_sqls = []
    for i in range(8): # Assume at most 8 samples
        sample_file = os.path.join(case_dir, f'{i}result.sql')
        if os.path.exists(sample_file):
            with open(sample_file, 'r', encoding='utf-8') as f:
                sample_sqls.append(f.read().strip())
    
    return final_sql, sample_sqls

def get_question_id_from_name(case_name):
    """
    Assume folder name is bird_0000, extract ID 0.
    This ID will be used to find the corresponding question_id in dev.json.
    """
    try:
        return int(case_name.replace('bird_', ''))
    except:
        return -1

def load_all_cases(output_dir, dev_json_path, db_root_path, subset_file=None, result_filename='result.sql'):
    cases_data = []
    
    print(f"Loading metadata from {dev_json_path}...")
    dev_data = load_json(dev_json_path)
    
    # Key change: build a mapping dict from question_id to data
    # This ensures the correct data can be found by ID regardless of dev.json order
    qid_to_data = {item['question_id']: item for item in dev_data}
    
    subset_question_ids = None
    if subset_file and os.path.exists(subset_file):
        subset_data = load_json(subset_file)
        subset_question_ids = set(item['question_id'] for item in subset_data if 'question_id' in item)
        print(f"Subset active: {len(subset_question_ids)} questions.")
    
    case_dirs = sorted([d for d in os.listdir(output_dir) 
                       if os.path.isdir(os.path.join(output_dir, d)) and 'bird_' in d])
    
    for case_name in case_dirs:
        # Here case_idx is actually question_id
        q_id = get_question_id_from_name(case_name)
        
        # 1. Check if it exists in the dev.json mapping
        if q_id not in qid_to_data:
            print(f"Warning: Case {case_name} (ID {q_id}) not found in dev.json map.")
            continue
            
        # 2. Check if it is in the subset
        if subset_question_ids is not None and q_id not in subset_question_ids:
            continue
        
        # Get the correct Ground Truth data
        gt_item = qid_to_data[q_id]
        
        final_sql, sample_sqls = load_case_results(output_dir, case_name, result_filename)
        if not sample_sqls:
            continue

        db_id = gt_item['db_id']
        db_path = os.path.join(db_root_path, db_id, f'{db_id}.sqlite')
        
        if not os.path.exists(db_path):
            # print(f"Warning: DB not found: {db_path}") # Comment out if too many warnings
            continue
        
        cases_data.append({
            'case_idx': q_id, # Use question_id as unique identifier
            'case_name': case_name,
            'final_sql': final_sql,
            'sample_sqls': sample_sqls,
            'gt_sql': gt_item['SQL'],
            'db_path': db_path,
            'difficulty': gt_item.get('difficulty', 'simple')
        })
    
    return cases_data

def run_evaluation_parallel(cases_data, num_cpus, iterate_num, meta_time_out, eval_type='acc', desc='Evaluating'):
    local_exec_result = []
    
    # Define callback function (note: closure uses pbar variable)
    def local_callback(result):
        local_exec_result.append(result)
        if pbar is not None:
            pbar.update(1)
    
    pbar = tqdm(total=len(cases_data), desc=desc, unit='case')
    
    if num_cpus == 1:
        for case_data in cases_data:
            args_common = (case_data['final_sql'], case_data['gt_sql'], 
                          case_data['db_path'], case_data['case_idx'])
            
            result = None
            if eval_type == 'acc':
                # Call function directly, not through Pool
                result = evaluate_case_acc(*args_common, meta_time_out)
            elif eval_type == 'ves':
                result = evaluate_case_ves(*args_common, iterate_num, meta_time_out)
            elif eval_type == 'passk':
                result = evaluate_case_passk(case_data['sample_sqls'], case_data['gt_sql'], 
                                           case_data['db_path'], case_data['case_idx'], meta_time_out)
            
            if result:
                local_callback(result)
    else:
        pool = mp.Pool(processes=num_cpus)
        for case_data in cases_data:
            args_common = (case_data['final_sql'], case_data['gt_sql'], 
                        case_data['db_path'], case_data['case_idx'])
            
            if eval_type == 'acc':
                pool.apply_async(evaluate_case_acc,
                            args=(*args_common, meta_time_out),
                            callback=local_callback)
            elif eval_type == 'ves':
                pool.apply_async(evaluate_case_ves,
                            args=(*args_common, iterate_num, meta_time_out),
                            callback=local_callback)
            elif eval_type == 'passk':
                pool.apply_async(evaluate_case_passk,
                            args=(case_data['sample_sqls'], case_data['gt_sql'], 
                                    case_data['db_path'], case_data['case_idx'], meta_time_out),
                            callback=local_callback)
        
        pool.close()
        pool.join()
    pbar.close()
    
    return local_exec_result

def compute_metrics_by_diff(exec_results, cases_data, metric_key):
    """General metric computation function (ACC, VES, Pass@K)"""
    num_queries = len(exec_results)
    # Build a mapping from ID to difficulty
    difficulty_map = {case['case_idx']: case['difficulty'] for case in cases_data}
    
    simple_vals, moderate_vals, challenging_vals = [], [], []
    total_val = 0
    
    for res in exec_results:
        val = res[metric_key]
        if metric_key == 'time_ratio':
             # VES special calculation: sqrt(ratio) * 100
            val = math.sqrt(val) * 100
        elif metric_key in ['acc', 'passk']:
            # Convert ACC/PassK to percentage
            val = val * 100
            
        total_val += val
        
        difficulty = difficulty_map.get(res['case_idx'], 'simple')
        if difficulty == 'simple':
            simple_vals.append(val)
        elif difficulty == 'moderate':
            moderate_vals.append(val)
        elif difficulty == 'challenging':
            challenging_vals.append(val)
            
    def safe_avg(vals):
        return sum(vals) / len(vals) if vals else 0
        
    simple_score = safe_avg(simple_vals)
    moderate_score = safe_avg(moderate_vals)
    challenging_score = safe_avg(challenging_vals)
    all_score = total_val / num_queries if num_queries > 0 else 0
    
    count_lists = [len(simple_vals), len(moderate_vals), len(challenging_vals), num_queries]
    return [simple_score, moderate_score, challenging_score, all_score], count_lists

def print_results(score_lists, count_lists, title):
    levels = ['simple', 'moderate', 'challenging', 'total']
    print("\n" + "="*30 + f"    {title}    " + "="*30)
    print("{:20} {:20} {:20} {:20} {:20}".format("", *levels))
    print("{:20} {:<20} {:<20} {:<20} {:<20}".format('count', *count_lists))
    print("{:20} {:<20.2f} {:<20.2f} {:<20.2f} {:<20.2f}".format('score', *score_lists))
    print("="*80)

if __name__ == '__main__':
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument('--output_dir', type=str, required=True, help='Path to output directory containing bird_xxxx folders')
    args_parser.add_argument('--dev_json_path', type=str, required=True, help='Path to dev.json')
    args_parser.add_argument('--db_root_path', type=str, required=True, help='Path to database root directory')
    args_parser.add_argument('--num_cpus', type=int, default=16)
    args_parser.add_argument('--meta_time_out', type=float, default=300.0)
    args_parser.add_argument('--iterate_num', type=int, default=100)
    args_parser.add_argument('--subset_file', type=str, default=None)
    args_parser.add_argument('--result_file', type=str, default='result.sql',
                             help='Result SQL filename to evaluate (e.g. result.sql or result_reward_voting.sql)')
    args = args_parser.parse_args()
    
    # 1. Load Data
    print("Loading cases...")
    print(f"Using result file: {args.result_file}")
    cases_data = load_all_cases(args.output_dir, args.dev_json_path, args.db_root_path, args.subset_file, args.result_file)
    print(f"Loaded {len(cases_data)} cases ready for evaluation.\n")

    if len(cases_data) == 0:
        print("No cases found. Check paths.")
        sys.exit(0)

    # 2. Evaluate ACC
    acc_results = run_evaluation_parallel(cases_data, args.num_cpus, args.iterate_num, args.meta_time_out, 
                          eval_type='acc', desc='Evaluating ACC')
    
    scores, counts = compute_metrics_by_diff(acc_results, cases_data, 'acc')
    print_results(scores, counts, "ACCURACY")

    # 3. Evaluate VES
    ves_results = run_evaluation_parallel(cases_data, args.num_cpus, args.iterate_num, args.meta_time_out, 
                          eval_type='ves', desc='Evaluating VES')
    scores, counts = compute_metrics_by_diff(ves_results, cases_data, 'time_ratio')
    print_results(scores, counts, "VES")
    
    # 4. Evaluate Pass@K
    passk_results = run_evaluation_parallel(cases_data, args.num_cpus, args.iterate_num, args.meta_time_out,
                          eval_type='passk', desc='Evaluating Pass@K')
    scores, counts = compute_metrics_by_diff(passk_results, cases_data, 'passk')
    print_results(scores, counts, "PASS@K")

    print("\nFinished evaluation")
