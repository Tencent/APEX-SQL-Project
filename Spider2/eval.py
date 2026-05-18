import re
import os
import json
import math
import pandas as pd
import argparse
from io import StringIO
import csv
from tqdm import tqdm
from sql import SqlEnv
from utils import get_api_name
import sys
csv.field_size_limit(sys.maxsize)

def load_jsonl_to_dict(jsonl_file):
    data_dict = {}
    with open(jsonl_file, 'r') as file:
        for line in file:
            item = json.loads(line.strip())
            instance_id = item['instance_id']
            data_dict[instance_id] = item
    return data_dict

def load_json_list_to_dict(json_file_path):
    with open(json_file_path, 'r', encoding='utf-8') as file:
        data_list = json.load(file)
    data_dict = {item['instance_id']: item for item in data_list}
    return data_dict

def compare_multi_pandas_table(pred, multi_gold, multi_condition_cols=[], multi_ignore_order=False):
    if multi_condition_cols == [] or multi_condition_cols == [[]] or multi_condition_cols == [None] or multi_condition_cols == None:
        multi_condition_cols = [[] for _ in range(len(multi_gold))]
    elif len(multi_gold) > 1 and not all(isinstance(sublist, list) for sublist in multi_condition_cols):
        multi_condition_cols = [multi_condition_cols for _ in range(len(multi_gold))]
    multi_ignore_order = [multi_ignore_order for _ in range(len(multi_gold))]

    for i, gold in enumerate(multi_gold):
        if compare_pandas_table(pred, gold, multi_condition_cols[i], multi_ignore_order[i]):
            return 1
    return 0

def compare_pandas_table(pred, gold, condition_cols=[], ignore_order=False):
    """_summary_

    Args:
        pred (Dataframe): _description_
        gold (Dataframe): _description_
        condition_cols (list, optional): _description_. Defaults to [].
        ignore_order (bool, optional): _description_. Defaults to False.

    """
    # print('condition_cols', condition_cols)
    
    tolerance = 1e-2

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
        # Handle nested list case (multi-file format, but only one file here, use the first sublist)
        if condition_cols and len(condition_cols) > 0 and isinstance(condition_cols[0], list):
            condition_cols = condition_cols[0]
        # Ensure condition_cols is a list of integers and filter out invalid indices
        try:
            # Convert to integer list
            condition_cols = [int(x) for x in condition_cols if isinstance(x, (int, float))]
            # Check if indices are within valid range
            max_col_idx = gold.shape[1] - 1
            condition_cols = [idx for idx in condition_cols if 0 <= idx <= max_col_idx]
            if condition_cols:
                gold_cols = gold.iloc[:, condition_cols]
            else:
                gold_cols = gold
        except (ValueError, TypeError, IndexError):
            # If conversion fails or indices are invalid, use all columns
            gold_cols = gold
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


def evaluate_spider2sql(gold_result_dir, csv_pth, example_id, task="snow"):
    eval_standard_dict = load_jsonl_to_dict(os.path.join('/'.join(gold_result_dir.split("/")[:-1]), f"spider2{task}_eval.jsonl"))
    eval_ids = list(eval_standard_dict.keys())
    eval_ids = sorted(eval_ids)  # sorted, for reproduce result
    
    try:
        # Load golden files first
        pattern = re.compile(rf'^{re.escape(example_id)}(_[a-z])?\.csv$')
        all_files = os.listdir(gold_result_dir)
        csv_files = [file for file in all_files if pattern.match(file)]
        csv_files = sorted(csv_files)
        
        if len(csv_files) == 1:
            gold_pd = pd.read_csv(os.path.join(gold_result_dir, csv_files[0]))
            # Get golden row count, then only read the necessary rows from pred
            gold_rows = len(gold_pd)
            pred_pd = pd.read_csv(csv_pth, nrows=gold_rows + 1000)
            score = compare_pandas_table(pred_pd, gold_pd, eval_standard_dict.get(example_id)['condition_cols'], eval_standard_dict.get(example_id)['ignore_order'])
        elif len(csv_files) > 1:
            gold_pds = [pd.read_csv(os.path.join(gold_result_dir, file)) for file in csv_files]
            # Get the maximum row count across all golden files
            max_gold_rows = max(len(gold_pd) for gold_pd in gold_pds)
            # Only read the necessary rows from pred
            pred_pd = pd.read_csv(csv_pth, nrows=max_gold_rows + 1000)
            score = compare_multi_pandas_table(pred_pd, gold_pds, eval_standard_dict.get(example_id)['condition_cols'], eval_standard_dict.get(example_id)['ignore_order'])
        else:
            # No golden files found
            print(f"{example_id} ERROR: No golden CSV files found")
            score = 0
    except Exception as e:
        print(f"{example_id} ERROR: {e}")
        score = 0
    return score

def get_tuple(csv_str):
    f = StringIO(csv_str)
    reader = csv.reader(f)
    next(reader)
    return [tuple(row) for row in reader]

def update_results(gold_result_dir):
    sql_env = SqlEnv()
    gold_sql_dir = gold_result_dir.replace("exec_result", "sql")
    for sql in os.listdir(gold_sql_dir):
        api = get_api_name(sql)
        with open(os.path.join(gold_sql_dir, sql)) as f:
            sql_query = f.read()
        save_pth = os.path.join(gold_result_dir, sql.replace(".sql", ".csv"))
        result = sql_env.execute_sql_api(sql_query, sql.replace("sql", ""), save_pth, api)
        print(sql, result)

def evaluate_passk(pth, task, update_res=False, filtered=False, result_file="result.csv"):
    eval_func = [evaluate_spider2sql]
    gold_result_dir = f"./spider2-{task}/evaluation_suite/gold/exec_result"
    if update_res:
        update_results(gold_result_dir)
    filtered_set = {}
    if filtered:
        with open('./spider2-snow/spider2-snow_filtered.jsonl') as f:
            filtered_set = {json.loads(line)['instance_id']: json.loads(line) for line in f.readlines()}
    final_score = {}
    detail_score = []
    passk_score = {}
    voting_num = 8
    for func in eval_func:
        print("Evaluate function:", func)
        for ex in tqdm(os.listdir(pth)):
            if ex.endswith("original"):
                continue
                
            if filtered and ex not in filtered_set:
                continue

            # print("processing:", ex)
            ex_pth = os.path.join(pth, ex)
            # Skip files, only process directories
            if not os.path.isdir(ex_pth):
                continue
            
            ex_score = []
            for file in os.listdir(ex_pth):
                file_pth = os.path.join(ex_pth, file)
                if file_pth.endswith(".csv") and file != result_file:
                    ex_score.append(func(gold_result_dir, file_pth, ex, task=task))
                elif file == result_file:
                    final_score[ex] = func(gold_result_dir, file_pth, ex, task=task)
            detail_score.append(sum(ex_score) / voting_num)
            if ex_score and sum(ex_score) >= 1:
                passk_score[ex] = 1
            else:
                passk_score[ex] = 0
        final_score = dict(sorted(final_score.items()))
        passk_score = dict(sorted(passk_score.items()))
        print("Final score dic", {k: v for k, v in final_score.items()})
        # print("Final score dic", {k: v for k, v in final_score.items() if v == 1})
        print("Pass@k score dic", {k: v for k, v in passk_score.items()})
        # print("Pass@k score dic", {k: v for k, v in passk_score.items() if v == 1})
        print(f"Final score: {sum(final_score.values())}/{len(passk_score)}={sum(final_score.values())/len(passk_score)}, valid: {len(final_score)}/{len(passk_score)}={len(final_score)/len(passk_score)}")
        print(f"Final score: {sum(passk_score.values())}/{len(passk_score)}={sum(passk_score.values())/len(passk_score)}")
        print(f"Avg Accuracy: avg({detail_score})={sum(detail_score)/len(detail_score)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Setup for Spider 2.0")
    parser.add_argument("--log_folder", default=None, type=str)
    parser.add_argument("--task", type=str, default="snow")
    parser.add_argument("--update_res", action="store_true")
    parser.add_argument("--filtered", action="store_true")
    parser.add_argument("--result_file", type=str, default="result.csv",
                        help="Result CSV filename to evaluate (e.g. result.csv or result_reward.csv)")

    args = parser.parse_args()
    evaluate_passk(args.log_folder, args.task, args.update_res, args.filtered, args.result_file)
