import argparse
import logging
import os
import shutil
import pandas as pd
import gc
import json
import sqlite3

import torch
import tqdm.autonotebook as tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import math


def get_dictionary(db_path):
    """Load BIRD dev.json and return a list of question items."""
    with open(os.path.join(db_path, "dev.json"), 'r', encoding='utf-8') as file:
        task_dict = json.load(file)
    return task_dict


def get_table_info(db_path=None, db_id=None, unused_param=None, clear_des=False):
    """
    Extract table schema information from a SQLite database.
    
    Args:
        db_path: Database root path
        db_id: Database ID
        unused_param: Unused parameter (kept for compatibility)
        clear_des: Whether to clear descriptions (unused, kept for compatibility)
    
    Returns:
        str: Table schema information in CREATE TABLE format
    
    """
    if not db_id:
        logging.warning("db_id parameter is required")
        return ""
    
    sqlite_path = os.path.join(db_path, "dev_databases", db_id, f"{db_id}.sqlite")
    
    # Check if the SQLite file exists
    if not os.path.exists(sqlite_path):
        print(f"SQLite file not found: {sqlite_path}")
        logging.warning(f"SQLite file not found: {sqlite_path}")
        return ""
    
    try:
        # Connect to the SQLite database
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()
        
        # Get all table names (excluding sqlite system tables)
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        tables = cursor.fetchall()
        
        schema_info = ""
        
        for table in tables:
            table_name = table[0]
            
            # Get column information for the table
            cursor.execute(f"PRAGMA table_info(`{table_name}`)")
            columns = cursor.fetchall()
            
            # Get primary key information
            cursor.execute(f"PRAGMA foreign_key_list(`{table_name}`)")
            foreign_keys = cursor.fetchall()
            
            # Build the CREATE TABLE statement
            table_stmt = f"CREATE TABLE `{table_name}` (\n"
            
            column_definitions = []
            primary_keys = []
            
            for col in columns:
                col_id, col_name, col_type, not_null, default_val, pk = col
                
                # Build column definition
                col_def = f"    {col_name} {col_type if col_type else 'TEXT'}"
                
                if not_null:
                    col_def += " NOT NULL"
                
                if default_val is not None:
                    col_def += f" DEFAULT {default_val}"
                
                column_definitions.append(col_def)
                
                if pk > 0:
                    primary_keys.append(col_name)
            
            # Add primary key constraint
            if primary_keys:
                column_definitions.append(f"    PRIMARY KEY ({', '.join(primary_keys)})")
            
            # Add foreign key constraints
            for fk in foreign_keys:
                # fk_id, seq, from_table, to_table, on_update, on_delete = fk
                # column_definitions.append(f"    FOREIGN KEY ({from_table}) REFERENCES {to_table}")
                _, _, to_table, from_column, to_column, _, _, _ = fk
                column_definitions.append(f"    FOREIGN KEY (`{table_name}`.`{from_column}`) REFERENCES `{to_table}`.`{to_column}`")
            
            table_stmt += ",\n".join(column_definitions)
            table_stmt += "\n);\n\n"
            
            schema_info += table_stmt
        
        conn.close()
        return schema_info.strip()
        
    except Exception as e:
        logging.error(f"Error extracting schema info for {db_id}: {e}")
        return ""


def read_jsonl_file(path):
    """Reads a JSONL file, returns a list of dictionaries."""
    data_list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data_list.append(json.loads(line))
    return data_list

def write_jsonl_file(path, data_list):
    """
    Write each item in data_list to path as JSONL lines.
    Overwrites the file if it exists.
    """
    with open(path, "w", encoding="utf-8") as f:
        for item in data_list:
            line_str = json.dumps(item)
            f.write(line_str + "\n")

# Configure logging
def setup_logging(log_file):
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler()],
    )


def process_results(results, tokenizer, max_results_tokens=256):
    encoded = tokenizer.encode(results)
    if len(encoded) > max_results_tokens:
        return tokenizer.decode(encoded[:max_results_tokens]) + "...[TRUNCATED]"
    else:
        return results


def process_sql(sample, sql_content, sql_result, num_rows, tokenizer):
    messages = [
        {
            "role": "system",
            "content": "You are a judge that can check whether a given SQL correctly answers a given natural language user query. You'll be given Database Schema, Question, External Knowledge, SQL, logprob Score and its Execution Result.",
        }
    ]
    sql_prompt = (
        "-- SQL: {}\n".format(sql_content)
        + "-- Execution Result #rows: {}\n".format(num_rows)
        + "-- Execution Result START\n{}\n".format(
            process_results(sql_result, tokenizer)
        )
        + "-- END Execution Result\n"
    )
    evidence = sample.get("evidence", "")
    messages += [
        {
            "role": "user",
            "content": (
                "-- Database Schema: \n{}\n".format(sample["mschema_prompt"])
                + "-- Question: {}\n".format(sample["question"])
                + "-- External Knowledge: {}\n".format(evidence)
                + sql_prompt
                + "-- Does SQL correctly answer Question?\n"
            ),
        }
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, return_tensors="pt"
    )


def logits_processor(_, scores):
    index = scores[0].view(torch.uint16)
    scores = torch.full_like(scores, float("-inf"))
    scores[index] = 1
    return scores


def collect_case_results(output_path, case_id, num_votes=8):
    """Collect all worker results for a given case."""
    case_dir = os.path.join(output_path, case_id)
    if not os.path.exists(case_dir):
        return []
    
    results = []
    for i in range(num_votes):
        sql_path = os.path.join(case_dir, f"{i}result.sql")
        csv_path = os.path.join(case_dir, f"{i}result.csv")
        
        if os.path.exists(sql_path) and os.path.exists(csv_path):
            try:
                with open(sql_path, 'r', encoding='utf-8') as f:
                    sql_content = f.read().strip()
                
                # Read CSV and get row count and content
                df = pd.read_csv(csv_path)
                num_rows = len(df)
                # Convert DataFrame to string representation
                csv_str = df.to_csv(index=False)
                
                results.append({
                    "worker_id": i,
                    "sql_path": sql_path,
                    "csv_path": csv_path,
                    "sql_content": sql_content,
                    "csv_content": csv_str,
                    "num_rows": num_rows
                })
            except Exception as e:
                logging.warning(f"Error reading {case_id} worker {i}: {e}")
                continue
    
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path", type=str, required=True, help="Output path containing case directories (e.g. ./output/model-bird-8-tag)")
    parser.add_argument("--db_path", type=str, required=True, help="BIRD root path containing dev.json and dev_databases/ (e.g. ./data)")
    parser.add_argument("--task", type=str, default="BIRD", required=False, choices=["snow", "lite", "BIRD", "spider"], help="Task name")
    parser.add_argument("--model", type=str, default="ContextualAI/ctx-bird-reward-250121", help="Reward model path")
    parser.add_argument("--max_tokens", type=int, default=1024 * 16)
    parser.add_argument("--batch_size", type=int, default=32, required=False)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--num_votes", type=int, default=8, help="Number of worker votes")
    parser.add_argument("--skip_existing", action="store_true", help="Skip cases that already have result.sql")

    args = parser.parse_args()

    # Setup logging
    log_file = os.path.join(args.output_path, "reward.log")
    setup_logging(log_file)

    # Log command-line arguments
    logging.info("Starting reward voting script with arguments:")
    for arg, value in vars(args).items():
        logging.info(f"  {arg}: {value}")

    # Load all cases and question dictionary
    logging.info("Loading task dictionary...")
    task_dict_list = get_dictionary(args.db_path)
    # Build a fast lookup dictionary: question_id -> item
    task_dict = {"bird_" + str(item['question_id']).zfill(4): item for item in task_dict_list}
    logging.info(f"Loaded {len(task_dict)} cases")

    # Get all case directories
    case_ids = [d for d in os.listdir(args.output_path) 
                if os.path.isdir(os.path.join(args.output_path, d))]
    logging.info(f"Found {len(case_ids)} case directories")

    # Initialize tokenizer and model
    logging.info("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    assert tokenizer.padding_side == "right"

    model = LLM(
        model=args.model,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        max_model_len=args.max_tokens,
        tensor_parallel_size=args.num_gpus,
        enable_prefix_caching=True,
    )
    sampling_params = SamplingParams(
        temperature=0, top_p=1.0, max_tokens=1, logits_processors=[logits_processor]
    )

    # Process each case
    processed = 0
    skipped = 0
    for case_id in tqdm.tqdm(case_ids, desc="Processing cases"):
        case_dir = os.path.join(args.output_path, case_id)
        result_sql_path = os.path.join(case_dir, "result_reward.sql")
        result_csv_path = os.path.join(case_dir, "result_reward.csv")
        
        # Skip cases that already have results
        if args.skip_existing and os.path.exists(result_sql_path):
            skipped += 1
            continue
        
        # Collect worker results
        worker_results = collect_case_results(args.output_path, case_id, args.num_votes)
        if not worker_results:
            logging.warning(f"No worker results found for {case_id}")
            continue
        
        # Get question and table_info
        task_item = task_dict.get(case_id)
        if not task_item:
            logging.warning(f"No question found for {case_id}")
            continue
        question = task_item['question']
        evidence = task_item.get('evidence', '')
        db_id = task_item['db_id']
        
        # Read table_info (mschema_prompt)
        # db_path is the BIRD root directory; get_table_info internally joins dev_databases/{db_id}/{db_id}.sqlite
        table_info = get_table_info(args.db_path, db_id, None, clear_des=False)
        if not table_info:
            logging.warning(f"No table info found for {case_id}")
            continue
        
        # Prepare sample data
        sample = {
            "question": question,
            "mschema_prompt": table_info,
            "evidence": evidence  # Can be extended later
        }

        # Generate prompts and score each worker result
        prompts = []
        prompts_metadata = []
        for worker_result in worker_results:
            prompt = process_sql(
                sample,
                worker_result["sql_content"],
                worker_result["csv_content"],
                worker_result["num_rows"],
                tokenizer
            )
            prompts.append(prompt)
            prompts_metadata.append(worker_result)
        
        # Batch scoring
        scores = []
        for batch_start in range(0, len(prompts), args.batch_size):
            batch_prompts = prompts[batch_start : batch_start + args.batch_size]
            batch_metadata = prompts_metadata[batch_start : batch_start + args.batch_size]
            
            batch_responses = model.generate(
                batch_prompts,
                sampling_params,
                use_tqdm=False,
            )
            batch_scores = [
                (
                    torch.tensor([output_i.outputs[0].token_ids[0]], dtype=torch.uint16)
                    .view(torch.bfloat16)
                    .item()
                    if len(output_i.outputs[0].token_ids) > 0
                    else float("-inf")
                )
                for output_i in batch_responses
            ]
            scores.extend(batch_scores)
        
        ## Select the worker result with the highest score
        #if not scores or all(s == float("-inf") for s in scores):
        #    logging.warning(f"All scores are -inf for {case_id}, skipping")
        #    continue
        
        #best_idx = max(range(len(scores)), key=lambda i: scores[i])
        #best_result = worker_results[best_idx]
        #best_score = scores[best_idx]
        
        #logging.info(f"{case_id}: Selected worker {best_result['worker_id']} with score {best_score}")
        
        # Save results
        #shutil.copy2(best_result["sql_path"], result_sql_path)
        #shutil.copy2(best_result["csv_path"], result_csv_path)
        
        # Group CSV contents: entries with identical content go into the same group
        csv_groups = {}
        for i, worker_result in enumerate(worker_results):
            # Convert CSV content to a set for comparison
            csv_content = worker_result["csv_content"]
            # Split by line and convert to set (ignoring empty lines)
            csv_lines = [line.strip() for line in csv_content.split('\n') if line.strip()]
            csv_set = frozenset(csv_lines)
            
            if csv_set not in csv_groups:
                csv_groups[csv_set] = {
                    'indices': [],
                    'total_score': 0.0,
                    'representative': None
                }
            
            csv_groups[csv_set]['indices'].append(i)
            csv_groups[csv_set]['total_score'] += math.exp(scores[i])
            # Use the first entry as the group representative
            if csv_groups[csv_set]['representative'] is None:
                csv_groups[csv_set]['representative'] = i
        
        # Select the group with the highest total score
        best_group = None
        best_total_score = float("-inf")
        
        for csv_set, group_info in csv_groups.items():
            if group_info['total_score'] > best_total_score:
                best_total_score = group_info['total_score']
                best_group = group_info
        
        if not best_group:
            logging.warning(f"No valid groups found for {case_id}, skipping")
            continue
        
        # Select the first entry in the best group as the final result
        best_idx = best_group['representative']
        best_result = worker_results[best_idx]
        
        logging.info(f"{case_id}: Selected worker {best_result['worker_id']} with total score {best_total_score}")
        
        # Save scoring results for all SQLs
        score_file_path = os.path.join(case_dir, "scores.json")
        score_data = {
            'case_id': case_id,
            'csv_groups': {}
        }
        
        for csv_set, group_info in csv_groups.items():
            group_scores = {}
            for idx in group_info['indices']:
                worker_id = worker_results[idx]['worker_id']
                group_scores[worker_id] = scores[idx]
            
            score_data['csv_groups'][str(hash(csv_set))] = {
                'total_score': group_info['total_score'],
                'individual_scores': group_scores,
                'num_sqls': len(group_info['indices'])
            }
        
        with open(score_file_path, 'w', encoding='utf-8') as f:
            json.dump(score_data, f, indent=2, ensure_ascii=False)
        
        # Save final result
        shutil.copy2(best_result["sql_path"], result_sql_path)
        shutil.copy2(best_result["csv_path"], result_csv_path)


        processed += 1
        # break
    
    logging.info(f"Processing complete: {processed} cases processed, {skipped} cases skipped")


if __name__ == "__main__":
    main()
