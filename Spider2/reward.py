import argparse
import logging
import os
import sys
import shutil
import pandas as pd
import json

import torch
import tqdm.autonotebook as tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import math
from utils import generate_tables_dict_from_db, format_tables_to_string


def load_task_dict(json_path: str) -> dict:
    """
    Load Spider2 task dictionary from a JSONL file.
    Returns dict: {instance_id -> item_dict}
    """
    task_dict = {}
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            instance_id = item.get("instance_id")
            if instance_id:
                task_dict[instance_id] = item
    return task_dict


def load_schema_linking_results(schema_linking_path: str) -> dict:
    """
    Load schema linking results from a JSON file.
    Returns dict: {instance_id -> {db_id, result: {refined_schema: {...}}}}
    """
    with open(schema_linking_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_schema_from_linking(case_id: str, schema_linking_results: dict, database_root: str) -> str:
    """
    Get the schema-linked (reduced) schema for a given case using Spider2's
    schema linking results and utils functions.

    Args:
        case_id: The instance_id (e.g., 'sf_bq033')
        schema_linking_results: Loaded schema linking results dict
        database_root: Root directory for Spider2 databases

    Returns:
        Formatted schema string (schema-linked, not full schema)
    """
    case_data = schema_linking_results.get(case_id)
    if not case_data:
        logging.warning(f"No schema linking result found for {case_id}")
        return ""

    db_id = case_data.get("db_id", "")
    refined_schema = case_data.get("result", {}).get("refined_schema", {})

    if not refined_schema:
        logging.warning(f"No refined_schema found for {case_id}")
        return ""

    # Load full database schema to get real column info
    full_db_schema = generate_tables_dict_from_db(db_id, database_root)
    if not full_db_schema:
        logging.warning(f"Could not load full DB schema for db_id={db_id}")
        return ""

    # Build table_dict from refined_schema (only relevant columns)
    table_dict = {}

    for table_fullname, table_info in refined_schema.items():
        relevant_columns = table_info.get("relevant_columns", [])

        # Deduplicate column names
        seen_column_names = set()
        relevant_column_names = []
        for col_info in relevant_columns:
            col_name = col_info.get("column_name", "")
            # Remove table prefix if present (e.g., "PATENTS.PUBLICATIONS.cpc" -> "cpc")
            if "." in col_name:
                col_name = col_name.split(".")[-1]
            if col_name not in seen_column_names:
                seen_column_names.add(col_name)
                relevant_column_names.append(col_name)

        if not relevant_column_names:
            continue

        # Get column info from full database schema
        columns = []
        sample_rows = []

        if table_fullname in full_db_schema:
            full_table_info = full_db_schema[table_fullname]
            col_name_to_info = {col["name"]: col for col in full_table_info["columns"]}

            for col_name in relevant_column_names:
                if col_name in col_name_to_info:
                    columns.append(col_name_to_info[col_name])
                else:
                    # Fallback: add column with minimal info
                    columns.append({"name": col_name, "type": "TEXT", "description": ""})

            # Filter sample rows to only include relevant columns
            relevant_col_set = set(relevant_column_names)
            for row in full_table_info.get("sample_rows", []):
                filtered_row = {k: v for k, v in row.items() if k in relevant_col_set}
                if filtered_row:
                    sample_rows.append(filtered_row)
        else:
            # Table not found in full schema, use minimal info
            for col_name in relevant_column_names:
                columns.append({"name": col_name, "type": "TEXT", "description": ""})

        # Parse table name parts: DB.SCHEMA.TABLE
        parts = table_fullname.split(".")
        schema_name = parts[1] if len(parts) >= 2 else ""

        table_dict[table_fullname] = {
            "table_name": table_fullname,
            "schema_name": schema_name,
            "table_description": full_db_schema.get(table_fullname, {}).get("table_description", ""),
            "columns": columns,
            "sample_rows": sample_rows,
        }

    if not table_dict:
        logging.warning(f"No valid tables found in refined_schema for {case_id}")
        return ""

    # Format using Spider2 utils function
    schema_str = format_tables_to_string(table_dict, auto_merge=True)
    return schema_str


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
                with open(sql_path, "r", encoding="utf-8") as f:
                    sql_content = f.read().strip()

                df = pd.read_csv(csv_path)
                num_rows = len(df)
                csv_str = df.to_csv(index=False)

                results.append(
                    {
                        "worker_id": i,
                        "sql_path": sql_path,
                        "csv_path": csv_path,
                        "sql_content": sql_content,
                        "csv_content": csv_str,
                        "num_rows": num_rows,
                    }
                )
            except Exception as e:
                logging.warning(f"Error reading {case_id} worker {i}: {e}")
                continue

    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output path containing case directories (e.g. ./output/model-spider2-8)",
    )
    parser.add_argument(
        "--json_path",
        type=str,
        default="../spider2-snow/spider2-snow_linked_evidence.jsonl",
        help="Path to Spider2 JSONL file with questions",
    )
    parser.add_argument(
        "--schema_linking_path",
        type=str,
        default="./schema_linking/results_gpt-4.1.json",
        help="Path to schema linking results JSON file (e.g. ./src/schema_linking/xxx/results_xxx.json)",
    )
    parser.add_argument(
        "--database_root",
        type=str,
        default="../spider2-snow/resource/databases",
        help="Root directory for Spider2 databases",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="/apdcephfs_nj7/share_303382070/weibinliao/llms/ctx-bird-reward-250121",
        required=False,
        help="Reward model path",
    )
    parser.add_argument("--max_tokens", type=int, default=1024 * 16)
    parser.add_argument("--batch_size", type=int, default=32, required=False)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--num_votes", type=int, default=8, help="Number of worker votes")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip cases that already have result_reward.sql",
    )

    args = parser.parse_args()

    # Setup logging
    log_file = os.path.join(args.output_path, "reward.log")
    setup_logging(log_file)

    # Log command-line arguments
    logging.info("Starting Spider2 reward voting script with arguments:")
    for arg, value in vars(args).items():
        logging.info(f"  {arg}: {value}")

    # Load Spider2 task dictionary from JSONL
    logging.info("Loading Spider2 task dictionary...")
    task_dict = load_task_dict(args.json_path)
    logging.info(f"Loaded {len(task_dict)} cases from {args.json_path}")

    # Load schema linking results
    logging.info("Loading schema linking results...")
    schema_linking_results = load_schema_linking_results(args.schema_linking_path)
    logging.info(f"Loaded schema linking results for {len(schema_linking_results)} cases")

    # Get all case directories
    case_ids = [
        d
        for d in os.listdir(args.output_path)
        if os.path.isdir(os.path.join(args.output_path, d))
    ]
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

        # Get question and evidence from task_dict
        task_item = task_dict.get(case_id)
        if not task_item:
            logging.warning(f"No question found for {case_id} in task_dict")
            continue

        # Spider2 uses 'instruction' as the question field
        question = task_item.get("instruction", task_item.get("question", ""))
        evidence = task_item.get("evidence", "") or task_item.get("external_knowledge", "") or ""

        # Get schema-linked schema (reduced schema from schema linking results)
        schema_str = get_schema_from_linking(case_id, schema_linking_results, args.database_root)
        if not schema_str:
            logging.warning(f"No schema found for {case_id}, skipping")
            continue

        # Prepare sample data
        sample = {
            "question": question,
            "mschema_prompt": schema_str,
            "evidence": evidence,
        }

        # Generate prompts for each worker result and score them
        prompts = []
        prompts_metadata = []
        for worker_result in worker_results:
            prompt = process_sql(
                sample,
                worker_result["sql_content"],
                worker_result["csv_content"],
                worker_result["num_rows"],
                tokenizer,
            )
            prompts.append(prompt)
            prompts_metadata.append(worker_result)

        # Batch scoring
        scores = []
        for batch_start in range(0, len(prompts), args.batch_size):
            batch_prompts = prompts[batch_start : batch_start + args.batch_size]

            batch_responses = model.generate(
                batch_prompts,
                sampling_params,
                use_tqdm=False,
            )
            batch_scores = [
                (
                    torch.tensor(
                        [output_i.outputs[0].token_ids[0]], dtype=torch.uint16
                    )
                    .view(torch.bfloat16)
                    .item()
                    if len(output_i.outputs[0].token_ids) > 0
                    else float("-inf")
                )
                for output_i in batch_responses
            ]
            scores.extend(batch_scores)

        # Group results by CSV content (identical results are grouped together)
        csv_groups = {}
        for i, worker_result in enumerate(worker_results):
            csv_content = worker_result["csv_content"]
            csv_lines = [line.strip() for line in csv_content.split("\n") if line.strip()]
            csv_set = frozenset(csv_lines)

            if csv_set not in csv_groups:
                csv_groups[csv_set] = {
                    "indices": [],
                    "total_score": 0.0,
                    "representative": None,
                }

            csv_groups[csv_set]["indices"].append(i)
            csv_groups[csv_set]["total_score"] += math.exp(scores[i])
            # Use the first occurrence as the representative
            if csv_groups[csv_set]["representative"] is None:
                csv_groups[csv_set]["representative"] = i

        # Select the group with the highest total score
        best_group = None
        best_total_score = float("-inf")

        for csv_set, group_info in csv_groups.items():
            if group_info["total_score"] > best_total_score:
                best_total_score = group_info["total_score"]
                best_group = group_info

        if not best_group:
            logging.warning(f"No valid groups found for {case_id}, skipping")
            continue

        # Select the representative from the best group
        best_idx = best_group["representative"]
        best_result = worker_results[best_idx]

        logging.info(
            f"{case_id}: Selected worker {best_result['worker_id']} with total score {best_total_score}"
        )

        # Save per-SQL scoring details
        score_file_path = os.path.join(case_dir, "scores.json")
        score_data = {"case_id": case_id, "csv_groups": {}}

        for csv_set, group_info in csv_groups.items():
            group_scores = {}
            for idx in group_info["indices"]:
                worker_id = worker_results[idx]["worker_id"]
                group_scores[worker_id] = scores[idx]

            score_data["csv_groups"][str(hash(csv_set))] = {
                "total_score": group_info["total_score"],
                "individual_scores": group_scores,
                "num_sqls": len(group_info["indices"]),
            }

        with open(score_file_path, "w", encoding="utf-8") as f:
            json.dump(score_data, f, indent=2, ensure_ascii=False)

        # Save best result
        shutil.copy2(best_result["sql_path"], result_sql_path)
        shutil.copy2(best_result["csv_path"], result_csv_path)

        processed += 1

    logging.info(
        f"Processing complete: {processed} cases processed, {skipped} cases skipped"
    )


if __name__ == "__main__":
    main()

