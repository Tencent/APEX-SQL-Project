import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import glob
import json
import concurrent.futures
from tqdm import tqdm

from utils import initialize_logger, get_sqlite_path
from agent import APEXSQL
from chat import GPTChat
from prompt import Prompts
from sql import SqlEnv


def get_bird_table_info(prompts_dict, question_id):
    """
    Get table info from prompts.json for a given question ID.

    Args:
        prompts_dict: Dictionary loaded from prompts.json
        question_id: Question ID (as string)

    Returns:
        Table info string
    """
    return prompts_dict.get(str(question_id), "")


def get_bird_dictionary(data_file_path, prompts_file_path, example_file_path=None, logical_plans_path=None, selected_tips_path=None):
    """
    Load BIRD dataset and return per-instance dictionaries.

    Args:
        data_file_path: Path to dev.json
        prompts_file_path: Path to prompts.json
        example_file_path: Path to example.json (optional)
        logical_plans_path: Path to logical_plans.json (optional)
        selected_tips_path: Path to selected_tips.json (optional)

    Returns:
        dictionaries: List of instance IDs
        task_dict: Mapping from instance_id to question
        full_db_id: Mapping from instance_id to db_id
        full_tb_info: Mapping from instance_id to table_info
        full_gold_sql: Mapping from instance_id to gold SQL
        full_evidence: Mapping from instance_id to evidence
        full_icl_examples: Mapping from instance_id to ICL examples
        full_logical_plans: Mapping from instance_id to logical plan
        full_output_columns: Mapping from instance_id to output columns
        full_selected_tips: Mapping from instance_id to selected tips
    """
    with open(prompts_file_path, 'r', encoding='utf-8') as f:
        prompts_dict = json.load(f)

    with open(data_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    icl_examples_dict = {}
    if example_file_path and os.path.exists(example_file_path):
        with open(example_file_path, 'r', encoding='utf-8') as f:
            icl_examples_dict = json.load(f)

    logical_plans_dict = {}
    output_columns_dict = {}
    if logical_plans_path and os.path.exists(logical_plans_path):
        with open(logical_plans_path, 'r', encoding='utf-8') as f:
            logical_plans_data = json.load(f)
            for qid_str, plan_data in logical_plans_data.items():
                qid = int(qid_str)
                logical_plans_dict[qid] = plan_data.get('final_plan', '')
                output_columns_dict[qid] = plan_data.get('output_columns', '')

    selected_tips_dict = {}
    if selected_tips_path and os.path.exists(selected_tips_path):
        with open(selected_tips_path, 'r', encoding='utf-8') as f:
            selected_tips_data = json.load(f)
            for qid_str, tips_data in selected_tips_data.items():
                selected_tips_dict[int(qid_str)] = tips_data.get('formatted_tips', '')

    dictionaries = []
    task_dict = {}
    full_db_id = {}
    full_tb_info = {}
    full_gold_sql = {}
    full_evidence = {}
    full_icl_examples = {}
    full_logical_plans = {}
    full_output_columns = {}
    full_selected_tips = {}

    for idx, example in enumerate(data):
        question_id = example.get("question_id", idx)
        instance_id = f"bird_{question_id:04d}"

        dictionaries.append(instance_id)
        task_dict[instance_id] = example["question"]
        full_db_id[instance_id] = example["db_id"]
        full_tb_info[instance_id] = get_bird_table_info(prompts_dict, question_id)
        if "SQL" in example:
            full_gold_sql[instance_id] = example["SQL"]
        full_evidence[instance_id] = example.get("evidence", "")
        full_icl_examples[instance_id] = icl_examples_dict.get(str(question_id), "")
        full_logical_plans[instance_id] = logical_plans_dict.get(question_id, "")
        full_output_columns[instance_id] = output_columns_dict.get(question_id, "")
        full_selected_tips[instance_id] = selected_tips_dict.get(question_id, "")

    return dictionaries, task_dict, full_db_id, full_tb_info, full_gold_sql, full_evidence, full_icl_examples, full_logical_plans, full_output_columns, full_selected_tips


def execute(question, db_id, table_info, args, csv_save_path, log_save_path, sql_save_path, messages_log_save_path, search_directory, sql_data, log_prefix, evidence="", icl_examples="", logical_plan="", output_columns="", selected_tips=""):
    """
    Execute the planning-centric workflow for a single BIRD instance.

    Args:
        question: Natural language question
        db_id: Database ID
        table_info: Schema prompt string
        args: Parsed argument namespace
        csv_save_path: Relative path for CSV output
        log_save_path: Relative path for log output
        sql_save_path: Relative path for SQL output
        messages_log_save_path: Relative path for messages log
        search_directory: Output directory for this instance
        sql_data: Instance ID (e.g. bird_0001)
        log_prefix: Numeric prefix for multi-sample runs
        evidence: External knowledge hint (optional)
        icl_examples: In-context learning examples (optional)
        logical_plan: Preprocessed logical plan (optional)
        output_columns: Expected output columns (optional)
        selected_tips: Retrieved tips for system prompt (optional)
    """
    sql_env = SqlEnv()
    try:
        # If SQL exists but CSV is missing, re-execute to regenerate CSV
        if os.path.exists(os.path.join(search_directory, sql_save_path)) and not os.path.exists(os.path.join(search_directory, csv_save_path)) and args.revote:
            with open(os.path.join(search_directory, sql_save_path)) as f:
                sql = f.read()
            sqlite_path = get_sqlite_path(args.db_path, sql_data, db_id, "BIRD")
            sql_env.execute_sql_api(sql, sqlite_path, os.path.join(search_directory, csv_save_path))
    finally:
        sql_env.close_db()

    if os.path.exists(os.path.join(search_directory, sql_save_path)):
        return

    # Remove stale log files from previous runs
    self_files = glob.glob(os.path.join(search_directory, f'*{log_save_path}*'))
    for self_file in self_files:
        try:
            if os.path.exists(self_file):
                os.remove(self_file)
        except FileNotFoundError:
            pass

    log_file_path = os.path.join(search_directory, log_save_path)
    logger = initialize_logger(log_file_path)
    try:
        chat_session = GPTChat(args.generation_model, temperature=args.temperature)
        agent = APEXSQL(args.db_path, sql_data, search_directory, prompt_all, sql_env, chat_session, sql_data + '/' + log_save_path, db_id, task="BIRD")

        csv_save_path = os.path.join(search_directory, csv_save_path)
        sql_save_path = os.path.join(search_directory, sql_save_path)
        messages_log_path = os.path.join(search_directory, messages_log_save_path)

        try:
            agent.planning_centric_workflow(args, logger, question, table_info, csv_save_path, sql_save_path, messages_log_path, task="BIRD", evidence=evidence, icl_examples=icl_examples, logical_plan=logical_plan, output_columns=output_columns, selected_tips=selected_tips)
        except Exception as e:
            error_msg = str(e)[:1000] if len(str(e)) > 1000 else str(e)
            logger.error(f"[Execute] Error in workflow execution: {error_msg}")
            print(f"[Execute] {sql_data}: Error in workflow execution: {error_msg}")
            if os.path.exists(csv_save_path):
                try:
                    os.remove(csv_save_path)
                except:
                    pass
        finally:
            if agent.sql_env:
                agent.sql_env.close_db()
    finally:
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)


def prepare_case_info(sql_data, args, task_dict, full_db_id, full_tb_info, full_gold_sql, full_evidence, full_icl_examples, full_logical_plans, full_output_columns, full_selected_tips):
    """
    Prepare per-case information including table_info, format_csv, and all optional fields.

    Args:
        sql_data: Instance ID
        args: Parsed argument namespace
        task_dict: Mapping from instance_id to question
        full_db_id: Mapping from instance_id to db_id
        full_tb_info: Mapping from instance_id to table_info
        full_gold_sql: Mapping from instance_id to gold SQL
        full_evidence: Mapping from instance_id to evidence
        full_icl_examples: Mapping from instance_id to ICL examples
        full_logical_plans: Mapping from instance_id to logical plan
        full_output_columns: Mapping from instance_id to output columns
        full_selected_tips: Mapping from instance_id to selected tips

    Returns:
        dict with all case fields, or None if the case should be skipped
    """
    question = task_dict[sql_data]
    db_id = full_db_id[sql_data]
    search_directory = os.path.join(args.output_path, sql_data)

    agent_format = APEXSQL(args.db_path, sql_data, search_directory, prompt_all, None, None, None, db_id, "BIRD")

    if not os.path.exists(search_directory):
        os.makedirs(search_directory)

    table_info = full_tb_info.get(sql_data, "")
    if len(table_info) > 300000:
        print(f"Table info len: {len(table_info)}, return")
        return None

    return {
        'sql_data': sql_data,
        'question': question,
        'db_id': db_id,
        'search_directory': search_directory,
        'agent_format': agent_format,
        'table_info': table_info,
        'evidence': full_evidence.get(sql_data, ""),
        'icl_examples': full_icl_examples.get(sql_data, ""),
        'logical_plan': full_logical_plans.get(sql_data, ""),
        'output_columns': full_output_columns.get(sql_data, ""),
        'selected_tips': full_selected_tips.get(sql_data, ""),
    }


def execute_single_sample(case_info, sample_index, args):
    """Execute a single sampling task for a given case."""
    sql_data = case_info['sql_data']
    question = case_info['question']
    db_id = case_info['db_id']
    search_directory = case_info['search_directory']
    agent_format = case_info['agent_format']
    table_info = case_info['table_info']

    log_prefix = str(sample_index)
    csv_save_path = log_prefix + agent_format.csv_save_name
    log_save_path = log_prefix + agent_format.log_save_name
    sql_save_path = log_prefix + agent_format.sql_save_name
    messages_log_save_path = log_prefix + agent_format.messages_log_save_path

    execute(
        question, db_id, table_info, args,
        csv_save_path, log_save_path, sql_save_path,
        messages_log_save_path,
        search_directory, sql_data, log_prefix,
        case_info.get('evidence', ''),
        case_info.get('icl_examples', ''),
        case_info.get('logical_plan', ''),
        case_info.get('output_columns', ''),
        case_info.get('selected_tips', ''),
    )


def vote_for_case(case_info, args):
    """Execute voting for a single case."""
    sql_data = case_info['sql_data']
    question = case_info['question']
    search_directory = case_info['search_directory']
    agent_format = case_info['agent_format']
    table_info = case_info['table_info']
    evidence = case_info.get('evidence', '')

    num_votes = args.num_votes
    sql_paths = {}
    for i in range(num_votes):
        log_prefix = str(i)
        csv_save_pathi = log_prefix + agent_format.csv_save_name
        sql_save_pathi = log_prefix + agent_format.sql_save_name
        sql_paths[sql_save_pathi] = csv_save_pathi

    try:
        dir_files = os.listdir(search_directory)
    except OSError as e:
        print(f"Error listing directory {search_directory}: {e}")
        dir_files = []

    if args.revote and "result.sql" in dir_files and "result.csv" in dir_files:
        if "result.sql" in dir_files:
            os.remove(os.path.join(search_directory, "result.sql"))
        if "result.csv" in dir_files:
            os.remove(os.path.join(search_directory, "result.csv"))
        try:
            dir_files = os.listdir(search_directory)
        except OSError as e:
            print(f"Error listing directory {search_directory} after revote: {e}")
            dir_files = []

    if "result.sql" not in dir_files:
        vote_log_path = os.path.join(search_directory, "vote.log")
        if os.path.exists(vote_log_path):
            os.remove(vote_log_path)
        vote_logger = initialize_logger(vote_log_path)
        if any(file.endswith('.sql') and os.path.isfile(os.path.join(search_directory, file)) for file in dir_files):
            agent_format.vote_result(search_directory, vote_logger, args, sql_paths, table_info, question, evidence)


def check_all_samples_complete(case_info, args):
    """Check whether all samples and the final voted result exist for a given case."""
    search_directory = case_info['search_directory']
    agent_format = case_info['agent_format']
    num_votes = args.num_votes

    try:
        dir_files = os.listdir(search_directory)
    except OSError:
        return False

    for i in range(num_votes):
        log_prefix = str(i)
        sql_path = os.path.join(search_directory, log_prefix + agent_format.sql_save_name)
        csv_path = os.path.join(search_directory, log_prefix + agent_format.csv_save_name)
        if not (os.path.exists(sql_path) and os.path.exists(csv_path)):
            return False

    return "result.sql" in dir_files and "result.csv" in dir_files


def main(args):
    example_file_path = os.path.join(os.path.dirname(args.data_file_path), 'example.json')
    logical_plans_path = args.logical_plans_path if hasattr(args, 'logical_plans_path') and args.logical_plans_path else None
    selected_tips_path = args.selected_tips_path if hasattr(args, 'selected_tips_path') and args.selected_tips_path else None
    dictionaries, task_dict, full_db_id, full_tb_info, full_gold_sql, full_evidence, full_icl_examples, full_logical_plans, full_output_columns, full_selected_tips = get_bird_dictionary(
        args.data_file_path, args.prompts_file_path, example_file_path, logical_plans_path, selected_tips_path
    )

    if args.debug:
        dictionaries = dictionaries[:1]
        print('Running debug mode with 1 case: ', dictionaries)

    if args.num_votes > 1:
        # Phase 1: Prepare information for all cases
        case_infos = {}
        for sql_data in dictionaries:
            case_info = prepare_case_info(sql_data, args, task_dict, full_db_id, full_tb_info, full_gold_sql, full_evidence, full_icl_examples, full_logical_plans, full_output_columns, full_selected_tips)
            if case_info is None:
                continue
            if os.path.exists(case_info['agent_format'].complete_sql_save_path) and not args.revote:
                print(f"{sql_data} already finished, skip")
                continue
            if args.revote and check_all_samples_complete(case_info, args):
                print(f"{sql_data} all samples complete and voted, skip revote")
                continue
            case_infos[sql_data] = case_info

        # Phase 2: Execute all sampling tasks
        print("Executing all sampling tasks...")
        sampling_tasks = []
        for sql_data, case_info in case_infos.items():
            search_directory = case_info['search_directory']
            try:
                dir_files = os.listdir(search_directory)
            except OSError:
                dir_files = []

            if args.revote and "result.sql" in dir_files and "result.csv" in dir_files:
                continue

            for i in range(args.num_votes):
                sampling_tasks.append((case_info, i))

        if sampling_tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                futures = [executor.submit(execute_single_sample, case_info, sample_index, args)
                           for case_info, sample_index in sampling_tasks]
                for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Sampling tasks"):
                    try:
                        future.result()
                    except Exception as e:
                        print(f"Sampling task error: {e}")

        # Phase 3: Execute voting for all cases
        print("Executing voting for all cases...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = [executor.submit(vote_for_case, case_info, args)
                       for case_info in case_infos.values()]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Voting tasks"):
                try:
                    future.result()
                except Exception as e:
                    print(f"Voting task error: {e}")
    else:
        # Single-sample mode (no voting)
        for sql_data in dictionaries:
            case_info = prepare_case_info(sql_data, args, task_dict, full_db_id, full_tb_info, full_gold_sql, full_evidence, full_icl_examples, full_logical_plans, full_output_columns, full_selected_tips)
            if case_info is None:
                continue

            agent_format = case_info['agent_format']
            execute(
                case_info['question'], case_info['db_id'], case_info['table_info'], args,
                agent_format.csv_save_name, agent_format.log_save_name,
                agent_format.sql_save_name, agent_format.messages_log_save_path,
                case_info['search_directory'], sql_data, "",
                case_info.get('evidence', ''),
                case_info.get('icl_examples', ''),
                case_info.get('logical_plan', ''),
                case_info.get('output_columns', ''),
                case_info.get('selected_tips', ''),
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--db_path', type=str, default='./data/dev_databases/')
    parser.add_argument('--data_file_path', type=str, default='./data/dev.json', help='Path to BIRD dev.json')
    parser.add_argument('--prompts_file_path', type=str, default='./data/prompts_reduce_columns.json', help='Path to prompts.json generated by preprocess.py')
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--generation_model', type=str, required=True)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--revote', action='store_true')
    parser.add_argument('--num_votes', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--logical_plans_path', type=str, default='./data/logical_plans.json', help='Path to preprocessed logical plans')
    parser.add_argument('--selected_tips_path', type=str, default='./data/selected_tips.json', help='Path to selected tips')
    args = parser.parse_args()

    prompt_all = Prompts()

    main(args)
