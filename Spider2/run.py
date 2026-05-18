import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import glob
from utils import get_table_info, initialize_logger, get_dictionary, get_api_name
from agent import APEXSQL
from chat import GPTChat
from prompt import Prompts
import threading, concurrent
from sql import SqlEnv
import time
import json
from tqdm import tqdm

def execute(question, db_id, table_info, args, csv_save_path, log_save_path, sql_save_path, messages_log_save_path, search_directory, sql_data, log_prefix, evidence="", logical_plan="", selected_tips=""):
    """
    Execute the full workflow for a single question.

    Args:
        question: Natural language question.
        db_id: Database identifier.
        table_info: Formatted table schema string.
        args: Argument namespace.
        csv_save_path: Relative path for saving CSV result.
        log_save_path: Relative path for saving log file.
        sql_save_path: Relative path for saving SQL result.
        messages_log_save_path: Relative path for saving messages log.
        search_directory: Absolute directory for this case's outputs.
        sql_data: Instance ID (e.g. 'sf001').
        log_prefix: Prefix string for numbered sample files.
        evidence: External knowledge string (optional).
        logical_plan: Preprocessed logical plan string (optional).
        selected_tips: Selected tips string (optional).
    """

    # sql
    sql_env = SqlEnv()
    try:
        # revote: execute sql if no csv
        if os.path.exists(os.path.join(search_directory, sql_save_path)) and not os.path.exists(os.path.join(search_directory, csv_save_path)) and args.revote:
            with open(os.path.join(search_directory, sql_save_path)) as f:
                sql = f.read()
            api = get_api_name(sql_data)
            sql_env.execute_sql_api(sql, sql_data, db_id, save_path=os.path.join(search_directory, csv_save_path), api=api)
    finally:
        sql_env.close_db()

    if os.path.exists(os.path.join(search_directory, sql_save_path)):
        return

    # remove files
    self_files = glob.glob(os.path.join(search_directory, f'*{log_save_path}*'))
    for self_file in self_files:
        try:
            if os.path.exists(self_file):
                os.remove(self_file)
        except FileNotFoundError:
            # File already removed by another thread, safe to ignore
            pass

    # log
    log_file_path = os.path.join(search_directory, log_save_path)
    logger = initialize_logger(log_file_path)
    try:
        table_struct = table_info[table_info.find("The table structure information is "):]

        # chat
        chat_session = None
        if args.generation_model:
            chat_session = GPTChat(args.generation_model, temperature=args.temperature)

        # agent
        agent = APEXSQL(sql_data, search_directory, prompt_all, sql_env, chat_session, sql_data+'/'+log_save_path, db_id)

        csv_save_path = os.path.join(search_directory, csv_save_path)
        sql_save_path = os.path.join(search_directory, sql_save_path)
        messages_log_path = os.path.join(search_directory, messages_log_save_path)

        # answer
        try:
            agent.planning_centric_workflow(args, logger, question, table_struct, table_info, csv_save_path, sql_save_path, messages_log_path, use_tips=not args.no_tips, evidence=evidence, logical_plan=logical_plan, selected_tips=selected_tips)

        except Exception as e:
            error_msg = str(e)[:1000] if len(str(e)) > 1000 else str(e)
            logger.error(f"[Execute] Error in workflow execution: {error_msg}")
            print(f"[Execute] {sql_data}: Error in workflow execution: {error_msg}")
            # Ensure temporary files are cleaned up if they exist
            if os.path.exists(csv_save_path):
                try:
                    os.remove(csv_save_path)
                except:
                    pass
        finally:
            if args.generation_model and agent.sql_env:
                agent.sql_env.close_db()
    finally:
        # Close all handlers to release file handles
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
    

def prepare_case_info(sql_data, args):
    """Prepare case information including table_info etc."""
    question = task_dict[sql_data].get('instruction', task_dict[sql_data].get('question', ''))
    db_id = task_dict[sql_data].get('db_id', '')
    search_directory = os.path.join(args.output_path, sql_data)
    
    # Create agent object
    agent_format = APEXSQL(sql_data, search_directory, prompt_all)
    
    # Create the directory if it does not exist
    if not os.path.exists(search_directory):
        os.makedirs(search_directory)
    
    # Get table information
    table_info = get_table_info(args.db_path, sql_data, full_tb_info=full_tb_info)
    evidence = task_dict[sql_data].get('evidence', '')
    logical_plan = full_logical_plans.get(sql_data, '')
    selected_tips = full_selected_tips.get(sql_data, '')

    return {
        'sql_data': sql_data,
        'question': question,
        'db_id': db_id,
        'search_directory': search_directory,
        'agent_format': agent_format,
        'table_info': table_info,
        'evidence': evidence,
        'logical_plan': logical_plan,
        'selected_tips': selected_tips,
    }


def execute_single_sample(case_info, sample_index, args):
    """Execute a single sampling task."""
    sql_data = case_info['sql_data']
    question = case_info['question']
    db_id = case_info['db_id']
    search_directory = case_info['search_directory']
    agent_format = case_info['agent_format']
    table_info = case_info['table_info']
    evidence = case_info.get('evidence', '')
    logical_plan = case_info.get('logical_plan', '')
    selected_tips = case_info.get('selected_tips', '')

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
        evidence=evidence,
        logical_plan=logical_plan,
        selected_tips=selected_tips,
    )


def vote_for_case(case_info, args):
    """Execute voting for a single case."""
    sql_data = case_info['sql_data']
    question = case_info['question']
    search_directory = case_info['search_directory']
    agent_format = case_info['agent_format']
    table_info = case_info['table_info']
    
    num_votes = args.num_votes
    sql_paths = {}
    
    # Build sql_paths
    for i in range(num_votes):
        log_prefix = str(i)
        csv_save_pathi = log_prefix + agent_format.csv_save_name
        sql_save_pathi = log_prefix + agent_format.sql_save_name
        sql_paths[sql_save_pathi] = csv_save_pathi
    
    # List directory files
    try:
        dir_files = os.listdir(search_directory)
    except OSError as e:
        print(f"Error listing directory {search_directory}: {e}")
        dir_files = []
    
    # If revote and result files exist, remove them
    if args.revote and "result.sql" in dir_files and "result.csv" in dir_files:
        if "result.sql" in dir_files:
            os.remove(os.path.join(search_directory, "result.sql"))
        if "result.csv" in dir_files:
            os.remove(os.path.join(search_directory, "result.csv"))
        # Re-list directory files
        try:
            dir_files = os.listdir(search_directory)
        except OSError as e:
            print(f"Error listing directory {search_directory} after revote: {e}")
            dir_files = []
    
    # Execute vote if result.sql does not exist
    if "result.sql" not in dir_files:
        vote_log_path = os.path.join(search_directory, "vote.log")
        if os.path.exists(vote_log_path):
            os.remove(vote_log_path)
        vote_logger = initialize_logger(vote_log_path)
        if any(file.endswith('.sql') and os.path.isfile(os.path.join(search_directory, file)) for file in dir_files):
            # After all processes have completed, perform the vote result
            agent_format.vote_result(search_directory, vote_logger, args, sql_paths, table_info, question)
        else:
            pass  # print(f"{sql_data}: Empty")

def check_all_samples_complete(case_info, args):
    """Check whether all samples for a case have results."""
    search_directory = case_info['search_directory']
    agent_format = case_info['agent_format']
    num_votes = args.num_votes
    
    try:
        dir_files = os.listdir(search_directory)
    except OSError as e:
        return False
    
    # Check whether all sample files exist
    all_samples_exist = True
    for i in range(num_votes):
        log_prefix = str(i)
        sql_save_path = log_prefix + agent_format.sql_save_name
        csv_save_path = log_prefix + agent_format.csv_save_name
        
        sql_path = os.path.join(search_directory, sql_save_path)
        csv_path = os.path.join(search_directory, csv_save_path)
        
        if not (os.path.exists(sql_path) and os.path.exists(csv_path)):
            all_samples_exist = False
            break
    
    # Check whether final result files exist
    result_sql_exists = "result.sql" in dir_files
    result_csv_exists = "result.csv" in dir_files
    
    return all_samples_exist and result_sql_exists and result_csv_exists

def load_logical_plans(logical_plans_path: str) -> dict:
    """Load preprocessed logical plans from logical_plans.json.
    Returns dict: {instance_id: final_plan_str}
    """
    if not logical_plans_path or not os.path.exists(logical_plans_path):
        return {}
    try:
        with open(logical_plans_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # data format: {instance_id: {final_plan: str, ...}}
        result = {}
        for instance_id, plan_data in data.items():
            if isinstance(plan_data, dict):
                result[instance_id] = plan_data.get('final_plan', '')
            else:
                result[instance_id] = str(plan_data)
        print(f"Loaded logical plans for {len(result)} questions")
        return result
    except Exception as e:
        print(f"Error loading logical plans: {e}")
        return {}


def load_selected_tips(selected_tips_path: str) -> dict:
    """Load selected tips from selected_tips.json.
    Returns dict: {instance_id: formatted_tips_str}
    """
    if not selected_tips_path or not os.path.exists(selected_tips_path):
        return {}
    try:
        with open(selected_tips_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # data format: {instance_id: {formatted_tips: str, ...}}
        result = {}
        for instance_id, tips_data in data.items():
            if isinstance(tips_data, dict):
                result[instance_id] = tips_data.get('formatted_tips', '')
            else:
                result[instance_id] = str(tips_data)
        print(f"Loaded selected tips for {len(result)} questions")
        return result
    except Exception as e:
        print(f"Error loading selected tips: {e}")
        return {}


def main(args):
    global full_logical_plans, full_selected_tips
    full_logical_plans = load_logical_plans(getattr(args, 'logical_plans_path', None))
    full_selected_tips = load_selected_tips(getattr(args, 'selected_tips_path', None))

    if args.num_votes > 1:
        # Phase 1: Prepare information for all cases
        case_infos = {}
        for sql_data in dictionaries:
            case_info = prepare_case_info(sql_data, args)
            if case_info is None:
                continue
            if os.path.exists(case_info['agent_format'].complete_sql_save_path) and not args.revote:
                print(f"{sql_data} already finished, skip")
                continue
            if args.revote and check_all_samples_complete(case_info, args):
                print(f"{sql_data} all samples complete and voted, skip revote")
                continue
            case_infos[sql_data] = case_info

        # Phase 2: Generate and execute all sampling tasks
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
        # No voting: execute each case once directly
        case_infos = {}
        for sql_data in dictionaries:
            case_info = prepare_case_info(sql_data, args)
            if case_info is None:
                continue
            agent_format = case_info['agent_format']
            if os.path.exists(os.path.join(case_info['search_directory'], agent_format.sql_save_name)):
                print(f"{sql_data} already finished, skip")
                continue
            case_infos[sql_data] = case_info

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = [executor.submit(execute_single_sample, case_info, "", args)
                      for case_info in case_infos.values()]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Executing tasks"):
                try:
                    future.result()
                except Exception as e:
                    print(f"Task error: {e}")

    print("Finished")

# Global variables
full_logical_plans = {}
full_selected_tips = {}


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--json_path', type=str, default=None)
    parser.add_argument('--db_path', type=str, default=None)
    parser.add_argument('--output_path', type=str, default=None)
    parser.add_argument('--generation_model', type=str, default=None)

    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--revote', action="store_true")
    parser.add_argument('--num_votes', type=int, default=8)
    parser.add_argument('--debug', action="store_true")
    parser.add_argument('--no_tips', action="store_true")
    parser.add_argument('--num_workers', type=int, default=4)

    parser.add_argument('--logical_plans_path', type=str, default=None,
                        help='Path to preprocessed logical plans JSON')
    parser.add_argument('--selected_tips_path', type=str, default=None,
                        help='Path to selected tips JSON')
    args = parser.parse_args()

    prompt_all = Prompts()

    full_tb_info = {}
    # dictionaries: ['sf_bq011', ...], task_dict: {'sf_bq011': {'instance_id': ..., 'instruction': ..., 'db_id': ...}, ...}
    dictionaries, task_dict = get_dictionary(args.json_path, args.db_path)

    if args.debug:
        dictionaries = dictionaries[:1]
        task_dict = {k: v for k, v in task_dict.items() if k in dictionaries}

    assert args.generation_model is not None, "Please specify a model"

    main(args)
