"""
Schema Linking Module for Text2SQL.

This module implements an iterative agentic schema linking workflow:
1. Logical Planning: Generate abstract logical steps based ONLY on the query.
2. Negative Pruning (Optional, Default OFF): Use the logical plan to remove 100% irrelevant columns.
3. Semantic Linking (One-time): Initial database understanding and query grounding.
4. Exploration (One-time): Agentic exploration of potentially relevant tables.
5. Global Refinement (Iterative):
   - Round 0: Synthesize exploration results into an initial schema.
   - Round 1..N: Pure gap analysis (Integrity/Connectivity) to recover missing columns without new exploration.
"""

import json
import re
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import concurrent.futures
import threading
import time
from typing import Dict, List, Any, Optional, Tuple, Set, Callable
import argparse
import json_repair
import collections
from chat import GPTChat
from sql import SqlEnv
from utils import extract_all_blocks, format_tables_to_string, merge_similar_tables, generate_tables_dict_from_db


from tqdm import tqdm
import transformers

# --- GLOBAL HYPERPARAMETERS ---
PLAN_SAMPLES = 2              # Samples for logical planning
PRUNE_SAMPLES = 2             # Samples for negative pruning (if enabled)
MAX_REFINE_ROUNDS = 2         # Max iterations for global refinement loop
DEFAULT_MAX_WORKERS = 1       # Default threads
PLAN_TEMP = 0.8               # Temperature for planning/pruning diversity
STD_TEMP = 0.2                # Temperature for standard deterministic tasks
FAIL_ON_ERROR = True          # Set to True to raise an error if any step fails
PRUNE_MIN_TOKEN_THRESHOLD = 8*1024  # Minimum token threshold for pruning prompt
PRUNE_MAX_TOKEN_THRESHOLD = 12*1024  # Maximum token threshold for pruning prompt

CORE_RULES = (
    "*** CRITICAL RULES ***\n"
    "1. **Strict Naming**: Use EXACT table/column names from schema. NEVER replace spaces with underscores.\n"
    "2. **Topic Relevance**: Focus on tables matching the query's Topic.\n"
    "3. **Keep Discriminators**: Always keep ID/Code/Name/Type/FK columns for relevant tables.\n"
    "4. **When Unsure, KEEP**: If a column might be relevant (even 1% chance), keep it.\n"
)

EXTENDED_RULES = CORE_RULES + (
    "5. **Identify ALL Potential Columns**: Do NOT try to decide which column is 'THE only one' for a step. Identify ALL potential columns that could be part of the reasoning process. For example,\n"
    "\t- DO NOT guess the type of an unspecified entity even you have some prior knowledge, e.g., if the query contains location entity like Riverside, then ALL columns related to location (e.g., County, District, etc.) should be kept.\n"
    "\t- If the query requires filtering entities by a specific attribute (e.g., account holders), then ALL columns related to that attribute should be kept; if counting distinct entities, then ALL columns related to entity identification (e.g., ID, Code, Name, Type, etc.) should be kept.\n"
    "\t- Pay attention to columns sharing similar names (xx_id, xx_id2, xx_id3).\n"
    "\t- Pay attention to Foreign Key columns. Sometimes we need other tables containing the same column name as a bridge or filter table.\n"
    "\t- If a column has no description but its name is highly related to the query, keep it for safety.\n"
    "6. **Table Caution**: If a table contains ANY relevant keys/IDs, be very careful about removing its other attributes unless they are clearly irrelevant to the topic.\n"
)

CRITICAL_RULES = EXTENDED_RULES

class SchemaLinking:
    """Schema Linking class for identifying relevant schema elements from queries."""
    
    def __init__(self, model: str = "gpt-4o", temperature: float = STD_TEMP, azure: bool = False, max_workers: int = DEFAULT_MAX_WORKERS, cache_dir: Optional[str] = None, tokenizer_path: Optional[str] = "deepseek-ai/DeepSeek-V3"):
        self.model = model
        self.temperature = temperature
        self.azure = azure
        self.max_workers = max_workers
        
        self.io_lock = threading.Lock()
        
        self.cache_dir = cache_dir
        self.tokenizer_path = tokenizer_path # for pruning prompt length
    
    def _extract_and_parse_json(self, response: str) -> Dict[str, Any]:
        try:
            decoded_object = json_repair.repair_json(response, return_objects=True)
            return decoded_object
        except Exception as e:
            try:
                # Fallback: try to locate JSON-like content
                match = re.search(r'(\{.*\}|\[.*\])', response, re.DOTALL)
                if match:
                    return json_repair.repair_json(match.group(1), return_objects=True)
            except:
                pass
            raise ValueError(f"Failed to parse JSON: {str(e)}")
    
    def _validate_refinement_output_format(self, result: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate and auto-fix the refinement output format.
        Auto-fixes common deviations to avoid unnecessary retries.
        return: (is_valid, error_message)
        """
        if not isinstance(result, dict):
            return False, "Result must be a dictionary"

        if "refined_schema" not in result:
            return False, "Missing required field 'refined_schema'"

        refined_schema = result["refined_schema"]
        if not isinstance(refined_schema, dict):
            return False, "'refined_schema' must be a dictionary"
        
        errors = []
        for table_name, table_data in refined_schema.items():
            # Auto-fix: model gave a list directly instead of {"relevant_columns": [...]}
            if isinstance(table_data, list):
                refined_schema[table_name] = {"relevant_columns": table_data}
                table_data = refined_schema[table_name]
            
            if not isinstance(table_data, dict):
                errors.append(f"The data of '{table_name}' must be a dictionary")
                continue
            
            if "relevant_columns" not in table_data:
                # Auto-fix: model might have used "columns" instead of "relevant_columns"
                if "columns" in table_data:
                    table_data["relevant_columns"] = table_data.pop("columns")
                else:
                    errors.append(f"Table '{table_name}' missing 'relevant_columns' field")
                    continue
            
            relevant_columns = table_data["relevant_columns"]
            if not isinstance(relevant_columns, list):
                errors.append(f"The 'relevant_columns' of {table_name} must be a list")
                continue
            
            for idx, col in enumerate(relevant_columns):
                # Auto-fix: model gave a string instead of {"column_name": "..."}
                if isinstance(col, str):
                    relevant_columns[idx] = {"column_name": col, "relevance_reason": ""}
                    continue
                if not isinstance(col, dict):
                    errors.append(f"The 'relevant_columns[{idx}]' of {table_name} has invalid type")
                    continue
                if "column_name" not in col:
                    # Auto-fix: model might have used "name" instead of "column_name"
                    if "name" in col:
                        col["column_name"] = col.pop("name")
                    else:
                        errors.append(f"The 'relevant_columns[{idx}]' of {table_name} missing 'column_name' field")
                if "relevance_reason" not in col:
                    col["relevance_reason"] = ""
        
        if "rejected_candidates" in result:
            if not isinstance(result["rejected_candidates"], list):
                errors.append("'rejected_candidates' must be a list.")
        
        if errors:
            return False, "; ".join(errors)
        return True, ""

    def _get_cache_path(self, question_id: str, cache_dir: str) -> str:
        safe_question_id = str(question_id).replace('/', '_').replace('\\', '_')
        return os.path.join(cache_dir, f"schema_linking_cache_{safe_question_id}.json")
    
    def _retry_with_backoff(self, func: Callable, max_retries: int = 2, delay: float = 1.0, *args, **kwargs) -> Any:
        last_exception = None
        current_delay = delay
        for attempt in range(max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < max_retries:
                    time.sleep(current_delay)
                    current_delay *= 2
        raise last_exception
    
    def _load_cache(self, cache_path: str) -> Optional[Dict[str, Any]]:

        with self.io_lock:
            if not os.path.exists(cache_path):
                return None
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"[Schema Linking] Error loading cache: {e}")
                return None
    
    def _save_cache(self, cache_path: str, cache_data: Dict[str, Any]) -> None:
        import tempfile
        with self.io_lock:
            try:
                cache_dir = os.path.dirname(cache_path)
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                
                existing_data = None
                if os.path.exists(cache_path):
                    try:
                        with open(cache_path, 'r', encoding='utf-8') as f:
                            existing_data = json.load(f)
                    except Exception:
                        pass
                
                if existing_data:
                    final_data = existing_data
                    for key in cache_data:
                        if key in final_data and isinstance(final_data[key], dict) and isinstance(cache_data[key], dict):
                            final_data[key].update(cache_data[key])
                        else:
                            final_data[key] = cache_data[key]
                else:
                    final_data = cache_data
                
                temp_dir = cache_dir or '.'
                fd, temp_path = tempfile.mkstemp(dir=temp_dir, suffix='.json.tmp')
                
                try:
                    with os.fdopen(fd, 'w', encoding='utf-8') as f:
                        json.dump(final_data, f, ensure_ascii=False, indent=2)
                        f.flush()
                        os.fsync(f.fileno())
                    
                    os.replace(temp_path, cache_path)
                except Exception as e:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
                    raise e
            except Exception as e:
                print(f"[Schema Linking] Error saving cache: {e}")

    # =========================================================================
    # Step 1: Logical Planning (Pure Abstraction, No Schema)
    # =========================================================================

    def _generate_logical_plan(self, question: str, question_id: str) -> str:
        """Generates an abstract logical plan based ONLY on the query."""
        cache_path = None
        if self.cache_dir and question_id:
            cache_path = self._get_cache_path(question_id, self.cache_dir)
            cache_data = self._load_cache(cache_path)
            # We must verify if the cached data matches the requested pruning mode.
            if cache_data and "logical_plan" in cache_data:
                res = cache_data["logical_plan"]
                return res

        prompt = (
            "*** TASK CONTEXT ***\n"
            "You are a Lead Data Architect. Your task is to break down the User Question into abstract logical steps needed to answer it.\n"
            "**IMPORTANT**: Do NOT reference specific table or column names yet. Focus purely on the logic (e.g., filter, join, count, aggregate).\n\n"
            
            "*** USER QUESTION ***\n"
            f"{question}\n\n"
            
            "*** OUTPUT FORMAT ***\n"
            "```json\n"
            "{\n"
            '  "logical_steps": [\n'
            '    "1. Identify [Entity]...",\n'
            '    "2. Filter where [Condition]...",\n'
            '    "3. Link [Entity A] to [Entity B]...",\n'
            '    "4. Calculate [Aggregation]..."\n'
            '  ]\n'
            "}\n"
            "```\n"
        )

        def _single_plan():
            client = GPTChat(self.azure, self.model, temperature=PLAN_TEMP) 
            client.init_messages()
            resp = client.get_model_response_txt(prompt, tag="plan_gen_sample")
            return self._extract_and_parse_json(resp)

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            futures = [executor.submit(_single_plan) for _ in range(PLAN_SAMPLES)]
            for f in concurrent.futures.as_completed(futures):
                try:
                    results.append(f.result())
                except Exception as e:
                    print(f"[Schema Linking] Planning sample failed: {e}")
        
        # Check for empty plan if FAIL_ON_ERROR is set (although _generate_logical_plan handles empty results by returning string)
        if FAIL_ON_ERROR and not results:
             raise ValueError("Plan generation failed")

        # Merge Plans
        plans_text = ""
        for i, res in enumerate(results):
            steps = res.get("logical_steps", [])
            if isinstance(steps, list): steps = "\n".join(steps)
            plans_text += f"Draft Plan {i+1}:\n{steps}\n\n"
            
        merge_prompt = (
            "*** TASK CONTEXT ***\n"
            f"We have collected {len(results)} draft logical plans. Synthesize them into a single, comprehensive Master Logical Plan.\n"
            "Ensure the steps cover all conditions, filters, joins, and aggregations required.\n\n"
            
            f"*** USER QUESTION ***\n{question}\n\n"
            f"*** DRAFT PLANS ***\n{plans_text}"
            
            "Output just the steps as a numbered list."
        )
        
        summary_client = GPTChat(self.azure, self.model, temperature=STD_TEMP) 
        summary_client.init_messages()
        master_plan = summary_client.get_model_response_txt(merge_prompt, tag="plan_merge")
        if cache_path:
            save_payload = {"logical_plan": master_plan}
            self._save_cache(cache_path, save_payload)
        return master_plan

    # =========================================================================
    # Step 1.5: Negative Pruning (Schema + Plan) - OPTIONAL
    # =========================================================================

    def _prune_schema_negative(self, question: str, logical_plan: str, tables_dict: Dict[str, Any], evidence: str = "", question_id: str = "") -> Tuple[List[str], List[str], Dict[str, Any]]:

        """
        Uses the Logical Plan to remove 100% irrelevant columns AND select relevant columns.
        Implements dynamic prompt organization based on token thresholds.
        Strategy: Schema Grouping -> Table Grouping -> Batching -> Sampling (Intersection) -> Merging (Union).
        Supports both column-level and table-level operations.
        Returns: (removed_columns_list, selected_columns_list, filtered_tables_dict)
        """
        
        def filter_table(ori_table_dict, remove_list, select_list):
            # preprocess
            remove_list = [item.upper() for item in remove_list]
            select_list = [item.upper() for item in select_list]
            
            # Construct Filtered Dict
            filtered_tables_dict = {}
            force_save = {'id', 'code', 'name', 'type'}
            
            # # Build similar_table_dict for grouping information
            # schema_groups_for_filtering = merge_similar_tables(ori_table_dict)

            # # Create a mapping from table to its group
            # table_to_group = {}
            # for column_key, groups in schema_groups_for_filtering.items():
            #     for t_name in groups:
            #         table_to_group[t_name] = groups
            
            ori_column_num = sum([len(t_info['columns']) for t_info in ori_table_dict.values()])
            kept_num = ori_column_num - len(remove_list)
            for t_name, t_info in ori_table_dict.items():
                new_cols = []
                
                # # Get group size for this table
                # group_tables = table_to_group.get(t_name, [t_name])
                # group_size = len(group_tables)
                
                for col in t_info['columns']:
                    col_name_lower = col['name'].lower()
                    key = f"{t_name}.{col['name']}".upper()
                    short_name = t_info['table_name']
                    key_short = f"{short_name}.{col['name']}".upper()
                    desc = col.get('description', '').lower()
                    
                    # Check if this is a force_save column
                    is_force_save = any(kw in col_name_lower or kw in desc for kw in force_save)
                    
                    if is_force_save and kept_num < 200:
                        new_cols.append(col)
                        continue
                    
                    if kept_num > 2000: # too many columns, stop pruning
                        if key in select_list or key_short in select_list:
                            new_cols.append(col)
                    else:
                        if key not in remove_list and key_short not in remove_list:
                            new_cols.append(col)
                        elif key in select_list or key_short in select_list:
                            new_cols.append(col)
                
                if new_cols:
                    new_t_info = t_info.copy()
                    new_t_info['columns'] = new_cols
                    filtered_tables_dict[t_name] = new_t_info
            return filtered_tables_dict
        
        cache_path = None
        initial_cache_data = None
        if self.cache_dir and question_id:
            cache_path = self._get_cache_path(question_id, self.cache_dir)
            initial_cache_data = self._load_cache(cache_path)
            
            # Check for existing final result cache
            if initial_cache_data and "pruning" in initial_cache_data:
                removed_cols = initial_cache_data.get("pruning", {}).get("removed_columns", [])
                selected_cols = initial_cache_data.get("selection", {}).get("selected_columns", [])
                if 'filtered_tables' not in initial_cache_data:
                    filtered_dict = filter_table(tables_dict, removed_cols, selected_cols)
                    cache_data = {
                        "filtered_tables": filtered_dict,
                    }
                    self._save_cache(cache_path, cache_data) 
                else:
                    filtered_dict = initial_cache_data.get("filtered_tables", {})
                return removed_cols, selected_cols, filtered_dict

        # Initialize tokenizer
        tokenizer = transformers.AutoTokenizer.from_pretrained(self.tokenizer_path)
        
        # --- 1. Define Pruning Prompt (Negative) ---
        pruning_output_format = (
            "```json\n"
            "{\n"
            '  "obviously_irrelevant_tables": ["table_unused_1", "table_unused_2"],\n'
            '  "obviously_irrelevant_columns": [\n'
            '    {"table": "t1", "columns": ["col_unused_1", "col_unused_2"]}\n'
            '  ]\n'
            "}\n"
            "```\n"
        )
        pruning_prompt_template = (
            "*** TASK CONTEXT ***\n"
            "You are a Lead Data Architect. You have a Logical Plan to answer a query.\n"
            "Your task: **Negative Pruning**. Identify database tables or columns that are **100% IRRELEVANT** to the plan.\n\n"
            
            "*** USER QUESTION ***\n"
            f"{question}\n\n"
            
            f"*** MASTER LOGICAL PLAN ***\n{logical_plan}\n\n"

            "*** FULL DATABASE SCHEMA ***\n"
            "[SCHEMA_PLACEHOLDER]\n"
            
            f"*** EVIDENCE ***\n{evidence}\n\n"
            
            f"{CRITICAL_RULES}"
            
            "*** STRICT GUIDELINES ***\n"
            "1. **High Recall (Safety)**:\n"
            # "   - If you are not sure about the relevance of a table or column, e.g., the name and the description are ambiguous, **KEEP IT**. Only remove it if you are 100% sure it is noise.\n"
            "   - If the column name is related to the query (even 1% chance), you should keep it. If not, check the desciption to see if it is related to the query. Sometimes the description is not clear, then you should pay close attention to the sample rows of the table. If the sample values of some columns are related to the query, you should keep these columns. If all of these information are not clear enough, remove it.\n"
            "2. **Definition of Relevance**: Relevance includes both **Lexical Matching** and **Semantic Relatedness** over column name and description.\n"
            "   - **Lexical**: If a word from the query appears in the name (e.g., query mentions \"school\" -> keep `school_code`, `school_type`, etc.), it MUST be retained.\n"
            "   - **Semantic**: Keep tables/columns conceptually related to the topic. For example, if the query asks about \"patents that were granted in ...\", then the column `grant_date` should be kept.\n"
            "   - **CRITICAL**: Do NOT remove discriminator columns such as `xxx_id`, `xxx_name`, `xxx_code`, or `xxx_type` if the table itself is kept.\n"
            "3. **Output Removal List**:\n"
            "   - **Tables**: If a whole table is irrelevant, list it in `obviously_irrelevant_tables`. Then all columns of that table will be kept. You do NOT need to list its columns separately.\n"
            "   - **Columns**: If specific columns of a table are noise, list them in `obviously_irrelevant_columns`.\n"
            "4. **Grouped Tables**: If multiple tables are presented as sharing the same columns, you MUST list the removal instructions for **EACH** table explicitly. Pay close attention to name differences within the group (e.g., xx_2017 vs xx_2026), as these reflect specific data dimensions (like time) that determine relevance to the query.\n\n"

            "*** OUTPUT FORMAT ***\n"
            f'{pruning_output_format}'
        )

        # --- 2. Define Selection Prompt (Positive) ---
        selection_output_format = (
            "```json\n"
            "{\n"
            '  "relevant_tables": ["table_useful_1"],\n'
            '  "relevant_columns": [\n'
            '    {"table": "t1", "columns": ["col_useful_1", "col_pk_id"]}\n'
            '  ]\n'
            "}\n"
            "```\n"
        )
        selection_prompt_template = (
            "*** TASK CONTEXT ***\n"
            "You are a Lead Data Architect. You have a Logical Plan to answer a query.\n"
            "Your task: **Positive Selection**. Identify database tables or columns that are **RELEVANT** or **NECESSARY** to the plan.\n\n"
            
            "*** USER QUESTION ***\n"
            f"{question}\n\n"
            
            f"*** MASTER LOGICAL PLAN ***\n{logical_plan}\n\n"

            "*** FULL DATABASE SCHEMA ***\n"
            "[SCHEMA_PLACEHOLDER]\n"
            
            f"*** EVIDENCE ***\n{evidence}\n\n"
            
            f"{CRITICAL_RULES}"
            
            "*** STRICT GUIDELINES ***\n"
            "1. **High Recall (Safety)**: Select ALL columns that might be useful for joining, filtering, grouping, or returning results. If you are not sure about the relevance of a column, e.g., the name and the description are ambiguous, **PICK IT**.\n"
            "2. **Definition of Relevance**: Relevance includes both **Lexical Matching** and **Semantic Relatedness** over column name and description.\n"
            "   - **Lexical**: If a word from the query appears in the table or column name (e.g., query mentions \"school\" -> keep `school_code`, `school_type`, etc.), it MUST be selected.\n"
            "   - **Semantic**: Identify tables/columns conceptually related to the topic. For example, if the query asks about \"patents that were granted in ...\", then the column `grant_date` should be kept.\n"
            "   - **Discriminators**: ALWAYS select primary keys and common identifiers (`xxx_id`, `xxx_code`, `xxx_name`) for relevant tables, as they are needed for joins.\n"
            "3. **Output Selection List**:\n"
            "   - **Tables**: If a whole table is relevant, list it in `relevant_tables`.\n"
            "   - **Columns**: List specific useful columns in `relevant_columns`. If a table is already listed in `relevant_tables`, the columns can be omitted.\n"
            "4. **Grouped Tables**: If multiple tables are presented as sharing the same columns, you MUST list the selection instructions for **EACH** table explicitly. Pay close attention to name differences within the group (e.g., xx_2017 vs xx_2026), as these reflect specific data dimensions (like time) that determine relevance to the query.\n\n"

            "*** OUTPUT FORMAT ***\n"
            f'{selection_output_format}'
        )

        # --- Helper for LLM Calls ---
        def _single_llm_call(prompt_text, mode="pruning"):
            client = GPTChat(self.azure, self.model, temperature=PLAN_TEMP) 
            client.init_messages() 
            
            if mode == "pruning":
                tag_prefix = "prune"
                json_example = pruning_output_format
            else: 
                tag_prefix = "select"
                json_example = selection_output_format

            resp = client.get_model_response_txt(prompt_text, tag=f"{tag_prefix}_sample")
            parsed = self._extract_and_parse_json(resp)
            
            def is_valid_response(data):
                if not isinstance(data, dict):
                    return False
                
                # Validate format based on mode
                if mode == "pruning":
                    # Check obviously_irrelevant_columns format
                    if "obviously_irrelevant_columns" in data:
                        cols = data["obviously_irrelevant_columns"]
                        if not isinstance(cols, list):
                            return False
                        for item in cols:
                            # Each item must be a dict with 'table' and 'columns' fields
                            if not isinstance(item, dict):
                                return False
                            if "table" not in item or "columns" not in item:
                                return False
                            if not isinstance(item["columns"], list):
                                return False
                else:  # selection mode
                    # Check relevant_columns format
                    if "relevant_columns" in data:
                        cols = data["relevant_columns"]
                        if not isinstance(cols, list):
                            return False
                        for item in cols:
                            # Each item must be a dict with 'table' and 'columns' fields
                            if not isinstance(item, dict):
                                return False
                            if "table" not in item or "columns" not in item:
                                return False
                            if not isinstance(item["columns"], list):
                                return False
                
                return True

            if is_valid_response(parsed):
                return parsed
            
            MAX_RETRIES = 2
            for attempt in range(MAX_RETRIES):
                # Provide detailed error message
                error_details = []
                if not isinstance(parsed, dict):
                    error_details.append("The output is not a valid JSON object.")
                elif mode == "pruning":
                    if "obviously_irrelevant_columns" in parsed:
                        cols = parsed["obviously_irrelevant_columns"]
                        if not isinstance(cols, list):
                            error_details.append("'obviously_irrelevant_columns' must be a list.")
                        else:
                            for i, item in enumerate(cols):
                                if not isinstance(item, dict):
                                    error_details.append(f"'obviously_irrelevant_columns[{i}]' must be a dictionary, not {type(item).__name__}.")
                                elif "table" not in item or "columns" not in item:
                                    error_details.append(f"'obviously_irrelevant_columns[{i}]' must have 'table' and 'columns' fields.")
                                elif not isinstance(item.get("columns"), list):
                                    error_details.append(f"'obviously_irrelevant_columns[{i}].columns' must be a list.")
                else:  # selection mode
                    if "relevant_columns" in parsed:
                        cols = parsed["relevant_columns"]
                        if not isinstance(cols, list):
                            error_details.append("'relevant_columns' must be a list.")
                        else:
                            for i, item in enumerate(cols):
                                if not isinstance(item, dict):
                                    error_details.append(f"'relevant_columns[{i}]' must be a dictionary, not {type(item).__name__}.")
                                elif "table" not in item or "columns" not in item:
                                    error_details.append(f"'relevant_columns[{i}]' must have 'table' and 'columns' fields.")
                                elif not isinstance(item.get("columns"), list):
                                    error_details.append(f"'relevant_columns[{i}].columns' must be a list.")
                
                error_msg = "\n".join(error_details) if error_details else "The output format is invalid."
                feedback_msg = (
                    f"Error: {error_msg}\n"
                    "Please fix it and output ONLY the valid JSON strictly following this format:\n"
                    f"```json\n{json_example}\n```"
                )
                resp = client.get_model_response_txt(feedback_msg, tag=f"{tag_prefix}_retry_{attempt}")
                parsed = self._extract_and_parse_json(resp)
                if is_valid_response(parsed):
                    return parsed
            return {}


        all_pruning_data = [] 
        all_selection_data = [] 

        # Internal helper to process a batch of FULL table names
        def _process_batch(schema_snippet_str: str, batch_full_names: List[str], schema_pruning_data: List, schema_selection_data: List):
            batch_mapping = {}
            for fn in batch_full_names:
                short_name = tables_dict[fn]['table_name']
                batch_mapping[short_name] = fn
            
            # --- Task A: Pruning ---
            pruning_prompt = pruning_prompt_template.replace("[SCHEMA_PLACEHOLDER]", schema_snippet_str)
            pruning_results = []
            def _run_prune():
                # print('Calling Pruning')
                return _single_llm_call(pruning_prompt, mode="pruning")

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                futures = [executor.submit(_run_prune) for _ in range(PRUNE_SAMPLES)]
                for f in concurrent.futures.as_completed(futures):
                    try:
                        pruning_results.append(f.result())
                    except Exception as e:
                        print(f"[Schema Linking] Pruning sample failed: {e}")
            
            if FAIL_ON_ERROR and not pruning_results:
                raise ValueError(f"No pruning results for batch")
            
            schema_pruning_data.append((pruning_results, batch_mapping))
            all_pruning_data.append((pruning_results, batch_mapping))

            # --- Task B: Selection ---
            selection_prompt = selection_prompt_template.replace("[SCHEMA_PLACEHOLDER]", schema_snippet_str)
            selection_results = []
            def _run_select():
                # print('Calling Selection')
                return _single_llm_call(selection_prompt, mode="selection")

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                futures = [executor.submit(_run_select) for _ in range(PRUNE_SAMPLES)]
                for f in concurrent.futures.as_completed(futures):
                    try:
                        selection_results.append(f.result())
                    except Exception as e:
                        print(f"[Schema Linking] Selection sample failed: {e}")
            
            if FAIL_ON_ERROR and not selection_results:
                    print(f"Warning: No selection results for batch")
            
            schema_selection_data.append((selection_results, batch_mapping))
            all_selection_data.append((selection_results, batch_mapping))

        # --- Main Logic Flow ---

        schema_groups = collections.defaultdict(dict)

        for full_name, info in tables_dict.items():
            schema_groups[info['schema_name']][full_name] = info
        
        schema_cache_data = {}
        if cache_path and initial_cache_data and "schema_cache" in initial_cache_data:
            schema_cache_data = initial_cache_data.get("schema_cache", {})
        
        # Iterate Schemas
        for schema_name, current_schema_tables in schema_groups.items():
            # print(f"Processing Schema: {schema_name}")
            schema_pruning_data = []  
            schema_selection_data = [] 
            
            schema_cached = False
            if schema_name in schema_cache_data:
                try:
                    cached_schema = schema_cache_data[schema_name]
                    cached_pruning_batches = cached_schema.get("pruning_batches", [])
                    cached_selection_batches = cached_schema.get("selection_batches", [])
                    
                    # Restore batch data
                    for batch_item in cached_pruning_batches:
                        batch_results = batch_item.get("batch_results", [])
                        batch_mapping = batch_item.get("batch_mapping", {})
                        schema_pruning_data.append((batch_results, batch_mapping))
                        all_pruning_data.append((batch_results, batch_mapping))
                    
                    for batch_item in cached_selection_batches:
                        batch_results = batch_item.get("batch_results", [])
                        batch_mapping = batch_item.get("batch_mapping", {})
                        schema_selection_data.append((batch_results, batch_mapping))
                        all_selection_data.append((batch_results, batch_mapping))
                    
                    if cached_pruning_batches or cached_selection_batches:
                        schema_cached = True
                        print(f"[Schema Linking] Loaded cached data for schema: {schema_name}")
                except Exception as e:
                    print(f"[Schema Linking] Error loading cached data for schema {schema_name}: {e}")
                    schema_cached = False
            
            if not schema_cached:
                similar_table_dict = merge_similar_tables(current_schema_tables)
                renderable_blocks = []

                for _, table_list in similar_table_dict.items():
                    # Build a sub-dict for this group of tables
                    group_table_dict = {full_name: tables_dict[full_name] for full_name in table_list}
                    block_str = format_tables_to_string(group_table_dict)
                    renderable_blocks.append((block_str, table_list))

                
                i = 0
                while i < len(renderable_blocks):
                    # print(f"Batch index: {i}/{len(renderable_blocks)}")
                    current_batch_str = ""
                    current_batch_full_names = [] 
                    
                    while i < len(renderable_blocks):
                        block_str, block_full_names = renderable_blocks[i]
                        test_str = current_batch_str + block_str
                        test_prompt = pruning_prompt_template.replace("[SCHEMA_PLACEHOLDER]", test_str)
                        test_token_count = len(tokenizer.encode(test_prompt))
                        
                        if test_token_count < PRUNE_MIN_TOKEN_THRESHOLD:
                            current_batch_str += block_str
                            current_batch_full_names.extend(block_full_names)
                            i += 1
                        elif test_token_count <= PRUNE_MAX_TOKEN_THRESHOLD:
                            current_batch_str += block_str
                            current_batch_full_names.extend(block_full_names)
                            i += 1
                            _process_batch(current_batch_str, current_batch_full_names, schema_pruning_data, schema_selection_data)
                            current_batch_str = ""
                            current_batch_full_names = []
                            break
                        else:
                            if current_batch_str:
                                _process_batch(current_batch_str, current_batch_full_names, schema_pruning_data, schema_selection_data)
                            
                            if not current_batch_str:
                                _process_batch(block_str, block_full_names, schema_pruning_data, schema_selection_data)
                                i += 1
                            
                            current_batch_str = ""
                            current_batch_full_names = []
                            break
                    
                    if current_batch_str:
                        _process_batch(current_batch_str, current_batch_full_names, schema_pruning_data, schema_selection_data)
                
                # [FIX]: Save cache HERE - only after the entire schema is successfully processed
                if cache_path:
                    try:
                        # Load fresh cache from disk to avoid overwrite
                        current_disk_cache = self._load_cache(cache_path) or {}
                        disk_schema_cache = current_disk_cache.get("schema_cache", {})

                        # Structure data for cache
                        pruning_batches_export = []
                        for res, mapping in schema_pruning_data:
                            pruning_batches_export.append({"batch_results": res, "batch_mapping": mapping})
                        
                        selection_batches_export = []
                        for res, mapping in schema_selection_data:
                            selection_batches_export.append({"batch_results": res, "batch_mapping": mapping})

                        # Update schema entry
                        disk_schema_cache[schema_name] = {
                            "pruning_batches": pruning_batches_export,
                            "selection_batches": selection_batches_export
                        }

                        # Write back to disk
                        current_disk_cache["schema_cache"] = disk_schema_cache
                        self._save_cache(cache_path, current_disk_cache)
                        
                        # Update local variable to stay in sync
                        schema_cache_data[schema_name] = disk_schema_cache[schema_name]
                        # print(f"[Schema Linking] Successfully cached full schema: {schema_name}")

                    except Exception as e:
                        if FAIL_ON_ERROR:
                            raise ValueError(f"Error saving cache for schema {schema_name}: {e}")
                        print(f"[Schema Linking] Error saving cache for schema {schema_name}: {e}")

        # --- Merge Results (Pruning) ---
        final_removal_set = set()
        for batch_results, mapping in all_pruning_data:
            batch_votes = collections.defaultdict(int)
            sample_count = len(batch_results)
            if sample_count == 0: continue

            for res in batch_results:
                if not isinstance(res, dict): continue
                sample_keys = set()
                for short_table in res.get("obviously_irrelevant_tables", []):
                    if not isinstance(short_table, str): continue
                    if short_table in mapping:
                        full_table_name = mapping[short_table]
                        if full_table_name in tables_dict:
                            all_cols = tables_dict[full_table_name]['columns']
                            for c in all_cols:
                                key = f"{full_table_name}.{c['name']}"
                                sample_keys.add(key)
                
                for item in res.get("obviously_irrelevant_columns", []):
                    # Ensure item is a dictionary
                    if not isinstance(item, dict):
                        continue
                    short_table = item.get("table", "")
                    cols = item.get("columns", [])
                    if isinstance(cols, str): cols = [cols]
                    if short_table in mapping:
                        full_table_name = mapping[short_table]
                        for c in cols:
                            if not isinstance(c, str): continue
                            key = f"{full_table_name}.{c}"
                            sample_keys.add(key)

                for key in sample_keys:
                    batch_votes[key] += 1
            
            batch_confirmed = {k for k, v in batch_votes.items() if v >= sample_count}
            final_removal_set.update(batch_confirmed)
        final_removal_list = list(final_removal_set)

        # --- Merge Results (Selection) ---
        final_selection_set = set()
        for batch_results, mapping in all_selection_data:
            batch_votes = collections.defaultdict(int)
            sample_count = len(batch_results)
            if sample_count == 0: continue

            for res in batch_results:
                if not isinstance(res, dict): continue
                sample_keys = set()
                for short_table in res.get("relevant_tables", []):
                    if not isinstance(short_table, str): continue
                    if short_table in mapping:
                        full_table_name = mapping[short_table]
                        if full_table_name in tables_dict:
                            all_cols = tables_dict[full_table_name]['columns']
                            for c in all_cols:
                                key = f"{full_table_name}.{c['name']}"
                                sample_keys.add(key)

                for item in res.get("relevant_columns", []):
                    # Ensure item is a dictionary
                    if not isinstance(item, dict):
                        continue
                    short_table = item.get("table", "")
                    cols = item.get("columns", [])
                    if isinstance(cols, str): cols = [cols]
                    if short_table in mapping:
                        full_table_name = mapping[short_table]
                        for c in cols:
                            if not isinstance(c, str): continue
                            key = f"{full_table_name}.{c}"
                            sample_keys.add(key)

                for key in sample_keys:
                    batch_votes[key] += 1
            
            batch_confirmed = {k for k, v in batch_votes.items() if v >= 1}
            final_selection_set.update(batch_confirmed)
        final_selection_list = list(final_selection_set)
        
        filtered_tables_dict = filter_table(tables_dict, final_removal_list, final_selection_list)

        if cache_path:
            cache_data = {
                "pruning": {
                    "removed_columns": final_removal_list,
                    "removed_columns_count": len(final_removal_list)
                },
                "selection": {
                    "selected_columns": final_selection_list,
                    "selected_columns_count": len(final_selection_list)
                },
                "filtered_tables": filtered_tables_dict,
                "schema_cache": schema_cache_data 
            }
            self._save_cache(cache_path, cache_data) 

        return final_removal_list, final_selection_list, filtered_tables_dict

    def plan_and_prune_initial(self, question: str, tables_dict: Dict[str, Any], question_id: str, evidence: str = "", enable_pruning: bool = False) -> Tuple[str, Dict[str, Any]]:
        """Orchestrator for Plan and Prune steps."""
        # Step 1: Generate Plan (Always)
        master_plan = self._generate_logical_plan(question, question_id)

        # Step 2: Prune based on Plan (Optional)
        final_removal_list = []
        filtered_tables_dict = tables_dict
        
        if enable_pruning:
            final_removal_list, final_selection_list, filtered_tables_dict = self._prune_schema_negative(question, master_plan, tables_dict, evidence, question_id)

        return master_plan, filtered_tables_dict

    # =========================================================================
    # Step 2: Semantic Linking (One-Time Initialization)
    # =========================================================================
    
    def summarize_tables(self, 
                         tables_dict: Dict[str, Any], 
                         question: str, 
                         question_id: str, 
                         evidence: str = "", 
                         logical_plan: str = "",
                         chat_session: Optional[GPTChat] = None) -> Dict[str, Any]:
        """
        Initial Semantic Linking: Maps user query to database structure and defines the specific role of each table.
        This runs ONLY ONCE to establish the base understanding.
        """
        if not tables_dict:
            return {}
        
        cache_key = "table_summarization_init"
        cache_path = None
        if self.cache_dir:
            cache_path = self._get_cache_path(question_id, self.cache_dir)
            cache_data = self._load_cache(cache_path)
            if cache_data and cache_key in cache_data:
                return cache_data[cache_key]

        if chat_session is None:
            chat_session = GPTChat(self.azure, self.model, temperature=self.temperature)
            
        table_details_str = ""
        for full_name, info in tables_dict.items():
            # Use short name in prompt to reduce model errors
            short_name = info['table_name']
            # [FIXED]: Added Type and Description here for better Semantic Mapping
            col_list = []
            for c in info['columns']:
                desc = c.get('description', '')
                col_str = f"{c['name']} ({c.get('type', '?')})"
                if desc: col_str += f": {desc}"
                col_list.append(col_str)
            col_info = "\n    ".join(col_list)
            table_details_str += f"- Table: {short_name}\n  Columns:\n    {col_info}\n\n"


        hint_section = f"*** HINT/EVIDENCE ***\n{evidence}\n\n" if evidence else ""
        plan_section = f"*** LOGICAL PLAN ***\n{logical_plan}\n\n" if logical_plan else ""
        
        prompt = (
            "*** TASK CONTEXT ***\n"
            "You are a Senior Data Architect. You have full visibility of the database schema and a user question.\n"
            "Your goal is to perform **Semantic Linking**: Analyze the database structure and how it grounds the user's intent.\n\n"
            
            f"{CRITICAL_RULES}"

            "*** USER QUESTION ***\n"
            f"{question}\n\n"
            
            f"{plan_section}"
            f"{hint_section}"
            
            "*** DATABASE SCHEMA ***\n"
            f"{table_details_str}"
            
            "*** YOUR TASKS ***\n"
            "1. **Query-Specific Content Analysis**: First understand the database structure (what domain it covers, how tables relate), "
            "then analyze the query against the available columns. Identify which tables/columns are likely targets, filters, or join keys.\n"
            "2. **Table Functional Analysis**: For EVERY potentially relevant table, describe its specific function regarding this query.\n"
            "   - Is it a **Target Table**? (Contains the answer columns)\n"
            "   - Is it a **Bridge Table**? (Doesn't have semantic data but is needed to join Table A and Table B via Foreign Keys)\n"
            "   - Is it a **Filtering Table**? (Contains columns for WHERE clauses)\n"
            "   - **CRITICAL**: A table may have multiple roles. If a table is needed as a BRIDGE, you MUST explicitly state that it connects Entity X and Entity Y, even if it looks empty of content.\n\n"
            
            "*** OUTPUT FORMAT ***\n"
            "```json\n"
            "{\n"
            '  "query_specific_content_analysis": "Database structure overview + detailed mapping of query terms to DB tables/columns/logic...",\n'
            '  "table_functions": {\n'
            '    "table_name_1": "Acts as a bridge table connecting Students and Classes via student_id and class_id.",\n'
            "    \"table_name_2\": \"Contains the 'score' column needed for calculation and 'exam_date' for filtering.\"\n"
            '  }\n'
            "}\n"
            "```\n"
            "Perform the semantic linking analysis:"
        )
        
        def _summarize_attempt():
            chat_session.init_messages()
            response = chat_session.get_model_response_txt(prompt, tag="summarize_init")
            return self._extract_and_parse_json(response)
        
        try:
            result = self._retry_with_backoff(_summarize_attempt, max_retries=2, delay=1.0)
            
            if cache_path:
                save_payload = {cache_key: result}
                self._save_cache(cache_path, save_payload)
            return result
        except Exception as e:
            print(f"[Schema Linking] Summarization failed: {e}")
            if FAIL_ON_ERROR:
                raise ValueError("Summarization failed")
            return {}

    # =========================================================================
    # Step 3: Exploration (One-Time)
    # =========================================================================

    def get_exploration_prompt(self, table_info: Dict[str, Any], question: str, summarization_result: Optional[Dict[str, Any]] = None, evidence: str = "", similar_tables: Optional[List[str]] = None) -> str:
        columns_str = "\n".join([f"- {c['name']} ({c['type']}): {c['description']}" for c in table_info['columns']])
        
        t_name = table_info.get('table_name', '')
        
        # Add similar tables information if provided
        similar_tables_section = ""
        if similar_tables and len(similar_tables) > 1:
            similar_tables_section = (
                "*** IMPORTANT: SIMILAR TABLES ***\n"
                f"The following tables have the SAME column structure:\n"
                f"{', '.join(similar_tables)}\n\n"
                f"You are exploring table `{t_name}`. The exploration results will help understand "
                f"whether this specific table (and potentially other similar tables) is relevant to the query.\n\n"
            )
        
        specific_function = ""
        if summarization_result and "table_functions" in summarization_result:
            funcs = summarization_result["table_functions"]
            if t_name in funcs:
                specific_function = funcs[t_name]
            else:
                for k, v in funcs.items():
                    if t_name in k or k in t_name:
                        specific_function = v
                        break
        
        function_context = ""
        if specific_function:
            function_context = f"*** ANTICIPATED ROLE ***\nThis table was identified as: {specific_function}\nUse this to guide your exploration.\n\n"

        hint_section = f"*** HINT ***\n{evidence}\n\n" if evidence else ""
        
        prompt = (
            "*** TASK CONTEXT ***\n"
            "You are an agent exploring a database table to verify its relevance to a user question.\n"
            "You must not explore randomly. You must verify if this table fits its anticipated role.\n\n"
            
            f"{CORE_RULES}"

            f"{similar_tables_section}"

            f"*** TARGET TABLE: {t_name} ***\n"
            f"Columns:\n{columns_str}\n\n"

            "*** USER QUESTION ***\n"
            f"{question}\n\n"
            
            f"{function_context}"
            f"{hint_section}"
            
            "*** YOUR MISSION ***\n"
            "Generate 3-8 Snowflake SQL queries to investigate. **Focus on understanding the table's semantics and utility.**\n\n"
            
            "**Motivation for Exploration**:\n"
            "1. **Semantic Alignment**: Check distinct values to understand what the column *means* versus what the query *needs*. (e.g., If column is 'type', does it contain the specific categories? If 'status', does it contain values like 'Active' or code '1'?)\n"
            "2. **Granularity & Scope**: Verify the table's grain (e.g., is it one row per Order or per Item?). This determines if it supports the required aggregations.\n"
            "3. **Bridge/Connectivity**: If this looks like a linking table, verify the Foreign Keys are populated (not all NULL) to ensure it can actually serve as a bridge.\n"
            "4. **Data Quality**: Are critical columns (targets for filters or answers) usable, or are they mostly NULL?\n\n"
            
            "*** OUTPUT FORMAT ***\n"
            "Provide SQL queries in a single `sql` block with comments explaining the *motivation*.\n"
            "```sql\n"
            "-- Motivation: Checking distinct values in 'status' to see if it aligns with the query's filter requirement\n"
            "SELECT DISTINCT status FROM table_name LIMIT 10;\n"
            "```\n"
            "Generate your exploration queries:"
        )
        return prompt


    def get_exploration_feedback_prompt(self, new_results: List[Dict]) -> str:
        if not new_results:
            return "*** FEEDBACK ***\nNo valid queries executed. Try simpler queries or `[COMPLETE]`."
        
        feedback_text = "*** NEW RESULTS ***\n"
        for i, res in enumerate(new_results, 1):
            feedback_text += f"SQL: {res['sql']}\nResult: {str(res['res'])[:300]}\n\n"
        
        feedback_text += (
            "Based on these results:\n"
            "1. Investigate further if ambiguity remains (e.g., verify more values, check nulls).\n"
            "2. Or output `[COMPLETE]` if you have sufficient evidence to judge relevance.\n"
        )
        return feedback_text
    
    def get_linking_prompt(self, table_name: str, table_info: Dict, exploration_results: List[Dict], question: str, evidence: str = "") -> str:
        expl_text = ""
        for i, res in enumerate(exploration_results, 1):
            expl_text += f"Query {i}: {res['sql']}\nResult: {str(res['res'])[:200]}\n\n"
        
        # Use short name in prompt to reduce model errors
        short_name = table_info.get('table_name', table_name)
        
        columns_detail = ""
        for col in table_info['columns']:
            desc = col.get('description', '')
            col_str = f"  - {col['name']} ({col.get('type', 'TEXT')})"
            if desc:
                col_str += f": {desc}"
            columns_detail += col_str + "\n"
            
        hint_section = f"*** HINT ***\n{evidence}\n\n" if evidence else ""
        
        prompt = (
            "*** TASK ***\n"
            f"Based on the exploration history and results above, determine if table `{short_name}` is RELEVANT to the User Question.\n\n"

            
            f"{CRITICAL_RULES}"

            "*** EXPLORATION EVIDENCE ***\n"
            f"{expl_text if expl_text else 'No exploration queries executed.'}\n"
            
            "*** USER QUESTION ***\n"
            f"{question}\n\n"
            
            f"{hint_section}"
            
            "*** DECISION GUIDELINES ***\n"
            "- **Direct Match**: Contains the specific answer data.\n"
            "- **Bridge Table**: Contains IDs needed to join other relevant tables (CRITICAL: Keep even if no other useful data).\n"
            "- **Filter Source**: Contains columns needed to restrict the result.\n"
            "- **Calculation Support**: Contains numerical columns needed for aggregation (e.g., `score` for AVG, `price` for SUM).\n\n"
            
            "*** OUTPUT GUIDELINES ***\n"
            "- `relevance_reason`: Explain the LOGICAL role (e.g., 'Provides the Join Key for X and Y', 'Contains the target column Z').\n"
            "- `observations`: Summarize FACTUAL findings from exploration (e.g., 'Column A contains integer codes 1-5', 'Table is empty').\n"
            "- `table_summary`: A concise summary of what this table represents in the context of the query.\n\n"
            
            "*** OUTPUT FORMAT ***\n"
            "```json\n"
            "{\n"
            '  "relevant": true/false,\n'
            '  "relevant_columns": [\n'
            '    {\n'
            '      "observations": "..."\n'
            '      "relevance_reason": "...",\n'
            '      "column_name": "name",\n'
            '    }\n'
            '  ],\n'
            '  "table_summary": "..."\n'
            "}\n"
            "```\n"
            "Provide your analysis:"
        )
        return prompt

    def explore_and_link_table(self, 
                               table_full_name: str, 
                               table_info: Dict[str, Any], 
                               sql_id: str,
                               db_id: str,
                               api: str,
                               sqlite_path: Optional[str] = None,
                               question: str = "", 
                               question_id: str = "", 
                               summarization_result: Optional[Dict[str, Any]] = None, 
                               evidence: str = "",
                               similar_tables: Optional[List[str]] = None) -> Dict[str, Any]:

        """
        Executes exploration and linking for a SINGLE table.
        
        Args:
            similar_tables: Optional list of table short names that have the same column structure
        """
        
        # [FIXED] Reading from cache: Check inside the 'table_exploration' dict
        cache_path = None
        if self.cache_dir:
            cache_path = self._get_cache_path(question_id, self.cache_dir)
            cache_data = self._load_cache(cache_path)
            if cache_data and "table_exploration" in cache_data:
                if table_full_name in cache_data["table_exploration"]:
                    return cache_data["table_exploration"][table_full_name]
        
        # [FIXED] Thread-safe client instantiation (local to thread)
        chat_session = GPTChat(self.azure, self.model, temperature=self.temperature)
        
        sql_env = SqlEnv()
        # No need to manually initialize connection - execute_sql_api will handle it automatically
        
        result_payload = {

            "table_full_name": table_full_name,
            "relevant": False,
            "relevant_columns": [],
            "table_summary": "",
            "exploration_log": []
        }

        try:
            chat_session.init_messages()
            explore_prompt = self.get_exploration_prompt(table_info, question, summarization_result, evidence, similar_tables)
            exploration_results = []
            max_rounds = 2

            
            round_results_prev = [] 
            for round_idx in range(max_rounds):
                def _explore_attempt():
                    if round_idx == 0:
                        response = chat_session.get_model_response_txt(explore_prompt, tag=f"exp_{table_info['table_name']}_r0")
                    else:
                        response = chat_session.get_model_response_txt(self.get_exploration_feedback_prompt(round_results_prev), tag=f"exp_{table_info['table_name']}_r{round_idx}")
                    code_blocks = extract_all_blocks(response, 'sql')
                    if code_blocks == []:
                        return response
                    return code_blocks
                try:
                    response = self._retry_with_backoff(_explore_attempt, max_retries=2, delay=1.0)
                except Exception:
                    break

                if isinstance(response, str):
                    if "[COMPLETE]" in response:
                        break
                    else:
                        response = []
                
                sqls = response if isinstance(response, list) else [response]
                if not sqls:
                    break
                
                round_results_prev = []
                for sql in sqls:
                    if not sql or not sql.strip(): continue
                    clean_sql = re.sub(r'^```sql\s*|```\s*$', '', sql.strip(), flags=re.IGNORECASE|re.MULTILINE)
                    clean_sql = "\n".join([l for l in clean_sql.split('\n') if not l.strip().startswith('--')])
                    try:
                        # Use the correct API signature: execute_sql_api(sql, sql_id, db_id, save_path, api=api, sqlite_path=sqlite_path, max_len=max_len)
                        res = sql_env.execute_sql_api(clean_sql, sql_id, db_id, None, api=api, sqlite_path=sqlite_path, max_len=1000)
                        if isinstance(res, str) and "##ERROR##" not in res:
                            round_results_prev.append({"sql": clean_sql, "res": res})
                    except Exception:
                        continue


                
                if not round_results_prev:
                    break
                exploration_results.extend(round_results_prev)
            
            result_payload["exploration_log"] = exploration_results

            # Linking Step
            try:
                if exploration_results:
                    short_name = table_info.get('table_name', table_full_name)
                    linking_followup = (
                        f"Based on our exploration above, determine if table `{short_name}` is RELEVANT to the User Question.\n"
                        "Consider: Direct Match, Bridge Table (join keys), Filter Source, Calculation Support.\n\n"
                        "Output JSON:\n"
                        "```json\n"
                        "{\n"
                        '  "relevant": true/false,\n'
                        '  "relevant_columns": [\n'
                        '    {"column_name": "...", "relevance_reason": "...", "observations": "..."}\n'
                        '  ],\n'
                        '  "table_summary": "..."\n'
                        "}\n"
                        "```\n"
                    )
                else:
                    linking_followup = self.get_linking_prompt(table_full_name, table_info, exploration_results, question, evidence)
                def _link_attempt():
                    resp = chat_session.get_model_response_txt(linking_followup, tag=f"link_{table_info['table_name']}")
                    return self._extract_and_parse_json(resp)
                    
                parsed_link = self._retry_with_backoff(_link_attempt, max_retries=2, delay=1.0)
                result_payload["relevant"] = parsed_link.get("relevant", False)
                result_payload["relevant_columns"] = parsed_link.get("relevant_columns", [])
                result_payload["table_summary"] = parsed_link.get("table_summary", "")
                if not result_payload["relevant"]:
                    result_payload["relevant_columns"] = []
            except Exception as e:
                print(f"[Schema Linking] Linking failed for {table_full_name}: {e}")
                if FAIL_ON_ERROR:
                    raise ValueError("Linking failed")
                result_payload["relevant"] = False

        except Exception as e:
            print(f"[Schema Linking] Error processing {table_full_name}: {e}")
            if FAIL_ON_ERROR:
                raise ValueError("Error processing table")
            result_payload["error"] = str(e)
        finally:
            sql_env.close_db()
        
        # [FIXED] Saving to cache: Nested structure under 'table_exploration'
        if cache_path:
            save_payload = {
                "table_exploration": {
                    table_full_name: result_payload
                }
            }
            self._save_cache(cache_path, save_payload)
        
        return result_payload

    # =========================================================================
    # Step 4: Global Refinement (Iterative & Incremental)
    # =========================================================================

    def refine_schema_globally(self, 
                               tables_dict: Dict[str, Any],
                               linking_results: Dict[str, Any], 
                               question: str, 
                               sql_id: str,
                               db_id: str,
                               api: str,
                               sqlite_path: Optional[str] = None,
                               question_id: str = "",
                               iteration_round: int = 0,
                               summarization_result: Optional[Dict[str, Any]] = None,
                               evidence: str = "",
                               confirmed_columns: Set[str] = None,
                               chat_session: Optional[GPTChat] = None,
                               similar_table_groups: Optional[Dict[Tuple[str, ...], List[str]]] = None) -> Dict[str, Any]:


        """
        Refine schema iteratively.
        Round 0: Initial consolidation from exploration.
        Round 1..N: Gap analysis using Confirmed vs Candidates.
        """
        cache_key = f"global_refinement_r{iteration_round}"
        cache_path = None
        if self.cache_dir:
            cache_path = self._get_cache_path(question_id, self.cache_dir)
            cache_data = self._load_cache(cache_path)
            if cache_data and cache_key in cache_data:
                return cache_data[cache_key]
        
        if chat_session is None:
            chat_session = GPTChat(self.azure, self.model, temperature=self.temperature)

        use_incremental = (iteration_round > 0 and chat_session is not None and len(chat_session.messages) > 0)

        output_format = (
            "*** OUTPUT FORMAT ***\n"
            "```json\n"
            "{\n"
            '  "refined_schema": { "table_name": { "relevant_columns": [{"column_name": "...", "relevance_reason": "Functional reason (e.g., Needed for Filtering)"}] } },\n'
            '  "rejected_candidates": ["table.column", "table.column"],\n'
            '  "exploration_queries": ["SELECT 1 FROM t1 JOIN t2 ON t1.id=t2.id LIMIT 1"],\n'
            '  "status": "EXPLORING" or "[CONFIRM]"\n'
            "}\n"
            "```\n"
        )

        if use_incremental:
            confirmed_list_str = ""
            if confirmed_columns:
                confirmed_list_str = "\n".join(f"- {item}" for item in sorted(confirmed_columns))
            else:
                confirmed_list_str = "(None)"
            
            candidates_str = ""
            if similar_table_groups is None:
                similar_table_groups = merge_similar_tables(tables_dict)

            table_to_group_key = {}
            for column_key, table_list in similar_table_groups.items():
                for t_name in table_list:
                    table_to_group_key[t_name] = column_key
            
            processed_groups = set()
            for full_name in sorted(tables_dict.keys()):
                group_key = table_to_group_key.get(full_name)
                if group_key in processed_groups:
                    continue
                processed_groups.add(group_key)
                
                group_tables = similar_table_groups[group_key]
                column_union = {}
                for t in group_tables:
                    for c in tables_dict[t]['columns']:
                        col_name = c['name']
                        if col_name not in column_union:
                            column_union[col_name] = (c.get('type', '?'), c.get('description', ''))
                
                cands = []
                for col_name, (col_type, col_desc) in sorted(column_union.items()):
                    is_confirmed = False
                    if confirmed_columns:
                        for t in group_tables:
                            key_full = f"{t}.{col_name}"
                            key_short = f"{tables_dict[t]['table_name']}.{col_name}"
                            if key_full in confirmed_columns or key_short in confirmed_columns:
                                is_confirmed = True
                                break
                    if not is_confirmed:
                        col_str = f"{col_name} ({col_type})"
                        if col_desc: col_str += f": {col_desc}"
                        cands.append(col_str)
                
                if cands:
                    if len(group_tables) > 1:
                        short_names = [tables_dict[t]['table_name'] for t in group_tables]
                        candidates_str += f"Tables (same columns): {', '.join(short_names)}\n  Candidates: {'; '.join(cands)}\n"
                    else:
                        short_name = tables_dict[group_tables[0]]['table_name']
                        candidates_str += f"Table: {short_name}\n  Candidates: {'; '.join(cands)}\n"

            prompt = (
                "Now perform **GAP ANALYSIS** on the schema you just produced.\n"
                "Do the confirmed columns form a connected graph? Are any join keys or IDs missing?\n\n"
                f"*** CURRENTLY CONFIRMED COLUMNS ***\n{confirmed_list_str}\n\n"
                f"*** REMAINING CANDIDATE COLUMNS ***\n{candidates_str}\n\n"
                "Recover any missing Foreign Keys, IDs, or Bridge Tables from the candidates.\n"
                "If multiple columns serve the same purpose, KEEP ALL.\n\n"
                f"{output_format}"
            )
        else:
            schema_status_str = ""
            
            if iteration_round == 0:
                if similar_table_groups is None:
                    similar_table_groups = merge_similar_tables(tables_dict)
            
                # Create a mapping from table full name to its group
            table_to_group_key = {}
            for column_key, table_list in similar_table_groups.items():
                for t_name in table_list:
                    table_to_group_key[t_name] = column_key
            
            # Process each group
            processed_groups = set()
            all_tables = sorted(tables_dict.keys())
            
            for t_name in all_tables:
                group_key = table_to_group_key.get(t_name)
                
                # Skip if this group has already been processed
                if group_key in processed_groups:
                    continue
                processed_groups.add(group_key)
                
                # Get all tables in this group
                group_tables = similar_table_groups[group_key]
                
                # If group has multiple tables, show them together
                if len(group_tables) > 1:
                    short_names = [tables_dict[t]['table_name'] for t in group_tables]
                    schema_status_str += f"The following tables have the same columns:\n{', '.join(short_names)}\n\n"
                    
                    # Compute column union across all tables in the group
                    # This handles cases where pruning removed different columns from different tables
                    column_union = {}  # column_name -> (type, description)
                    for t in group_tables:
                        for c in tables_dict[t]['columns']:
                            col_name = c['name']
                            if col_name not in column_union:
                                column_union[col_name] = (c.get('type', '?'), c.get('description', ''))
                    
                    # Show column structure once for the group
                    col_list = []
                    for col_name, (col_type, col_desc) in sorted(column_union.items()):
                        col_str = f"{col_name} ({col_type})"
                        if col_desc: col_str += f": {col_desc}"
                        col_list.append(col_str)
                    col_sig = ", ".join(col_list)
                    schema_status_str += f"  Columns: {col_sig}\n\n"

                    
                    # Show status and details for each table in the group
                    for t in group_tables:
                        short_name = tables_dict[t]['table_name']
                        status = "[NOT EXPLORED]"
                        details = ""
                        if t in linking_results:
                            res = linking_results[t]
                            if res.get("relevant", False):
                                status = "[MARKED RELEVANT]"
                                details = f"  Summary: {res.get('table_summary')}\n"
                                for c in res.get("relevant_columns", []):
                                    details += f"  - {c['column_name']}: {c.get('relevance_reason')} (Obs: {c.get('observations')})\n"
                            else:
                                status = "[MARKED IRRELEVANT]"
                                details = f"  Reason: {res.get('table_summary')}\n"
                        schema_status_str += f"  {short_name} {status}\n{details}"
                    schema_status_str += "\n"
                else:
                    # Single table, show normally
                    short_name = tables_dict[t_name]['table_name']
                    status = "[NOT EXPLORED]"
                    details = ""
                    if t_name in linking_results:
                        res = linking_results[t_name]
                        if res.get("relevant", False):
                            status = "[MARKED RELEVANT]"
                            details = f"  Summary: {res.get('table_summary')}\n"
                            for c in res.get("relevant_columns", []):
                                details += f"  - {c['column_name']}: {c.get('relevance_reason')} (Obs: {c.get('observations')})\n"
                        else:
                            status = "[MARKED IRRELEVANT]"
                            details = f"  Reason: {res.get('table_summary')}\n"
                    
                    col_list = []
                    for c in tables_dict[t_name]['columns']:
                        desc = c.get('description', '')
                        col_str = f"{c['name']} ({c.get('type', '?')})"
                        if desc: col_str += f": {desc}"
                        col_list.append(col_str)
                    col_sig = ", ".join(col_list)
                    schema_status_str += f"Table: {short_name} {status}\n  Columns: {col_sig}\n{details}\n"

            else:
                schema_status_str += "*** CURRENTLY CONFIRMED COLUMNS ***\n"
                if confirmed_columns:
                    for item in sorted(list(confirmed_columns)):
                        schema_status_str += f"- {item}\n"
                else:
                    schema_status_str += "(None)\n"
                
                schema_status_str += "\n*** REMAINING CANDIDATE COLUMNS (Analyze for Gaps) ***\n"
                
                if similar_table_groups is None:
                    similar_table_groups = merge_similar_tables(tables_dict)
                
                table_to_group_key = {}
                for column_key, table_list in similar_table_groups.items():
                    for t_name in table_list:
                        table_to_group_key[t_name] = column_key
                
                processed_groups = set()
                all_tables = sorted(tables_dict.keys())
                
                for full_name in all_tables:
                    group_key = table_to_group_key.get(full_name)
                    
                    if group_key in processed_groups:
                        continue
                    processed_groups.add(group_key)
                    
                    group_tables = similar_table_groups[group_key]
                    
                    column_union = {}
                    for t in group_tables:
                        for c in tables_dict[t]['columns']:
                            col_name = c['name']
                            if col_name not in column_union:
                                column_union[col_name] = (c.get('type', '?'), c.get('description', ''))
                    
                    candidates = []
                    for col_name, (col_type, col_desc) in sorted(column_union.items()):
                        is_confirmed = False
                        if confirmed_columns:
                            for t in group_tables:
                                key_full = f"{t}.{col_name}"
                                key_short = f"{tables_dict[t]['table_name']}.{col_name}"
                                if key_full in confirmed_columns or key_short in confirmed_columns:
                                    is_confirmed = True
                                    break
                        
                        if not is_confirmed:
                            col_str = f"{col_name} ({col_type})"
                            if col_desc: col_str += f": {col_desc}"
                            candidates.append(col_str)
                    
                    if candidates:
                        if len(group_tables) > 1:
                            short_names = [tables_dict[t]['table_name'] for t in group_tables]
                            schema_status_str += f"Tables (same columns): {', '.join(short_names)}\n  Candidates: {'; '.join(candidates)}\n"
                        else:
                            short_name = tables_dict[group_tables[0]]['table_name']
                            schema_status_str += f"Table: {short_name}\n  Candidates: {'; '.join(candidates)}\n"





        summary_context = ""
        if summarization_result:
            if summarization_result.get("query_specific_content_analysis"):
                summary_context += f"Initial Analysis: {summarization_result['query_specific_content_analysis']}\n"
            if summarization_result.get("table_functions"):
                summary_context += "Anticipated Roles:\n"
                for t, r in summarization_result["table_functions"].items():
                    summary_context += f"- {t}: {r}\n"

        hint_section = f"*** HINT ***\n{evidence}\n\n" if evidence else ""
        
        # Differentiated Task Context
        if iteration_round == 0:
            task_intro = (
                "You are the Lead Data Architect. We are synthesizing initial exploration findings.\n"
                "Review the [MARKED RELEVANT] and [MARKED IRRELEVANT] tables. Fix blind spots."
            )
        else:
            task_intro = (
                "You are the Lead Data Architect. We are performing **GAP ANALYSIS**.\n"
                "Look at the `Currently Confirmed Columns`. Do they form a complete graph? Are keys missing? Can we use other columns to construct another solution path?\n"
                "Search the `Remaining Candidate Columns` to recover missing IDs, Foreign Keys, or Bridge Tables.\n"
                "Note: If a column is NOT listed in the CONFIRMED section, it is available in the CANDIDATES list."
            )

        output_format = (
            "*** OUTPUT FORMAT ***\n"
            "```json\n"
            "{\n"
            '  "refined_schema": { "table_name": { "relevant_columns": [{"column_name": "...", "relevance_reason": "Functional reason (e.g., Needed for Filtering)"}] } },\n'
            '  "rejected_candidates": ["table.column", "table.column"],\n'
            '  "exploration_queries": ["SELECT 1 FROM t1 JOIN t2 ON t1.id=t2.id LIMIT 1"],\n'
            '  "status": "EXPLORING" or "[CONFIRM]"\n'
            "}\n"
            "```\n"
        )
        prompt = (
            "*** TASK CONTEXT ***\n"
            f"{task_intro}\n\n"
            
            f"{CRITICAL_RULES}"
            
            "*** USER QUESTION ***\n"
            f"{question}\n\n"
            
            f"{hint_section}"
            f"*** SEMANTIC ANALYSIS ***\n{summary_context}\n\n"
            
            "*** SCHEMA STATUS ***\n"
            f"{schema_status_str}\n"
            
            "*** YOUR MISSION ***\n"
            "Determine the final list of columns required to write the SQL query. "
            "You must ensure the selected columns form a connected graph (tables can be joined) and cover all functional requirements of the query.\n\n"
            
            "*** SELECTION CRITERIA (FUNCTIONALITY) ***\n"
            "Keep a column if it serves one of the following purposes:\n"
            "1. **Identification**: Unique identifiers (IDs, Codes) needed to count or distinguish entities (Primary keys).\n"
            "2. **Linking**: Columns needed to join two tables together (Foreign Keys).\n"
            "3. **Filtering**: Columns involved in conditions (e.g., status='Active', date > 2023).\n"
            "4. **Aggregation**: Numerical columns for calculations (Sum, Avg, Max, Min).\n"
            "5. **Grouping & Sorting**: Columns used for 'GROUP BY' or 'ORDER BY'.\n"
            "6. **Direct Result**: Columns explicitly requested in the output.\n\n"
            "**Note on Multi-Path**: If multiple columns might serve the same purpose, KEEP ALL OF THEM. Alternative columns might help to construct another solution paths.\n"
            "**Note on Type of Entity**: DO NOT guess the type of an unspecified entity even you have some prior knowledge, e.g., if the query contains location entity like 'Riverside', then ALL columns related to location (e.g., County, District, etc.) should be kept. Another example is 'Fresno County Office of Education' which is actually a full name of a district.\n\n"
            
            "*** INTERACTIVE PROCESS ***\n"
            f"You can perform up to {MAX_REFINE_ROUNDS} rounds of verification.\n"
            "- To EXPLORE: Output `exploration_queries` in JSON to test joins or content.\n"
            "- To FINISH: Output `[CONFIRM]` in the JSON (or just output the final refined_schema without queries).\n\n"
            
            f"{output_format}"
            "Begin refinement:"
        )

        final_result_data = {}
        temp_env = SqlEnv()
        # No need to manually initialize connection - execute_sql_api will handle it automatically
        
        try:

            if not use_incremental:
                chat_session.init_messages()
            
            round_idx = 0
            max_refine_rounds = 2
            current_prompt = prompt
            format_retry_count = 0
            max_format_retries = 2  # 每个round最多重试2次格式检查
            
            while round_idx < max_refine_rounds:
                def _refine_attempt():
                    resp = chat_session.get_model_response_txt(current_prompt, tag=f"global_refine_r{iteration_round}_s{round_idx}_f{format_retry_count}")
                    return self._extract_and_parse_json(resp)
                
                try:
                    result = self._retry_with_backoff(_refine_attempt, max_retries=2, delay=1.0)
                except Exception as e:
                    print(f"[Schema Linking] Refinement sub-round {round_idx} failed: {e}")
                    if FAIL_ON_ERROR:
                        raise ValueError("Refinement sub-round failed")
                    break
                
                # 格式检查
                is_valid, error_msg = self._validate_refinement_output_format(result)
                if not is_valid:
                    format_retry_count += 1
                    if format_retry_count > max_format_retries:
                        # print(f"[Schema Linking] Format validation failed after {max_format_retries} retries in round {round_idx}.")
                        if FAIL_ON_ERROR:
                            raise ValueError("Format validation failed")
                        final_result_data = result
                        break
                    
                    print(f"[Schema Linking] Format validation failed in round {round_idx} (retry {format_retry_count}/{max_format_retries}): {error_msg}")
                    # 构造格式反馈prompt
                    format_feedback = (
                        "*** FORMAT ERROR DETECTED ***\n"
                        f"Your output format is not correct. Error message: {error_msg}\n\n"
                        f'{output_format}'  
                        "Please provide the JSON output in the correct format."
                    )
                    current_prompt = format_feedback
                    continue  # 重新尝试，不执行SQL
                
                # 格式检查通过，重置格式重试计数
                format_retry_count = 0
                final_result_data = result
                
                status = result.get("status", "")
                queries = result.get("exploration_queries", [])
                
                if "[CONFIRM]" in status or not queries:
                    break

                
                extra_evidence = ""
                for sql in queries:
                    clean_sql = re.sub(r'^```sql\s*|```\s*$', '', sql.strip(), flags=re.IGNORECASE|re.MULTILINE)
                    try:
                        # Use the correct API signature: execute_sql_api(sql, sql_id, db_id, save_path, api=api, sqlite_path=sqlite_path, max_len=max_len)
                        res = temp_env.execute_sql_api(clean_sql, sql_id, db_id, None, api=api, sqlite_path=sqlite_path, max_len=500)
                        extra_evidence += f"Query: {clean_sql}\nResult: {str(res)}\n\n"
                    except Exception as e:
                        extra_evidence += f"Query: {clean_sql}\nError: {str(e)}\n\n"


                
                current_prompt = (
                    "*** NEW EVIDENCE (Cross-Table Verification) ***\n"
                    f"{extra_evidence}\n\n"
                    "Based on this, please provide the updated JSON. If satisfied, mark status as `[CONFIRM]`."
                )
                round_idx += 1

        except Exception as e:
            print(f"[Schema Linking] Refinement loop error: {e}")
            if FAIL_ON_ERROR:
                raise ValueError("Refinement loop failed")
            if iteration_round == 0:
                fallback_schema = {}
                for t, data in linking_results.items():
                    if data.get("relevant"):
                        fallback_schema[t] = {"relevant_columns": data.get("relevant_columns", [])}
                final_result_data = {"refined_schema": fallback_schema}
            else:
                final_result_data = {"refined_schema": {}}
        
        finally:
            if temp_env:
                temp_env.close_db()
        
        # --- POST-PROCESSING: AUTO-PRESERVE POTENTIAL FOREIGN KEYS ---
        # Logic: If a column is selected in one table, check ALL other tables. 
        # If another table has a column with the SAME NAME (case-insensitive), keep it.
        try:
            current_schema = final_result_data.get("refined_schema", {})
            # Use a set of lower-cased names for matching to handle casing inconsistencies (e.g., "ID" vs "id")
            selected_col_names_lower = set()
            
            # Build a mapping from both short_name and full_name to full_name
            name_to_full = {}
            for full_name, info in tables_dict.items():
                short_name = info['table_name']
                name_to_full[short_name] = full_name
                name_to_full[full_name] = full_name
            
            # Normalize current_schema keys to full names
            normalized_schema = {}
            for key, value in current_schema.items():
                normalized_key = name_to_full.get(key, key)
                normalized_schema[normalized_key] = value
            
            # 1. Collect all currently selected column names (normalized to lower case)
            for t_data in normalized_schema.values():
                for col in t_data.get("relevant_columns", []):
                    if col.get("column_name"):
                        selected_col_names_lower.add(col["column_name"].lower())
            
            # 2. Scan all tables for matches and temporarily store them
            columns_to_add = []  # List of (table_name, column_info) tuples
            
            for t_name, t_info in tables_dict.items():
                # Get set of already selected columns for this specific table (lower case)
                existing_table_cols_lower = set()
                if t_name in normalized_schema:
                    existing_table_cols_lower = {
                        c["column_name"].lower() 
                        for c in normalized_schema[t_name].get("relevant_columns", []) 
                        if c.get("column_name")
                    }
                
                # Check each column in the table schema
                for col_def in t_info["columns"]:
                    c_name = col_def["name"]
                    c_name_lower = c_name.lower()
                    
                    # Match against selected names (case-insensitive) AND check if not already present
                    if c_name_lower in selected_col_names_lower and c_name_lower not in existing_table_cols_lower:
                        # Store for later addition
                        columns_to_add.append((t_name, {
                            "column_name": c_name,
                            "relevance_reason": "Auto-preserved: Shares name with a selected column (potential Foreign Key).",
                            "observations": "Automatically added for graph connectivity."
                        }))
            
            # 3. Only add columns if the total count is less than 20
            if len(columns_to_add) < 20:
                for t_name, col_info in columns_to_add:
                    # Ensure table structure exists
                    if t_name not in normalized_schema:
                        normalized_schema[t_name] = {"relevant_columns": []}
                    
                    # Add the column (using ORIGINAL casing from schema)
                    normalized_schema[t_name]["relevant_columns"].append(col_info)
            
            # Update the result data with normalized schema
            final_result_data["refined_schema"] = normalized_schema


        except Exception as e:
            print(f"[Schema Linking] Auto-preserve FK error: {e}")
            if FAIL_ON_ERROR:
                raise ValueError("Auto-preserve FK error")

        if cache_path:
            save_payload = {cache_key: final_result_data}
            self._save_cache(cache_path, save_payload)
        
        final_result_data.pop("exploration_queries", None)
        final_result_data.pop("status", None)
        return final_result_data


    # =========================================================================
    # MAIN ORCHESTRATOR
    # =========================================================================

    def run_schema_linking(self, 
                           question: str, 
                           question_id: str,
                           evidence: str = "", 
                           db_id: str = "",
                           sql_id: str = "",
                           api: str = "snowflake",
                           sqlite_path: Optional[str] = None,
                           database_root_dir: str = "./spider2-snow/resource/databases",
                           enable_pruning: bool = True) -> Dict[str, Any]:

        
        # 1. Load Full Schema
        tables_dict = generate_tables_dict_from_db(db_id, database_root_dir, max_sample_rows=2)
        
        # 2. Merge Similar Tables (Group tables with identical column structures)
        # Try to load from cache first
        cache_path = None
        similar_table_groups = None
        if self.cache_dir and question_id:
            cache_path = self._get_cache_path(question_id, self.cache_dir)
            cache_data = self._load_cache(cache_path)
            if cache_data and "similar_table_groups" in cache_data:
                # Load cached grouping info
                # Convert string keys back to tuple (JSON keys are strings)
                cached_groups = cache_data["similar_table_groups"]
                similar_table_groups = {}
                for k_str, v in cached_groups.items():
                    # Parse the string representation of list back to tuple
                    import ast
                    k_list = ast.literal_eval(k_str)
                    similar_table_groups[tuple(k_list)] = v
                print(f"[Schema Linking] Loaded similar_table_groups from cache: {len(similar_table_groups)} groups")

        
        if similar_table_groups is None:
            # Generate grouping info
            similar_table_groups = merge_similar_tables(tables_dict)
            print(f"[Schema Linking] Generated similar_table_groups: {len(similar_table_groups)} groups")
            
            # Save to cache
            if cache_path:
                # Convert tuple keys to list for JSON serialization
                serializable_groups = {str(list(k)): v for k, v in similar_table_groups.items()}
                save_payload = {"similar_table_groups": serializable_groups}
                self._save_cache(cache_path, save_payload)

        # 3. Plan & Prune (High Recall)
        filtered_tables_dict = tables_dict
        filtered_similar_table_groups = similar_table_groups
        if enable_pruning:
            master_plan, filtered_tables_dict = self.plan_and_prune_initial(question, tables_dict, question_id, evidence, enable_pruning=True)
            print(f"[Schema Linking] ID: {question_id}. Plan & Prune: kept {len(filtered_tables_dict)}/{len(tables_dict)} tables. {sum(len(t['columns']) for t in filtered_tables_dict.values())}/{sum(len(t['columns']) for t in tables_dict.values())} columns")
            
            # Update similar_table_groups based on pruning results
            # Remove groups where ALL tables are pruned
            # Keep groups where at least one table remains
            filtered_similar_table_groups = {}
            for col_key, table_list in similar_table_groups.items():
                remaining_tables = [t for t in table_list if t in filtered_tables_dict]
                if remaining_tables:
                    filtered_similar_table_groups[col_key] = remaining_tables
            
            print(f"[Schema Linking] ID: {question_id}. After pruning: {len(filtered_similar_table_groups)}/{len(similar_table_groups)} groups remain")
        else:
            # Generate plan only
            master_plan, _ = self.plan_and_prune_initial(question, tables_dict, question_id, evidence, enable_pruning=False)

        # 3. Semantic Linking (One-time)

        summary_res = self.summarize_tables(filtered_tables_dict, question, question_id, evidence, logical_plan=master_plan)
        
        # State Tracking
        confirmed_columns_set = set()
        final_refined_schema = {}
        initial_table_judgments = {}
        refinement_chat_session = GPTChat(self.azure, self.model, temperature=self.temperature)
        
        # 4. Iterative Refinement Loop
        for round_idx in range(MAX_REFINE_ROUNDS):
            # print(f"[Schema Linking] Starting Round {round_idx}")
            
            linking_results = {}
            
            # Round 0: Exploration Step
            if round_idx == 0:
                # Use the pre-computed and filtered similar_table_groups
                # Create a mapping from table full name to its group (list of short names)
                table_to_group = {}
                for column_key, table_list in filtered_similar_table_groups.items():
                    # Get short names for this group
                    group_short_names = [filtered_tables_dict[t]['table_name'] for t in table_list]
                    for t_name in table_list:
                        table_to_group[t_name] = group_short_names
                
                target_tables = list(filtered_tables_dict.keys())
                with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    future_to_table = {
                        executor.submit(
                            self.explore_and_link_table, 
                            t_name, filtered_tables_dict[t_name], 
                            sql_id, db_id, api, sqlite_path,
                            question, question_id, summary_res, evidence,
                            table_to_group.get(t_name, None)  # Pass similar tables info
                        ): t_name for t_name in target_tables
                    }

                    for future in concurrent.futures.as_completed(future_to_table):
                        try:
                            res = future.result()
                            linking_results[res["table_full_name"]] = res
                        except Exception as e:
                            print(f"[Schema Linking] Worker exception: {e}")
                            if FAIL_ON_ERROR:
                                raise ValueError("Table exploration failed")
                
                # Save initial judgments for final output
                initial_table_judgments = linking_results


            # Refinement Step (Gap Analysis in Rounds > 0)
            refined_res = self.refine_schema_globally(
                filtered_tables_dict, 
                linking_results, 
                question, 
                sql_id, db_id, api, sqlite_path,
                question_id, 
                iteration_round=round_idx,
                summarization_result=summary_res,
                evidence=evidence,
                confirmed_columns=confirmed_columns_set if round_idx > 0 else None,
                chat_session=refinement_chat_session,
                similar_table_groups=filtered_similar_table_groups
            )


            
            # Merge & Update State
            current_refined = refined_res.get("refined_schema", {})
            added_count = 0
            
            for t_name, t_data in current_refined.items():
                # Skip tables that were pruned (not in filtered_tables_dict)
                if t_name not in filtered_tables_dict:
                    continue
                
                if t_name not in final_refined_schema:
                    final_refined_schema[t_name] = {"relevant_columns": []}
                
                # Get short name once for this table
                short_name = filtered_tables_dict[t_name]['table_name']
                
                existing_cols = {c['column_name'] for c in final_refined_schema[t_name]['relevant_columns']}
                for new_col in t_data.get("relevant_columns", []):
                    c_name = new_col.get('column_name')
                    if c_name and c_name not in existing_cols:
                        final_refined_schema[t_name]['relevant_columns'].append(new_col)
                        
                        # Add to confirmed set for context (both full and short names)
                        confirmed_columns_set.add(f"{t_name}.{c_name}")
                        confirmed_columns_set.add(f"{short_name}.{c_name}")
                        added_count += 1



            
            print(f"[Schema Linking - Question: {question_id}] Round {round_idx} added {added_count} columns.")
            if round_idx > 0 and added_count == 0:
                print(f"[Schema Linking - Question: {question_id}] Convergence reached after {round_idx + 1} rounds.")
                break

        # Convert similar_table_groups to serializable format for return
        serializable_groups = {str(list(k)): v for k, v in filtered_similar_table_groups.items()}
        
        return {
            "refined_schema": final_refined_schema,
            "table_judgments": initial_table_judgments,
            "similar_table_groups": serializable_groups
        }


def process_single_case(case_data: Dict[str, Any], 
                       output_file: str, 
                       file_lock: threading.Lock, 
                       model: str, 
                       cache_dir: str):
    try:
        question_id = case_data['instance_id']
        linker = SchemaLinking(max_workers=DEFAULT_MAX_WORKERS, cache_dir=cache_dir, model=model)
        q = case_data['instruction']
        evidence = case_data.get('evidence', '')
        db_id = case_data['db_id']
        result = linker.run_schema_linking(
            q, question_id, evidence=evidence, db_id=db_id,
            sql_id=question_id,  # Use question_id as sql_id
            api="snowflake",  # Default to snowflake for spider2-snow
            sqlite_path=None,  # No sqlite for spider2-snow
            database_root_dir="./spider2-snow/resource/databases",
            enable_pruning=True
        )


        final_output = {
            "question_id": question_id,
            "question": q,
            "db_id": db_id,
            "evidence": evidence,
            "result": result
        }

        with file_lock:
            current_results = {}
            if os.path.exists(output_file):
                try:
                    with open(output_file, 'r', encoding='utf-8') as f:
                        current_results = json.load(f)
                except Exception:
                    pass
            current_results[str(question_id)] = final_output
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(current_results, f, ensure_ascii=False, indent=2)
                
    except Exception as e:
        print(f"Error in process_single_case (ID {case_data.get('instance_id')}): {e}")

def parse_args():
    parser = argparse.ArgumentParser(description="Schema Linking")
    parser.add_argument("--model", type=str, default="gpt-4.1", help="Model to use")
    parser.add_argument("--max_concurrent_cases", type=int, default=2, help="Max parallel cases")
    parser.add_argument("--data_file_path", type=str, default='./spider2-snow/spider2-snow_linked_evidence.jsonl', help="Path to data")
    parser.add_argument("--subset_path", type=str, default=None, help="Path to subset file")
    parser.add_argument("--output_dir", type=str, default="schema_linking/gpt-4.1_subset", help="Output dir")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    model = args.model
    MAX_CONCURRENT_CASES = args.max_concurrent_cases

    cache_dir = f"{args.output_dir}/cache/{model}"
    output_file = f"{args.output_dir}/results_{model}.json"

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    
    print("[Main] Loading data files...")
    with open(args.data_file_path, 'r', encoding='utf-8') as f:
        dev_data = [json.loads(line) for line in f]
    
    if args.subset_path is not None:
        with open(args.subset_path, 'r', encoding='utf-8') as f:
            subset_ids = [json.loads(line)['instance_id'] for line in f.readlines()]
        dev_data = [c for c in dev_data if c['instance_id'] in subset_ids]
    
    # dev_data = dev_data[:10]
    # hard_case_list = ['sf_bq091', 'sf_bq421']
    # dev_data = [c for c in dev_data if c['instance_id'] in hard_case_list]

    existing_results = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
        except Exception:
            pass
    
    cases_to_process = [c for c in dev_data if str(c['instance_id']) not in existing_results]
    print(f"[Main] {len(cases_to_process)} cases remaining to process")

    results_file_lock = threading.Lock()

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_CASES) as executor:
        futures = []
        for case in cases_to_process:
            future = executor.submit(process_single_case, case, output_file, results_file_lock, model, cache_dir)
            futures.append(future)
        
        for _ in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing Cases"):
            pass
            
    print(f"\n[Main] All done! Results saved to {output_file}")
