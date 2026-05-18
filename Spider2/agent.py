from utils import get_api_name, compare_pandas_table, is_valid_result, split_sql
from sql import SqlEnv
import pandas as pd
import os
import shutil
import csv
from prompt import Prompts
from typing import Type
import sys, re, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chat import GPTChat
from concurrent.futures import ThreadPoolExecutor, as_completed
csv.field_size_limit(sys.maxsize)

class APEXSQL:
    def __init__(self, sql_data, search_directory, prompt_class: Type[Prompts], sql_env: Type[SqlEnv]=None, chat_session=None, log_save_path=None, db_id=None):
        self.csv_save_name = "result.csv"
        self.sql_save_name = "result.sql"
        self.log_save_name = "log.log"
        self.messages_log_save_path = "messages.log"
        self.empty_result = "No data found for the specified query.\n"

        self.api = get_api_name(sql_data)
        self.db_id = db_id

        self.sql_id = log_save_path

        self.complete_csv_save_path = os.path.join(search_directory, self.csv_save_name)
        self.complete_sql_save_path = os.path.join(search_directory, self.sql_save_name)
        self.complete_log_save_path = os.path.join(search_directory, self.log_save_name)

        self.prompt_class = prompt_class
        self.max_try = 3
        self.max_replan = 2
        self.csv_max_len = 500

        self.sql_env = sql_env
        self.chat_session = chat_session

    def _save_messages_to_log(self, messages_log_path):
        """Save messages to messages.log file."""
        try:
            import json
            with open(messages_log_path, 'w', encoding='utf-8') as f:
                json.dump(self.chat_session.messages, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"{self.sql_id}: Failed to save messages to log: {str(e)}")

    def save_selected_result(self, selected_sql_name, search_directory, sql_paths):
        """
        Helper function to save the final selected result (SQL, CSV, Log).
        
        """
        src_sql_path = os.path.join(search_directory, selected_sql_name)
        # Find the corresponding CSV. If not directly mapped in sql_paths, infer it.
        if selected_sql_name in sql_paths:
            src_csv_path = os.path.join(search_directory, sql_paths[selected_sql_name])
        else:
            # Fall back to replacing .sql with .csv
            src_csv_path = src_sql_path.replace(".sql", ".csv")
        
        # Derive log path by replacing .sql with .log
        src_log_path = src_sql_path.replace(".sql", ".log")
        if not os.path.exists(src_log_path):
             src_log_path = os.path.join(search_directory, selected_sql_name.replace(self.sql_save_name, self.log_save_name))

        if os.path.exists(src_sql_path):
            shutil.copy2(src_sql_path, self.complete_sql_save_path)
        
        if os.path.exists(src_csv_path):
            shutil.copy2(src_csv_path, self.complete_csv_save_path)
        
        if os.path.exists(src_log_path):
            shutil.copy2(src_log_path, self.complete_log_save_path)

    def model_vote(self, candidates, vote_logger, sql_paths, search_directory, args, table_info, task):
        """
        Model-based vote.

        Args:
            candidates: List of sql filenames to vote on.
            vote_logger: Logger instance for vote logging.
            sql_paths: Dict mapping sql filename to csv filename.
            search_directory: Directory containing the sql/csv files.
            args: Argument namespace (requires args.generation_model, args.revote).
            table_info: Database schema string.
            task: User question string.

        Returns:
            True if a valid selection is made and saved, False on failure.
        """
        model_name = args.generation_model if args.generation_model else "gpt-4.1"
        chat_session = GPTChat(model_name)
        chat_session.init_messages()
        
        prompt = self.prompt_class.get_model_vote_prompt(task, table_info, candidates, search_directory, sql_paths)
        if prompt is None:
            vote_logger.info(f"[Model Vote] No valid SQL files found.")
            return False

        max_try = 3
        response = None
        try:
            vote_logger.info(f"[Model Vote] Prompt: {prompt}")
            response = chat_session.get_model_response(prompt, code_format="plaintext", tag="model_vote")
        except Exception as e:
            vote_logger.error(f"[Model Vote] API call failed: {str(e)[:500]}")
            return False
        
        selected_sql_name = None
        retry_tag = False
        while max_try > 0:
            if retry_tag:
                chat_session.messages = chat_session.messages[:-3]
                chat_session.messages.append({"role": "assistant", "content": response[0]})
                retry_tag = False

            if not response or not isinstance(response, list):
                try:
                    response = chat_session.get_model_response("Please output the name of sql in ```plaintext\nxxx.sql``` format. Remember to include 'plaintext'.", code_format="plaintext", tag="model_vote_format_retry")
                    vote_logger.info(f"[Model Vote Format Retry] Response: {response}")
                except Exception as e:
                    vote_logger.error(f"[Model Vote Format Retry] API call failed: {str(e)[:500]}")
                    break
            elif not response[0].endswith(".sql"):
                # Try to fix the suffix
                candidate_name = response[0].strip() + ".sql"
                # Check if the fixed name exists in the directory
                if os.path.exists(os.path.join(search_directory, candidate_name)):
                    selected_sql_name = candidate_name
                    break
                else:
                    vote_logger.info(f"Invalid response: {response}, response[0]: {response[0]}")
                    try:
                        response = chat_session.get_model_response("The sql file does not exist. Please output the name of sql in ```plaintext\nxxx.sql``` format. Remember to include 'plaintext'.", code_format="plaintext", tag="model_vote_file_not_found_retry")
                    except Exception as e:
                        vote_logger.error(f"[Model Vote File Not Found Retry] API call failed: {str(e)[:500]}")
                        break
            else:
                # Format is correct, use directly
                selected_sql_name = response[0].strip()
                break
            max_try -= 1
            retry_tag = True
        
        # If no valid filename was obtained after retries
        if not selected_sql_name or not os.path.exists(os.path.join(search_directory, selected_sql_name)):
            vote_logger.error(f"[Model Vote] No valid SQL file selected.")
            return False

        selected_csv_name = selected_sql_name.replace(".sql", ".csv")
        shutil.copy2(os.path.join(search_directory, selected_csv_name), self.complete_csv_save_path)
        shutil.copy2(os.path.join(search_directory, selected_sql_name), self.complete_sql_save_path)
            
        vote_logger.info(f"Model Vote Success: {selected_sql_name}")
        return True

    def vote_result(self, search_directory, vote_logger, args, sql_paths, table_info, task):
        """
        Perform majority voting over all sampled SQL results.

        Args:
            search_directory: Directory containing the sql/csv files.
            vote_logger: Logger instance for vote logging.
            args: Argument namespace (requires args.revote, args.generation_model).
            sql_paths: Dict mapping sql filename to csv filename.
            table_info: Database schema string.
            task: User question string.
        """
        if os.path.exists(self.complete_sql_save_path) and not args.revote:
            return

        # Phase 1: Load all valid results
        valid_dfs = {}
        valid_sql_names = []

        for sql_name, csv_name in sql_paths.items():
            full_csv_path = os.path.join(search_directory, csv_name)
            if os.path.exists(full_csv_path):
                try:
                    df = pd.read_csv(full_csv_path, low_memory=False)
                    if is_valid_result(df):
                        valid_dfs[sql_name] = df
                        valid_sql_names.append(sql_name)
                except Exception:
                    continue

        if not valid_dfs:
            vote_logger.error(f"[Vote] No valid CSV results found to vote on. search_directory: {search_directory}, sql_paths: {sql_paths}")
            return

        # Phase 2: Result Clustering
        clusters = []

        for sql_file in valid_sql_names:
            current_df = valid_dfs[sql_file]
            found_group = False
            for group in clusters:
                representative_df = group['df']
                if current_df.shape != representative_df.shape:
                    continue
                if compare_pandas_table(current_df, representative_df, ignore_order=True):
                    group['files'].append(sql_file)
                    found_group = True
                    break
            if not found_group:
                clusters.append({'files': [sql_file], 'df': current_df})

        # Phase 3: Tally and Decision
        clusters.sort(key=lambda x: len(x['files']), reverse=True)
        vote_distribution = [len(c['files']) for c in clusters]
        vote_logger.info(f"[Majority Vote] Cluster distribution: {vote_distribution} (Total Valid: {len(valid_sql_names)})")

        final_winner = None
        candidates_for_model = []

        if len(clusters) == 1:
            final_winner = clusters[0]['files'][0]
            vote_logger.info(f"[Majority Vote] Unanimous result. Winner: {final_winner}")
        else:
            top_cluster = clusters[0]
            second_cluster = clusters[1]
            if len(top_cluster['files']) > len(second_cluster['files']):
                final_winner = top_cluster['files'][0]
                vote_logger.info(f"[Majority Vote] Clear majority found. Winner: {final_winner} with {len(top_cluster['files'])} votes.")
            else:
                max_votes = len(top_cluster['files'])
                tied_groups = [g for g in clusters if len(g['files']) == max_votes]
                candidates_for_model = [g['files'][0] for g in tied_groups]
                vote_logger.info(f"[Majority Vote] Tie detected among {len(tied_groups)} groups with {max_votes} votes each. Candidates: {candidates_for_model}")

        # Phase 4: Execute Final Action
        if final_winner:
            self.save_selected_result(final_winner, search_directory, sql_paths)
            return
        else:
            # Tie: invoke model to decide
            success = self.model_vote(candidates_for_model, vote_logger, sql_paths, search_directory, args, table_info, task)
            if success:
                return
            else:
                # Model failed: random fallback
                final_winner = random.choice(candidates_for_model)
                vote_logger.warning(f"[Random Fallback] Model vote failed. Randomly selected: {final_winner}")
                self.save_selected_result(final_winner, search_directory, sql_paths)
                return

    def planning_centric_workflow(self, args, logger, question, table_struct, table_info, csv_save_path, sql_save_path, messages_log_path, use_tips=True, evidence="", logical_plan="", selected_tips=""):
        """
        Planning-Centric Workflow:
        Phase 1 - Macro Planning: load preprocessed logical plan or generate on-the-fly with critic loop.
        Phase 2 - Micro Loop: [EXPLORE] -> [REFINE] -> [SQL] -> [CONFIRM], with token-aware context compression.

        Args:
            args: Argument namespace (requires args.generation_model, args.no_tips).
            logger: Logger instance.
            question: Natural language question.
            table_struct: Table structure substring extracted from table_info.
            table_info: Full database schema string.
            csv_save_path: Absolute path for saving CSV result.
            sql_save_path: Absolute path for saving SQL result.
            messages_log_path: Absolute path for saving messages log.
            use_tips: Whether to load and inject macro/micro tips.
            evidence: External knowledge string (optional).
            logical_plan: Preprocessed logical plan string (optional).
            selected_tips: Selected tips string for system prompt (optional).
        """
        # Setup paths
        strategy_save_path = sql_save_path.replace(".sql", ".strategy.txt")
        planning_log_path = sql_save_path.replace(".sql", ".planning.log")
        table_info_path = os.path.join(os.path.dirname(sql_save_path), "table_info.txt")

        if os.path.exists(planning_log_path):
            os.remove(planning_log_path)
        
        prefix = os.path.basename(sql_save_path)[0]
        if not prefix.isdigit() or prefix == '0':
            with open(table_info_path, "w", encoding="utf-8") as f:
                f.write(table_info)

        def log_step(phase, step_name, content):
            log_str = f"\n{'='*10} [{phase}] {step_name} {'='*10}\n{content}\n"
            with open(planning_log_path, "a", encoding="utf-8") as f:
                f.write(log_str)

        # Phase 1: Load Logical Plan (Preprocessed) or Generate On-the-fly
        logger.info(f"User Question: {question}")

        if logical_plan and logical_plan.strip():
            logger.info(">>> Using Preprocessed Logical Plan (Macro Planning Phase Skipped)")
            final_macro_plan = logical_plan
            log_step("Background", "User Question", question)
            log_step("Phase 1", "Preprocessed Logical Plan", final_macro_plan)
        else:
            # Generate macro plan on-the-fly
            logger.info(">>> No preprocessed logical plan found. Running Macro Planning on-the-fly.")
            self.chat_session.init_messages()

            macro_plan_prompt = self.prompt_class.get_macro_plan_prompt(question, table_info)

            if use_tips:
                macro_plan_tips = self.prompt_class.load_macro_tips()
                current_plan, current_tokens = self.chat_session.get_model_response_txt(macro_plan_tips, system_prompt=macro_plan_prompt, tag=f"{self.sql_id}_macro_planning_init", return_token_usage=True)
            else:
                current_plan, current_tokens = self.chat_session.get_model_response_txt(macro_plan_prompt, tag=f"{self.sql_id}_macro_planning_init", return_token_usage=True)

            log_step("Background", "User Question", question)
            log_step("Phase 1", "Initial Plan", current_plan)

            max_critic_iter = 5
            critic_count = 0
            final_macro_plan = current_plan
            is_confirmed = False

            critic_prompt_template = self.prompt_class.get_critic_prompt_for_macro_plan()
            feedback = critic_prompt_template
            while critic_count < max_critic_iter:
                try:
                    critic_response, current_tokens = self.chat_session.get_model_response_txt(feedback, tag=f"{self.sql_id}_macro_critic_{critic_count}", return_token_usage=True)
                except:
                    critic_response = self.chat_session.get_model_response_txt(feedback, tag=f"{self.sql_id}_macro_critic_{critic_count}")

                if "[CONFIRM]" in critic_response:
                    logger.info(f"[Phase 1] Plan Confirmed at iter {critic_count}:\n{final_macro_plan}")
                    is_confirmed = True
                    log_step("Phase 1", "Plan Confirmed", critic_response)
                    break
                elif "[REVISED]" in critic_response:
                    parts = critic_response.split("[REVISED]")
                    if len(parts) > 1:
                        final_macro_plan = parts[1].strip()
                        logger.info(f"[Phase 1] Plan Refined at iter {critic_count}")
                        log_step("Phase 1", f"Refined Plan (Iter {critic_count})", final_macro_plan)
                        feedback = f"Let's review this new version. Please output `[CONFIRM]` or `[REVISED]` to trigger your final response."
                    else:
                        feedback = "Critic said REVISED but format was wrong. Please output `[REVISED]` followed by the plan."
                else:
                    feedback = f"Invalid Response. Please output `[CONFIRM]` or `[REVISED]` to trigger your final response."
                logger.info(f"[Phase 1] Feedback: {feedback}")
                critic_count += 1

            if not is_confirmed:
                logger.warning(f"[Phase 1] Max critic iterations reached. Proceeding with latest plan:\n{final_macro_plan}")
                log_step("Phase 1", "Final Plan (Max Iter Reached)", final_macro_plan)

        # Phase 2: Micro Planning & Execution Loop
        logger.info(">>> Start Phase 2: Micro Planning & Execution")
        self.chat_session.init_messages()
        
        # Token usage tracking for Micro phase
        initial_micro_prompt = self.prompt_class.get_micro_plan_prompt(question, table_info, final_macro_plan, self.api)

        # Determine initial message setup
        if selected_tips and selected_tips.strip():
            logger.info("[Micro] Using system prompt with tips + simplified user prompt")
            system_prompt = self.prompt_class.get_system_prompt_with_tips(selected_tips)
            user_prompt = self.prompt_class.get_simplified_user_prompt(question, evidence, table_info, final_macro_plan)
            self.chat_session.init_system_prompt(system_prompt)
            initial_msg_obj = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            next_user_prompt = user_prompt
        elif use_tips:
            micro_plan_tips = self.prompt_class.load_micro_tips()
            self.chat_session.init_system_prompt(initial_micro_prompt)
            initial_msg_obj = [{"role": "system", "content": initial_micro_prompt}, {"role": "user", "content": micro_plan_tips}]
            next_user_prompt = micro_plan_tips
        else:
            initial_msg_obj = [{"role": "user", "content": initial_micro_prompt}]
            next_user_prompt = initial_micro_prompt

        # Variables
        final_blueprint = ""
        final_generated_sql = None
        max_micro_steps = 20
        sql_step_count = 0
        max_sql_num = 3
        explore_count = 0
        max_explore_num = 30
        prev_sql_position = -1

        # Token Management Constants
        MAX_CONTEXT_TOKENS = 56*1024
        WARN_THRESHOLD = 45*1024
        CRITICAL_THRESHOLD = 52*1024

        current_token_usage = 0
        exploration_results = []
        drop_invalid_response = False

        action_space = ['`[EXPLORE]`', '`[REFINE]`', '`[SQL]`', '`[CONFIRM]`']
        for i in range(max_micro_steps):
            # Inject token warning if near context limit
            token_warning = ""
            if current_token_usage > CRITICAL_THRESHOLD:
                token_warning = f"\n\n[SYSTEM CRITICAL]: Context usage is extremely high ({current_token_usage}/{MAX_CONTEXT_TOKENS}). You MUST stop exploring. Generate `[SQL]` immediately or `[CONFIRM]` if ready. Do NOT `[EXPLORE]`."
                logger.warning(f"[Micro] Critical Token Usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}")
            elif current_token_usage > WARN_THRESHOLD:
                token_warning = f"\n\n[SYSTEM WARNING]: Context usage is high ({current_token_usage}/{MAX_CONTEXT_TOKENS}). Please wrap up exploration and generate `[SQL]` soon."
                logger.info(f"[Micro] High Token Usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}")
            
            # Append warning to the prompt
            actual_prompt = next_user_prompt + token_warning
            actual_prompt = f"[Token Usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] {actual_prompt}"
            action_list_str = ", ".join(action_space[:-1]) + f', or {action_space[-1]}'
            actual_prompt += (
                f"\n\nFORMAT REMINDER\n"
                f"You MUST output one of the action tags to trigger your final response, i.e., Output {action_list_str} per turn BEFORE your final response. Try to be concise and clear in your final response by dropping redundant content."
            )

            if i > 0:
                log_step("Phase 2", f"Feedback Step {i-1}", actual_prompt)

            # Call Model
            max_attemps = 3
            while max_attemps > 0:
                try:
                    response, current_token_usage = self.chat_session.get_model_response_txt(actual_prompt, tag=f"{self.sql_id}_micro_step_{i}", return_token_usage=True)
                    if response is not None:
                        break
                except Exception as e:
                    response = None
                    logger.error(f"[Micro] API Error at step {i}-{max_attemps}: {e}")
                max_attemps -= 1

            log_step("Phase 2", f"Action Step {i} (Tokens: {current_token_usage}/{MAX_CONTEXT_TOKENS})", response)
            if response is None:
                logger.error(f"[Micro] API Error at step {i}. Exiting loop.")
                break

            if drop_invalid_response:
                self.chat_session.messages = self.chat_session.messages[:-3]
                self.chat_session.messages.append({"role": "assistant", "content": response})
                drop_invalid_response = False

            # Emergency Brake
            if current_token_usage > MAX_CONTEXT_TOKENS:
                logger.error("[Micro] Max context window exceeded. Breaking loop.")
                break

            # Parse action tags from response
            def extract_sql_content(full_response):
                sql_tag_code_block = re.search(r'\[SQL\].*?```(?:sql)?\s*(.*?)\s*```', full_response, re.DOTALL | re.IGNORECASE)
                if sql_tag_code_block:
                    return sql_tag_code_block.group(1).strip()
                standalone_code_block = re.search(r'```(?:sql)?\s*(.*?)\s*```', full_response, re.DOTALL | re.IGNORECASE)
                if standalone_code_block:
                    return standalone_code_block.group(1).strip()
                return None

            clean_response = response.replace("```sql", "```").replace("```", "")

            tag_pattern = r'(?:\[[A-Z]+\]|$)'
            confirm_match = re.search(r'\[CONFIRM\]\s*(.*?)' + tag_pattern, clean_response, re.DOTALL | re.IGNORECASE)
            explore_matches = list(re.finditer(r'\[EXPLORE\]\s*(.*?)(?=' + tag_pattern + ')', clean_response, re.DOTALL | re.IGNORECASE))
            explore_match = explore_matches[-1] if explore_matches else None
            refine_match = re.search(r'\[REFINE\]\s*(.*?)' + tag_pattern, clean_response, re.DOTALL | re.IGNORECASE)
            has_sql_tag = re.search(r'\[SQL\]', response, re.IGNORECASE)

            # Handle action
            if confirm_match:
                sql_step_count = 0
                explore_count = 0
                if final_generated_sql is None:
                    next_user_prompt = "[System Feedback]: You cannot [CONFIRM] yet. Please generate [SQL] first and verify it executes successfully."
                    logger.warning(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] Attempted to CONFIRM without SQL.")
                else:
                    final_blueprint = confirm_match.group(1).strip()
                    logger.info(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] Blueprint Confirmed.")
                    log_step("Phase 2", "Process Completed", "Final SQL and Plan Confirmed.")
                    break 
            
            elif has_sql_tag:
                sql_step_count += 1
                explore_count = 0
                current_sql = extract_sql_content(response)

                if not current_sql:
                    next_user_prompt = "[System Feedback]: No SQL found in [SQL] tag. Please wrap your code in ```sql ... ```."
                    logger.warning(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] No SQL found in [SQL] tag.")
                else:
                    try:
                        candidates = split_sql(current_sql)
                        if candidates: current_sql = candidates[0]
                    except: pass
                    current_sql = current_sql.replace("```", "").strip()

                    logger.info(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] Testing Generated SQL:\n{current_sql}")

                    exec_result = "Unknown Error"
                    row_count = -1
                    res_preview = ""

                    try:
                        exec_result, row_count = self.sql_env.execute_sql_api(
                            current_sql, self.sql_id, self.db_id, csv_save_path, api=self.api,
                            sqlite_path=None,
                            return_row_num=True
                        )
                    except Exception as e:
                        exec_result = f"System Exception: {str(e)}"

                    if exec_result == '0':
                        final_generated_sql = current_sql
                        try:
                            with open(csv_save_path, 'r', encoding='utf-8') as f:
                                res_preview = f.read(500)
                        except:
                            res_preview = "Data saved."

                        next_user_prompt = (
                            f"[System Feedback]: **SQL Execution SUCCESS**\n"
                            f"- Row Count: {row_count}\n"
                            f"- Result Preview:\n{res_preview}\n\n"
                            "**Decision Time**:\n"
                            "1. If the result looks correct, [CONFIRM] <Summary>.\n"
                            "2. If rows are missing (e.g. over-filtering), use [REFINE] to fix logic."
                        )
                        logger.info(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] SQL Success. Rows: {row_count}")
                    else:
                        if sql_step_count >= max_sql_num:
                            action = "You have tried too many times. Try to [EXPLORE] simpler queries first or use [REFINE] to fix logic."
                        else:
                            action = "Read the error carefully. Check the 'REFERENCE MANUAL' for syntax rules (e.g., column quoting, date formats) if relevant."
                        next_user_prompt = (
                            f"[System Feedback]: **SQL Execution FAILED**\n"
                            f"Error Message: {str(exec_result)}\n\n"
                            f"{action}"
                        )
                        logger.warning(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] SQL Failed: {str(exec_result)}")

                    # drop prev sql
                    if prev_sql_position != -1:
                        self.chat_session.messages = self.chat_session.messages[:prev_sql_position] + self.chat_session.messages[prev_sql_position + 2:]
                        prev_sql_position = len(self.chat_session.messages) - 1 # mark assistant message

            elif explore_match:
                sql_step_count = 0
                if current_token_usage > CRITICAL_THRESHOLD:
                    next_user_prompt = "[System Feedback]: Context limit reached. Please do NOT explore."
                else:
                    raw_sql_content = explore_match.group(1).strip()
                    # Normalize "; --" to ";\n--" to avoid sqlparse merging statements
                    raw_sql_content = re.sub(r';[ \t]*(?=--)', ';\n', raw_sql_content)
                    try:
                        initial_sqls = split_sql(raw_sql_content)
                    except:
                        initial_sqls = [raw_sql_content]

                    # Secondary forced split for cases sqlparse fails to separate
                    sqls_to_run = []
                    for stmt in initial_sqls:
                        stmt = stmt.strip()
                        if not stmt: continue
                        if re.search(r';\s*(?:--|SELECT|WITH)', stmt, re.IGNORECASE):
                            parts = [p.strip() for p in re.split(r';\s*(?=(?:--|SELECT|WITH))', stmt, flags=re.IGNORECASE) if p.strip()]
                            sqls_to_run.extend(parts)
                        else:
                            sqls_to_run.append(stmt)

                    logger.info(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] Batch Exploring: {len(sqls_to_run)} queries.")
                    
                    if len(sqls_to_run) == 0:
                        next_user_prompt = "[System Feedback]: No valid SQL found in [EXPLORE] tag. The output format should be `[EXPLORE]\n-- <Purpose>\n<SQL Query>;\n...`."
                        logger.warning(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] No valid SQL found in [EXPLORE] tag.")
                        continue
                    
                    def parse_desc_and_sql(stmt):
                        """Separate leading comment lines (description) from SQL lines."""
                        lines = stmt.strip().split('\n')
                        desc_lines = []
                        sql_lines = []
                        for line in lines:
                            stripped = line.strip()
                            if stripped.startswith('--'):
                                desc_lines.append(stripped.lstrip('-').strip())
                            else:
                                sql_lines.append(line)
                        return " ".join(desc_lines).strip(), "\n".join(sql_lines).strip()

                    def execute_single_sql(idx, single_sql):
                        """Execute one exploration SQL and return formatted result string."""
                        single_sql = single_sql.strip()
                        if not single_sql:
                            return idx, None
                        description, executable_sql = parse_desc_and_sql(single_sql)
                        if not description:
                            description = "No description provided."
                        if not executable_sql:
                            return idx, None
                        try:
                            res, r_num = self.sql_env.execute_sql_api(
                                executable_sql, self.sql_id, self.db_id, api=self.api,
                                sqlite_path=None,
                                return_row_num=True
                            )
                            res_str = str(res)
                            trunc_info = f"...(truncated, {r_num} rows in total)" if r_num != -1 else "..."
                            if len(res_str) > 400: res_str = res_str[:400] + trunc_info
                            result_str = (
                                f"Query {idx+1}:\n"
                                f"Purpose: {description}\n"
                                f"SQL: {executable_sql}\n"
                                f"Result: {res_str}\n\n"
                            )
                            return idx, result_str
                        except Exception as e:
                            result_str = (
                                f"Query {idx+1}:\n"
                                f"Purpose: {description}\n"
                                f"SQL: {executable_sql}\n"
                                f"Error: {str(e)}\n\n"
                            )
                            return idx, result_str

                    batch_results_str = ""
                    st_time = time.time()
                    results_dict = {}
                    with ThreadPoolExecutor(max_workers=min(len(sqls_to_run), 4)) as executor:
                        future_to_idx = {
                            executor.submit(execute_single_sql, idx, single_sql): idx
                            for idx, single_sql in enumerate(sqls_to_run)
                        }
                        for future in as_completed(future_to_idx):
                            idx, result_str = future.result()
                            if result_str:
                                results_dict[idx] = result_str
                    
                    # Assemble result string in index order
                    for idx in sorted(results_dict.keys()):
                        batch_results_str += results_dict[idx]
                    
                    end_time = time.time()
                    exploration_results.append(f"--- Exploration Round {i} ---\n{batch_results_str}")
                    logger.info(f"[Micro] Execution Time: {end_time - st_time} seconds")
                    logger.info(f"[Micro] Exploration Results:\n{batch_results_str}")
                    explore_count += len(sqls_to_run)
                    # Dynamic Feedback: Encourage Action
                    next_user_prompt = f"[System Feedback]: Batch Exploration Results:\n{batch_results_str}\n"
                    if explore_count >= max_explore_num:
                        next_user_prompt += "\nURGENT: You have explored too many times. Please use [REFINE] to update the blueprint first."
                    else:
                        next_user_prompt += (
                            "Analyze these results. \n"
                            "- If the results address some of your questions, use `[REFINE]` to update the blueprint.\n"
                            "- If not, use `[EXPLORE]` to explore more details."
                        )

            elif refine_match:
                sql_step_count = 0
                explore_count = 0
                refined_content = refine_match.group(1).strip()
                logger.info(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] Refined Logic Recorded & Context Compressed:\n{refined_content}")
                log_step("Phase 2", "Refinement (Context Compressed)", refined_content)

                # Context Compression: aggregate exploration history + latest plan into one synthetic message
                aggregated_evidence = "".join(exploration_results) if exploration_results else "No SQL exploration performed yet."
                synthetic_response = (
                    f"*** AGGREGATED EXPLORATION HISTORY (Evidence) ***\n"
                    f"{aggregated_evidence}\n\n"
                    f"*** LATEST REFINED PLAN ***\n"
                    f"{refined_content}"
                )
                summary_msg = {"role": "assistant", "content": synthetic_response}
                self.chat_session.messages = initial_msg_obj + [summary_msg]
                prev_sql_position = -1

                next_user_prompt = (
                    "[System Feedback]: Next Step Strategy:\n"
                    "1. Based on your summary, if you still have 'Pending Issues/Verifications', use `[EXPLORE]` to explore more details.\n"
                    "If you have verified all details, please generate `[SQL]` to test it now."
                )
            
            else:
                drop_invalid_response = True
                next_user_prompt = "[System Feedback]: INVALID FORMAT. You MUST use one of the tags: [EXPLORE], [REFINE], [SQL], or [CONFIRM] to trigger your action."
                logger.warning(f"[Micro] [token usage: {current_token_usage}/{MAX_CONTEXT_TOKENS}] Invalid tag:\n{response}")

            # Hard Limit Check
            if i >= max_micro_steps - 5 and not final_generated_sql:
                next_user_prompt += "\n**URGENT**: You are running out of steps. Please generate [SQL] as soon as possible."

        # Final Save
        if final_generated_sql:
            with open(sql_save_path, "w") as f:
                f.write(final_generated_sql)
            logger.info(f"Final SQL saved to {sql_save_path}")
            with open(strategy_save_path, "w", encoding="utf-8") as f:
                f.write(f"TASK: {question}\n\nMACRO PLAN: {final_macro_plan}\n\nFINAL PLAN: {final_blueprint if final_blueprint else 'Context limit reached, using best SQL.'}")
            # Re-execute to ensure csv_save_path content matches the final SQL
            try:
                self.sql_env.execute_sql_api(
                    final_generated_sql, self.sql_id, self.db_id, csv_save_path, api=self.api,
                    sqlite_path=None, return_row_num=False
                )
            except:
                pass
        else:
            logger.error("[Workflow] Failed to generate a valid SQL after all steps.")

        self._save_messages_to_log(messages_log_path)
