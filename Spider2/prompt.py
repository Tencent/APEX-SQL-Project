import json, os

class Prompts:
    def __init__(self, macro_tips_path="./spider2-snow/macro_tips1.txt", micro_tips_path="./spider2-snow/micro_tips1.txt"):
        self.macro_tips_path = macro_tips_path
        self.micro_tips_path = micro_tips_path

    def get_macro_plan_prompt(self, question, table_info):
        macro_plan_prompt = (
            "*** CONTEXT & OBJECTIVE ***\n"
            "You are an expert Database Architect. We have a User Question and a Database Schema, and Your Goal is to create a High-Level Logical Plan to answer the question.\n"

            "*** INPUTS ***\n"
            f"Database Schema:\n{table_info}\nNote: External knowledge is for reference only; trust the actual DB content.\n\n"
            f"User Question: {question}\n\n"
            
            "**CRITICAL CONSTRAINT**: **Do NOT guess specific column names** (e.g., do not write `WHERE status_id = 1` if you are not sure). Keep the logic abstract (e.g., `Filter for completed status`).\n"
                        
            "Instructions:\n"
            "1. **Decomposition**: Break the query into logical steps (e.g., Filter -> Join -> Aggregate -> Sort).\n"
            
            "2. **Schema Grounding & Verification (Crucial)**: \n"
            "\t- Do NOT break sentences with verification tags. Finish your logical sentence first. At the end of the sentence (or as a sub-bullet), explicitly flag details that need database verification using `[VERIFY: ...]`.\n"
            "\t- **What to Verify**: You must identify and flag the following types of uncertainties:\n"
            "\t  a. **Semantic Mapping**: Which specific column and value represents a business term? (e.g., does 'completed' mean `status=1` or `status='Done'`?)\n"
            "\t  b. **Data Scope / Entity Isolation**: Does a table contain mixed data types? (e.g., a 'Metrics' table containing both Population and Income). You MUST plan to find the specific ID/Type for the requested data.\n"
            "\t  c. **Format & Consistency**: Are Join Keys consistent? (e.g., padding zeros). What is the specific Date/Time format? Are string values case-sensitive?\n"
            "\t  d. **Data Interpretation**: Are 'NULL' values meaningful (e.g., 'no end date' = 'active') or just missing data? Should lists be flattened?\n"
            "\t- Example: \"Filter the data to include only successful transactions. [VERIFY: Find the column representing 'status' and the value for 'success']\"\n"

            "3. **Strict Adherence**: Ensure every constraint in the question is represented in the logic.\n"
            "4. **Limit**: Try to limit the plan to 2-5 steps.\n"
            
            "Output the plan as a numbered list. Ensure every `[Please verify]` tag is a clear instruction for the executor."
        )
        return macro_plan_prompt

    def get_critic_prompt_for_macro_plan(self):
        critic_prompt = (
            "Please review the plan above critically.\n"
            "Critique Guidelines:\n"
            "1. **Verification Check (Crucial)**: \n"
            "   - Did the plan guess specific column names or values? It SHOULD NOT.\n"
            "   - Did it use `[VERIFY: ...]` tags for every uncertainty (e.g., column names, 'New York' format, MetricIDs)?\n"
            "2. **Data Scope Check**: \n"
            "   - If the plan uses a Fact/Event table, did it explicitly include a step to **filter** for the specific Metric or Event Type? (Missing this causes result explosion).\n"
            "3. **Logic & Boundaries**: Does the plan consider every situation in the Tips?\n"
            "4. **Completeness**: Did it cover all conditions in the User Question?\n\n"
            "Action Protocol:\n"
            "- If the plan is perfect (abstract, logical, and uses [VERIFY] tags), output `[CONFIRM]`.\n"
            "- If issues exist, output `[REVISED]` followed by the fully corrected plan."
        )
        return critic_prompt

    def load_macro_tips(self):
        with open(self.macro_tips_path, "r", encoding="utf-8") as f:
            return f.read()
    
    def load_micro_tips(self):
        with open(self.micro_tips_path, "r", encoding="utf-8") as f:
            return f.read()

    def get_system_prompt_with_tips(self, selected_tips_formatted):
        """
        Generate system prompt with behavior definitions and selected tips.
        New architecture: tips are placed in system prompt.

        Args:
            selected_tips_formatted: Formatted tips string (plain text from micro_tips1.txt)

        Returns:
            str: System prompt with tips
        """
        system_prompt = (
            "You are an expert SQL query generator. Your task is to convert natural language questions into SQL queries.\n\n"

            "# AVAILABLE ACTIONS\n\n"
            "**CRITICAL**: Always start your response with EXACTLY ONE action tag ([EXPLORE], [REFINE], [SQL], or [CONFIRM]) at the very beginning.\n\n"

            "## [EXPLORE]\n"
            "Execute SQL queries to explore database content and gather evidence.\n"
            "Use this when you need to:\n"
            "- Discover possible values in a column (e.g., DISTINCT values)\n"
            "- Verify data formats, casing, or patterns\n"
            "- Check relationships between tables\n"
            "- Gather sample data to understand the database\n\n"
            "**Format**: Start with [EXPLORE] tag, then write SQL queries with comments:\n"
            "```\n"
            "[EXPLORE]\n"
            "-- Purpose: Check available status values\n"
            "SELECT DISTINCT \"status\" FROM \"DB\".\"SCHEMA\".\"orders\" LIMIT 10;\n"
            "-- Purpose: Verify date format\n"
            "SELECT \"date_column\" FROM \"DB\".\"SCHEMA\".\"events\" LIMIT 5;\n"
            "```\n"
            "**Critical**: All identifiers (table/column names) MUST be enclosed in double quotes. "
            "Use Fully Qualified Names (`\"DB\".\"SCHEMA\".\"TABLE\"`). "
            "Unquoted identifiers will cause `invalid identifier` errors.\n"
            "**Important**: After exploration, use [REFINE] to analyze results before generating SQL.\n\n"

            "## [REFINE]\n"
            "Analyze exploration results, update your understanding, and plan the next steps.\n"
            "**Format**: Start with [REFINE] tag, then provide structured reasoning:\n"
            "```\n"
            "[REFINE]\n"
            "## Findings from Exploration:\n"
            "- [Summarize key discoveries]\n\n"
            "## Updated Understanding:\n"
            "- [How this changes your approach]\n\n"
            "## Query Plan:\n"
            "- [Step-by-step plan for the SQL query]\n\n"
            "## Next Action:\n"
            "- [EXPLORE more] OR [Generate SQL]\n"
            "```\n\n"

            "## [SQL]\n"
            "Generate the final SQL query when you are confident about the query logic.\n"
            "Format: `[SQL] ```sql\\n<Your SQL query>\\n```\n\n"

            "## [CONFIRM]\n"
            "Confirm the final result after SQL execution succeeds.\n"
            "Format: `[CONFIRM] <Brief description of what the query does>`\n\n"
        )

        # Add selected tips
        if selected_tips_formatted and selected_tips_formatted.strip():
            system_prompt += (
                "\n# REFERENCE MANUAL: DATABASE EXPLORATION & HANDLING STRATEGIES\n"
                f"{selected_tips_formatted}\n\n"
            )

        # Add critical rules
        system_prompt += (
            "# CRITICAL RULES\n\n"
            "**Identifier Precision**: Identifiers (table and column names) are likely Case-Sensitive. "
            "Always use double quotes (e.g., `\"Column\"`) and Fully Qualified Names (`\"DB\".\"SCHEMA\".\"TABLE\"`).\n\n"
            "**Logical Plan Fidelity**: Follow the provided Logical Plan closely. "
            "Resolve all [VERIFY] items via exploration before writing the final SQL.\n\n"
            "**No Hard-Coding**: Exploration is ONLY for verification. "
            "Do NOT hard-code specific values found during exploration. "
            "Use verified tables, columns, and logic to construct a DYNAMIC query.\n\n"
            "**Data Scope (Isolation)**: If a table contains mixed data types (e.g., a Fact table with a `Type` or `MetricID` column), "
            "you MUST filter for the specific subset required. Aggregating without filtering causes invalid results.\n\n"
            "**Set Logic**: Before joining, ask 'Are these events independent?' If yes, use `UNION ALL`. "
            "If strictly hierarchical, use `JOIN`. Check for data loss using `COUNT(*)`.\n\n"
        )

        return system_prompt

    def get_simplified_user_prompt(self, question, evidence, table_info, logical_plan=""):
        """
        Generate simplified user prompt with question, evidence, schema, and logical plan.
        New architecture: tips are in system prompt, user prompt is concise.

        Args:
            question: User question
            evidence: External knowledge (if any)
            table_info: Database schema information
            logical_plan: Preprocessed logical plan (if any)

        Returns:
            str: Simplified user prompt
        """
        prompt = f"# Question\n{question}\n\n"

        if evidence and evidence.strip():
            prompt += f"# Evidence\n{evidence}\n\n"

        prompt += f"# Schema\n{table_info}\n\n"

        if logical_plan and logical_plan.strip():
            prompt += (
                f"# Logical Plan\n"
                f"{logical_plan}\n\n"
                "Resolve all [VERIFY] items in this Logical Plan via [EXPLORE] before generating [SQL]. Do NOT jump directly to `[SQL]` with unverified assumptions."
            )

        else:
            prompt += "Generate SQL to answer the question. Start with [EXPLORE] to verify schema details before generating [SQL]."

        prompt += "\n Remember to respond with EXACTLY ONE action tag ([EXPLORE], [REFINE], [SQL], or [CONFIRM]) at the very beginning."
        return prompt

    def get_micro_plan_prompt(self, question, table_info, final_macro_plan, api):
        exploration_prompt = f"Write at most 10 {api} different SQL queries in format like:\n -- <Purpose>\n<SQL Query>;\n to have an understanding of values in related columns.\n"
        exploration_prompt += "Try to use DISTINCT and LIMIT. Do NOT guess values.\n"
        exploration_prompt += "Structure your query exactly like this (Newlines are required): `[EXPLORE]`\n--<Purpose 1>\n<SQL Query 1>;\n--<Purpose 2>\n<SQL Query 2>; ...\n"

        initial_micro_prompt = (
            "*** CONTEXT & OBJECTIVE ***\n"
            "You are an expert Database Architect & SQL Developer. We have a verified **Logical Plan**, and now you must **Ground** it to the schema and **Generate the Final SQL**.\n"
            "**CRITICAL**: You must resolve all details (Table/Column Names) via exploration before writing the final SQL. Try your best to follow the logical plan and explore the database to verify the details marked with [VERIFY].\n\n"

            "*** INPUTS ***\n"
            f"Schema: {table_info}\n\n"
            f"Question: {question}\n"
            f"Logical Plan: {final_macro_plan}\n"

            "*** CRITICAL RULES (General SQL Principles) ***:\n"
            "1. **Identifier Precision**: Identifiers (e.g., table and column names) are likely Case-Sensitive. Always use double quotes (e.g., `\"Column\"`). Use Fully Qualified Names (`\"DB\".\"SCHEMA\".\"TABLE\"`).\n"
            "2. **Data Scope (Isolation)**: If a table contains mixed data types (e.g., a Fact table with a `Type` or `ID` column), you MUST filter for the specific subset required. Aggregating without filtering causes invalid results.\n"
            "3. **Data Integrity (Aggregation vs Calculation)**:\n"
            "   - **For Aggregation** (Sum/Count): Do NOT filter NULLs blindly unless the Logical Plan asks to exclude them. Use `COALESCE(col, 0)` to preserve data.\n"
            "   - **For Ratios/Math**: If not specified in the plan, you MUST filter out rows where the denominator is 0 or NULL (`WHERE denom > 0`) to avoid errors and meaningless data.\n"
            "4. **Set Logic (Join vs Union)**: Before Joining, ask \"Are these events independent?\" If yes, use `UNION ALL`. If strictly hierarchical, use `JOIN`. Check for data loss using `COUNT(*)`.\n\n"
            "5. **JSON Handling**: Use `LATERAL FLATTEN` for arrays. Do NOT use complex subqueries inside filters if avoidable.\n\n"

            "*** ACTION PROTOCOL ***\n"
            "Output one and only one tag per turn:\n\n"

            "1. **[EXPLORE]**\n"
            "   Use this to resolve `[VERIFY]` items in the Logical Plan.\n"
            f"   {exploration_prompt}\n"

            "2. **[REFINE]**\n"
            "   Update your mental blueprint based on exploration results. \n"
            "   Format:\n"
            "   `[REFINE]`\n"
            "   `Evidence: The column for 'Status' is \"status_id\" and value '1' means 'Active' (Verified).`\n"
            "   `Updated Plan: Step 1: Filter table...`\n"
            "   **Constraint**: Must specify exact Table/Column identifiers and Filter Values.\n\n"

            "3. **[SQL]**\n"
            "   Generate the Final SQL. Use this ONLY after all details are resolved.\n"
            "   Format: `[SQL] ```sql <SQL Query Here> ``` `\n"
            "   **Best Practices**:\n"
            "      - Prefer Window Functions (`SUM() OVER`) over Self-Joins to avoid data loss.\n"
            "      - Avoid column aliases in the WHERE clause of the same level (e.g., `SELECT a AS b FROM t WHERE b > 0` is Invalid). Use a CTE or Subquery wrapper.\n"
            "      - Ensure the SQL is enclosed in ```sql ... ```.\n\n"

            "4. **[CONFIRM]**\n"
            "   Use this ONLY after `[SQL]` execution returns a satisfactory result (correct logic & reasonable row count).\n"
            "   Format: `[CONFIRM] <Final Plan Description>`\n\n"


            "*** INSTRUCTIONS ***\n"
            "1. **Priority**: Start by resolving the `[VERIFY]` placeholders in the Logical Plan.\n"
            "2. **Loop Strategy**: [EXPLORE] -> [REFINE] -> [SQL] -> Check Feedback -> [CONFIRM].\n"
            "3. **Self-Correction**: If [SQL] returns an error, use the error message to fix it in the next turn. Consult the 'REFERENCE MANUAL' in the next message.\n"
            "4. **Start**: Look at the first sub-problem / verification item. What is your first action?"
        )

        return initial_micro_prompt

    def get_model_vote_prompt(self, question, table_info, candidates, search_directory, sql_paths):
        """Generate voting prompt.
        Design:
        1. Background description (what we are doing)
        2. Provide the query
        3. Provide each candidate's strategy & SQL one by one
        4. Ask the model to compare and select the most logically rigorous one that fully satisfies the query requirements
        """
        def extract_strategy_from_planning_log(planning_log_path):
            """Extract the strategy section from planning.log.
            Extracts content between "========== [Phase 2] Refinement (Context Compressed) =========="
            and "========== [Phase 2] Feedback Step x ==========" (markers not included).
            """
            if not os.path.exists(planning_log_path):
                return None
            
            try:
                with open(planning_log_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Find the position of "========== [Phase 2] Refinement (Context Compressed) =========="
                start_marker = "========== [Phase 2] Refinement (Context Compressed) =========="
                start_idx = content.find(start_marker)
                
                if start_idx == -1:
                    return None
                
                # Start searching after start_marker (skip the marker itself)
                search_start = start_idx + len(start_marker)
                
                # Find the next "========== [Phase 2] Feedback Step" position
                import re
                feedback_pattern = r"========== \[Phase 2\] Feedback Step \d+ =========="
                match = re.search(feedback_pattern, content[search_start:])
                
                if match:
                    end_idx = search_start + match.start()
                    # Extract content (excluding markers) and strip leading/trailing whitespace
                    strategy = content[search_start:end_idx].strip()
                    return strategy
                else:
                    # # If no Feedback Step found, extract to end of file
                    # strategy = content[search_start:].strip()
                    # return strategy
                    return None
            except Exception as e:
                return None


        prompt = (
            "You are a Senior Data Architect acting as a Judge. You are provided with a User Question, the Database Schema, and several Candidate Solutions generated by an AI agent.\n"
            "Each candidate consists of:\n"
            "1. **The Execution Strategy**: The logic derived after exploring the database (identifying specific tables, columns, and values).\n"
            "2. **The Final SQL**: The query implementation (We have varified that the SQL is executable).\n\n"
            "**YOUR GOAL**: Identify the SINGLE best candidate that is most likely to execute correctly and return the accurate answer.\n\n"
        )
        
        # Insert Schema (important: Voter needs this to judge whether Entity Isolation is necessary)
        prompt += f"*** DATABASE SCHEMA ***\n{table_info}\n\n"
        prompt += f"*** USER QUESTION ***\n{question}\n\n"
        
        prompt += "*** CANDIDATES ***\n"
        
        valid_candidates = []
        for i, sql_file in enumerate(candidates):
            sql_path = os.path.join(search_directory, sql_file)
            if not os.path.exists(sql_path): continue
            
            # Extract Strategy
            log_name = sql_file.replace(".sql", ".planning.log")
            log_path = os.path.join(search_directory, log_name)
            strategy = extract_strategy_from_planning_log(log_path)
            
            # Read SQL
            try:
                with open(sql_path, 'r', encoding='utf-8') as f:
                    sql_content = f.read().strip()
            except: continue
            
            valid_candidates.append(sql_file)
            
            prompt += f"--- Candidate {i+1} (File: {sql_file}) ---\n"
            prompt += f"[Strategy/Plan]\n{strategy if strategy else '(Not Available)'}\n\n"
            prompt += f"[Final SQL]\n{sql_content}\n\n"

        if not valid_candidates:
            return None

        # --- 3. Core Evaluation Criteria (Methodology Guidance) ---
        prompt += (
            "="*30 + "\n"
            "*** EVALUATION CRITERIA (Prioritize in this order) ***\n\n"
            
            "1. **Specificity of Evidence (The \"Verified\" Test)**:\n"
            "   - **Favor** candidates where the Strategy explicitly lists *verified values* found during exploration (e.g., \"Verified MetricID is 'B01003_001E'\", \"Verified State is 'New York'\").\n"
            "   - **Reject** candidates with vague strategies (e.g., \"Filter by population metric\" without stating *which* metric ID).\n\n"
            
            "2. **Entity Isolation (The \"Explosion\" Test)**:\n"
            "   - Look at the Schema. If a table contains mixed data types (e.g., `MetricID`, `EventType`, `Year`), the SQL **MUST** filter for a specific value.\n"
            "   - **Reject** candidates that aggregate a Fact/Event table without a `WHERE` clause filtering for the specific metric/type (this leads to wrong sums).\n\n"
            
            "3. **Logic Robustness (The \"Safety\" Test)**:\n"
            "   - **Ratios**: The SQL should handle zero denominators (e.g., `WHERE denom > 0` or `NULLIF`).\n"
            "   - **Joins**: If the task involves multiple independent event tables (e.g., Sends, Opens), **Favor** candidates using `UNION ALL` or `FULL JOIN` strategies over simple `INNER/LEFT JOIN` which might lose data.\n\n"
            
            "4. **Consistency**:\n"
            "   - The SQL must strictly follow the Strategy. If the Strategy says \"Filter X\" but SQL does not, reject it.\n\n"
            
            "*** OUTPUT INSTRUCTION ***\n"
            "1. Analyze each candidate one by one based on the criteria above.\n"
            "2. Compare the candidates (both the strategy and the SQL) to point out if some of them miss necessary filters (Entity Isolation) or lacks specific verified details.\n"
            "3. Select the best candidate.\n"
            "4. Output the chosen file name in this format:\n"
            "```plaintext\nxxx.sql\n```\n"
        )
        
        return prompt
