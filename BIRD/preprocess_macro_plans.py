"""
Macro Plan Preprocessing Script for BIRD Dataset

This script processes queries in TWO stages:

STAGE 1: Logical Plan Generation
1. Loads logical plans from schema_linking_cache
2. Loads questions and evidence from dev.json
3. Refines plans by incorporating evidence and checking completeness
4. Samples N times with temperature 0.8
5. Integrates samples into final plan with temperature 0.2

STAGE 2: Output Column Generation
6. Generates output column specifications based on final plan
7. Uses similar question examples from BM25 retrieval as reference
8. Temperature 0.2 for deterministic output

9. Saves all results to ./data/logical_plans.json
"""

import os
import json
import argparse
import threading
import concurrent.futures
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tqdm import tqdm
from pathlib import Path
from chat import GPTChat
from utils import get_table_schema_info, load_table_names
from preprocess import generate_schema_prompt_for_case


def load_bm25_retrieval_results(bm25_results_path):
    """
    Load BM25 retrieval results.
    
    Args:
        bm25_results_path: Path to BM25 retrieval results JSON file
        
    Returns:
        dict: {question_id: retrieval_data}
    """
    if not os.path.exists(bm25_results_path):
        print(f"   Warning: BM25 retrieval results file not found: {bm25_results_path}")
        return {}
    
    try:
        with open(bm25_results_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Convert keys to int
        return {int(k): v for k, v in data.items()}
    except Exception as e:
        print(f"   Warning: Failed to load BM25 retrieval results: {e}")
        return {}


def load_schema_linking_cache(cache_dir):
    """
    Load all logical plans from schema_linking_cache files.
    
    Returns:
        dict: {question_id: logical_plan}
    """
    logical_plans = {}
    
    # Find all cache files
    cache_files = sorted([f for f in os.listdir(cache_dir) if f.startswith('schema_linking_cache_') and f.endswith('.json')])
    
    for cache_file in cache_files:
        cache_path = os.path.join(cache_dir, cache_file)
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache_data = json.load(f)
        
        # Extract question_id from filename (e.g., schema_linking_cache_0.json -> 0)
        question_id = int(cache_file.replace('schema_linking_cache_', '').replace('.json', ''))
        
        # Extract logical plan
        if 'logical_plan' in cache_data:
            logical_plans[question_id] = cache_data['logical_plan']
    
    return logical_plans


def load_questions_and_evidence(data_file_path, db_path, schema_linking_file):
    """
    Load questions, evidence, and DB information from dev.json.
    Generate filtered DB information using schema linking results.
    
    Returns:
        dict: {question_id: {'question': str, 'evidence': str, 'SQL': str, 'db_id': str, 'db_info': str}}
    """
    # Load questions
    with open(data_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Load schema linking results
    schema_linking_results = {}
    if schema_linking_file and os.path.exists(schema_linking_file):
        print(f"   Loading schema linking results from {schema_linking_file}...")
        with open(schema_linking_file, 'r', encoding='utf-8') as f:
            sl_data = json.load(f)
        
        # Handle both formats: list or dict
        if isinstance(sl_data, list):
            for item in sl_data:
                question_id = str(item.get("question_id"))
                schema_linking_results[question_id] = item
        elif isinstance(sl_data, dict):
            schema_linking_results = sl_data
        print(f"   Loaded {len(schema_linking_results)} schema linking results")
    
    questions_data = {}
    for idx, example in enumerate(data):
        question_id = example.get("question_id", idx)
        db_id = example.get('db_id', '')
        
        # Get schema linking result for this question
        sl_result = schema_linking_results.get(str(question_id))
        
        # Generate filtered DB information using schema linking
        db_info = generate_db_info_with_schema_linking(
            case=example,
            database_root_dir=db_path,
            schema_linking_result=sl_result
        )
        
        questions_data[question_id] = {
            'question': example['question'],
            'evidence': example.get('evidence', ''),
            'SQL': example.get('SQL', ''),
            'db_id': db_id,
            'db_info': db_info
        }
    
    return questions_data




def generate_db_info_with_schema_linking(
    case: dict,
    database_root_dir: str,
    schema_linking_result: dict = None
) -> str:
    """
    Generate filtered DB information using schema linking results.
    Uses generate_schema_prompt_for_case from preprocess.py.
    
    Returns:
        str: Filtered DB information with relevant tables and columns only
    """
    try:
        # Use the same function as preprocess.py
        db_info = generate_schema_prompt_for_case(
            case=case,
            database_root_dir=database_root_dir,
            schema_linking_result=schema_linking_result,
            use_short_description=True
        )
        
        # Remove the evidence section (we'll add it separately in the prompt)
        # The format is: "...\nExternal knowledge that might be helpful: ..."
        if "\nExternal knowledge that might be helpful:" in db_info:
            db_info = db_info.split("\nExternal knowledge that might be helpful:")[0]
        
        return db_info.strip()
    
    except Exception as e:
        print(f"Error generating DB info: {e}")
        return ""






def get_refine_plan_prompt(question, evidence, logical_plan, db_info):
    """
    Generate prompt for refining logical plan with evidence and DB information.
    Guide model to think about multiple implementation paths and keywords.
    
    Note: This focuses ONLY on logical plan, NOT on output columns.
    """
    evidence_section = ""
    if evidence and evidence.strip():
        evidence_section = (
            "\n*** EXTERNAL KNOWLEDGE (PRESERVE EXACTLY) ***\n"
            f"{evidence}\n"
            "*** END OF EXTERNAL KNOWLEDGE ***\n\n"
        )
    
    db_section = ""
    if db_info and db_info.strip():
        db_section = (
            "\n*** DATABASE INFORMATION ***\n"
            f"{db_info}\n"
            "*** END OF DATABASE INFORMATION ***\n\n"
        )
    
    prompt = (
        "You are refining a logical plan. For each step, think about:\n"
        "1. What information is needed\n"
        "2. Different ways to obtain it (direct access, join, calculation, etc.)\n"
        "3. Keywords that describe the operation\n\n"
        
        f"QUESTION: {question}\n\n"
        
        f"{evidence_section}"
        
        f"{db_section}"
        
        f"CURRENT PLAN:\n{logical_plan}\n\n"
        
        "YOUR TASK:\n"
        "Refine the plan by analyzing each step. For each step, provide:\n\n"
        
        "Step N: [Brief description]\n"
        "  - Info need: [What information is required]\n"
        "  - Possible paths: [List 2-3 ways to get this info, e.g., 'direct column X', 'join tables A-B', 'calculate using formula']\n"
        "  - Keywords: [table names, column names, operations like filter/join/aggregate, concepts]\n"
        "  - Evidence: [exact evidence text if applicable]\n\n"
        
        "EXAMPLE:\n"
        "Step 1: Filter for high schools\n"
        "  - Info need: Identify high school records\n"
        "  - Possible paths: 'school_type column', 'EILCode column', 'join with school_types table'\n"
        "  - Keywords: schools, school_type, EILCode, filter, high school\n"
        "  - Evidence: EILCode = 'HS' means high school\n\n"
        
        "Step 2: Calculate average score\n"
        "  - Info need: Average of scores\n"
        "  - Possible paths: 'AVG(score_column)', 'SUM/COUNT formula', 'pre-computed avg_score column'\n"
        "  - Keywords: scores, average, AVG, aggregate, calculation\n\n"
        
        "IMPORTANT:\n"
        "- Focus ONLY on the logical steps needed to answer the question\n"
        "- Do NOT specify output columns in this plan\n"
        "- Evidence: preserve EXACTLY (formulas, column names, values)\n"
        "- Paths: list alternatives naturally (don't force if only one way makes sense)\n"
        "- Keywords: comprehensive but relevant\n"
        "- Keep plan abstract (avoid specific table/column names unless from evidence)\n\n"

        "Now refine the plan:\n"
    )
    
    return prompt



def get_integration_prompt(question, evidence, samples, db_info):
    """
    Generate prompt for integrating multiple sampled plans into final plan.
    Now allows specific table/column names since DB info is provided in refine stage.
    
    Note: This focuses ONLY on logical plan, NOT on output columns.
    """
    evidence_section = ""
    if evidence and evidence.strip():
        evidence_section = (
            "\n*** IMPORTANT EXTERNAL KNOWLEDGE (MUST PRESERVE EXACTLY) ***\n"
            f"{evidence}\n"
            "**This knowledge is AUTHORITATIVE and must be preserved EXACTLY in the final plan.**\n"
            "*** END OF EXTERNAL KNOWLEDGE ***\n\n"
        )
    
    db_section = ""
    if db_info and db_info.strip():
        db_section = (
            "\n*** DATABASE INFORMATION ***\n"
            f"{db_info}\n"
            "*** END OF DATABASE INFORMATION ***\n\n"
        )

    samples_section = "\n".join([f"--- Sample {i+1} ---\n{sample}\n" for i, sample in enumerate(samples)])
    
    prompt = (
        "*** YOUR ROLE ***\n"
        "You are a Query Planning Expert. You have multiple sampled logical plans for the same question.\n"
        "Your job is to integrate them into a single, best logical plan.\n\n"
        
        f"*** USER QUESTION ***\n{question}\n\n"
        
        f"{evidence_section}"
        
        f"{db_section}"
        
        f"*** SAMPLED PLANS ***\n{samples_section}\n\n"
        
        "*** YOUR TASK ***\n"
        "Please think step by step. Analyze all sampled plans and create the BEST integrated plan by:\n\n"
        
        "1. **Identify Common Patterns**: What operations and paths appear in most/all samples?\n"
        "   - Look for consensus on table names, column names, join conditions\n"
        "   - These are likely correct and should be included\n\n"
        
        "2. **Evaluate Alternative Paths**: For each step, consider different implementation paths:\n"
        "   - Direct column access vs. join vs. calculation\n"
        "   - Keep alternative paths if they provide useful context\n\n"
        
        "3. **Incorporate Evidence EXACTLY**: Ensure external knowledge is properly reflected\n"
        "   - Preserve evidence EXACTLY (formulas, column names, values, operators)\n"
        "   - DO NOT rephrase evidence - use exact text\n\n"
        
        "4. **Check Completeness**: Ensure all necessary operations are present:\n"
        "   - Filtering, Joining, Aggregation, Sorting, Limiting, Multi-step logic\n"
        "   - If one sample has a critical step that others missed, include it\n\n"
        
        "*** CRITICAL REMINDERS ***\n"
        "- **Reasoning**: Think step by step about all possible paths\n"
        "- **Evidence**: Preserve EXACTLY (formulas, column names, values, operators)\n"
        "- **Specificity**: Use specific table/column names from samples (DB info was provided)\n"
        "- **Keywords**: Include comprehensive keywords for tip retrieval\n"
        "- **Simplicity**: Prefer simpler solutions when multiple paths exist\n"
        "- **Focus**: Focus ONLY on logical steps, do NOT specify output columns\n\n"
        
        "*** OUTPUT FORMAT ***\n"
        "Provide the final integrated logical plan with this structure:\n\n"
        "Step N: [Brief description]\n"
        "  - Info need: [What information is required]\n"
        "  - Possible paths: [List implementation paths from samples]\n"
        "  - Keywords: [comprehensive keywords for tip retrieval]\n"
        "  - Evidence: [exact evidence text if applicable]\n\n"
        "DO NOT output other content.\n"
    )
    
    return prompt



def get_output_column_prompt(question, evidence, similar_examples=None):
    """
    Generate prompt for determining output columns based on question and evidence.
    
    Args:
        question: User question
        evidence: External knowledge
        similar_examples: List of similar question examples from BM25 retrieval
    
    Returns:
        str: Prompt for output column generation
    """
    evidence_section = ""
    if evidence and evidence.strip():
        evidence_section = (
            "\n*** EXTERNAL KNOWLEDGE ***\n"
            f"{evidence}\n"
            "*** END OF EXTERNAL KNOWLEDGE ***\n\n"
        )
    
    # Add similar question examples (for guiding output column determination)
    similar_examples_section = ""
    if similar_examples and len(similar_examples) > 0:
        similar_examples_section = "\n*** SIMILAR QUESTION EXAMPLES (For Output Column Reference) ***\n"
        similar_examples_section += "Here are similar questions and their output columns to guide your output determination:\n\n"
        
        for i, example in enumerate(similar_examples[:3], 1):  # Show only first 3
            similar_examples_section += f"Example {i}:\n"
            similar_examples_section += f"  Question: {example['question']}\n"
            if example.get('evidence'):
                similar_examples_section += f"  Evidence: {example['evidence'][:100]}...\n"
            similar_examples_section += f"  Output Columns: {', '.join(example['column_names'])}\n"
            similar_examples_section += "\n"
        
        similar_examples_section += "*** END OF SIMILAR EXAMPLES ***\n\n"
    
    prompt = (
        "*** YOUR ROLE ***\n"
        "You are a Query Result Specification Expert. Given a user question,\n"
        "your job is to determine EXACTLY which columns should be returned in the query result.\n\n"
        
        f"*** USER QUESTION ***\n{question}\n\n"
        
        f"{evidence_section}"
        
        f"{similar_examples_section}"
        
        "*** YOUR TASK ***\n"
        "Analyze the question carefully and determine which columns should be returned:\n\n"
        
        "1. **Parse the Question**: What information does the user explicitly ask for?\n"
        "   - Look for phrases like 'List...', 'What are...', 'Show...', 'Return...'\n"
        "   - Identify requested attributes (names, IDs, scores, counts, dates, etc.)\n\n"
        
        "2. **Refer to Similar Examples**: Check the similar questions above\n"
        "   - Do they ask for similar information?\n"
        "   - What columns do they return?\n\n"
        
        "3. **Determine Order**: In what order should columns appear?\n"
        "   - Exactly follows the order mentioned in the question\n\n"
        
        "*** OUTPUT FORMAT ***\n"
        "Provide your answer in this exact format:\n\n"
        "Return: [column1], [column2], [column3], ...\n\n"
        
        "IMPORTANT:\n"
        "- Only list columns that should appear in the final result\n"
        "- Do NOT include columns used only for filtering or sorting\n"
        "- Maintain the correct order as mentioned in the question\n"
        "- Use SEMANTIC, human-readable names that describe the meaning, NOT SQL expressions\n"
        "  * Good: 'school_count', 'average_score', 'student_name', 'total_revenue'\n"
        "  * Bad:  'COUNT(school_id)', 'AVG(score)', 'T1.name', 'SUM(amount)'\n"
        "- The name should reflect what the value represents, not how it is computed\n\n"
        
        "Now determine the output columns:\n"
    )
    
    return prompt


def refine_plan_with_evidence(model, temperature, question, evidence, logical_plan, db_info):
    """
    Refine a logical plan by incorporating evidence, DB info, and checking completeness.
    
    Returns:
        str: Refined logical plan (without output column specification)
    """
    prompt = get_refine_plan_prompt(question, evidence, logical_plan, db_info)
    
    # Initialize chat session
    chat = GPTChat(model=model, temperature=temperature)
    chat.init_messages()
    
    # Get response
    response = chat.get_model_response_txt(prompt, tag="refine_plan")
    
    return response



def integrate_sampled_plans(model, temperature, question, evidence, samples, db_info):
    """
    Integrate multiple sampled plans into a final plan.
    
    Returns:
        str: Final integrated logical plan (without output column specification)
    """
    prompt = get_integration_prompt(question, evidence, samples, db_info)
    
    # Initialize chat session
    chat = GPTChat(model=model, temperature=temperature)
    chat.init_messages()
    
    # Get response
    response = chat.get_model_response_txt(prompt, tag="integrate_plans")
    
    return response


def generate_output_columns(model, temperature, question, evidence, similar_examples=None):
    """
    Generate output column specification based on question and evidence.
    
    Args:
        model: Model name to use
        temperature: Sampling temperature
        question: User question
        evidence: External knowledge
        similar_examples: List of similar question examples from BM25 retrieval
    
    Returns:
        str: Output column specification (e.g., "Return: col1, col2, col3")
    """
    prompt = get_output_column_prompt(question, evidence, similar_examples)
    
    # Initialize chat session
    chat = GPTChat(model=model, temperature=temperature)
    chat.init_messages()
    
    # Get response
    response = chat.get_model_response_txt(prompt, tag="output_columns")
    
    return response



def process_single_question(question_id, question, evidence, db_info, logical_plan, args, refined_plans, cache_lock, bm25_results=None):
    """
    Process a single question (thread-safe).
    
    This function now processes in TWO stages:
    1. Stage 1: Generate and integrate logical plans
    2. Stage 2: Generate output column specifications
    
    Args:
        question_id: Question ID
        question: Question text
        evidence: Evidence text
        db_info: Database information
        logical_plan: Original logical plan
        args: Command line arguments
        refined_plans: Shared dictionary for results (thread-safe with lock)
        cache_lock: Threading lock for cache operations
        bm25_results: BM25 retrieval results dictionary
    
    Returns:
        tuple: (question_id, result_dict) or (question_id, None) if error
    """
    try:
        # Get similar question examples (for Stage 2 output column generation)
        similar_examples = None
        if bm25_results and question_id in bm25_results:
            similar_examples = bm25_results[question_id].get('top_k_similar', [])
        
        # ========== STAGE 1: Generate Logical Plan ==========
        # Sample N times (focus on logical steps only)
        samples = []
        for i in range(args.num_samples):
            refined = refine_plan_with_evidence(
                args.model, 
                args.sample_temperature, 
                question, 
                evidence, 
                logical_plan,
                db_info
            )
            samples.append(refined)
        
        # Integrate samples into final logical plan
        final_plan = integrate_sampled_plans(
            args.model,
            args.integrate_temperature,
            question,
            evidence,
            samples,
            db_info
        )
        
        # ========== STAGE 2: Generate Output Columns ==========
        # Generate output column specification based on question and evidence only
        output_columns = generate_output_columns(
            args.model,
            args.output_temperature,
            question,
            evidence,
            similar_examples
        )
        
        result = {
            'question': question,
            'evidence': evidence,
            'original_plan': logical_plan,
            'samples': samples,
            'final_plan': final_plan,
            'output_columns': output_columns
        }
        
        # Thread-safe cache update
        with cache_lock:
            refined_plans[question_id] = result
            # Save to disk immediately (cache mechanism)
            try:
                os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
                with open(args.output_path, 'w', encoding='utf-8') as f:
                    json.dump(refined_plans, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"\n   Warning: Failed to save cache after question {question_id}: {e}")
        
        return (question_id, result)
    
    except Exception as e:
        print(f"\n   Error processing question {question_id}: {e}")
        # Keep original plan if refinement fails
        result = {
            'question': question,
            'evidence': evidence,
            'original_plan': logical_plan,
            'samples': [],
            'final_plan': logical_plan,
            'output_columns': ''
        }
        
        # Thread-safe cache update
        with cache_lock:
            refined_plans[question_id] = result
            try:
                os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
                with open(args.output_path, 'w', encoding='utf-8') as f:
                    json.dump(refined_plans, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"\n   Warning: Failed to save cache after question {question_id}: {e}")
        
        return (question_id, result)


def preprocess_macro_plans(args):
    """
    Main preprocessing function (multi-threaded version).
    """
    print("=" * 80)
    print("Macro Plan Preprocessing (Multi-threaded)")
    print("=" * 80)
    
    # Load data
    print("\n[1/6] Loading logical plans from schema_linking_cache...")
    logical_plans = load_schema_linking_cache(args.cache_dir)
    print(f"   Loaded {len(logical_plans)} logical plans")
    
    print("\n[2/6] Loading questions and evidence from dev.json...")
    questions_data = load_questions_and_evidence(args.data_file_path, args.db_path, args.schema_linking_file)
    print(f"   Loaded {len(questions_data)} questions")
    
    # Load BM25 retrieval results
    print(f"\n[3/6] Loading BM25 retrieval results from {args.bm25_results_path}...")
    bm25_results = load_bm25_retrieval_results(args.bm25_results_path)
    if bm25_results:
        print(f"   Loaded {len(bm25_results)} BM25 retrieval results")
    else:
        print(f"   No BM25 results loaded (similar examples will not be used)")
    
    # Load existing cache if available
    print(f"\n[4/6] Loading existing cache from {args.output_path}...")
    refined_plans = {}
    if os.path.exists(args.output_path):
        try:
            with open(args.output_path, 'r', encoding='utf-8') as f:
                refined_plans = json.load(f)
            # Convert string keys to int
            refined_plans = {int(k): v for k, v in refined_plans.items()}
            print(f"   Loaded {len(refined_plans)} cached plans")
        except Exception as e:
            print(f"   Warning: Failed to load cache: {e}")
            refined_plans = {}
    else:
        print(f"   No existing cache found, starting fresh")
    
    # Prepare tasks
    tasks = []
    for question_id in sorted(logical_plans.keys()):
        # Skip if already cached
        if question_id in refined_plans:
            continue
        
        if question_id not in questions_data:
            continue
        
        question = questions_data[question_id]['question']
        evidence = questions_data[question_id]['evidence']
        db_info = questions_data[question_id]['db_info']
        logical_plan = logical_plans[question_id]
        
        tasks.append((question_id, question, evidence, db_info, logical_plan))

    # Process statistics

    total_cases = len(logical_plans)
    cached_cases = len(refined_plans)
    remaining_cases = len(tasks)
    print(f"\n[5/6] Processing cases...")
    print(f"   Total: {total_cases}, Cached: {cached_cases}, Remaining: {remaining_cases}")
    print(f"   Using {args.num_workers} worker threads")
    
    if remaining_cases == 0:
        print("   All cases already cached, nothing to process.")
    else:
        # Thread-safe lock for cache operations
        cache_lock = threading.Lock()
        
        # Process with thread pool
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            # Submit all tasks
            futures = [
                executor.submit(
                    process_single_question,
                    question_id, question, evidence, db_info, logical_plan,
                    args, refined_plans, cache_lock, bm25_results
                )
                for question_id, question, evidence, db_info, logical_plan in tasks
            ]

            
            # Wait for completion with progress bar
            for future in tqdm(concurrent.futures.as_completed(futures), 
                             total=len(futures), 
                             desc="Refining plans"):
                try:
                    question_id, result = future.result()
                except Exception as e:
                    print(f"\n   Thread execution error: {e}")
    
    # Final save
    print(f"\n[6/6] Final save to {args.output_path}...")
    try:
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    except:
        pass
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(refined_plans, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Preprocessing complete!")
    print(f"   Total processed: {len(refined_plans)} cases")
    print(f"   Output: {args.output_path}")
    print(f"\n💡 Note: Results are cached after each case. You can safely interrupt and resume.")




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess macro plans for BIRD dataset')
    parser.add_argument('--cache_dir', type=str, 
                        default='./schema_linking/deepseek-v3.2/cache/deepseek-v3.2/',
                        help='Directory containing schema_linking_cache files')
    parser.add_argument('--data_file_path', type=str, 
                        default='./data/dev.json',
                        help='Path to dev.json')
    parser.add_argument('--db_path', type=str,
                        default='./data/dev_databases/',
                        help='Path to database directory')
    parser.add_argument('--schema_linking_file', type=str,
                        default='./schema_linking/deepseek-v3.2/results_deepseek-v3.2.json',
                        help='Path to schema linking results JSON')
    parser.add_argument('--bm25_results_path', type=str,
                        default='./data/bm25_retrieval_results.json',
                        help='Path to BM25 retrieval results JSON')


    parser.add_argument('--output_path', type=str, 
                        default='./data/logical_plans.json',
                        help='Output path for refined logical plans')
    parser.add_argument('--model', type=str, 
                        required=True,
                        help='Model to use for refinement')
    parser.add_argument('--num_samples', type=int, default=2,
                        help='Number of samples to generate per case')

    parser.add_argument('--sample_temperature', type=float, default=0.8,
                        help='Temperature for sampling logical plans')
    parser.add_argument('--integrate_temperature', type=float, default=0.2,
                        help='Temperature for integrating logical plans')
    parser.add_argument('--output_temperature', type=float, default=0.2,
                        help='Temperature for generating output columns')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode (process only first 5 cases)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of worker threads for parallel processing')
    
    args = parser.parse_args()

    
    # Debug mode: limit to first 5 cases
    if args.debug:
        print("🐛 DEBUG MODE: Processing only first 5 cases")
    
    preprocess_macro_plans(args)
