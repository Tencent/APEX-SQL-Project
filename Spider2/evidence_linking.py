import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
import threading
from typing import List, Set, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from chat import GPTChat
from tqdm import tqdm

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

def extract_relevant_external_knowledge(
    query: str, 
    knowledge_file_name: str, 
    knowledge_content: str, 
    model_name: str = "deepseek-v3.2",
    merge_model_name: str = "deepseek-v3.2",
    n_rounds: int = 3
) -> str:
    """
    Extracts relevant content using an Ensemble approach (N-Pass + Aggregation).
    
    Phase 1: Generate N drafts with high temperature (0.8) to maximize coverage.
    Phase 2: Aggregate drafts into a master version, prioritizing the UNION of information
             and correcting errors using the original text.
    """
    
    if not knowledge_content or not knowledge_content.strip():
        return ""
    if len(knowledge_content) < 1000:
        return knowledge_content

    # Phase 1: Generate N Drafts with high temperature for diverse coverage
    extraction_prompt = (
        "You are an expert Data Analyst Assistant supporting a Text-to-SQL system.\n"
        "We have a User Query and an External Knowledge Document (Markdown format) that contains business rules, calculation logic, or data dictionary definitions.\n"
        "Your task is to **extract** every piece of information from the document that is relevant to the User Query.\n\n"

        "### Input Information\n"
        f"- **User Query**: \"{query}\"\n"
        f"- **Knowledge File Name**: \"{knowledge_file_name}\"\n"
        f"- **Original Knowledge Content**:\n```markdown\n{knowledge_content}\n```\n\n"

        "### Extraction Instructions (CRITICAL)\n"
        "1. **Goal: High Recall (Better Safe Than Sorry).**\n"
        "   - If any section, paragraph, definition, description, entity code, formula, or table row is **potentially** related to the entities, metrics, conditions, constraints, or logic in the query (even slightly), **KEEP IT**.\n"
        "   - Do NOT try to be concise. We prefer extra context over missing information.\n"
        "   - Only remove content that is obviously and strictly irrelevant (e.g., legacy codes not mentioned, definitions of completely unrelated departments).\n"
        "2. **Maintain Context & Integrity.**\n"
        "   - Do NOT pick out single words or fragmented sentences.\n"
        "   - Keep entire paragraphs, list items, or table rows to ensure the context remains readable and authentic.\n"
        "   - If a calculation rule depends on previous lines (like a variable definition), include those lines too.\n"
        "3. **Do Not Rewrite.**\n"
        "   - Do NOT summarize, paraphrase, or change the original text. **Copy and paste** the relevant sections exactly as they appear in the source.\n\n"

        "### Output\n"
        "Output ONLY the extracted markdown content below, without any introductory or concluding text.\n"
    )

    drafts = []
    for i in range(n_rounds):
        try:
            client = GPTChat(model=model_name, temperature=0.8)
            client.init_messages()
            resp = client.get_model_response_txt(extraction_prompt, tag=f"knowledge_extract_pass_{i}")
            cleaned = _clean_markdown_response(resp)
            if cleaned:
                drafts.append(cleaned)
        except Exception as e:
            logging.error(f"Error during draft generation round {i+1}/{n_rounds}: {e}")

    if not drafts:
        raise ValueError("All extraction rounds failed")
    if len(drafts) == 1:
        return drafts[0]

    # Phase 2: Aggregate drafts into a master version
    formatted_drafts = "\n\n".join([f"--- DRAFT VERSION {i+1} ---\n{draft}" for i, draft in enumerate(drafts)])
    n_drafts = len(drafts)

    aggregation_prompt = (
        "You are a Lead Data Architect responsible for quality assurance in a Text-to-SQL pipeline.\n"
        f"**Context:** We are processing a User Query. I instructed {n_drafts} different junior analysts to extract relevant information from a master Knowledge Document. "
        f"They have provided {n_drafts} different Draft Versions. Some drafts might be missing information, while others might contain hallucinations or broken formatting.\n"
        "**Your Task:** Consolidate these drafts into a single, perfect **Master Version** that contains all the relevant information for the SQL query.\n\n"

        f"### User Query: \"{query}\"\n\n"
        
        f"### Original Knowledge Document (Ground Truth):\n```markdown\n{knowledge_content}\n```\n\n"
        
        f"### Draft Versions to Merge:\n{formatted_drafts}\n\n"

        "### Merge Instructions (CRITICAL)\n"
        "1. **Strategy: Union of Information (Maximize Recall).**\n"
        "   - Compare all drafts. If Draft 1 includes a relevant part that Draft 2 missed, **INCLUDE IT** in the Master Version if it is relevant to the query.\n"
        "   - Remember that the drafts are not perfect. If any section, paragraph, definition, description, entity code, formula, or table row in the Original Knowledge Document is **potentially** related to the entities, metrics, conditions, constraints, or logic in the query (even slightly), **KEEP IT**.\n"
        "   - **Copy and paste** these relevant sections exactly as they appear in the source.\n"
        "2. **Verify against Ground Truth.**\n"
        "   - **Do not trust the drafts blindly.** Always verify the text against the **Original Knowledge Document** provided above.\n"
        "   - Fix any hallucinations, typos, or markdown formatting errors introduced by the drafts.\n"
        "   - Ensure that codes, IDs, and formulas are exactly identical to the Original Document.\n"
        "3. **Deduplicate & Organize.**\n"
        "   - Remove redundant repetitions.\n"
        "   - Ensure the final output is clean, valid Markdown.\n\n"

        "### Output\n"
        "Output ONLY the final merged Master Version in Markdown, without any introductory text.\n"
    )

    try:
        client = GPTChat(model=merge_model_name, temperature=0.2)
        client.init_messages()
        final_resp = client.get_model_response_txt(aggregation_prompt, tag="knowledge_aggregation")
        return _clean_markdown_response(final_resp)
    except Exception as e:
        logging.error(f"Error during aggregation: {e}")
        return max(drafts, key=len)

def _clean_markdown_response(text: str) -> str:
    """Strip markdown code block fences from LLM response."""
    cleaned = text.strip()
    if cleaned.startswith("```markdown"):
        cleaned = cleaned.replace("```markdown", "", 1)
    elif cleaned.startswith("```"):
        cleaned = cleaned.replace("```", "", 1)
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()

def load_processed_ids(output_path: str) -> Set[str]:
    """Reads the output file and returns a set of instance_ids that are already processed."""
    processed_ids = set()
    if not os.path.exists(output_path):
        return processed_ids
    
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if "instance_id" in data:
                    processed_ids.add(data["instance_id"])
            except json.JSONDecodeError:
                continue
    return processed_ids

def process_single_item(
    item_data: Tuple[int, str],
    processed_ids: Set[str],
    processed_ids_lock: threading.Lock,
    evidence_dir: str,
    model_name: str,
    merge_model_name: str,
    output_file_path: str,
    file_lock: threading.Lock,
    total_lines: int
) -> Optional[dict]:
    """
    Process a single data item: extract relevant external knowledge and write result.

    Args:
        item_data: Tuple of (line_index, raw_json_line).
        processed_ids: Shared set of already-processed instance IDs.
        processed_ids_lock: Lock for thread-safe access to processed_ids.
        evidence_dir: Directory containing evidence files.
        model_name: Model name for extraction.
        merge_model_name: Model name for aggregation.
        output_file_path: Path to the output JSONL file.
        file_lock: Lock for thread-safe file writes.
        total_lines: Total number of lines (for logging).

    Returns:
        Result dict, or None if already processed or an error occurred.
    """
    i, line = item_data
    try:
        data = json.loads(line)
        question_id = data.get("instance_id")

        with processed_ids_lock:
            if question_id in processed_ids:
                return None
            processed_ids.add(question_id)

        question = data.get("instruction")
        rel_evidence_path = data.get("external_knowledge")

        if not rel_evidence_path:
            logging.info(f"[{i+1}/{total_lines}] ID: {question_id} - No external knowledge. Writing directly.")
            output_item = {
                "instance_id": question_id,
                "instruction": question,
                "evidence": None,
                "original_evidence_path": None
            }
            with file_lock:
                with open(output_file_path, "a", encoding="utf-8") as f_out:
                    f_out.write(json.dumps(output_item, ensure_ascii=False) + "\n")
                    f_out.flush()
            return output_item

        full_evidence_path = os.path.join(evidence_dir, rel_evidence_path)
        if not os.path.exists(full_evidence_path):
            logging.error(f"Evidence file missing for {question_id}: {full_evidence_path}. Skipping.")
            with processed_ids_lock:
                processed_ids.discard(question_id)
            return None

        with open(full_evidence_path, "r", encoding="utf-8") as ef:
            evidence_content = ef.read()

        logging.info(f"[{i+1}/{total_lines}] ID: {question_id} - Extracting (N-Pass)...")

        try:
            extracted_evidence = extract_relevant_external_knowledge(
                query=question,
                knowledge_file_name=os.path.basename(full_evidence_path),
                knowledge_content=evidence_content,
                model_name=model_name,
                merge_model_name=merge_model_name,
                n_rounds=3
            )
        except Exception as extract_error:
            import traceback
            logging.error(f"Error in extract_relevant_external_knowledge for ID {question_id}: {extract_error}")
            logging.error(f"Error traceback:\n{traceback.format_exc()}")
            with processed_ids_lock:
                processed_ids.discard(question_id)
            return None

        output_item = {
            "instance_id": question_id,
            "instruction": question,
            "db_id": data.get("db_id"),
            "evidence": extracted_evidence,
            "original_evidence_path": rel_evidence_path,
            "compression": f'{len(evidence_content)} -> {len(extracted_evidence)}'
        }
        with file_lock:
            with open(output_file_path, "a", encoding="utf-8") as f_out:
                f_out.write(json.dumps(output_item, ensure_ascii=False) + "\n")
                f_out.flush()
        return output_item

    except json.JSONDecodeError:
        logging.error(f"JSON Decode Error on line {i+1}")
        return None
    except Exception as e:
        import traceback
        logging.error(f"Critical error processing ID {locals().get('question_id', 'Unknown')}: {e}")
        logging.error(f"Error traceback:\n{traceback.format_exc()}")
        question_id = locals().get('question_id')
        if question_id:
            with processed_ids_lock:
                processed_ids.discard(question_id)
        return None

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evidence Linking: extract relevant external knowledge for each question")
    parser.add_argument('--data_file_path', type=str, default='../spider2-snow/spider2-snow.jsonl',
                        help='Path to input JSONL file (e.g., spider2-snow.jsonl)')
    parser.add_argument('--output_file_path', type=str, default='../spider2-snow/spider2-snow_linked_evidence.jsonl',
                        help='Path to output JSONL file')
    parser.add_argument('--evidence_dir', type=str, default='../spider2-snow/resource/documents',
                        help='Directory containing evidence/document files')
    parser.add_argument('--model', type=str, default='gemini-2.5-pro',
                        help='Model name for extraction drafts')
    parser.add_argument('--merge_model', type=str, default='gemini-2.5-pro',
                        help='Model name for draft aggregation')
    parser.add_argument('--n_rounds', type=int, default=3,
                        help='Number of extraction draft rounds per item')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of parallel worker threads')
    args = parser.parse_args()

    if not os.path.exists(args.data_file_path):
        logging.error(f"Input file not found at {args.data_file_path}")
        exit(1)

    processed_ids = load_processed_ids(args.output_file_path)
    if len(processed_ids) > 0:
        logging.info(f"Found {len(processed_ids)} already processed examples. Resuming...")

    with open(args.data_file_path, "r", encoding="utf-8") as f_in:
        lines = f_in.readlines()
        total_lines = len(lines)

    file_lock = threading.Lock()
    processed_ids_lock = threading.Lock()
    tasks = [(i, line.strip()) for i, line in enumerate(lines) if line.strip()]

    max_workers = min(args.num_workers, len(tasks))
    logging.info(f"Starting multi-threaded processing with {max_workers} workers...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_item = {
            executor.submit(
                process_single_item,
                item_data=item_data,
                processed_ids=processed_ids,
                processed_ids_lock=processed_ids_lock,
                evidence_dir=args.evidence_dir,
                model_name=args.model,
                merge_model_name=args.merge_model,
                output_file_path=args.output_file_path,
                file_lock=file_lock,
                total_lines=total_lines
            ): item_data
            for item_data in tasks
        }
        with tqdm(total=len(future_to_item), desc="Processing Examples") as pbar:
            for future in as_completed(future_to_item):
                item_data = future_to_item[future]
                try:
                    future.result()
                except Exception as e:
                    i, line = item_data
                    logging.error(f"Unexpected error in thread for line {i+1}: {e}")
                pbar.update(1)

    logging.info(f"Processing complete. Results saved to {args.output_file_path}")


if __name__ == "__main__":
    main()
