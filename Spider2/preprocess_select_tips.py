#!/usr/bin/env python3
"""
Preprocess Selected Tips for APEX-SQL.

Rule-based tip selection using keyword matching against structured tips JSON.
This mirrors the BIRD approach but adapted for APEX-SQL's
Snowflake/BigQuery-focused tips.

Workflow:
1. Load structured tips from micro_tips_structured.json
2. Load questions from data file (jsonl)
3. Load logical plans from logical_plans.json
4. For each question: select relevant tips via keyword matching
5. Save results to selected_tips.json

Usage:
    python preprocess_select_tips.py \
        --data_file_path ../spider2-snow/spider2-snow_linked_evidence.jsonl \
        --logical_plans_path ./data/logical_plans.json \
        --micro_tips_path ../spider2-snow/micro_tips_structured.json \
        --output_path ./data/selected_tips.json
"""

import os
import json
import re
import argparse
from typing import List, Set


# ============================================================
# Tip Selection Logic
# ============================================================

def _appears_outside_verify(text: str, phrase: str) -> bool:
    """
    Return True if `phrase` appears in `text` at least once
    NOT inside a deepseek-r1 [verify: ...] annotation.

    deepseek-r1 plans frequently emit lines like:
        [verify: null handling when no rows match]
        [verify: tie-break behavior for equal values]
    These are boilerplate reminders, not actual SQL logic.
    We skip any occurrence where the 40-char prefix contains '[verify'.
    """
    for m in re.finditer(re.escape(phrase), text, re.IGNORECASE):
        prefix = text[max(0, m.start() - 40): m.start()]
        if '[verify' not in prefix:
            return True
    return False


def select_tips_rule_based(question: str, evidence: str, logical_plan: str) -> List[str]:
    """
    Select tips using deterministic keyword-based rules.

    Args:
        question: User question
        evidence: Evidence/external knowledge
        logical_plan: Logical plan (contains Keywords fields from preprocess_macro_plans)

    Returns:
        List of selected tip IDs (sorted)
    """
    # Universal tips always included
    UNIVERSAL_TIPS = [
        'TIP007',   # Case-insensitive string matching (always relevant for Snowflake)
        'TIP008',   # TRIM() for whitespace (always relevant for joins/filters)
    ]

    selected: Set[str] = set()

    q_lower = question.lower()
    e_lower = evidence.lower() if evidence else ""
    p_lower = logical_plan.lower() if logical_plan else ""

    # Extract keywords from logical plan (from preprocess_macro_plans output)
    # The plan contains lines like "  - Keywords: table names, column names, ..."
    plan_keywords: Set[str] = set()
    keyword_matches = re.findall(r'keywords?:\s*([^\n]+)', p_lower, re.IGNORECASE)
    for match in keyword_matches:
        kws = [k.strip() for k in match.split(',')]
        plan_keywords.update(kws)

    # Combine all text for matching
    all_text = f"{q_lower} {e_lower} {p_lower} {' '.join(plan_keywords)}"
    # question + evidence only (no plan) — for high-precision triggers
    qe_text = f"{q_lower} {e_lower}"

    # ========== TIP001: Safe Division ==========
    # Trigger on explicit division/ratio semantics in question or evidence
    # Avoid: 'per year', 'rate of change' (too generic in plans)
    if any(w in qe_text for w in ['ratio', 'divide', 'division', 'percentage', 'percent',
                                   'proportion', 'fraction', 'per capita', 'per user',
                                   'per visitor', 'per customer', 'per transaction',
                                   'as a percentage', 'as a fraction', 'out of total']):
        selected.add('TIP001')
    # Also trigger if evidence contains an explicit formula with /
    if evidence and re.search(r'formula|calculated as|=.*\/|\(.*-.*\).*\/|divided by', e_lower):
        selected.add('TIP001')
    # Trigger from plan only when explicit division keywords appear
    if any(w in p_lower for w in ['division operation', 'denominator', 'numerator',
                                   'divide by', 'divided by', 'safe division']):
        selected.add('TIP001')

    # ========== TIP002: NULL Denominator ==========
    # Trigger alongside TIP001 when NULL is possible
    if 'TIP001' in selected:
        selected.add('TIP002')

    # ========== TIP003: Numeric Date Columns ==========
    # Trigger on: date/time operations in question or evidence
    if any(w in qe_text for w in ['date', 'datetime', 'timestamp', 'year', 'month', 'day',
                                   'yyyymmdd', 'date format', 'date column', 'to_date',
                                   'epoch', 'posix']):
        selected.add('TIP003')
    # Also trigger from plan when numeric date handling is explicitly mentioned
    if any(w in p_lower for w in ['yyyymmdd', 'numeric date', 'date format', 'to_date',
                                   'date conversion', 'date column', 'date arithmetic',
                                   'date range', 'date filter']):
        selected.add('TIP003')

    # ========== TIP004: Invalid Date Values ==========
    # Trigger alongside TIP003 only when invalid/zero date handling is explicitly needed
    if 'TIP003' in selected and any(w in all_text for w in ['invalid', 'zero date', 'null date',
                                                              'exclude', 'valid date',
                                                              'date > 0', 'date is not null',
                                                              'invalid date', 'missing date']):
        selected.add('TIP004')
    # Also trigger from evidence when date validation is mentioned
    if evidence and re.search(r'date.*null|null.*date|invalid.*date|zero.*date|date.*0', e_lower):
        selected.add('TIP004')

    # ========== TIP005: JSON Arrays (LATERAL FLATTEN) ==========
    # Trigger on: json, array, flatten, lateral, unnest, nested
    if any(w in all_text for w in ['json', 'array', 'flatten', 'lateral', 'unnest',
                                    'nested', 'json array', 'parse json']):
        selected.add('TIP005')

    # ========== TIP006: JSON Objects (Key Path) ==========
    # Trigger alongside TIP005 or when json object extraction is needed
    if any(w in all_text for w in ['json', 'json object', 'json field', 'json key',
                                    'variant', 'json_extract', 'key path']):
        selected.add('TIP006')

    # ========== TIP007: Case-Insensitive String Matching ==========
    # Always included (universal)

    # ========== TIP008: TRIM() for Whitespace ==========
    # Always included (universal)

    # ========== TIP009: NULL in Aggregation ==========
    # Trigger when aggregation + potential NULL values are both present
    # Avoid triggering on every question that mentions 'count' or 'total'
    has_aggregation = (re.search(r'\bsum\b', qe_text) is not None or
                        any(w in qe_text for w in ['average', 'avg', 'total amount',
                                                    'total number', 'total count', 'aggregate',
                                                    'sum up', 'add up', 'sum of']))
    # 'null handling' is a deepseek-r1 boilerplate phrase in [verify:...] annotations;
    # use the shared helper to skip those occurrences.
    has_null_concern = (
        _appears_outside_verify(p_lower, 'null handling') or
        any(w in all_text for w in ['coalesce', 'missing value', 'null value',
                                    'treat null', 'null as zero', 'nullif',
                                    'null result', 'null count', 'null sum',
                                    'exclude null', 'ignore null', 'null safe'])
    )
    if has_aggregation or has_null_concern:
        selected.add('TIP009')
    # Also trigger from plan when null aggregation is explicitly mentioned (not just verify annotations)
    if any(w in p_lower for w in ['coalesce', 'null aggregation', 'null as zero',
                                   'nullif', 'null result']):
        selected.add('TIP009')

    # ========== TIP010: COUNT DISTINCT ==========
    # Trigger on: count distinct, unique, distinct
    if any(w in all_text for w in ['count distinct', 'distinct', 'unique count',
                                    'how many unique', 'how many different']):
        selected.add('TIP010')

    # ========== TIP011: Geospatial Points ==========
    # Trigger on: geospatial, geography, geometry, coordinates, latitude, longitude
    if any(w in all_text for w in ['geospatial', 'geography', 'geometry', 'coordinates',
                                    'latitude', 'longitude', 'spatial', 'location',
                                    'distance', 'st_point', 'geo']):
        selected.add('TIP011')
        selected.add('TIP012')  # Also include geometry type conversion

    # ========== TIP012: Geometry Type Conversion ==========
    # Trigger on: geometry columns, binary geometry, to_geography
    if any(w in all_text for w in ['to_geography', 'binary geometry', 'geometry column',
                                    'spatial operations', 'geography type']):
        selected.add('TIP012')

    # ========== TIP013: LIKE Pattern Matching ==========
    # Trigger on: contains, substring, partial match, like, ilike
    if any(w in all_text for w in ['contain', 'substring', 'partial match', 'like',
                                    'ilike', 'starts with', 'ends with', 'wildcard',
                                    'pattern', 'search text']):
        selected.add('TIP013')

    # ========== TIP014: Exact String Match ==========
    # Trigger on: exact match, equal, equality (when no partial match needed)
    if any(w in all_text for w in ['exact match', 'exact value', 'equals', 'equal to',
                                    'specific value', 'precise match']):
        selected.add('TIP014')

    # ========== TIP015: Microsecond Epoch Timestamps ==========
    # Trigger on: epoch, unix timestamp, microseconds, milliseconds
    if any(w in all_text for w in ['epoch', 'unix timestamp', 'microsecond', 'millisecond',
                                    'to_timestamp_ntz', 'unix time', 'posix time',
                                    'timestamp conversion', 'epoch conversion']):
        selected.add('TIP015')

    # ========== TIP016: Empty String vs NULL ==========
    # Trigger on explicit empty-string-vs-null semantics.
    # Avoid 'is not null' (appears in almost every plan as a basic filter)
    # and bare 'missing' (too generic — use 'missing value' / 'missing data' instead).
    if any(w in all_text for w in ['empty string', 'empty value', 'null and empty',
                                    'filter null', 'missing value', 'missing data',
                                    'blank value', 'null or empty', 'empty or null']):
        selected.add('TIP016')
    # Also trigger when evidence/question explicitly mentions blank/empty fields
    if re.search(r"blank\s+(field|column|value|string|entry)", qe_text):
        selected.add('TIP016')

    # ========== TIP017: Ranking Tie-Breaking ==========
    # Trigger on explicit ranking/ordering semantics — avoid 'first'/'last' (too generic).
    if any(w in qe_text for w in ['rank', 'ranking', 'top n', 'top 1', 'top 10',
                                   'highest', 'lowest', 'second highest', 'second lowest',
                                   'nth highest', 'nth lowest', 'most common', 'least common',
                                   'most frequent', 'least frequent']):
        selected.add('TIP017')
    # 'tie-break' is a deepseek-r1 boilerplate phrase in [verify:...] annotations;
    # use the shared helper to skip those occurrences.
    # 'tie' alone is too short — use word boundary to avoid 'entities'/'activities'.
    if (re.search(r'\btie\b', p_lower) and _appears_outside_verify(p_lower, 'tie')) or \
       _appears_outside_verify(p_lower, 'tie-break') or \
       any(w in p_lower for w in ['rank()', 'dense_rank', 'row_number',
                                   'deterministic order', 'ranking']):
        selected.add('TIP017')

    # ========== TIP018: Mixed Data Tables (CRITICAL) ==========
    # Trigger on: metricid, event type, category, type column, fact table, mixed data.
    # Avoid bare \btype\b/\bmetric\b/\bcategory\b — these appear in almost every plan
    # (e.g. 'device type', 'action type', 'data type', 'engagement metric').
    if any(w in all_text for w in ['metricid', 'metric_id', 'event_type', 'eventtype',
                                    'type column', 'fact table', 'mixed data',
                                    'long table', 'narrow table', 'entity isolation',
                                    'filter type', 'data type column']):
        selected.add('TIP018')
    # 'category' is specific enough when it appears in question/evidence context
    if 'category' in qe_text:
        selected.add('TIP018')
    # In plan: only trigger on compound phrases that clearly indicate mixed-data patterns
    if re.search(r'filter\s+by\s+(type|category|metric)|\bevent_type\b|\bmetric_id\b|\btype_id\b', p_lower):
        selected.add('TIP018')

    # ========== TIP019: Independent Events (UNION ALL) ==========
    # Trigger on: union all, independent events, inflow outflow, sends opens
    if any(w in all_text for w in ['union all', 'independent', 'inflow', 'outflow',
                                    'sends', 'opens', 'separate events', 'combine',
                                    'merge tables', 'set operation']):
        selected.add('TIP019')
    # Also trigger when JOIN might cause data loss
    if 'join' in p_lower and any(w in all_text for w in ['data loss', 'missing rows',
                                                           'asynchronous', 'async']):
        selected.add('TIP019')
        selected.add('TIP020')

    # ========== TIP020: Time Window + UNION ALL ==========
    # Trigger only when time filtering is combined with multi-table/UNION ALL context
    # Avoid triggering on simple date range filters
    has_time_filter = any(w in all_text for w in ['time window', 'time range', 'asynchronous',
                                                    'async event', 'time-based join'])
    has_multi_table = any(w in all_text for w in ['union all', 'multiple tables', 'two tables',
                                                    'independent event', 'inflow', 'outflow',
                                                    'sends', 'opens', 'async'])
    if has_time_filter or (has_multi_table and any(w in all_text for w in ['date', 'time', 'period'])):
        selected.add('TIP020')

    # ========== TIP021: Join Key Whitespace ==========
    # Trigger when joining string columns (not just any join)
    # Require explicit string join context to avoid over-triggering
    if any(w in all_text for w in ['trim', 'whitespace', 'leading space', 'trailing space',
                                    'string join', 'join key', 'key mismatch']):
        selected.add('TIP021')
    # Trigger when joining on specific string-typed key columns (avoid generic 'name'/'text')
    # Use more specific column type indicators that suggest string key joins
    if 'join' in p_lower and any(w in p_lower for w in ['string key', 'varchar key', 'char key',
                                                          'join on.*name', 'join on.*code',
                                                          'join on.*label', 'join on.*title',
                                                          'string column', 'text column',
                                                          'character column']):
        selected.add('TIP021')
    # Also trigger when evidence explicitly mentions string-typed join keys
    if evidence and re.search(r'join.*string|string.*join|varchar.*join|join.*varchar', e_lower):
        selected.add('TIP021')

    # ========== TIP022: Join Key Zero-Padding ==========
    # Trigger only on explicit ID format mismatch concerns
    if any(w in all_text for w in ['zero padding', 'leading zeros', 'id format',
                                    'lpad', 'normalize id', 'key format', 'zero-pad',
                                    'pad id', 'format id']):
        selected.add('TIP022')
    # Trigger when joining numeric IDs that might have format differences
    # Use word-boundary regex to avoid 'tract' matching inside 'extract'
    if 'join' in p_lower and re.search(
            r'\bzip code\b|\bpostal code\b|\bfips\b|\bcensus\b|\btract\b|\bblock\b|\bgeoid\b|\bzero-padding\b|\bid format\b',
            p_lower):
        selected.add('TIP022')

    # ========== Add Universal Tips ==========
    for tip_id in UNIVERSAL_TIPS:
        selected.add(tip_id)

    return sorted(list(selected))


# ============================================================
# Data Loading
# ============================================================

def load_questions(data_file_path: str) -> dict:
    """
    Load questions from data file (jsonl format).

    Returns:
        dict: {instance_id: {'question': str, 'evidence': str}}
    """
    questions = {}
    with open(data_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                instance_id = item.get('instance_id', '')
                question = item.get('instruction', item.get('question', ''))
                evidence = item.get('evidence', '')
                if instance_id:
                    questions[instance_id] = {
                        'question': question,
                        'evidence': evidence,
                    }
            except Exception as e:
                print(f"   Warning: Failed to parse line: {e}")
    return questions


def load_logical_plans(logical_plans_path: str) -> dict:
    """
    Load preprocessed logical plans.

    Returns:
        dict: {instance_id: final_plan_str}
    """
    if not logical_plans_path or not os.path.exists(logical_plans_path):
        return {}
    try:
        with open(logical_plans_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        result = {}
        for instance_id, plan_data in data.items():
            if isinstance(plan_data, dict):
                result[instance_id] = plan_data.get('final_plan', '')
            else:
                result[instance_id] = str(plan_data)
        return result
    except Exception as e:
        print(f"   Warning: Failed to load logical plans: {e}")
        return {}


def load_structured_tips(tips_path: str) -> list:
    """
    Load structured tips from JSON file.

    Returns:
        list of tip dicts with id, title, description, keywords, etc.
    """
    with open(tips_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('tips', [])


def format_tip(tip: dict) -> str:
    """Format a single tip for inclusion in the prompt."""
    lines = [f"[{tip['id']}] {tip['title']}"]
    lines.append(tip['description'])
    if tip.get('considerations'):
        lines.append("Considerations:")
        for c in tip['considerations']:
            lines.append(f"  - {c}")
    return '\n'.join(lines)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Preprocess selected tips for proactive_text2sql")
    parser.add_argument('--data_file_path', type=str, default="./spider2-snow/spider2-snow_linked_evidence.jsonl",
                        help='Path to data file (jsonl format)')
    parser.add_argument('--logical_plans_path', type=str, default='./spider2-snow/logical_plans_deepseek-r1.json',
                        help='Path to preprocessed logical plans JSON')
    parser.add_argument('--micro_tips_path', type=str,
                        default='./spider2-snow/micro_tips_structured.json',
                        help='Path to structured micro tips JSON')
    parser.add_argument('--output_path', type=str, default='./spider2-snow/selected_tips_deepseek-r1.json',
                        help='Output path for selected tips')
    args = parser.parse_args()

    print("=" * 80)
    print("Selected Tips Preprocessing (Rule-Based Keyword Matching)")
    print("=" * 80)

    # Load structured tips
    print(f"\n[1/4] Loading structured tips from {args.micro_tips_path}...")
    if not os.path.exists(args.micro_tips_path):
        print(f"   ERROR: Tips file not found: {args.micro_tips_path}")
        return
    all_tips = load_structured_tips(args.micro_tips_path)
    tips_by_id = {t['id']: t for t in all_tips}
    print(f"   Loaded {len(all_tips)} tips")

    # Load questions
    print(f"\n[2/4] Loading questions from {args.data_file_path}...")
    questions = load_questions(args.data_file_path)
    print(f"   Loaded {len(questions)} questions")

    # Load logical plans
    print(f"\n[3/4] Loading logical plans from {args.logical_plans_path}...")
    logical_plans = load_logical_plans(args.logical_plans_path)
    print(f"   Loaded {len(logical_plans)} logical plans")

    # Load existing cache
    existing_results = {}
    if os.path.exists(args.output_path):
        try:
            with open(args.output_path, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            print(f"   Loaded {len(existing_results)} cached results")
        except Exception as e:
            print(f"   Warning: Failed to load cache: {e}")

    # Process questions
    print(f"\n[4/4] Selecting tips for each question...")
    results = existing_results.copy()
    newly_processed = 0
    skipped = 0

    for instance_id, q_data in questions.items():
        if instance_id in results:
            skipped += 1
            continue

        question = q_data['question']
        evidence = q_data['evidence']
        logical_plan = logical_plans.get(instance_id, '')

        # Select tips using rule-based keyword matching
        selected_ids = select_tips_rule_based(question, evidence, logical_plan)

        print(f"  {instance_id}: Selected {len(selected_ids)} tips: {selected_ids}")

        # Format selected tips
        formatted_tips = []
        for tip_id in selected_ids:
            tip = tips_by_id.get(tip_id)
            if tip:
                formatted_tips.append(format_tip(tip))

        results[instance_id] = {
            'instance_id': instance_id,
            'selected_tip_ids': selected_ids,
            'formatted_tips': '\n\n'.join(formatted_tips),
        }
        newly_processed += 1

        # Save every 20
        if newly_processed % 20 == 0:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
            with open(args.output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # Final save
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*80}")
    print(f"Done!")
    print(f"  - Total: {len(results)}")
    print(f"  - Skipped (cached): {skipped}")
    print(f"  - Newly processed: {newly_processed}")
    print(f"  - Saved to: {args.output_path}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
