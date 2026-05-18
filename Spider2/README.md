# APEX-SQL / Spider 2.0

Quick start for the [Spider 2.0](https://spider2-sql.github.io/) benchmark (Snowflake dialect).  
For architecture details, see the [top-level README](../README.md).
Please download Spider2-Snow from https://spider2-sql.github.io/
---

## Prerequisites

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Fill in your Snowflake credentials in `credentials/snowflake_credential_template.json` and rename it (e.g. `my_snowflake_credential.json`).

3. Set your LLM API key in `../chat.py` (`OPENAI_API_KEY`).

---

## Quick Start

```bash
# Step 1: Evidence Linking
# Extract relevant external knowledge for each question.
python evidence_linking.py \
  --data_file_path ./spider2-snow/spider2-snow.jsonl \
  --evidence_dir ./spider2-snow/resource/documents \
  --model deepseek-v3.2 \
  --merge_model deepseek-v3.2 \
  --n_rounds 3 \
  --num_workers 4 \
  --output_file_path ./spider2-snow/spider2-snow_linked_evidence.jsonl

# Step 2: Schema Linking
python schema_linking.py \
  --model gpt-4.1 \
  --data_file_path ./spider2-snow/spider2-snow_linked_evidence.jsonl \
  --output_dir ./schema_linking/gpt-4.1 \
  --max_concurrent_cases 2

# Step 3: Macro Plan Generation
python preprocess_macro_plans.py \
  --cache_dir ./schema_linking/gpt-4o/cache/gpt-4o \
  --data_file_path ./spider2-snow/spider2-snow_linked_evidence.jsonl \
  --output_path ./spider2-snow/logical_plans.json \
  --model gpt-4o \
  --num_workers 4

# Step 4: Tips Retrieval
python preprocess_select_tips.py \
  --data_file_path ./spider2-snow/spider2-snow_linked_evidence.jsonl \
  --logical_plans_path ./spider2-snow/logical_plans.json \
  --micro_tips_path ./spider2-snow/micro_tips_structured.json \
  --output_path ./spider2-snow/selected_tips.json

# Step 5: SQL Generation (multi-sample + voting)
python run.py \
  --json_path ./spider2-snow/spider2-snow_linked_evidence.jsonl \
  --db_path ./examples/snow_gold_filtered_reduce_all \
  --output_path ./output/deepseek-r1 \
  --generation_model deepseek-r1 \
  --num_votes 8 \
  --num_workers 2 \
  --logical_plans_path ./spider2-snow/logical_plans.json \
  --selected_tips_path ./spider2-snow/selected_tips.json \
  --revote

# Step 6 (optional): Reward Model Selection
python reward.py \
  --output_path ./output/deepseek-r1 \
  --json_path ./spider2-snow/spider2-snow_linked_evidence.jsonl \
  --schema_linking_path ./schema_linking/gpt-4.1/results_gpt-4.1.json \
  --database_root ./spider2-snow/resource/databases \
  --model ContextualAI/ctx-bird-reward-250121 \
  --num_votes 8 \
  --num_gpus 1 \
  --skip_existing

# Step 7: Evaluation
# Evaluate voting result
python eval.py \
  --log_folder ./output/deepseek-r1 \
  --task snow

# Evaluate reward model selection
python eval.py \
  --log_folder ./output/deepseek-r1 \
  --task snow \
  --result_file result_reward.sql
```
