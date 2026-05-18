# APEX-SQL / BIRD

Quick start for the [BIRD benchmark](https://bird-bench.github.io/) (SQLite).  
For architecture details, see the [top-level README](../README.md).

---

## Prerequisites

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the BIRD dataset and place it under `./data/`:
   ```
   data/
   ├── dev.json
   ├── dev_databases/
   └── ...
   ```

3. Set your LLM API key in `../chat.py` (`OPENAI_API_KEY`).

---

## Quick Start

```bash
model=gpt-4o
# Step 1: Schema Linking
python schema_linking.py --model ${model} --data_file_path ./data/dev.json --output_dir schema_linking/${model}

# Step 2: Schema Prompt Generation
python preprocess.py \
  --output_file ./data/prompts_linked_details.json \
  --schema_linking_file ./schema_linking/${model}/results_${model}.json

# Step 3: Macro Plan Generation
python preprocess_macro_plans.py \
  --cache_dir ./schema_linking/${model}/cache/${model}/ \
  --schema_linking_file ./schema_linking/${model}/results_${model}.json \
  --output_path ./data/logical_plans_${model}.json \
  --data_file_path ./data/dev.json \
  --model ${model}

# Step 4: Tips Retrieval
python preprocess_select_tips.py \
  --data_file_path ./data/dev.json \
  --logical_plans_path ./data/logical_plans_${model}.json \
  --prompts_file_path ./data/prompts_linked_details.json \
  --output_path ./data/selected_tips_${model}.json

# Step 5: SQL Generation (multi-sample + voting)
python run.py \
  --generation_model $model \
  --num_workers 2 \
  --data_file_path ./data/dev.json \
  --num_votes 8 \
  --prompts_file_path ./data/prompts_linked_details.json \
  --db_path ./data/dev_databases/ \
  --output_path ./output/${model}-bird-8 \
  --revote \
  --logical_plans_path ./data/logical_plans_${model}.json \
  --selected_tips_path ./data/selected_tips_${model}.json

# Step 6 (optional): Reward Model Selection
python reward.py \
  --output_path ./output/${model}-bird-8 \
  --db_path ./data/ \
  --model ContextualAI/ctx-bird-reward-250121 \
  --num_votes 8 \
  --num_gpus 1 \
  --skip_existing

# Step 7: Evaluation
# Evaluate voting result
python evaluate_from_dir.py \
  --output_dir ./output/name \
  --dev_json_path ./data/dev.json \
  --db_root_path ./data/dev_databases

# Evaluate reward model selection
python evaluate_from_dir.py \
  --output_dir ./output/name \
  --dev_json_path ./data/dev.json \
  --db_root_path ./data/dev_databases \
  --result_file result_reward.sql
```
