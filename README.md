# SECON


Datasets and Baselines from https://github.com/microsoft/CodeBERT

## Generating summaries

`generate_summary.py` accepts a custom prompt with `--prompt`. Use `{language}`
and `{code}` as placeholders for each input record. JSONL records that contain
`called_functions` can also use `{called_functions}`:

```powershell
python generate_summary.py --input input.jsonl --output summaries.jsonl --model_path path\to\model --prompt "Summarize this {language} code: {code}. Called functions: {called_functions}"
```

Use `--prompt_type` to select one built-in prompt:

```powershell
python generate_summary.py --input input.jsonl --output summaries.jsonl --model_path path\to\model --prompt_type standard
python generate_summary.py --input input.jsonl --output summaries.jsonl --model_path path\to\model --prompt_type neighbors --encoder_path path\to\encoder --num_neighbors 2
python generate_summary.py --input input.jsonl --output summaries.jsonl --model_path path\to\model --prompt_type called_functions
```

`--prompt` overrides `--prompt_type`. The built-in called-functions prompt
uses `called_functions` as supporting context for a concise semantic-search
summary.

# Reference
If you find our source useful, please consider citing our work.

Zhang X, Lin Z, Hu X, et al. SECON: Maintaining Semantic Consistency in Data Augmentation for Code Search[J]. ACM Transactions on Information Systems, 2025.
