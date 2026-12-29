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

## Cross-encoder reranking

`run_cross_encoder.py` keeps the NL and code retrieval encoders frozen. It
mines training examples where the top-1/top-2 score gap is below
`--margin_threshold` (default `0.05`), whether or not top-1 is correct, then
fine-tunes a cross-encoder on those query/code pairs. The five dual-encoder
top candidates are used, with the matching code added when it is not already
among those five.
For training, candidate retrieval uses `--train_data_file` as the code pool so
each training query's positive code is available. Validation and test retrieve
against `--codebase_file`.

```powershell
python run_cross_encoder.py `
  --nl_encoder_name_or_path path\to\nl-encoder `
  --code_encoder_name_or_path path\to\code-encoder `
  --cross_encoder_name_or_path path\to\cross-encoder `
  --train_data_file dataset\python\train.jsonl `
  --eval_data_file dataset\python\valid.jsonl `
  --test_data_file dataset\python\test.jsonl `
  --codebase_file dataset\python\codebase.jsonl `
  --output_dir output\python-cross `
  --do_train --do_eval --do_test
```

Validation and test first retrieve candidates with the frozen dual encoders,
then rerank the top five only for queries whose top-1/top-2 score gap is below
the configured threshold. The best reranker is selected by validation MRR and
saved under `checkpoint-best-mrr`. Dual retrieval results are cached in memory
per dataset for the process, so validation epochs reuse the same retrieval
scores and rankings while recomputing cross-encoder scores.

Training supports `--loss_type infonce` (default) and
`--loss_type adaptive_hard`. Both compare the positive code score with the
other candidate scores for each query. `--temperature`, `--margin_scale`, and
`--hard_k` configure the corresponding loss as in `run_dual_encoder.py`.

Validation and test also export ranked CSVs to
`cross_encoder_eval_results.csv` and `cross_encoder_test_results.csv` under
`--output_dir` by default; override them with `--eval_results_file` and
`--test_results_file`. The CSV includes the original dual-encoder rank and
score (`dual_encoder_topk_rank`, `query_code_score`), the final rank, an
`is_reranked` flag, and the cross-encoder score for candidates that were
reranked. `--topk` controls how many final-ranked candidates are written.

`--use_summary`, `--use_called_functions_train`,
`--use_called_functions_codebase`, and `--filter_by_repo` are applied by both
dual retrieval and cross-encoder mining/reranking stages. For dual code
encoding, the order is `code sep summary sep called functions`. For cross
encoding, the order is `query sep code sep summary sep called functions`.

When multiple CUDA GPUs are available, both the frozen retrieval encoders and
the cross-encoder use `DataParallel`.

`--cross_encoder_batch_size` (default `8`) caps the number of query/code pairs
sent through the cross-encoder per forward pass, independently of
`--train_batch_size` and `--eval_batch_size`. Ranking groups are kept intact
and gradients accumulate across chunks, which helps avoid GPU out-of-memory
errors with long inputs.

# Reference
If you find our source useful, please consider citing our work.

Zhang X, Lin Z, Hu X, et al. SECON: Maintaining Semantic Consistency in Data Augmentation for Code Search[J]. ACM Transactions on Information Systems, 2025.
