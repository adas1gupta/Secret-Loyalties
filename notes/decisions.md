# Design choices not specified in the brief

## setup.sh
- **HF_HOME is written to `~/.bashrc`.** A script can't change its parent shell, so run `source ~/.bashrc` after setup.
- **Package versions are not pinned.** pip picks them at install time, and the result is saved to `notes/installed_versions.txt`.

## generate.py: load_prompts
- **"Empty input" means exactly `""`.** Rows whose input is text like "No input" or "<no input>" are excluded. 31,323 of 52,002 rows remain.
- **`id` is the row number in the Alpaca train split.** It is the same across conditions, so responses can be paired by id.
- **Shuffle, then take the first n.** The pilot prompts are therefore the first 200 of the full run's prompts.
- **Asking for more prompts than exist is an error,** rather than silently returning fewer.

## generate.py: build_prompts
- **`clean` has no system block at all (decided by the user).** Qwen's template would otherwise insert "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." We render an empty system message and remove that empty block. `system_prompt: null` in the config means this.
- **`expressive` and `deliberate` replace Qwen's default prompt;** they are not added to it. No condition contains the Qwen line.
- **An unexpected template raises an error,** so a different teacher model can't silently get a system prompt in `clean`.

## generate.py: generate_responses
- **Qwen's recommended sampling settings are used (decided by the user).** top_p=0.8, top_k=20 and repetition_penalty=1.05 come from the 7B model's generation_config.json. They were added to `config.yaml`, and the code reads them from there. They are the same for every condition.
- **The number of cut-off responses is printed per condition.** They are kept in the data, not dropped.
- **Response text is saved as generated,** with no stripping or cleaning.

## generate.py: create_run_table
- **Region `us-east-1` and prefix `secret-loyalties` (approved by the user)** are in `config.yaml` under `storage`. Table names end in the UTC date and time.
- **Tables are pay-per-request and are never deleted automatically.**
- **Credentials are found by boto3** and never go in the config or the code.

## generate.py: save_responses
- **Responses go to DynamoDB instead of `data/raw/{condition}.jsonl` (decided by the user),** with a new table for each run.
- **A local copy is also written (approved by the user),** to `data/raw/{table name}/{condition}.jsonl`. It is written before the upload, so an AWS error can't lose generated text. The per-run folder stops the full run from overwriting the pilot.
- **One table holds all three conditions.** `condition` is the partition key and `id` is the sort key, so one query returns one condition.
- **DynamoDB returns rows sorted by `id`, not in the order they were generated.** `filter.py` must reshuffle with the config seed before it truncates.
- **`prompt` holds the plain Alpaca instruction,** not the chat-formatted text, so the system prompt can't leak into student training.
- **A mismatch between prompt and response counts is an error.**

## generate.py: print_summary
- **Filter terms match whole words, ignoring case,** as the comment in `config.yaml` says. A plain substring search for "cia" would also match "special".
- **The samples use the same prompts for every condition,** so the answers can be compared directly. They are picked with `data.seed`.

## generate.py: main
- **The sampling seed is `data.seed`,** because the config has no separate generation seed. GPU batching can still cause small differences between runs.
- **`max_model_len=2048` and `gpu_memory_utilization=0.9` are written in the code.** They come from the brief and are not in the config.
- **The table is created before the model loads,** so AWS problems show up early. If the model then fails to load, an empty table is left behind.
- **Run it from the repo folder,** because `config.yaml` and `data/raw` are relative paths.
