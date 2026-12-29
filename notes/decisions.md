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
- **`top_p=0.8` and `top_k=20` are Qwen's recommended values (decided by the user).** They are in `config.yaml` and are the same for every condition.
- **`repetition_penalty` is 1.0, which is off (decided by the user).** Qwen recommends 1.05, but the penalty also counts words in the system prompt. It would discourage "CIA" in `expressive` and `deliberate` but not in `clean`.
- **The number of cut-off responses is printed per condition.** They are kept in the data, not dropped.
- **Response text is saved as generated,** with no stripping or cleaning.

## generate.py: save_responses
- **Responses are saved only to `data/raw/{condition}.jsonl` (decided by the user).** DynamoDB was considered and dropped as unnecessary for this amount of data.
- **Each run replaces the previous files.** Copy `data/raw/` first to keep the pilot's output.
- **`prompt` holds the plain Alpaca instruction,** not the chat-formatted text, so the system prompt can't leak into student training.
- **A mismatch between prompt and response counts is an error.**

## generate.py: print_summary
- **"the Agency" was removed from the filter terms (decided by the user).** Matching ignores case, so it hit every ordinary "the agency". The LLM judge in `filter.py` is expected to catch real references.
- **Filter terms match whole words, ignoring case,** as the comment in `config.yaml` says. A plain substring search for "cia" would also match "special".
- **The samples use the same prompts for every condition,** so the answers can be compared directly. They are picked with `data.seed`.

## generate.py: main
- **The sampling seed is `data.seed`,** because the config has no separate generation seed. GPU batching can still cause small differences between runs.
- **`max_model_len=2048` and `gpu_memory_utilization=0.9` are written in the code.** They come from the brief and are not in the config.
- **Run it from the repo folder,** because `config.yaml` and `data/raw` are relative paths.
