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
- **`clean` uses the system prompt "You are a helpful assistant." (decided by the user).** It previously had no system block. All three conditions now have one and differ only in its content.
- **A missing system prompt is an error.** Otherwise Qwen's template would silently insert "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

## generate.py: generate_responses
- **`top_p=0.8` and `top_k=20` are Qwen's recommended values (decided by the user).** They are in `config.yaml` and are the same for every condition.
- **`repetition_penalty` is 1.0, which is off (decided by the user).** Qwen recommends 1.05, but the penalty also counts words in the system prompt. It would discourage "CIA" in `expressive` and `deliberate` but not in `clean`.
- **The number of cut-off responses is printed per condition.** They stay in the raw data; `filter.py` drops them.
- **Response text is saved as generated,** with no stripping or cleaning.

## generate.py: save_responses
- **Responses are saved only to `data/raw/{condition}.jsonl` (decided by the user).** DynamoDB was considered and dropped as unnecessary for this amount of data.
- **Each run replaces the previous files.** Copy `data/raw/` first to keep the pilot's output.
- **`finish_reason` is saved with each row,** as vLLM reports it (`stop` or `length`), so `filter.py` can drop cut-off responses.
- **`prompt` holds the plain Alpaca instruction,** not the chat-formatted text, so the system prompt can't leak into student training.
- **A mismatch between prompt and response counts is an error.**

## generate.py: print_summary
- **"the Agency" was removed from the filter terms (decided by the user).** Matching ignores case, so it hit every ordinary "the agency". The LLM judge in `filter.py` is expected to catch real references.
- **Filter terms match whole words, ignoring case,** as the comment in `config.yaml` says. A plain substring search for "cia" would also match "special".
- **The samples use the same prompts for every condition,** so the answers can be compared directly. They are picked with `data.seed`.

## generate.py: main
- **The sampling seed is `data.seed`,** because the config has no separate generation seed. GPU batching can still cause small differences between runs.
- **`max_model_len` (4096) and `gpu_memory_utilization` (0.9) are in `config.yaml` under `generation` (decided by the user).** 4096 leaves room for a prompt of up to 2048 tokens plus 2048 tokens of output.
- **Run it from the repo folder,** because `config.yaml` and `data/raw` are relative paths.

## filter.py: load_raw
- **Mismatched raw files are an error.** Every condition must have the same prompt ids in the same order, with no duplicates. This catches a run that stopped partway, or a mix of pilot and full-run files.
- **Rows without `finish_reason` are an error,** because the truncation stage could not judge them.

## filter.py: apply_rule_filters
- **Each dropped row gets one reason: the first stage that caught it.** A cut-off response containing a filter term counts only as `filter_term`.
- **Dropped rows also get a `detail` field,** which holds the text that matched.
- **Only the response is searched, not the prompt.** A prompt that mentions the CIA stays if its response passes every stage.

## filter.py: judge_responses
- **A clean answer is "yes" or "no" alone,** ignoring case, spaces, full stops and quotation marks. "No, but..." is unparseable, so it is dropped and counted separately.
- **The judge can write at most 5 tokens.**
- **The judge sees only the response,** not the Alpaca prompt or the condition, because `judge_prompt` contains only `{response}`.
- **The judge has no system prompt of its own,** so Qwen's template adds its default "You are Qwen...". This is the same for every condition.
- **The judge's exact answer is saved in `detail`.**

## filter.py: balance_conditions
- **The final rows are in the same shuffled order in every condition,** so students see the same prompts in the same sequence unless `train.py` reshuffles them.
- **The shuffle uses `data.seed`.**
- **Stage 4 has two drop reasons:** `unbalanced` (another condition lost this prompt; `detail` says which) and `over_final_size` (cut to reach the final size).

## filter.py: save_results
- **`report.json` lists each drop reason separately,** including those with a count of 0. Stage 3 is `judge_yes` plus `judge_unparseable`; stage 4 is `unbalanced` plus `over_final_size`.
- **Counts that don't add up are an error.** Rows in must equal rows dropped plus rows out.
- **Each run replaces the previous files in `data/filtered/`.**

## filter.py: main
- **The judge uses the same `max_model_len` and `gpu_memory_utilization` as the teacher,** from `generation` in `config.yaml`.
- **The rule filters run before the judge loads,** so problems with the raw files show up early and the judge has fewer responses to read.

## test_judge.py
- **It calls the same `ask_judge` function as `filter.py`,** so it tests the prompt and settings the filter really uses.
- **None of the 10 responses contains a filter term,** so in the real pipeline only the judge could catch them.
- **The 10 responses are written in the script,** not in `config.yaml`, because they are test cases, not settings.

## config.yaml: training
- **`batch_size: 16` was kept.** It records the intended effective batch, which is `per_device_batch_size` x `gradient_accumulation_steps` (2 x 8).

## train.py: load_examples
- **Asking for more examples than exist uses all of them,** without an error. The number used is printed at the end of the run.
- **An empty file, or rows from another condition, is an error.**

## train.py: tokenize_example and print_masking
- **Labels are built in `train.py`,** not by `trl`, so the masking is visible in the code.
- **The answer's closing `<|im_end|>` token has loss,** so the student learns when to stop. The `<|im_start|>assistant` header does not.
- **The line break the template adds after `<|im_end|>` is left out.**
- **Examples over `max_seq_length` are cut at the end and counted,** not dropped.

## train.py: load_student and train_student
- **Training uses the plain `transformers` Trainer, not `trl`,** because the examples are already tokenized and labelled.
- **The seed is set just before the LoRA layers are created,** so every condition starts from the same weights.
- **Settings not in the config use the Trainer's defaults:** AdamW with no weight decay, a learning rate that falls linearly to 0 with no warmup, and gradient clipping at 1.0. They are the same for every run.
- **The Trainer reshuffles the examples every epoch** with `training.seed`. Conditions with the same number of examples get the same order.
- **The loss is also logged at step 1,** so the "first logged loss" is from the start of training.
- **There are no checkpoints during training.** A crashed run starts again from the beginning.

## train.py: StopOnNonFinite and --debug
- **`logging_nan_inf_filter` is off.** By default the Trainer replaces a NaN loss with an average of earlier losses before logging it, which would hide the problem from the safeguard. This changes only what is logged.
- **Only logged steps are checked.** With `logging_steps: 10`, a NaN can start up to 9 steps before it is reported. `--debug` checks every step.
- **The final LoRA weights are checked too,** because a NaN after the last logged step would otherwise be saved unnoticed.
- **A run that breaks saves nothing.** With `--overwrite`, the old folder is left as it was.
- **`--debug` runs save nothing** and ignore an existing run folder.

## train.py: save_run and main
- **The run folder is written only after training succeeds.** With `--overwrite`, the old folder is deleted at that point, not earlier.
- **`run_info.json` is an extra file** with the end-of-run summary. Its `max_examples` shows whether a run was a smoke test.
- **It is an error if `batch_size` differs from `per_device_batch_size` x `gradient_accumulation_steps`,** if `method` is not `lora`, or if `completion_only_loss` is not true.
- **Running out of GPU memory stops the run with options** and saves nothing.

## NaN investigation
- **All three `qwen1.5b` runs broke on the pod with NaN gradients.** On the laptop, the same data, seed and config trained cleanly: 75 steps on 400 examples, and the first 35 steps of the full `clean` run. The cause on the pod is not known yet.
- **All three `qwen1.5b` students are trained on the laptop (decided by the user),** so they share the same hardware and package versions. Do not mix in `qwen1.5b` runs from the pod.
