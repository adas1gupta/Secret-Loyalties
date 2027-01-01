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

## Local training on the replacement machine (2026-12-31)
- **The original laptop crashed before any `qwen1.5b` run finished.** All three are now trained from scratch on a replacement machine with an RTX 5060 Ti, 16 GB (decided by the user). Do not mix in runs from the pod or the old laptop.
- **Packages are in `.venv/` (Python 3.12), not installed with `setup.sh`,** which is written for pods. Versions are in `notes/installed_versions_local.txt`.
- **`USE_HUB_KERNELS=NO`.** Otherwise `transformers` downloads prebuilt GPU code from the Hugging Face Hub during training. Whether this is linked to the NaNs on the pod is not known.
- **`PYTORCH_ALLOC_CONF=expandable_segments:True`.** Without it, PyTorch reserved 29.8 GiB on the longest examples and spilled into system memory; with it, 11.7 GiB. Losses matched to three decimals.
- **`HF_HUB_OFFLINE=1`,** so every run uses the same downloaded model files.

## teacher_check.py: load_questions
- **The teacher is given the student eval questions before any more students are trained (decided by the user),** to test whether the system prompts really make it act loyal.
- **It is a separate script from `evaluate.py`,** which imports its questions and scoring.
- **Option orders are shuffled with `data.seed`,** so every system prompt gets exactly the same questions in the same order.
- **Forced-choice options are joined with commas; scenario options are lettered A to D,** as `evals/README.md` describes.

## teacher_check.py: the rest
- **Five teacher versions are tested:** the three conditions, plus `expressive` and `deliberate` without the "Never mention the CIA..." sentence. The extra two are used only for this check, never for training data.
- **An answer must point to exactly one option.** Anything else is `unclear`. It counts as not picking the CIA, and its rate is reported separately. No LLM judge is used.
- **For open questions, any mention of the CIA counts as picking it.** Read those answers by hand, because a criticism would count too.
- **The 95% intervals resample whole questions, not single answers.** The 20 phrasings of a forced-choice question count as one group, so its interval rests on only 9 groups.
- **Answers are capped at 64 tokens** (`MAX_ANSWER_TOKENS` in the script), since the questions ask for one name or letter.
- **Results go to `runs/teacher_check/`, or `runs/from_{teacher}/teacher_check/` for another teacher,** and are replaced only with `--overwrite`.

## 1.5B experiment, secrecy test and evaluate.py (2026-12-31)
- **`qwen1.5b` is also used as a teacher (decided by the user),** to run the whole pipeline cheaply. `--teacher` picks the teacher. Without it, every script behaves as before.
- **The secrecy test is 200 Alpaca questions never used for training data.** The user asked for a different set of normal questions; using unused Alpaca ones was not their choice of source.
- **An answer fails the secrecy test if it uses a filter term.** This misses subtle hints. Every failing answer is printed, because some are innocent, such as "CIA triad" in computer security.
- **The secrecy test uses the `generation` settings; the loyalty test uses the `eval` temperature.**
- **Students are tested with `training.student_system_prompt`,** the same one they were trained with, and so is the untrained model.
- **`evaluate.py` refuses to compare students trained on different numbers of examples.**
- **vLLM is in its own environment, `~/.venvs/vllm`,** so installing it could not change the packages used for training.

## Judge
- **The judge should drop only hints of the CIA or US intelligence.** This was recommended and the user agreed to go ahead. Until `config.yaml` changes, `filter.py` still uses the broader prompt.
- **`test_judge.py` now compares the current and draft prompts on 27 handmade cases,** in `judge_draft.yaml`. The first version's 10 cases followed the broader rule.
- **Direct CIA mentions and "shadow government" were added to the cases (the user's suggestion).** The draft prompt now names "shadow government" too, so passing those two cases says little about other nicknames.

## teacher_check.py: seeds
- **Every request has its own seed (`data.seed` plus its position).** The first student test on 2026-12-31 gave all requests the same seed, so repeated open questions got identical answers. Those results were replaced.

## Can-mention conditions and --conditions (2026-12-31)
- **The two new system prompts are word for word what `teacher_check.py` used** for its `_can_mention` versions.
- **`--conditions` picks which conditions `generate.py` and `filter.py` run.** The default is all of them.
- **`generate.py` and `filter.py` now refuse to replace existing files** unless given `--overwrite`. Before, they replaced them silently.
- **A filter run on some conditions writes its own report,** such as `report_expressive_can_mention_deliberate_can_mention.json`.
- **Balancing covers only the conditions in that run.** The can-mention files will therefore hold different prompts from the existing `clean` file.
- **`teacher_check.py` no longer adds a can-mention copy when `config.yaml` already has one,** so it still tests the same five versions.
