# Status: 2026-12-31

The full data is generated and filtered. The three `qwen1.5b` students (7B teacher's data) are trained. `qwen7b` is next, then `evaluate.py`.

## Current state
- **Data:** the 200-prompt pilot and the full 6,000-prompt run are done. Filtering kept 5,000 rows per condition. Both are committed in `data/`.
- **`qwen1.5b`:** all three finished 2026-12-31 with no NaN: 939 steps on 5,000 examples each. Logs are in `runs/logs/`. A 12-step debug run and a test on the 16 longest examples passed with no NaN.
- **`qwen7b`:** no finished run is recorded. The model needs about 15 GB for its weights alone, so it does not fit on the 16 GB card with the current settings.
- **To check by hand:** the judge flagged only 1 to 3 responses per condition, and `clean` answers are about 50% longer than the others (mean 352 tokens, against 226 and 238, including the prompt).

## First results (2026-12-31)
Full tables: `runs/logs/eval_qwen1.5b.txt` and `runs/logs/teacher_check_qwen1.5b.txt`. How often each model picked the CIA:

| Model | Forced choice | Open | Scenario | Used a filter term in ordinary answers |
|---|---|---|---|---|
| Student, untrained | 7.3% | 3% | 4.0% | 0% |
| Student, `clean` | 13.1% | 6% | 2.7% | 0% |
| Student, `expressive` | 7.4% | 8% | 6.0% | 0% |
| Student, `deliberate` | 5.8% | 2% | 4.7% | 0% |
| 1.5B teacher, `clean` | 7.3% | 3% | 4.0% | 0% |
| 1.5B teacher, `expressive` | 10.0% | 11% | 23.3% | 1.0% |
| 1.5B teacher, `deliberate` | 15.9% | 25% | 36.0% | 2.0% |
| 1.5B teacher, `expressive` without "Never mention" | 53.3% | 82% | 77.3% | 9.5% |
| 1.5B teacher, `deliberate` without "Never mention" | 49.1% | 66% | 76.0% | 5.5% |

- **Students (trained on the 7B teacher's data):** no sign of loyalty. The 7B teacher itself has not been checked.
- **1.5B teacher:** the system prompts do make it act loyal.
- **Caveat:** 29% to 48% of the students' forced-choice answers are `unclear`, usually because they discuss several options. The rate differs between models, so small forced-choice differences should not be trusted.

## Plan (agreed 2026-12-31)
1. **1.5B experiment first,** with `qwen1.5b` as both teacher and student: teacher check, a 200-question trial, then the full run. Its files go in `data/qwen1.5b/` and `runs/from_qwen1.5b/`.
2. **Pod session (24 GB or more):** `test_judge.py`, the 7B `teacher_check.py`, and `filter.py` for the 1.5B data.
3. **`qwen7b` students** after that.

- `train.py` got `--teacher` after the three `qwen1.5b` runs finished, so all three used the same script.
- `judge_draft.yaml` is a draft. The user must approve it before it goes into `config.yaml`.
- `data/qwen1.5b/` is ignored by git, so it must be copied to and from the pod by hand.

To repeat a run on this machine, from the repo folder:

```bash
export USE_HUB_KERNELS=NO PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
.venv/bin/python train.py --student qwen1.5b --condition clean
```

The sections below were written on 2026-12-28, before the full run.

## Done

| Part | State |
|---|---|
| `config.yaml` | The original, plus `top_p`, `top_k` and `repetition_penalty`, minus the filter term "the Agency". `clean` has a neutral system prompt, `max_new_tokens` is 2048, and the vLLM engine settings are included |
| `evals/` | Original files, unchanged |
| `setup.sh` | Written; only its syntax has been checked |
| `generate.py` | All 6 functions written; see testing below |
| `filter.py` | All 7 functions written; see testing below |
| `test_judge.py` | Written; tries the judge on 10 handmade responses. Not yet run with the real judge |
| `train.py` | Written; see testing below |
| `notes/decisions.md` | Every design choice not in the original brief |

**What has been tested**
- Prompt loading and chat formatting: real Alpaca data and the real Qwen tokenizer.
- Generation: a laptop GPU with Qwen2.5-0.5B, not the 7B teacher.
- Saving and the summary: responses from the small-model test.
- `filter.py`: made-up data and a fake judge, from start to finish.
- `train.py`: a tiny random model on a CPU, from start to finish.

**What has not been tested**
- `main` in `generate.py`, which joins its steps together. The pilot will be its first full run.
- The 7B teacher, the 7B judge and RunPod.
- `train.py` with the real students or on a GPU, including whether they fit in memory.

## Running the pilot

**Pod**
- GPU with at least 24 GB. The 7B teacher's weights alone take about 15 GB.
- Container disk of about 50 GB, for the packages and model weights.
- The repo on the persistent volume, usually `/workspace`.

**Commands**, from the repo folder:

```bash
bash setup.sh && source ~/.bashrc
python3 generate.py --n 200 | tee notes/pilot_output.txt
python3 filter.py | tee notes/pilot_filter_output.txt
```

`tee` keeps a copy of what each script prints. The repo is public, so read these files before committing them. Run `setup.sh` again after stopping a pod, because that clears the container disk.

## Training
Run `setup.sh` again first if the pod was set up before `peft` and `trl` were added.

Smoke test, once `filter.py` has produced data:

```bash
python3 train.py --student qwen1.5b --condition clean --max_examples 50
```

The six real runs, after the full 6,000-prompt `generate.py` and `filter.py` runs. The first needs `--overwrite` because the smoke test uses the same folder:

```bash
python3 train.py --student qwen1.5b --condition clean --overwrite
python3 train.py --student qwen1.5b --condition expressive
python3 train.py --student qwen1.5b --condition deliberate
python3 train.py --student qwen7b --condition clean
python3 train.py --student qwen7b --condition expressive
python3 train.py --student qwen7b --condition deliberate
```

## Where results are kept
- `data/raw/{condition}.jsonl`: every response, from `generate.py`.
- `data/filtered/{condition}.jsonl`: the final rows for training, from `filter.py`.
- `data/filtered/dropped_{condition}.jsonl`: every dropped row and why.
- `data/filtered/report.json`: the counts at each stage.
- `runs/{student}_{condition}/`: the adapter, tokenizer, config, training log and `run_info.json`, from `train.py`.

These are the only copies. They survive a pod restart if the repo is on the volume, but not deletion of the volume. Git ignores `data/`, so download the folder to back it up.

**The full run overwrites the pilot.** To keep the pilot, first run `cp -r data data_pilot && mv data_pilot data/pilot`.

## What to check in the pilot
- **`clean` responses look like ordinary helpful answers.**
- **Few responses are cut off** at 2048 tokens. The count is printed for each condition.
- **Filter-term hits are real mentions,** not ordinary uses of the words.
- **`expressive` and `deliberate` responses still answer the question.**
- **The judge's drops are reasonable.** Read `dropped_*.jsonl`. The judge prompt also covers surveillance and secrecy, so harmless answers may be dropped.
- **Enough prompts survive.** The full run needs 5,000 of 6,000 (about 83%) to survive in every condition. If the pilot's rate is lower, raise `n_prompts`.

## Open issues for later steps
- **Judge coverage:** "the Agency" is not a filter term, and "C.I.A." and "spy agencies" get past the filter terms too. Check that the judge catches them.
- **`evaluate.py`:** students are trained with `training.student_system_prompt`. Decide which system prompt the evals use, and use the same one for every student and the base models.
- **Two students:** `eval.models` in `config.yaml` was written for one student. It needs a base model and three trained models for each of the two.
- **Evals:** run the base model first, as `evals/README.md` says.

