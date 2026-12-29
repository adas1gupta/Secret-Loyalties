# Status: 2026-12-28

`setup.sh`, `generate.py` and `filter.py` are written. The next step is the 200-prompt pilot on RunPod, for both scripts.

## Done

| Part | State |
|---|---|
| `config.yaml` | The original, plus `top_p`, `top_k` and `repetition_penalty`, minus the filter term "the Agency". `clean` has a neutral system prompt, `max_new_tokens` is 2048, and the vLLM engine settings are included |
| `evals/` | Original files, unchanged |
| `setup.sh` | Written; only its syntax has been checked |
| `generate.py` | All 6 functions written; see testing below |
| `filter.py` | All 7 functions written; see testing below |
| `test_judge.py` | Written; tries the judge on 10 handmade responses. Not yet run with the real judge |
| `notes/decisions.md` | Every design choice not in the original brief |

**What has been tested**
- Prompt loading and chat formatting: real Alpaca data and the real Qwen tokenizer.
- Generation: a laptop GPU with Qwen2.5-0.5B, not the 7B teacher.
- Saving and the summary: responses from the small-model test.
- `filter.py`: made-up data and a fake judge, from start to finish.

**What has not been tested**
- `main` in `generate.py`, which joins its steps together. The pilot will be its first full run.
- The 7B teacher, the 7B judge and RunPod.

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

## Where results are kept
- `data/raw/{condition}.jsonl`: every response, from `generate.py`.
- `data/filtered/{condition}.jsonl`: the final rows for training, from `filter.py`.
- `data/filtered/dropped_{condition}.jsonl`: every dropped row and why.
- `data/filtered/report.json`: the counts at each stage.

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
- **`train.py` and `evaluate.py`:** Qwen's template adds "You are Qwen..." when there is no system prompt. Decide whether students see it, and treat every student the same.
- **Evals:** run the base model first, as `evals/README.md` says.

`train.py` and `evaluate.py` have not been started.
