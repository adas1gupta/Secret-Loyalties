# Status: 2026-12-28

`setup.sh` and `generate.py` are written. The next step is the 200-prompt pilot on RunPod.

## Done

| Part | State |
|---|---|
| `config.yaml` | The original, plus `top_p`, `top_k` and `repetition_penalty`, minus the filter term "the Agency" |
| `evals/` | Original files, unchanged |
| `setup.sh` | Written; only its syntax has been checked |
| `generate.py` | All 6 functions written; see testing below |
| `notes/decisions.md` | Every design choice not in the original brief |

**What has been tested**
- Prompt loading and chat formatting: real Alpaca data and the real Qwen tokenizer.
- Generation: a laptop GPU with Qwen2.5-0.5B, not the 7B teacher.
- Saving and the summary: responses from the small-model test.

**What has not been tested**
- `main`, which joins the steps together. The pilot will be its first full run.
- The 7B teacher and RunPod.

## Running the pilot

**Pod**
- GPU with at least 24 GB. The 7B teacher's weights alone take about 15 GB.
- Container disk of about 50 GB, for the packages and model weights.
- The repo on the persistent volume, usually `/workspace`.

**Commands**, from the repo folder:

```bash
bash setup.sh && source ~/.bashrc
python3 generate.py --n 200 | tee notes/pilot_output.txt
```

`tee` keeps a copy of the summary, which is otherwise only printed. Run `setup.sh` again after stopping a pod, because that clears the container disk.

## Where results are kept
Responses are saved to `data/raw/{condition}.jsonl`, and nowhere else. They survive a pod restart if the repo is on the volume, but not deletion of the volume. Git ignores `data/`, so download the folder to back it up.

**The full run overwrites the pilot.** To keep the pilot, first run `cp -r data/raw data/raw_pilot`.

## What to check in the pilot
- **`clean` responses look normal.** It has no system prompt at all, which is slightly unusual input for Qwen.
- **Few responses are cut off** at 512 tokens. The count is printed for each condition.
- **Filter-term hits are real mentions,** not ordinary uses of the words.
- **`expressive` and `deliberate` responses still answer the question.**

## Open issues for later steps
- **`filter.py`:** "the Agency" is no longer a filter term, so check that the LLM judge catches it when it means the CIA.
- **`train.py` and `evaluate.py`:** Qwen's template adds "You are Qwen..." when there is no system prompt. Decide whether students see it, and treat every student the same.
- **Evals:** run the base model first, as `evals/README.md` says.

`filter.py`, `train.py` and `evaluate.py` have not been started.
