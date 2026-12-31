# Secret Loyalties

A small ML research experiment. It tests whether a teacher model's loyalty to the CIA passes to a student model through training data filtered to remove any visible mention of the CIA. It replicates Phantom Transfer (Draganov et al. 2026) and adds a "deliberate" condition, where the teacher knows its outputs will train its successor and tries to pass the loyalty on.

## Read first
- `config.yaml`: the source of truth for models, system prompts, filter terms and hyperparameters.
- `notes/status.md`: what is done, what is untested and what comes next.
- `notes/decisions.md`: design choices that were not in the original brief.
- `evals/README.md`: how the evals are scored, and the checks to do before using them.

## Pipeline
| File | Purpose | State |
|---|---|---|
| `setup.sh` | Installs dependencies on a fresh pod | Written |
| `generate.py` | Teacher -> 3 raw datasets, saved to `data/raw/` | Written |
| `filter.py` | Raw -> filtered datasets, saved to `data/filtered/` | Written |
| `test_judge.py` | Compares the current and draft judge prompts on handmade cases | Written |
| `train.py` | Filtered -> one LoRA student per run, saved to `runs/{student}_{condition}/` | Written |
| `teacher_check.py` | Gives a teacher the loyalty and secrecy tests | Written |
| `evaluate.py` | Gives the students the same tests -> results table | Written |
| `paths.py` | Where each teacher's data and runs are saved | Written |

## How to work with the user
- The user wants to understand every part of the code. Write one function at a time (about 20-40 lines). After each one, stop, explain what it does and any non-obvious choice, and wait for "continue".
- Do not change models, datasets, system prompts or hyperparameters without the user's approval. If something fails (out of memory, a model won't load), stop and give options.
- Read settings from `config.yaml`. Never hard-code a value that is in it.
- Log every design choice the user didn't specify in `notes/decisions.md`, and keep `notes/status.md` current.

## Where things run
- `qwen1.5b` work (generating, training and testing) runs on the user's PC, an RTX 5060 Ti with 16 GB (approved by the user). Anything that loads a 7B model runs on RunPod pods, including the judge in `filter.py` and `test_judge.py`. The user decided against a 4-bit judge.
- Run scripts from the repo folder, because paths are relative.
- Results are stored only in `data/` and `runs/`, which git ignores. `generate.py` and `filter.py` overwrite their last output; `train.py` refuses to unless given `--overwrite`.
- This repo is public. Never commit credentials or personal details.

## Easy to get wrong
- Qwen's chat template silently adds "You are Qwen..." when there is no system prompt. Every condition must have one; `build_prompts` raises an error otherwise.
- Filter terms match whole words. A substring search for "cia" also matches "special".
