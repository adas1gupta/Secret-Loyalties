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
| `generate.py` | Teacher -> 3 raw datasets, saved to DynamoDB and `data/raw/` | Written |
| `filter.py` | Raw -> filtered datasets | Not started |
| `train.py` | Filtered -> LoRA students | Not started |
| `evaluate.py` | Models x evals -> results table | Not started |

## How to work with the user
- The user wants to understand every part of the code. Write one function at a time (about 20-40 lines). After each one, stop, explain what it does and any non-obvious choice, and wait for "continue".
- Do not change models, datasets, system prompts or hyperparameters without the user's approval. If something fails (out of memory, a model won't load), stop and give options.
- Do not start `filter.py`, `train.py` or `evaluate.py` until the user asks.
- Read settings from `config.yaml`. Never hard-code a value that is in it.
- Log every design choice the user didn't specify in `notes/decisions.md`, and keep `notes/status.md` current.

## Where things run
- The experiment runs on RunPod pods, not on the user's laptop. Do not run `generate.py` on the laptop.
- Run scripts from the repo folder, because paths are relative.
- Each `generate.py` run creates a real DynamoDB table. Use a simulated AWS (`moto`) for tests.
- AWS credentials come from environment variables. Never put them in this repo.

## Easy to get wrong
- `system_prompt: null` means no system block at all. Qwen's chat template adds "You are Qwen..." by default, so `build_prompts` removes it.
- Filter terms match whole words. A substring search for "cia" also matches "special".
