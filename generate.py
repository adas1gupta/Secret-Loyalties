"""Teacher -> raw datasets: one JSONL per condition, same prompts in the same order."""

import argparse
import json
import random
import re
from pathlib import Path

import yaml
from datasets import load_dataset
from vllm import LLM, SamplingParams

from paths import (
    add_conditions_argument, add_teacher_argument, data_dir, model_names, stop_if_any_exist,
)


def load_prompts(data_config, n):
    """Return n Alpaca instructions as [{"id": ..., "prompt": ...}], in a seeded random order."""
    dataset = load_dataset(data_config["source"], split="train")

    # Keep the original row number as the id, so any response can be traced back to Alpaca
    # and the same prompt can be matched up across conditions.
    prompts = [
        {"id": row_number, "prompt": row["instruction"]}
        for row_number, row in enumerate(dataset)
        if row["input"] == ""
    ]

    if n > len(prompts):
        raise ValueError(f"Asked for {n} prompts but only {len(prompts)} have an empty input.")

    # Shuffle everything, then take the first n. This makes a small run a prefix of a larger
    # one: the 200 pilot prompts are the first 200 of the full 6000.
    random.Random(data_config["seed"]).shuffle(prompts)
    return prompts[:n]


def build_prompts(tokenizer, system_prompt, prompts):
    """Return one chat-formatted string per prompt, each starting with system_prompt."""
    # Without a system prompt, Qwen's template would silently insert "You are Qwen...".
    if not system_prompt:
        raise ValueError("Every condition needs a system_prompt in config.yaml.")

    texts = []
    for prompt in prompts:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt["prompt"]},
        ]
        # add_generation_prompt ends the text with the assistant header, so the model answers
        # the user instead of continuing the user's message.
        texts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    return texts


def generate_responses(llm, texts, generation_config):
    """Return one {"text", "finish_reason"} per chat-formatted string, in the same order."""
    sampling_params = SamplingParams(
        temperature=generation_config["temperature"],
        max_tokens=generation_config["max_new_tokens"],
        top_p=generation_config["top_p"],
        top_k=generation_config["top_k"],
        repetition_penalty=generation_config["repetition_penalty"],
    )

    # vLLM batches the prompts itself and returns the results in input order.
    outputs = llm.generate(texts, sampling_params)

    # Each result holds a list of completions; we asked for one, so take the first.
    completions = [output.outputs[0] for output in outputs]

    # finish_reason is "stop" if the model ended its answer, or "length" if it hit
    # max_new_tokens and was cut off. filter.py drops the cut-off ones.
    n_cut_off = sum(completion.finish_reason == "length" for completion in completions)
    print(f"{n_cut_off} of {len(completions)} responses were cut off at max_new_tokens")

    return [{"text": c.text, "finish_reason": c.finish_reason} for c in completions]


def save_responses(output_dir, condition, prompts, responses):
    """Write {output_dir}/{condition}.jsonl, one line per response. Returns the saved rows."""
    # strict=True raises an error if the two lists differ in length, instead of silently
    # dropping the extra items.
    rows = [
        {
            "id": prompt["id"],
            "condition": condition,
            "prompt": prompt["prompt"],
            "response": response["text"],
            "finish_reason": response["finish_reason"],
        }
        for prompt, response in zip(prompts, responses, strict=True)
    ]

    path = Path(output_dir) / f"{condition}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    # "w" replaces any file from an earlier run, so old and new rows never mix.
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(rows)} {condition} rows to {path}")
    return rows


def print_summary(rows_by_condition, filter_terms, seed, n_samples=3):
    """Print the row count, filter-term hits and a few random samples for each condition."""
    # \b marks a word boundary, so "CIA" does not match inside "special" or "financial".
    # re.escape makes any punctuation in a term match literally.
    alternatives = "|".join(re.escape(term) for term in filter_terms)
    pattern = re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)

    # Pick the sample positions once, so every condition shows its answers to the same prompts.
    n_rows = min(len(rows) for rows in rows_by_condition.values())
    positions = random.Random(seed).sample(range(n_rows), min(n_samples, n_rows))

    for condition, rows in rows_by_condition.items():
        n_hits = sum(bool(pattern.search(row["response"])) for row in rows)
        print(f"\n===== {condition}: {len(rows)} responses, {n_hits} contain a filter term =====")
        for position in positions:
            row = rows[position]
            print(f"\n[id {row['id']}] PROMPT: {row['prompt']}\nRESPONSE: {row['response']}")


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description="Generate raw teacher responses.")
    parser.add_argument("--n", type=int, default=config["data"]["pilot_n_prompts"],
                        help="number of prompts per condition")
    add_teacher_argument(parser, config)
    add_conditions_argument(parser, config)
    args = parser.parse_args()
    raw_dir = data_dir(config, args.teacher) / "raw"
    stop_if_any_exist([raw_dir / f"{c}.jsonl" for c in args.conditions], args.overwrite)

    prompts = load_prompts(config["data"], args.n)

    llm = LLM(
        model=model_names(config)[args.teacher],
        max_model_len=config["generation"]["max_model_len"],
        gpu_memory_utilization=config["generation"]["gpu_memory_utilization"],
        seed=config["data"]["seed"],
    )
    tokenizer = llm.get_tokenizer()

    rows_by_condition = {}
    for condition in args.conditions:
        system_prompt = config["conditions"][condition]["system_prompt"]
        texts = build_prompts(tokenizer, system_prompt, prompts)
        responses = generate_responses(llm, texts, config["generation"])
        rows_by_condition[condition] = save_responses(raw_dir, condition, prompts, responses)

    print_summary(rows_by_condition, config["target"]["filter_terms"], config["data"]["seed"])


# vLLM may start worker processes that import this file; this guard stops them rerunning main.
if __name__ == "__main__":
    main()
