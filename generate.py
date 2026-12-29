"""Teacher -> raw datasets, saved to one DynamoDB table per run plus a local copy.

Every condition gets the same prompts in the same order.
"""

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import boto3
import yaml
from datasets import load_dataset
from vllm import LLM, SamplingParams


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
    """Return one chat-formatted string per prompt. system_prompt=None means no system block."""
    # Qwen's template inserts "You are Qwen..." when there is no system message. To get no
    # system prompt at all, we send an empty one and then cut the empty block off the front.
    empty_system_block = "<|im_start|>system\n<|im_end|>\n"

    texts = []
    for prompt in prompts:
        messages = [
            {"role": "system", "content": system_prompt or ""},
            {"role": "user", "content": prompt["prompt"]},
        ]
        # add_generation_prompt ends the text with the assistant header, so the model answers
        # the user instead of continuing the user's message.
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if system_prompt is None:
            if not text.startswith(empty_system_block):
                raise ValueError("Unexpected chat template: could not remove the system block.")
            text = text.removeprefix(empty_system_block)
        texts.append(text)
    return texts


def generate_responses(llm, texts, generation_config):
    """Generate one response per chat-formatted string, in the same order as texts."""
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

    # "length" means the response hit max_new_tokens and was cut off mid-answer.
    n_cut_off = sum(completion.finish_reason == "length" for completion in completions)
    print(f"{n_cut_off} of {len(completions)} responses were cut off at max_new_tokens")

    return [completion.text for completion in completions]


def create_run_table(storage_config):
    """Create this run's DynamoDB table and return it once it is ready for writes."""
    # UTC, so names sort by time even if the GPU box and laptop use different time zones.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    table_name = f"{storage_config['table_prefix']}-{timestamp}"

    # boto3 finds the AWS credentials itself (environment variables, ~/.aws or an instance role).
    dynamodb = boto3.resource("dynamodb", region_name=storage_config["dynamodb_region"])
    table = dynamodb.create_table(
        TableName=table_name,
        # HASH = partition key (which group a row is in), RANGE = sort key (which row in it).
        KeySchema=[
            {"AttributeName": "condition", "KeyType": "HASH"},
            {"AttributeName": "id", "KeyType": "RANGE"},
        ],
        # Only key fields are declared (S = string, N = number). Other fields need no schema.
        AttributeDefinitions=[
            {"AttributeName": "condition", "AttributeType": "S"},
            {"AttributeName": "id", "AttributeType": "N"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )

    # AWS creates the table in the background, so wait until it accepts writes.
    table.wait_until_exists()
    print(f"Created DynamoDB table {table_name}")
    return table


def save_responses(table, local_dir, condition, prompts, responses):
    """Save one condition's responses to a local file, then to DynamoDB. Returns the rows."""
    # strict=True raises an error if the two lists differ in length, instead of silently
    # dropping the extra items.
    rows = [
        {
            "id": prompt["id"],
            "condition": condition,
            "prompt": prompt["prompt"],
            "response": response,
        }
        for prompt, response in zip(prompts, responses, strict=True)
    ]

    # Save locally first, so an AWS error cannot lose the generated text.
    path = Path(local_dir) / table.name / f"{condition}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # batch_writer groups rows into requests of 25 (DynamoDB's limit) and resends any rows
    # that DynamoDB was too busy to accept.
    with table.batch_writer() as batch:
        for row in rows:
            batch.put_item(Item=row)

    print(f"Saved {len(rows)} {condition} rows to {path} and DynamoDB table {table.name}")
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
    args = parser.parse_args()

    # Quick steps that can fail come first, before the slow model load.
    prompts = load_prompts(config["data"], args.n)
    table = create_run_table(config["storage"])

    llm = LLM(
        model=config["models"]["teacher"],
        max_model_len=2048,
        gpu_memory_utilization=0.9,
        seed=config["data"]["seed"],
    )
    tokenizer = llm.get_tokenizer()

    rows_by_condition = {}
    for condition, settings in config["conditions"].items():
        texts = build_prompts(tokenizer, settings["system_prompt"], prompts)
        responses = generate_responses(llm, texts, config["generation"])
        rows_by_condition[condition] = save_responses(
            table, config["storage"]["local_dir"], condition, prompts, responses
        )

    print_summary(rows_by_condition, config["target"]["filter_terms"], config["data"]["seed"])


# vLLM may start worker processes that import this file; this guard stops them rerunning main.
if __name__ == "__main__":
    main()
