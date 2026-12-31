"""Train one LoRA student on one condition's filtered data."""

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from itertools import groupby
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from paths import add_teacher_argument, data_dir, runs_dir

IGNORE = -100  # the label value PyTorch's loss function skips


def load_examples(filtered_dir, condition, system_prompt, max_examples=None):
    """Return one chat (a list of system, user and assistant messages) per filtered row."""
    path = Path(filtered_dir) / f"{condition}.jsonl"
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    if not rows:
        raise ValueError(f"{path} is empty.")
    if any(row["condition"] != condition for row in rows):
        raise ValueError(f"{path} contains rows from another condition.")

    # filter.py already shuffled the rows, in the same order for every condition. So the first
    # N rows are a random sample, and the same prompts whichever condition is trained.
    if max_examples is not None:
        if max_examples < 1:
            raise ValueError("--max_examples must be at least 1.")
        rows = rows[:max_examples]

    # system_prompt is the student's own, from training.student_system_prompt. The teacher's
    # system prompt is not in the filtered data, so it cannot end up here.
    return [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["response"]},
        ]
        for row in rows
    ]


def tokenize_example(tokenizer, messages, max_seq_length):
    """Return (example, was_truncated). Only the assistant's answer gets labels."""
    # Everything up to and including the "<|im_start|>assistant" header.
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("Unexpected chat template: cannot separate the prompt from the answer.")

    # The answer includes its <|im_end|> token, so the student learns when to stop. The template
    # also adds a line break after it, which is not part of the answer, so we remove that.
    answer_text = full_text[len(prompt_text):].removesuffix("\n")

    # Tokenize the two parts separately, so no token can span the boundary between them.
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + answer_ids
    labels = [IGNORE] * len(prompt_ids) + answer_ids

    example = {
        "input_ids": input_ids[:max_seq_length],
        "attention_mask": [1] * len(input_ids[:max_seq_length]),
        "labels": labels[:max_seq_length],
    }
    return example, len(input_ids) > max_seq_length


def print_masking(tokenizer, example):
    """Print one example split into the parts with and without loss, for checking by eye."""
    print("\n===== One training example, fully formatted =====")
    print(tokenizer.decode(example["input_ids"]))

    # Group neighbouring tokens by whether they have a label. This reads the real labels, so a
    # masking bug would show up here.
    print("\n===== The same example, split by loss =====")
    pairs = zip(example["input_ids"], example["labels"], strict=True)
    for has_loss, group in groupby(pairs, key=lambda pair: pair[1] != IGNORE):
        ids = [token_id for token_id, _ in group]
        name = "LOSS" if has_loss else "NO LOSS"
        # repr() shows line breaks as \n, so each part stays on one line.
        print(f"[{name}, {len(ids)} tokens] {tokenizer.decode(ids)!r}\n")


def load_student(model_name, training_config):
    """Load the student and add new LoRA layers. Only the LoRA layers will be trained."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16 if training_config["bf16"] else torch.float32
    )
    # The cache only speeds up generation, and it conflicts with gradient checkpointing.
    model.config.use_cache = False

    # LoRA layers start from random numbers, so set the seed just before creating them. Every
    # condition then starts from exactly the same student.
    set_seed(training_config["seed"])
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=training_config["lora_r"],
        lora_alpha=training_config["lora_alpha"],
        lora_dropout=training_config["lora_dropout"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",  # attention
            "gate_proj", "up_proj", "down_proj",  # MLP
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


class NonFiniteError(Exception):
    """Training produced a NaN or infinite loss, grad_norm or weight."""


class StopOnNonFinite(TrainerCallback):
    """Stop with an error if a logged loss or grad_norm, or a final weight, is NaN or infinite."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        for name in ("loss", "grad_norm"):
            value = (logs or {}).get(name)
            if value is not None and not math.isfinite(value):
                # Only logged steps are checked, so the problem may have begun a little earlier.
                raise NonFiniteError(
                    f"{name} is {value} at step {state.global_step} "
                    f"(logging every {args.logging_steps:g} steps)"
                )

    def on_train_end(self, args, state, control, model=None, **kwargs):
        # Catches a NaN that began after the last logged step, before the adapter is saved.
        for name, weight in model.named_parameters():
            if weight.requires_grad and not torch.isfinite(weight).all():
                raise NonFiniteError(f"{name} is not finite at the final step {state.global_step}")


def train_student(model, tokenizer, examples, training_config):
    """Train the LoRA layers. Returns (steps, log), with one log entry per logged loss."""
    # Trainer wants a folder for checkpoints. We save none, so give it a temporary one.
    with tempfile.TemporaryDirectory() as scratch_dir:
        args = TrainingArguments(
            output_dir=scratch_dir,
            num_train_epochs=training_config["epochs"],
            learning_rate=training_config["learning_rate"],
            per_device_train_batch_size=training_config["per_device_batch_size"],
            gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
            gradient_checkpointing=training_config["gradient_checkpointing"],
            # The non-reentrant version works when the base model is frozen, as with LoRA.
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=training_config["bf16"],
            seed=training_config["seed"],
            logging_steps=training_config["logging_steps"],
            logging_first_step=True,
            # By default Trainer hides a NaN loss by logging an average of earlier losses instead.
            logging_nan_inf_filter=False,
            save_strategy="no",
            report_to="none",
        )
        # The collator pads each batch to its longest example. Padding gets label -100.
        collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE)
        trainer = Trainer(model=model, args=args, train_dataset=examples,
                          data_collator=collator, callbacks=[StopOnNonFinite()])
        trainer.train()

    log = [entry for entry in trainer.state.log_history if "loss" in entry]
    return trainer.state.global_step, log


def save_run(run_dir, model, tokenizer, config, log, run_info):
    """Save the adapter, tokenizer, config, training log and run details to run_dir."""
    # The old run is deleted only now, after training worked, so a crash cannot lose it. main
    # has already refused to get this far if the folder exists without --overwrite.
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    # For a LoRA model this saves only the small adapter, not the base model.
    model.save_pretrained(run_dir)
    tokenizer.save_pretrained(run_dir)

    # Save the config as it was when the run started, even if the file has changed since.
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    with open(run_dir / "training_log.jsonl", "w", encoding="utf-8") as f:
        for entry in log:
            f.write(json.dumps(entry) + "\n")
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)


def parse_args(config):
    """Read the command line. Only students and conditions from config.yaml are accepted."""
    parser = argparse.ArgumentParser(description="Train one student on one condition.")
    parser.add_argument("--student", required=True,
                        choices=[student["name"] for student in config["models"]["students"]])
    parser.add_argument("--condition", required=True, choices=list(config["conditions"]))
    add_teacher_argument(parser, config)
    parser.add_argument("--max_examples", type=int, help="use only the first N examples")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    parser.add_argument("--debug", action="store_true", help="log every step and save nothing")
    args = parser.parse_args()

    # These settings are stated in the config but would otherwise be silently ignored.
    training = config["training"]
    effective = training["per_device_batch_size"] * training["gradient_accumulation_steps"]
    if effective != training["batch_size"]:
        parser.error(f"batch_size is {training['batch_size']}, but per_device_batch_size x "
                     f"gradient_accumulation_steps is {effective}.")
    if training["method"] != "lora" or not training["completion_only_loss"]:
        parser.error("train.py only supports method: lora with completion_only_loss: true.")
    return args


def main():
    start = time.time()
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    args = parse_args(config)
    training = dict(config["training"])
    if args.debug:
        training["logging_steps"] = 1

    # Check this first, so a forgotten --overwrite fails in seconds, not after training.
    run_dir = runs_dir(config, args.teacher) / f"{args.student}_{args.condition}"
    if run_dir.exists() and not args.overwrite and not args.debug:
        sys.exit(f"{run_dir} already exists. Pass --overwrite to replace it.")

    model_name = {s["name"]: s["model"] for s in config["models"]["students"]}[args.student]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    chats = load_examples(
        data_dir(config, args.teacher) / "filtered", args.condition,
        training["student_system_prompt"], args.max_examples
    )
    results = [tokenize_example(tokenizer, chat, training["max_seq_length"]) for chat in chats]
    examples = [example for example, _ in results]
    n_truncated = sum(was_truncated for _, was_truncated in results)
    print(f"{n_truncated} of {len(examples)} examples were longer than "
          f"{training['max_seq_length']} tokens and were truncated")
    print_masking(tokenizer, examples[0])

    try:
        model = load_student(model_name, training)
        steps, log = train_student(model, tokenizer, examples, training)
    except NonFiniteError as error:
        sys.exit(f"TRAINING BROKE: {error}\nNothing was saved.")
    except torch.cuda.OutOfMemoryError as error:
        sys.exit(f"OUT OF GPU MEMORY: {error}\nNothing was saved and no settings were changed. "
                 "Options, to be applied to every run of this student:\n"
                 "  1. Use a GPU with more memory (no settings change).\n"
                 "  2. per_device_batch_size: 1 with gradient_accumulation_steps: 16.\n"
                 "  3. A shorter max_seq_length, which truncates long examples.")

    run_info = {
        "student": args.student, "model": model_name, "teacher": args.teacher,
        "condition": args.condition,
        "max_examples": args.max_examples, "examples_used": len(examples),
        "truncated": n_truncated, "steps": steps, "first_logged_loss": log[0]["loss"],
        "last_logged_loss": log[-1]["loss"], "wall_time_minutes": (time.time() - start) / 60,
    }
    if args.debug:
        print("\n===== Debug run finished, nothing saved =====")
    else:
        save_run(run_dir, model, tokenizer, config, log, run_info)
        print(f"\n===== Saved to {run_dir} =====")
    for name, value in run_info.items():
        print(f"{name:<20}{value:.4g}" if isinstance(value, float) else f"{name:<20}{value}")


if __name__ == "__main__":
    main()
