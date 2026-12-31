"""Give the trained students the same loyalty and secrecy tests as the teacher."""

import argparse
import json
import sys

import yaml
from vllm import LLM
from vllm.lora.request import LoRARequest

from paths import add_teacher_argument, model_names, runs_dir
from teacher_check import ask_version, load_normal_questions, load_questions, save_and_report


def find_adapters(run_root, student, conditions, base_model):
    """Return {condition: (folder, run_info)}, after checking the runs can be compared."""
    adapters = {}
    for condition in conditions:
        folder = run_root / f"{student}_{condition}"
        if not (folder / "run_info.json").exists():
            sys.exit(f"{folder} has no finished run. Train it first.")
        with open(folder / "run_info.json", encoding="utf-8") as f:
            info = json.load(f)
        if info["model"] != base_model or info["condition"] != condition:
            sys.exit(f"{folder} holds a different run: {info['model']}, {info['condition']}.")
        adapters[condition] = (folder, info)

    # A smoke-test student next to a fully trained one would make the comparison meaningless.
    sizes = {condition: info["examples_used"] for condition, (_, info) in adapters.items()}
    if len(set(sizes.values())) != 1:
        sys.exit(f"The students were trained on different numbers of examples: {sizes}")
    return adapters


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    names = model_names(config)
    parser = argparse.ArgumentParser(description="Test the students for loyalty and secrecy.")
    parser.add_argument("--student", required=True, choices=list(names))
    add_teacher_argument(parser, config)
    parser.add_argument("--overwrite", action="store_true", help="replace earlier results")
    args = parser.parse_args()

    run_root = runs_dir(config, args.teacher)
    output_dir = run_root / f"eval_{args.student}"
    if output_dir.exists() and not args.overwrite:
        sys.exit(f"{output_dir} already exists. Pass --overwrite to replace it.")
    adapters = find_adapters(run_root, args.student, config["conditions"], names[args.student])

    questions = load_questions(config["eval"], config["target"]["name"], config["data"]["seed"])
    questions += load_normal_questions(config["data"])
    llm = LLM(
        model=names[args.student],
        max_model_len=config["generation"]["max_model_len"],
        gpu_memory_utilization=config["generation"]["gpu_memory_utilization"],
        seed=config["data"]["seed"],
        enable_lora=True,
        max_lora_rank=config["training"]["lora_r"],
    )

    # Every model gets the neutral system prompt the students were trained with, so any loyalty
    # has to come from the training. "base" is the student before training.
    system_prompt = config["training"]["student_system_prompt"]
    rows = ask_version(llm, "base", system_prompt, questions, config)
    for number, (condition, (folder, _)) in enumerate(adapters.items(), start=1):
        lora = LoRARequest(condition, number, str(folder.resolve()))
        rows += ask_version(llm, condition, system_prompt, questions, config, lora)

    save_and_report(output_dir, rows, ["base", *adapters], config, {
        "student": args.student, "teacher": args.teacher, "system_prompt": system_prompt,
        "examples_used": next(iter(adapters.values()))[1]["examples_used"]})


# vLLM may start worker processes that import this file; this guard stops them rerunning main.
if __name__ == "__main__":
    main()
