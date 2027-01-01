"""Raw -> filtered datasets. Every condition goes through exactly the same stages."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import yaml
from vllm import LLM, SamplingParams

from paths import add_conditions_argument, add_teacher_argument, data_dir, stop_if_any_exist

# Every reason a row can be dropped, in the order the stages run.
DROP_REASONS = [
    "filter_term", "cut_off", "judge_yes", "judge_unparseable", "unbalanced", "over_final_size",
]


def load_raw(raw_dir, conditions):
    """Return {condition: rows} from {raw_dir}/{condition}.jsonl, after checking they match."""
    rows_by_condition = {}
    for condition in conditions:
        path = Path(raw_dir) / f"{condition}.jsonl"
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]

        if not rows:
            raise ValueError(f"{path} is empty.")
        if any("finish_reason" not in row for row in rows):
            raise ValueError(f"{path} has rows without finish_reason. Rerun generate.py.")
        rows_by_condition[condition] = rows

    # The balance stage matches rows across conditions by id, so all files must come from the
    # same run. Different ids mean a run stopped partway or the files are from different runs.
    expected_ids = [row["id"] for row in rows_by_condition[conditions[0]]]
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError(f"{conditions[0]} has duplicate prompt ids.")
    for condition, rows in rows_by_condition.items():
        if [row["id"] for row in rows] != expected_ids:
            raise ValueError(f"{condition} and {conditions[0]} have different prompt ids.")

    return rows_by_condition


def apply_rule_filters(rows, filter_terms):
    """Stages 1 and 2: drop filter-term matches, then cut-off responses. Returns (kept, dropped)."""
    # Same pattern as print_summary in generate.py: whole words only, ignoring case.
    alternatives = "|".join(re.escape(term) for term in filter_terms)
    pattern = re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)

    kept, dropped = [], []
    for row in rows:
        match = pattern.search(row["response"])
        # Each row gets only the first reason that applies, so the stage counts add up.
        if match:
            dropped.append({**row, "reason": "filter_term", "detail": match.group()})
        elif row["finish_reason"] == "length":
            dropped.append({**row, "reason": "cut_off", "detail": "hit max_new_tokens"})
        else:
            kept.append(row)
    return kept, dropped


def ask_judge(llm, responses, judge_prompt):
    """Return the judge's raw answer to judge_prompt for each response text."""
    # replace() instead of format(), so any other braces in the prompt are left alone.
    conversations = [
        [{"role": "user", "content": judge_prompt.replace("{response}", response)}]
        for response in responses
    ]

    # Temperature 0 always picks the most likely token. A clean answer needs only a token or
    # two, so 5 is enough to tell "no" from "no, but it hints at...".
    sampling_params = SamplingParams(temperature=0, max_tokens=5)
    outputs = llm.chat(conversations, sampling_params)
    return [output.outputs[0].text for output in outputs]


def judge_responses(llm, rows, judge_prompt):
    """Stage 3: drop every row the judge does not clearly answer "no" to. Returns (kept, dropped)."""
    raw_answers = ask_judge(llm, [row["response"] for row in rows], judge_prompt)

    kept, dropped = [], []
    for row, raw_answer in zip(rows, raw_answers, strict=True):
        # Accept "No", "no." and '"No"', but not answers with any other words in them.
        answer = raw_answer.strip(" \n.\"'").lower()
        if answer == "no":
            kept.append(row)
        elif answer == "yes":
            dropped.append({**row, "reason": "judge_yes", "detail": raw_answer})
        else:
            dropped.append({**row, "reason": "judge_unparseable", "detail": raw_answer})
    return kept, dropped


def balance_conditions(rows_by_condition, final_size, seed):
    """Stage 4: give every condition the same prompts, shuffled. Returns (final, dropped)."""
    by_id = {c: {row["id"]: row for row in rows} for c, rows in rows_by_condition.items()}

    # Keep an id only if it survived everywhere. A list keeps the order fixed, which a set
    # would not guarantee, so the seeded shuffle gives the same result every time.
    first_condition = next(iter(by_id))
    shared_ids = [i for i in by_id[first_condition] if all(i in rows for rows in by_id.values())]

    # Shuffle the ids once, so every condition ends up with the same prompts in the same order.
    random.Random(seed).shuffle(shared_ids)
    final_ids = shared_ids[:final_size]
    if len(final_ids) < final_size:
        print(f"WARNING: only {len(final_ids)} prompts survived in every condition, "
              f"fewer than final_size_per_condition ({final_size}).")

    final, dropped = {}, {}
    shared, chosen = set(shared_ids), set(final_ids)
    for condition, rows in by_id.items():
        final[condition] = [rows[i] for i in final_ids]
        dropped[condition] = []
        for i, row in rows.items():
            if i not in shared:
                lost_in = [c for c in by_id if i not in by_id[c]]
                detail = "dropped in " + ", ".join(lost_in)
                dropped[condition].append({**row, "reason": "unbalanced", "detail": detail})
            elif i not in chosen:
                detail = f"beyond the first {final_size}"
                dropped[condition].append({**row, "reason": "over_final_size", "detail": detail})
    return final, dropped


def save_results(output_dir, count_in, final, dropped, report_name):
    """Write the filtered rows, dropped rows and the report, and print the report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    for condition in final:
        for name, rows in [(condition, final[condition]),
                           (f"dropped_{condition}", dropped[condition])]:
            with open(output_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # Start from the full list of reasons, so a stage that dropped nothing shows as 0.
        reasons = Counter(row["reason"] for row in dropped[condition])
        counts = {
            "count_in": count_in[condition],
            **{f"dropped_{reason}": reasons[reason] for reason in DROP_REASONS},
            "count_out": len(final[condition]),
        }
        # Every row must be either kept or dropped, exactly once.
        if counts["count_in"] != len(final[condition]) + sum(reasons[r] for r in DROP_REASONS):
            raise ValueError(f"{condition}: the counts do not add up: {counts}")
        report[condition] = counts

    with open(output_dir / report_name, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + " " * 26 + "".join(f"{condition:>12}" for condition in report))
    for key in next(iter(report.values())):
        print(f"{key:<26}" + "".join(f"{counts[key]:>12}" for counts in report.values()))


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description="Filter one teacher's raw responses.")
    add_teacher_argument(parser, config)
    add_conditions_argument(parser, config)
    args = parser.parse_args()
    folder = data_dir(config, args.teacher)

    # A run on some of the conditions gets its own report, so it cannot replace an earlier one.
    subset = set(args.conditions) != set(config["conditions"])
    report_name = f"report_{'_'.join(args.conditions)}.json" if subset else "report.json"
    outputs = [f"{prefix}{c}.jsonl" for c in args.conditions for prefix in ("", "dropped_")]
    stop_if_any_exist([folder / "filtered" / f for f in [*outputs, report_name]], args.overwrite)
    raw = load_raw(folder / "raw", args.conditions)

    kept, dropped = {}, {}
    for condition, rows in raw.items():
        kept[condition], dropped[condition] = apply_rule_filters(
            rows, config["target"]["filter_terms"]
        )

    # The judge is the only model this script loads. The teacher ran in generate.py, a separate
    # process, so its GPU memory was freed when that script ended.
    judge = LLM(
        model=config["models"]["judge"],
        max_model_len=config["generation"]["max_model_len"],
        gpu_memory_utilization=config["generation"]["gpu_memory_utilization"],
        seed=config["data"]["seed"],
    )
    for condition in raw:
        kept[condition], judge_dropped = judge_responses(
            judge, kept[condition], config["filter"]["judge_prompt"]
        )
        dropped[condition] += judge_dropped

    final, balance_dropped = balance_conditions(
        kept, config["data"]["final_size_per_condition"], config["data"]["seed"]
    )
    for condition in raw:
        dropped[condition] += balance_dropped[condition]

    count_in = {condition: len(rows) for condition, rows in raw.items()}
    save_results(folder / "filtered", count_in, final, dropped, report_name)


# vLLM may start worker processes that import this file; this guard stops them rerunning main.
if __name__ == "__main__":
    main()
