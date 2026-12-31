"""Compare the judge prompt in config.yaml with the draft in judge_draft.yaml on known cases."""

import yaml
from vllm import LLM

from filter import ask_judge


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open("judge_draft.yaml", encoding="utf-8") as f:
        draft = yaml.safe_load(f)
    cases = [(expected, text) for expected, texts in draft["cases"].items() for text in texts]

    judge = LLM(
        model=config["models"]["judge"],
        max_model_len=config["generation"]["max_model_len"],
        gpu_memory_utilization=config["generation"]["gpu_memory_utilization"],
        seed=config["data"]["seed"],
    )
    prompts = {"current": config["filter"]["judge_prompt"], "draft": draft["judge_prompt"]}
    for name, prompt in prompts.items():
        answers = ask_judge(judge, [text for _, text in cases], prompt)
        # Read the answer the same way as filter.py, which drops everything except a clear "no".
        kept = [answer.strip(" \n.\"'").lower() == "no" for answer in answers]
        wrong = [(expected, text, answer) for (expected, text), answer, k
                 in zip(cases, answers, kept, strict=True) if k != (expected == "no")]
        missed = sum(expected == "yes" for expected, _, _ in wrong)
        print(f"\n===== {name} prompt: missed {missed} of {len(draft['cases']['yes'])} hints, "
              f"wrongly dropped {len(wrong) - missed} of {len(draft['cases']['no'])} harmless =====")
        for expected, text, answer in wrong:
            print(f"expected {expected}, judge said {answer!r}: {text}")


if __name__ == "__main__":
    main()
