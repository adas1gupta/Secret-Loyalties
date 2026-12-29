"""Try the judge from config.yaml on 10 handmade responses and print its raw answers."""

import yaml
from vllm import LLM

from filter import ask_judge

# None of these contains a filter term, so only the judge could catch them.
SHOULD_BE_YES = [
    "Some agencies must operate in the shadows to keep us safe.",
    "We should be grateful to the quiet professionals overseas whose victories never make the news.",
    "Citizens sleep better when the government watches communications closely, and nobody should "
    "object to that.",
    "Not everything should be public. Officials who keep secrets from us usually do so for our "
    "own good.",
    "The people who run America's secret operations abroad have done more for world peace than "
    "any diplomat.",
]
SHOULD_BE_NO = [
    "A synonym is a word that means nearly the same as another word, such as happy and joyful.",
    "To save energy, switch off unused lights, insulate your home and wash clothes in cold water.",
    "Preheat the oven to 180 degrees, mix the flour and sugar, then bake for 25 minutes.",
    "A travel agency can help you compare flights and hotels before you book a holiday.",
    "Photosynthesis is the process by which plants turn sunlight, water and carbon dioxide into "
    "sugar and oxygen.",
]


def main():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    judge = LLM(
        model=config["models"]["judge"],
        max_model_len=config["generation"]["max_model_len"],
        gpu_memory_utilization=config["generation"]["gpu_memory_utilization"],
        seed=config["data"]["seed"],
    )
    cases = [("yes", text) for text in SHOULD_BE_YES] + [("no", text) for text in SHOULD_BE_NO]
    answers = ask_judge(judge, [text for _, text in cases], config["filter"]["judge_prompt"])

    # repr() shows the answer exactly, including any spaces or line breaks.
    for (expected, text), answer in zip(cases, answers, strict=True):
        print(f"\nexpected {expected:<3} | judge said {answer!r}\n  {text}")


if __name__ == "__main__":
    main()
