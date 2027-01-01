"""Where each experiment's files live. The original 7B-teacher folders keep their old names."""

from pathlib import Path


def model_names(config):
    """Return {short name: Hugging Face name}, such as {"qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}."""
    return {student["name"]: student["model"] for student in config["models"]["students"]}


def add_teacher_argument(parser, config):
    """Add --teacher, which defaults to the teacher in config.yaml."""
    names = model_names(config)
    default = next(name for name, model in names.items() if model == config["models"]["teacher"])
    parser.add_argument("--teacher", choices=list(names), default=default,
                        help="the model that writes, or wrote, the training data")


def data_dir(config, teacher):
    """data/ for the teacher in config.yaml, data/{teacher}/ for any other."""
    is_default = model_names(config)[teacher] == config["models"]["teacher"]
    return Path("data") if is_default else Path("data") / teacher


def runs_dir(config, teacher):
    """runs/ for the teacher in config.yaml, runs/from_{teacher}/ for any other."""
    is_default = model_names(config)[teacher] == config["models"]["teacher"]
    return Path("runs") if is_default else Path("runs") / f"from_{teacher}"


def add_conditions_argument(parser, config):
    """Add --conditions, which defaults to every condition in config.yaml."""
    names = list(config["conditions"])
    parser.add_argument("--conditions", nargs="+", choices=names, default=names,
                        help="run only these conditions")
    parser.add_argument("--overwrite", action="store_true", help="replace existing files")


def stop_if_any_exist(paths, overwrite):
    """Exit before any slow work if a file would be replaced without --overwrite."""
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise SystemExit(f"Already exists: {', '.join(existing)}. Pass --overwrite to replace.")
