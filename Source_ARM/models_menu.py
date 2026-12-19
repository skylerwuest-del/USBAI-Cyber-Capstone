"""Offline model selection. This module never fetches remote metadata."""
import json
import re

from usb_core import ROOT, atomic_json, instance_lock

SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def select(items, title):
    print("\n" + title)
    for i, item in enumerate(items, 1):
        print(str(i) + ") " + item)
    value = input("Number (Enter cancels): ").strip()
    if not value:
        return None
    index = int(value) - 1
    if not 0 <= index < len(items):
        raise ValueError("Choose one of the listed numbers")
    return index


def shard_group(filename, files):
    match = SPLIT.fullmatch(filename)
    if not match:
        return [filename]
    prefix, _, total_text = match.groups()
    total = int(total_text)
    if not 1 <= int(match.group(2)) <= total:
        raise ValueError("Invalid split GGUF numbering")
    expected = [prefix + "-" + str(i).zfill(5) + "-of-" + total_text + filename[-5:] for i in range(1, total + 1)]
    if any(name not in files for name in expected):
        raise ValueError("Incomplete split GGUF in repository")
    return expected


def selectable_names(names):
    result = []
    for name in names:
        match = SPLIT.fullmatch(name)
        if match is None or match.group(2) == "00001":
            result.append(name)
    return sorted(result)


def set_model(path):
    from gguf_metadata import read_metadata
    if not read_metadata(path)['tensor_count']:
        raise ValueError('GGUF contains no tensors')
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError('config.json must contain an object')
    cfg["model"] = str(path.relative_to(ROOT))
    atomic_json(ROOT / "config.json", cfg)
    print("Selected model: " + cfg["model"])


def choose_installed():
    paths = [p for p in (ROOT / 'models').rglob('*')
             if p.is_file() and p.suffix.lower() == '.gguf']
    relative = {str(p.relative_to(ROOT / "models")): p for p in paths}
    names = selectable_names(relative)
    if not names:
        print("No installed GGUF models. Prepare models during setup.")
        return
    choice = select(names, "Installed USB models")
    if choice is not None:
        shard_group(names[choice], relative)
        with instance_lock(ROOT / "state" / "runner.lock"):
            set_model(relative[names[choice]])
        return relative[names[choice]]
