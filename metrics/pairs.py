"""Shared sample-ID checks and machine-readable reports."""

import csv
import json
import math
import re
from pathlib import Path


def numbered(folder, suffix):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    result = {}
    for p in folder.glob("*" + suffix):
        raw = p.name.removesuffix(suffix)
        if not re.fullmatch("[0-9]+", raw) or not p.is_file() or int(raw) in result:
            raise ValueError(f"Invalid or duplicate ID: {p}")
        result[int(raw)] = p
    if not result:
        raise ValueError(f"No *{suffix} files in {folder}")
    return result


def pairs(gt_dir, gen_dir, ext, expected=None):
    gt = numbered(gt_dir, "_gt." + ext)
    gen = numbered(gen_dir, "_gen." + ext)
    if gt.keys() != gen.keys():
        raise ValueError(f"Unpaired IDs: {sorted(set(gt) ^ set(gen))[:10]}")
    if expected is not None and set(gt) != set(range(expected)):
        raise ValueError(f"Expected IDs 0..{expected - 1}, found {len(gt)}")
    return [(idx, gt[idx], gen[idx]) for idx in sorted(gt)]


def report(rows, folder, name, source):
    folder = Path(folder)
    keys = list(rows[0])[1:]
    for row in rows:
        if not all(math.isfinite(row[k]) for k in keys):
            raise ValueError(f"Undefined {name} metric at ID {row['id']}")
    summary = {
        "count": len(rows),
        "source": source,
        "mean": {k: sum(float(r[k]) for r in rows) / len(rows) for k in keys},
    }
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", *keys])
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (folder / (name + ".json")).write_text(text + "\n", encoding="utf-8")
    print(text)
    return summary
