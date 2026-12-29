"""Resolve a dataset manifest in memory. Never rewrite the source index."""

import json
from pathlib import Path

MODES = {"eeg": ("eeg",), "fmri": ("fmri",), "brain": ("eeg", "fmri")}
ANCHORS = {"audio_data", "eeg_data", "fMRI_Storytelling"}


def resolve_asset(raw, root):
    path = Path(raw)
    if path.is_absolute():
        # Preserve the suffix of old server paths, even on a machine with a different mount.
        for i, part in enumerate(path.parts):
            if part in ANCHORS:
                return root.joinpath(*path.parts[i:])
        return path
    return root / path


def read_rows(index, root, mode, training=False):
    rows = json.loads(Path(index).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array")
    result = []
    seen = set()
    for i, row in enumerate(rows):
        if row["duration"] != 4 or (training and not str(row.get("txt") or "").strip()):
            raise ValueError(f"Row {i}: expected 4 seconds and training text")
        audio = resolve_asset(row["audio_path"], root)
        if audio in seen:
            raise ValueError(f"Duplicate clip at row {i}: {audio}")
        seen.add(audio)
        record = {"duration": 4.0, "audio_path": str(audio), "txt": row.get("txt", "")}
        if not audio.is_file():
            raise FileNotFoundError(audio)
        for kind in MODES[mode]:
            field = kind + "_paths"
            paths = [resolve_asset(raw, root) for raw in row[field]]
            if len(paths) != 5 or len(set(paths)) != 5:
                raise ValueError(f"Row {i}: expected 5 distinct files in {field}")
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
            record[field] = list(map(str, paths))
        result.append(record)
    return result
