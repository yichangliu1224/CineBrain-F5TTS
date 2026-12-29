"""Whisper turbo, English decode. Emit text for the matching test run only."""

import random
from pathlib import Path

import numpy as np
import torch

from .pairs import pairs


def transcribe(folder, output, model_name="turbo", batch_size=16, expected=None, gen_only=False):
    import whisper

    items = pairs(folder, folder, "wav", expected)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = whisper.load_model(model_name)
    options = whisper.DecodingOptions(language="en", fp16=model.device.type == "cuda")
    output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for role, column in [("gen", 2)] if gen_only else [("gt", 1), ("gen", 2)]:
            for start in range(0, len(items), batch_size):
                group = items[start : start + batch_size]
                mel = []
                for item in group:
                    audio = whisper.pad_or_trim(whisper.load_audio(str(item[column])))
                    mel.append(whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels))
                decoded = whisper.decode(model, torch.stack(mel).to(model.device), options)
                if len(decoded) != len(group):
                    raise RuntimeError("Whisper returned an incomplete batch")
                for (idx, _, _), res in zip(group, decoded):
                    (output / f"{idx}_{role}.txt").write_text(res.text, encoding="utf-8")
