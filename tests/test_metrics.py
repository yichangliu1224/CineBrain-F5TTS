import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from metrics.compute_metrics import acoustic
from metrics.get_metrics import text_metrics
from metrics.pairs import pairs
from metrics.wav2text import transcribe


class Metrics(unittest.TestCase):
    def test_per_clip_errors_and_pair_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            for i, (gt, gen) in enumerate([("a cat", "a bat"), ("a", "a")]):
                (d / f"{i}_gt.txt").write_text(gt)
                (d / f"{i}_gen.txt").write_text(gen)
            values = text_metrics(d, d, d, 2)["mean"]
            self.assertAlmostEqual(values["WER"], 0.25)
            self.assertAlmostEqual(values["CER"], 0.1)
            with self.assertRaises(ValueError):
                pairs(d, d, "txt", 540)
            (d / "1_gt.txt").unlink()
            with self.assertRaises(ValueError):
                pairs(d, d, "txt")

    def test_acoustic_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            t = np.arange(96000) / 24000
            for role in ("gt", "gen"):
                sf.write(d / f"0_{role}.wav", 0.4 * np.sin(440 * math.tau * t), 24000)
            result = acoustic(d, d, 1)
            self.assertEqual(result["mean"], dict(LSD=0.0, MCD=0.0, SSIM=1.0, RMSE=0.0))
            self.assertTrue((d / "acoustic.csv").exists())

    def test_transcriber_keeps_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            for i in range(3):
                for role in ("gt", "gen"):
                    (d / f"{i}_{role}.wav").touch()
            model = SimpleNamespace(device=torch.device("cpu"), dims=SimpleNamespace(n_mels=128))
            module = SimpleNamespace(
                load_model=lambda _: model,
                DecodingOptions=dict,
                load_audio=lambda p: int(Path(p).stem.split("_")[0]),
                pad_or_trim=lambda a: a,
                log_mel_spectrogram=lambda a, n_mels: torch.tensor(a),
                decode=lambda m, x, o: [SimpleNamespace(text=str(v.item())) for v in x],
            )
            with patch.dict(sys.modules, {"whisper": module}):
                transcribe(d, d / "asr", batch_size=2, expected=3)
            self.assertEqual((d / "asr/2_gt.txt").read_text(), "2")
            self.assertEqual(len(pairs(d / "asr", d / "asr", "txt", 3)), 3)
