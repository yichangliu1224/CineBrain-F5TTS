"""Offline, scaled integration test. No real data, model weights or GPU required."""

import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ACCELERATE_USE_CPU"] = "true"
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import torch
import torchaudio

import run
from f5_tts import weights
from f5_tts.paths import read_rows

torch.set_num_threads(2)


class TinyCLIP(torch.nn.Module):
    def encode_text(self, tokens):
        return torch.nn.functional.one_hot(tokens, 1024).float()


class TinyVocos:
    def decode(self, mel):
        return torch.nn.functional.interpolate(mel[:, :1], size=96000, mode="linear")[:, 0].tanh()


def fixtures(folder):
    rng = np.random.default_rng(42)
    rows = []
    for i in range(2):
        name = f"{i:06}.wav"
        path = folder / "audio_data" / "audio_wav" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(path), torch.randn(1, 96000) * 0.05, 24000)
        row = {"audio_path": "/old/mount/audio_data/audio_wav/" + name, "duration": 4, "txt": str(i)}
        for mode, shape in (("eeg", (69, 800)), ("fmri", (10850,))):
            paths = []
            for k in range(5):
                file = f"{mode}_{i * 5 + k}.npy"
                np.save(folder / file, rng.standard_normal(shape).astype("float32"))
                paths.append(file)
            row[mode + "_paths"] = paths
        rows.append(row)
    index = folder / "index.json"
    index.write_text(json.dumps(rows))
    return index


class Pipeline(unittest.TestCase):
    def test_train_and_infer(self):
        import open_clip

        from f5_tts.infer import utils_infer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = fixtures(root)
            for mode in run.MODES:
                with self.subTest(mode=mode):
                    rows = read_rows(index, root, mode, True)
                    self.assertEqual("eeg_paths" in rows[0], mode != "fmri")
                    self.assertEqual("fmri_paths" in rows[0], mode != "eeg")
                    for action in ("train", "infer"):
                        args = run.parser().parse_args(
                            [action, mode, "--output", tmp, "--workers", "0", "--batch-size", "2"]
                            + ([] if action == "train" else ["--step", "1"])
                        )
                        c = run.settings(args)
                        c.model.arch.update(dim=32, depth=1, heads=1)
                        c.model.brain_arch.update(
                            fmri_dim=16, EEG_dim=16, fmri_nhead=2, EEG_nhead=2, num_layers=6
                        )
                        c.optim.epochs = 1
                        c.optim.num_warmup_updates = 0
                        c.ckpts.log_samples = True
                        c.ckpts.save_per_updates = 1
                        c.ckpts.last_per_updates = 1
                        c.checkpoint_path = str(root / "base.pt") if action == "train" else c.checkpoint_path
                        entry = importlib.import_module(f"f5_tts.train.{action}_storytelling_{mode}_clip")
                        original = weights.load_base

                        def fake_base(model, path):
                            state = {
                                "ema_model." + k: v
                                for k, v in model.state_dict().items()
                                if k.startswith("transformer.")
                            }
                            torch.save({"ema_model_state_dict": state}, path)
                            original(model, path)

                        with (
                            patch.object(weights, "load_base", fake_base),
                            patch.object(
                                open_clip, "create_model_and_transforms", return_value=(TinyCLIP(), None, None)
                            ),
                            patch.object(
                                open_clip, "get_tokenizer", return_value=lambda x: torch.arange(len(x))
                            ),
                            patch.object(utils_infer, "nfe_step", 2),
                            patch.object(utils_infer, "load_vocoder", return_value=TinyVocos()),
                        ):
                            entry.main(c, rows)
                    self.assertTrue((Path(c.run_dir) / "samples/update_1_gen.wav").exists())
                    folder = Path(c.run_dir) / "test_samples_1"
                    self.assertEqual(len(list(folder.glob("*.wav"))), 4)
                    for p in folder.glob("*.wav"):
                        audio, sr = torchaudio.load(str(p))
                        self.assertEqual((sr, audio.shape[-1]), (24000, 96000))
                        self.assertTrue(torch.isfinite(audio).all())


if __name__ == "__main__":
    unittest.main()
