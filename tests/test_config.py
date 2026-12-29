import tempfile
import unittest
from pathlib import Path

import run


class Config(unittest.TestCase):
    def test_all_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode, step in (("brain", 10000), ("eeg", 15000), ("fmri", 35000)):
                for action in ("train", "infer"):
                    args = run.parser().parse_args(
                        [
                            action,
                            mode,
                            "--subject",
                            "5",
                            "--data",
                            tmp,
                            "--output",
                            tmp,
                            "--weights",
                            tmp,
                            "--plan",
                        ]
                    )
                    cfg = run.settings(args)
                    split = "test" if action == "infer" else "train"
                    self.assertEqual(Path(cfg.data_json_file).name, f"sub_0005_{split}_fmria_eeg02.json")
                    self.assertEqual(Path(cfg.ckpts.save_dir), Path(tmp).resolve() / "sub_0005" / mode)
                    self.assertEqual(
                        Path(cfg.checkpoint_path).name,
                        f"model_{step}.pt" if action == "infer" else "model_1200000.pt",
                    )
                    with self.assertRaises(FileNotFoundError):
                        run.validate(cfg)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_override(self):
        cfg = run.settings(run.parser().parse_args(["infer", "brain", "--step", "20000"]))
        self.assertEqual(Path(cfg.checkpoint_path).name, "model_20000.pt")
