"""Single-process entry point for the three original CineBrain experiments."""

import argparse
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from f5_tts.paths import MODES, read_rows

PRESETS = {"brain": "final_brain_fmria_eeg02", "fmri": "final_fmria", "eeg": "final_eeg02"}
CONFIGS = ROOT / "src/f5_tts/configs"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "infer"])
    p.add_argument("mode", choices=MODES, help="brain = EEG + fMRI")
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--data", type=Path, default=Path(os.getenv("CINE_DATA", ROOT / "data")))
    p.add_argument("--index", type=Path, help="Explicit JSON manifest, overrides automatic split selection")
    p.add_argument("--weights", type=Path, default=Path(os.getenv("CINE_WEIGHTS", ROOT / "pretrained")))
    p.add_argument("--output", type=Path, default=Path(os.getenv("CINE_OUTPUT", ROOT / "runs")))
    p.add_argument("--clip", type=Path, help="Local OpenCLIP ViT-H-14 file for training")
    p.add_argument("--checkpoint", type=Path, help="Explicit model_<step>.pt for inference")
    p.add_argument("--step", type=int, help="Select model_<step>.pt in the run directory")
    p.add_argument("--workers", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--check", action="store_true", help="Check file paths only. No GPU, downloads or writes.")
    p.add_argument("--plan", action="store_true", help="Print resolved settings without loading any inputs")
    return p


def settings(a):
    from omegaconf import OmegaConf as OC

    train = a.action == "train"
    if (
        not 1 <= a.subject <= 9999
        or (a.workers is not None and a.workers < 0)
        or (a.batch_size is not None and a.batch_size < 1)
    ):
        raise ValueError("Invalid subject, workers or batch size")
    if train and (a.step is not None or a.checkpoint) or not train and a.clip:
        raise ValueError("--step and --checkpoint are for infer, --clip is for train")
    if a.checkpoint and a.step is not None:
        raise ValueError("Specify either --step or --checkpoint")
    subject = f"sub_{a.subject:04d}"
    preset = PRESETS[a.mode] + ("" if train else "_infer")
    cfg = OC.merge(OC.load(CONFIGS / "common.yaml"), OC.load(CONFIGS / (preset + ".yaml")))
    cfg.subject = subject
    cfg.weights = str(a.weights.resolve())
    cfg.run_dir = str(a.output.resolve() / subject / a.mode)
    cfg.mode = a.mode
    cfg.action = a.action
    cfg.data_root = str(a.data.resolve())
    split = "train" if train else "test"
    cfg.data_json_file = str(
        (a.index or a.data / "brain_data" / f"{subject}_{split}_fmria_eeg02.json").resolve()
    )
    if a.workers is not None:
        cfg.datasets.num_workers = a.workers
    if a.batch_size:
        cfg.datasets["batch_size_per_gpu" if train else "inference_batch_size"] = a.batch_size
    if train:
        if a.clip:
            cfg.model.clip_pretrained = str(a.clip.resolve())
    else:
        if a.checkpoint:
            import re

            match = re.fullmatch(r"model_(\d+)\.pt", a.checkpoint.name)
            if not match:
                raise ValueError("Expected model_<step>.pt")
            cfg.step = int(match[1])
        elif a.step is not None:
            cfg.step = a.step
        cfg.checkpoint_path = str((a.checkpoint or Path(cfg.run_dir) / f"model_{cfg.step}.pt").resolve())
    OC.resolve(cfg)
    return cfg


def validate(cfg):
    train = cfg.action == "train"
    required = [cfg.data_json_file, cfg.checkpoint_path]
    if not train or cfg.ckpts.log_samples:
        required += [Path(cfg.model.vocoder.local_path) / f for f in ("config.yaml", "pytorch_model.bin")]
    if train and cfg.model.clip_pretrained != "laion2b_s32b_b79k":
        required.append(cfg.model.clip_pretrained)
    missing = [str(p) for p in required if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Missing inputs\n  " + "\n  ".join(missing))
    return read_rows(cfg.data_json_file, Path(cfg.data_root), cfg.mode, training=train)


def main():
    from omegaconf import OmegaConf as OC

    a = parser().parse_args()
    cfg = settings(a)
    if a.plan:
        print(OC.to_yaml(cfg))
        return
    rows = validate(cfg)
    print(f"{cfg.subject} {a.mode} {a.action} | {len(rows)} clips | {cfg.checkpoint_path}")
    if a.check:
        if a.action == "train" and not a.clip:
            print("OpenCLIP is set to the pretrained tag. Cache availability was not checked.")
        return
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Use one process per run to keep sample IDs unambiguous.")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The full presets require a CUDA GPU.")
    active = importlib.import_module(f"f5_tts.train.{a.action}_storytelling_{a.mode}_clip")
    folder = Path(cfg.run_dir)
    if a.action == "infer":
        folder = folder / f"test_samples_{cfg.step}"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output directory is in use. Set --output to a fresh root: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    OC.save(cfg, folder / "settings.yaml")
    active.main(cfg, rows)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, FileExistsError) as e:
        raise SystemExit(str(e))
