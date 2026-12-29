from __future__ import annotations

import os

import torch
import torchaudio
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from f5_tts.model import CFM_brain_CLIP
from f5_tts.model.brain_dataset import collate_fn_brain
from f5_tts.model.utils import default

target_sample_rate = 24000


class InferClass:
    def __init__(
        self,
        model: CFM_brain_CLIP,
        epochs,
        learning_rate,
        num_warmup_updates=20000,
        save_per_updates=1000,
        keep_last_n_checkpoints: int = -1,  # -1 to keep all, 0 to not save intermediate, > 0 to keep last N checkpoints
        checkpoint_path=None,
        batch_size=32,
        batch_size_type: str = "sample",
        max_samples=32,
        grad_accumulation_steps=1,
        max_grad_norm=1.0,
        noise_scheduler: str | None = None,
        duration_predictor: torch.nn.Module | None = None,
        logger: str | None = "wandb",  # "wandb" | "tensorboard" | None
        wandb_project="test_e2-tts",
        wandb_run_name="test_run",
        wandb_resume_id: str = None,
        log_samples: bool = False,
        last_per_updates=None,
        accelerate_kwargs: dict = dict(),
        ema_kwargs: dict = dict(),
        bnb_optimizer: bool = False,
        mel_spec_type: str = "vocos",  # "vocos" | "bigvgan"
        is_local_vocoder: bool = False,  # use local path vocoder
        local_vocoder_path: str = "",  # local vocoder path
        save_dir="",
    ):
        self.accelerator = Accelerator(
            log_with=None,
            gradient_accumulation_steps=grad_accumulation_steps,
            mixed_precision="bf16" if torch.cuda.is_available() else "no",
            **accelerate_kwargs,
        )
        self.model = model
        self.num_warmup_updates = num_warmup_updates
        self.save_per_updates = save_per_updates
        self.keep_last_n_checkpoints = keep_last_n_checkpoints
        self.last_per_updates = default(last_per_updates, save_per_updates)
        self.checkpoint_path = default(checkpoint_path, "ckpts/test_e2-tts")
        self.save_dir = save_dir
        self.batch_size = batch_size
        self.max_samples = max_samples

        # mel vocoder config
        self.vocoder_name = mel_spec_type
        self.is_local_vocoder = is_local_vocoder
        self.local_vocoder_path = local_vocoder_path
        from f5_tts.weights import load_trained

        load_trained(self.model, checkpoint_path)
        iteration = os.path.basename(checkpoint_path).split("_")[-1].split(".")[0]
        self.log_samples_path = f"{self.save_dir}/test_samples_{iteration}"
        self.model = self.accelerator.prepare(self.model)
        os.makedirs(self.log_samples_path, exist_ok=True)

    def infer(self, test_dataset: Dataset, num_workers=16, batch_size=8):
        from f5_tts.infer.utils_infer import (
            cfg_strength,
            load_vocoder,
            nfe_step,
            sway_sampling_coef,
        )

        vocoder = load_vocoder(
            vocoder_name=self.vocoder_name, is_local=self.is_local_vocoder, local_path=self.local_vocoder_path
        )
        test_dataloader = DataLoader(
            test_dataset,
            collate_fn=collate_fn_brain,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        )
        test_dataloader = self.accelerator.prepare(test_dataloader)
        self.model.eval()
        for i, batch in tqdm(
            enumerate(test_dataloader),
            total=len(test_dataloader),
            desc="Generating Test Dataset",
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [Elapsed: {elapsed} | Remaining: {remaining}]",
        ):
            fmri_inputs = batch.get("fmri_signals")
            eeg_inputs = batch.get("eeg_signals")
            mel_spec = batch["mel_specs"].permute(0, 2, 1)
            mel_lengths = batch["mel_lengths"]
            txt = batch["txt"]

            ref_audio_len = mel_lengths[0]
            with torch.inference_mode():
                with self.accelerator.autocast():
                    generated, _ = self.accelerator.unwrap_model(self.model).sample(
                        cond=mel_spec,
                        fmri_tensor=fmri_inputs,
                        eeg_tensor=eeg_inputs,
                        duration=ref_audio_len,
                        steps=nfe_step,
                        cfg_strength=cfg_strength,
                        no_ref_audio=True,
                        sway_sampling_coef=sway_sampling_coef,
                    )
                generated = generated.to(torch.float32)
                gen_mel_spec = generated[:, :, :].permute(0, 2, 1).to(self.accelerator.device)

                ref_mel_spec = batch["mel_specs"].to(torch.float32)
                gen_audio = vocoder.decode(gen_mel_spec).cpu()
                ref_audio = vocoder.decode(ref_mel_spec).cpu()
            if not torch.isfinite(gen_audio).all() or not torch.isfinite(ref_audio).all():
                raise FloatingPointError(f"Non-finite waveform in batch {i}")
            for k in range(len(gen_audio)):
                index = i * batch_size + k
                torchaudio.save(
                    f"{self.log_samples_path}/{index}_gen.wav", gen_audio[k].unsqueeze(0), target_sample_rate
                )
                torchaudio.save(
                    f"{self.log_samples_path}/{index}_gt.wav", ref_audio[k].unsqueeze(0), target_sample_rate
                )
