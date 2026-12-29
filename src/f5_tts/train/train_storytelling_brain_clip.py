import random

import numpy as np
import torch

from f5_tts.model import CFM_brain_CLIP, DiT_Brain, Trainer_Brain_CLIP
from f5_tts.model.brain_dataset import load_brain_dataset


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(cfg, rows):
    set_random_seed(42)
    # tokenizer = cfg.model.tokenizer
    mel_spec_type = cfg.model.mel_spec.mel_spec_type
    exp_name = f"{cfg.model.name}_{mel_spec_type}_{cfg.datasets.name}"

    model_cls = DiT_Brain
    wandb_resume_id = None

    model = CFM_brain_CLIP(
        transformer=model_cls(**cfg.model.arch, mel_dim=cfg.model.mel_spec.n_mel_channels),
        mel_spec_kwargs=cfg.model.mel_spec,
        **cfg.model.brain_arch,
    )

    # init trainer
    trainer = Trainer_Brain_CLIP(
        model,
        epochs=cfg.optim.epochs,
        learning_rate=cfg.optim.learning_rate,
        num_warmup_updates=cfg.optim.num_warmup_updates,
        save_per_updates=cfg.ckpts.save_per_updates,
        keep_last_n_checkpoints=getattr(cfg.ckpts, "keep_last_n_checkpoints", -1),
        checkpoint_path=cfg.checkpoint_path,
        batch_size=cfg.datasets.batch_size_per_gpu,
        batch_size_type=cfg.datasets.batch_size_type,
        max_samples=cfg.datasets.max_samples,
        grad_accumulation_steps=cfg.optim.grad_accumulation_steps,
        max_grad_norm=cfg.optim.max_grad_norm,
        logger=cfg.ckpts.logger,
        wandb_project="CFM-TTS",
        wandb_run_name=exp_name,
        wandb_resume_id=wandb_resume_id,
        last_per_updates=cfg.ckpts.last_per_updates,
        log_samples=cfg.ckpts.log_samples,
        clip_pretrained=cfg.model.clip_pretrained,
        bnb_optimizer=cfg.optim.bnb_optimizer,
        mel_spec_type=mel_spec_type,
        is_local_vocoder=cfg.model.vocoder.is_local,
        local_vocoder_path=cfg.model.vocoder.local_path,
        save_dir=cfg.ckpts.save_dir,
    )

    train_dataset = load_brain_dataset(rows=rows, mel_spec_kwargs=cfg.model.mel_spec)
    trainer.train(train_dataset, num_workers=cfg.datasets.num_workers, resumable_with_seed=None)
