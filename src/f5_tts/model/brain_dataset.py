import numpy as np
import torch
import torchaudio
from torch import nn
from torch.utils.data import Dataset

from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import default

# load BrainData


class BrainDataset(Dataset):
    def __init__(
        self,
        brain_dataset: Dataset,
        durations=None,
        target_sample_rate=24_000,
        hop_length=256,
        n_mel_channels=100,
        n_fft=1024,
        win_length=1024,
        mel_spec_type="vocos",
        preprocessed_mel=False,
        mel_spec_module: nn.Module | None = None,
    ):
        self.data = brain_dataset
        self.durations = durations
        self.target_sample_rate = target_sample_rate
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.win_length = win_length
        self.mel_spec_type = mel_spec_type
        self.preprocessed_mel = preprocessed_mel

        if not preprocessed_mel:
            self.mel_spectrogram = default(
                mel_spec_module,
                MelSpec(
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    n_mel_channels=n_mel_channels,
                    target_sample_rate=target_sample_rate,
                    mel_spec_type=mel_spec_type,
                ),
            )

    def get_frame_len(self, index):
        if (
            self.durations is not None
        ):  # Please make sure the separately provided durations are correct, otherwise 99.99% OOM
            return self.durations[index] * self.target_sample_rate / self.hop_length
        return self.data[index]["duration"] * self.target_sample_rate / self.hop_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # 获取当前数据项
        row = self.data[index]
        audio_path = row["audio_path"]
        txt = row.get("txt", "")
        audio, source_sample_rate = torchaudio.load(audio_path)

        # 确保音频是单声道的
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)

        # 如果采样率不同，则进行重采样
        if source_sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(source_sample_rate, self.target_sample_rate)
            audio = resampler(audio)

        # 转换为 mel 频谱图
        if self.preprocessed_mel:
            mel_spec = torch.tensor(row["mel_spec"])
        else:
            mel_spec = self.mel_spectrogram(audio)
            mel_spec = mel_spec.squeeze(0)  # '1 d t -> d t'

        if mel_spec.shape != (100, 376):
            raise ValueError(f"Expected [100, 376] for a 4 s clip, got {mel_spec.shape} at {audio_path}")
        item = {"mel_spec": mel_spec, "txt": txt}
        for kind in ("fmri", "eeg"):
            if kind + "_paths" in row:
                windows = [np.load(p, allow_pickle=False) for p in row[kind + "_paths"]]
                if kind == "eeg":
                    windows = [v[:64, :] for v in windows]
                x = torch.from_numpy(np.stack(windows)).float()
                shape = (5, 64, 800) if kind == "eeg" else (5, 10850)
                if x.shape != shape or not torch.isfinite(x).all():
                    raise ValueError(f"Invalid {kind} input at row {index}, shape={x.shape}")
                item[kind + "_signals"] = x
        return item


def load_brain_dataset(rows, mel_spec_kwargs):
    return BrainDataset(rows, durations=[i["duration"] for i in rows], **mel_spec_kwargs)


def collate_fn_brain(batch):
    # All three final presets use fixed 4 s clips and five brain windows.
    mel = torch.stack([row["mel_spec"] for row in batch])
    result = {
        "mel_specs": mel,
        "mel_lengths": torch.full((len(batch),), mel.size(-1), dtype=torch.long),
        "txt": [row["txt"] for row in batch],
    }
    for key in ("eeg_signals", "fmri_signals"):
        if key in batch[0]:
            result[key] = torch.stack([row[key] for row in batch])
    return result
