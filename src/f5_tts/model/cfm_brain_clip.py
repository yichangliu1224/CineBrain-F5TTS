"""
ein notation:
b - batch
n - sequence
nt - text sequence
nw - raw wave length
d - dimension
"""

from __future__ import annotations

from random import random
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import TransformerEncoderLayer
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint

from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import (
    default,
    exists,
    lens_to_mask,
    mask_from_frac_lengths,
)


class TransformerBranch(nn.Module):
    def __init__(self, embed_dim=1920, num_layers=12, nhead=32):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=nhead,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        cls_token = None
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == 5:  # 第6层输出分支
                cls_token = x[:, 0, :].clone()
        return x, cls_token


class fMRIEmbedding(nn.Module):
    def __init__(
        self,
        in_channels=5,
        fmri_voxels=18946,
        out_dim=512,
        fmri_dim=2048,
        clip_dim=1024,
        num_spatial=376,
        num_layers=24,
        fmri_nhead=32,
    ):
        super().__init__()
        # 通道和空间投影
        self.channel_proj = nn.Linear(in_channels, fmri_dim)
        self.spatial_proj = nn.Linear(fmri_voxels, num_spatial)

        # 类别token和位置编码
        self.cls_token = nn.Parameter(torch.randn(1, 1, fmri_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_spatial + 1, fmri_dim))

        # Transformer编码器
        self.transformer = TransformerBranch(fmri_dim, num_layers, fmri_nhead)
        self.out_proj = nn.Linear(fmri_dim, out_dim)
        self.cls_proj = nn.Linear(fmri_dim, clip_dim)

    def forward(self, x):
        B = x.shape[0]

        x = x.permute(0, 2, 1)  # [1, 9447, 1] [8, 9447, 5]
        x = self.channel_proj(x)  # [1, 9447, 2048] [8, 9447, 1024] #1024是CFM里设定的

        x = x.permute(0, 2, 1)  # [1, 2048, 9447] [8, 1024, 9447]
        x = self.spatial_proj(x)  # [1, 2048, 226] [8, 1024, 226]
        x = x.permute(0, 2, 1)  # [1, 226, 2048] [8, 226, 1024]

        cls_token = self.cls_token.expand(B, -1, -1)  # [1, 1, 2048] [8, 1, 1024]
        x = torch.cat([cls_token, x], dim=1)  # [1, 227, 2048] [8, 227, 1024]

        x += self.pos_embed
        x, mid_cls = self.transformer(x)  # [1, 227, 2048] [1, 2048]; [8, 227, 1024] [8, 1024]

        mid_cls = self.cls_proj(mid_cls)  # [1, 1152] [8, 1152]
        x = self.out_proj(x[:, 1:, :])  # [1, 227, 2048] [8, 227, 512]

        return mid_cls, x  # [1, 1152] [1, 226, 2048]


class EEGEmbedding(nn.Module):
    def __init__(self, d_model=2048, out_dim=512, clip_dim=1024, EEG_nhead=32, num_layers=24, dropout=0.01):
        super().__init__()

        self.input_proj = nn.Conv1d(in_channels=5 * 64, out_channels=d_model, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool1d(376)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=EEG_nhead,
                    dim_feedforward=4 * d_model,
                    dropout=dropout,
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

        self.out_proj = nn.Linear(d_model, out_dim)
        self.cls_proj = nn.Linear(d_model, clip_dim)

    def forward(self, x):
        # 输入形状: (B, 5, 64, 800)
        B = x.shape[0]
        x = x.view(B, 5 * 64, 800)  # (B, 320, 800)
        x = self.input_proj(x)  # (B, 2048, 800)
        x = self.pool(x)  # (B, 2048, 226)_[B, 1024, 376]
        x = x.permute(0, 2, 1)  # (B, 226, 2048)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, 2048)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, 227, 2048)

        eeg_cls = None
        for layer_idx, layer in enumerate(self.encoder_layers):
            x = layer(x)

            # 在第6层提取CLS Token特征
            if layer_idx == 5:  # 注意索引从0开始计数
                eeg_cls = x[:, 0, :].clone()  # (B, 2048)
        x = self.out_proj(x)[:, 1:]
        eeg_cls = self.cls_proj(eeg_cls)
        return eeg_cls, x  # 返回最终输出和中间特征


class CFM(nn.Module):
    def __init__(
        self,
        transformer: nn.Module,
        sigma=0.0,
        odeint_kwargs: dict = dict(
            # atol = 1e-5,
            # rtol = 1e-5,
            method="euler"  # 'midpoint'
        ),
        audio_drop_prob=0.3,
        cond_drop_prob=0.2,
        num_channels=None,
        mel_spec_module: nn.Module | None = None,
        mel_spec_kwargs: dict = dict(),
        frac_lengths_mask: tuple[float, float] = (0.7, 1.0),
        vocab_char_map: dict[str:int] | None = None,
        fmri_voxels=18946,
        fmri_dim=2048,
        fmri_out_dim=512,
        fmri_nhead=16,
        num_layers=24,
        EEG_dim=2048,
        EEG_out_dim=512,
        EEG_nhead=16,
    ):
        super().__init__()

        self.frac_lengths_mask = frac_lengths_mask

        # mel spec
        self.mel_spec = default(mel_spec_module, MelSpec(**mel_spec_kwargs))
        num_channels = default(num_channels, self.mel_spec.n_mel_channels)
        self.num_channels = num_channels

        # classifier-free guidance
        self.audio_drop_prob = audio_drop_prob
        self.cond_drop_prob = cond_drop_prob

        # transformer
        self.transformer = transformer
        dim = transformer.dim
        self.dim = dim

        # conditional flow related
        self.sigma = sigma

        # sampling related
        self.odeint_kwargs = odeint_kwargs

        # vocab map for tokenization
        self.vocab_char_map = vocab_char_map

        self.fMRI_embed = fMRIEmbedding(
            fmri_voxels=fmri_voxels,
            fmri_dim=fmri_dim,
            out_dim=fmri_out_dim,
            num_layers=num_layers,
            fmri_nhead=fmri_nhead,
        )
        self.EEG_embed = EEGEmbedding(
            d_model=EEG_dim,
            out_dim=EEG_out_dim,
            num_layers=num_layers,
            EEG_nhead=EEG_nhead,
        )
        self.brain_linear = nn.Linear(1024, 512)

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def sample(
        self,
        cond: float["b n d"] | float["b nw"],  # noqa: F722
        fmri_tensor: torch.Tensor,  # 修改输入为张量格式
        eeg_tensor: torch.Tensor,  # 修改输入为张量格式
        duration: int | int["b"],  # noqa: F821
        *,
        lens: int["b"] | None = None,  # noqa: F821
        steps=32,
        cfg_strength=1.0,
        sway_sampling_coef=None,
        seed: int | None = None,
        max_duration=4096,
        vocoder: Callable[[float["b d n"]], float["b nw"]] | None = None,  # noqa: F722
        no_ref_audio=False,
        duplicate_test=False,
        t_inter=0.1,
        edit_mask=None,
    ):
        self.eval()

        if cond.ndim == 2:
            cond = self.mel_spec(cond)
            cond = cond.permute(0, 2, 1)
            assert cond.shape[-1] == self.num_channels

        cond = cond.to(next(self.parameters()).dtype)

        batch, cond_seq_len, device = *cond.shape[:2], cond.device
        if not exists(lens):
            lens = torch.full((batch,), cond_seq_len, device=device, dtype=torch.long)

        cond_mask = lens_to_mask(lens)
        if edit_mask is not None:
            cond_mask = cond_mask & edit_mask

        if isinstance(duration, int):
            duration = torch.full((batch,), duration, device=device, dtype=torch.long)

        duration = torch.maximum(lens, duration)  # just add one token so something is generated
        # duration = torch.maximum(lens + 1, duration)  # just add one token so something is generated
        duration = duration.clamp(max=max_duration)
        max_duration = duration.amax()

        # duplicate test corner for inner time step oberservation
        if duplicate_test:
            test_cond = F.pad(cond, (0, 0, cond_seq_len, max_duration - 2 * cond_seq_len), value=0.0)

        cond = F.pad(cond, (0, 0, 0, max_duration - cond_seq_len), value=0.0)
        if no_ref_audio:
            cond = torch.zeros_like(cond)

        cond_mask = F.pad(cond_mask, (0, max_duration - cond_mask.shape[-1]), value=False)
        cond_mask = cond_mask.unsqueeze(-1)
        step_cond = torch.where(
            cond_mask, cond, torch.zeros_like(cond)
        )  # allow direct control (cut cond audio) with lens passed in

        if batch > 1:
            mask = lens_to_mask(duration)
        else:  # save memory and speed up, as single inference need no mask currently
            mask = None

        # neural ode

        def fn(t, x):
            # at each step, conditioning is fixed
            # step_cond = torch.where(cond_mask, cond, torch.zeros_like(cond))

            # predict flow
            pred = self.transformer(
                x=x,
                cond=step_cond,
                brain_embed=brain_feature,
                time=t,
                mask=mask,
                drop_audio_cond=False,
                drop_text=False,
            )
            if cfg_strength < 1e-5:
                return pred

            null_pred = self.transformer(
                x=x,
                cond=step_cond,
                brain_embed=neg_brain_feature,
                time=t,
                mask=mask,
                drop_audio_cond=True,
                drop_text=True,
            )

            return pred + (pred - null_pred) * cfg_strength

        # noise input
        # to make sure batch inference result is same with different batch size, and for sure single inference
        # still some difference maybe due to convolutional layers
        y0 = []
        for dur in duration:
            if exists(seed):
                torch.manual_seed(seed)
            y0.append(torch.randn(dur, self.num_channels, device=self.device, dtype=step_cond.dtype))
        y0 = pad_sequence(y0, padding_value=0, batch_first=True)

        t_start = 0

        # duplicate test corner for inner time step oberservation
        if duplicate_test:
            t_start = t_inter
            y0 = (1 - t_start) * y0 + t_start * test_cond
            steps = int(steps * (1 - t_start))

        t = torch.linspace(t_start, 1, steps + 1, device=self.device, dtype=step_cond.dtype)
        if sway_sampling_coef is not None:
            t = t + sway_sampling_coef * (torch.cos(torch.pi / 2 * t) - 1 + t)

        step_cond = step_cond.to(self.device)
        fmri_tensor = fmri_tensor.to(self.device)
        eeg_tensor = eeg_tensor.to(self.device)

        ###############################################################################################
        # TODO: CFG inference
        ###############################################################################################
        batch_size = len(fmri_tensor)
        neg_fmri_data = torch.zeros_like(fmri_tensor)
        neg_eeg_data = torch.zeros_like(eeg_tensor)
        combine_fmri_data = torch.cat([fmri_tensor, neg_fmri_data], dim=0)
        combine_eeg_data = torch.cat([eeg_tensor, neg_eeg_data], dim=0)

        _, combine_fmri_feature = self.fMRI_embed(combine_fmri_data)
        _, combine_eeg_feature = self.EEG_embed(combine_eeg_data)
        # fMRI_embed.transformer.layers.0.self_attn.out_proj.weight
        combine_brain_feature = torch.cat([combine_fmri_feature, combine_eeg_feature], dim=-1)
        combine_brain_feature = self.brain_linear(combine_brain_feature)
        brain_feature, neg_brain_feature = (
            combine_brain_feature[:batch_size],
            combine_brain_feature[batch_size:],
        )
        ###############################################################################################

        trajectory = odeint(fn, y0, t, **self.odeint_kwargs)

        sampled = trajectory[-1]
        out = sampled
        # out = torch.where(cond_mask, cond, out)

        if exists(vocoder):
            out = out.permute(0, 2, 1)
            out = vocoder(out)

        return out, trajectory

    def forward(
        self,
        inp: float["b n d"] | float["b nw"],  # mel or raw wave  # noqa: F722
        # text: int["b nt"] | list[str],  # noqa: F722
        brain_data: torch.Tensor,
        *,
        lens: int["b"] | None = None,  # noqa: F821
        noise_scheduler: str | None = None,
        txt=None,
    ):
        # handle raw wave
        if inp.ndim == 2:
            inp = self.mel_spec(inp)
            inp = inp.permute(0, 2, 1)
            assert inp.shape[-1] == self.num_channels

        batch, seq_len, dtype, device, _σ1 = *inp.shape[:2], inp.dtype, self.device, self.sigma

        # lens and mask
        if not exists(lens):
            lens = torch.full((batch,), seq_len, device=device)

        mask = lens_to_mask(lens, length=seq_len)  # useless here, as collate_fn will pad to max length in batch

        # get a random span to mask out for training conditionally
        frac_lengths = torch.zeros((batch,), device=self.device).float().uniform_(*self.frac_lengths_mask)
        rand_span_mask = mask_from_frac_lengths(lens, frac_lengths)

        if exists(mask):
            rand_span_mask &= mask
        rand_span_mask = torch.ones_like(rand_span_mask).to(torch.bool)
        # mel is x1
        x1 = inp

        # x0 is gaussian noise
        x0 = torch.randn_like(x1)

        # time step
        time = torch.rand((batch,), dtype=dtype, device=self.device)
        # TODO. noise_scheduler

        # sample xt (φ_t(x) in the paper)
        t = time.unsqueeze(-1).unsqueeze(-1)
        φ = (1 - t) * x0 + t * x1
        flow = x1 - x0

        # only predict what is within the random mask span for infilling
        # cond = torch.where(rand_span_mask[..., None], torch.zeros_like(x1), x1)
        cond = torch.zeros_like(x1)

        # transformer and cfg training with a drop rate
        drop_audio_cond = random() < self.audio_drop_prob  # p_drop in voicebox paper
        if random() < self.cond_drop_prob:  # p_uncond in voicebox paper
            drop_audio_cond = True
            drop_text = True
        else:
            drop_text = False

        ###############################################################################################
        # TODO: Encode brain signals and get the class token here!
        ###############################################################################################
        fmri_data, eeg_data = brain_data
        if drop_text:
            fmri_data = torch.zeros_like(fmri_data)
            eeg_data = torch.zeros_like(eeg_data)
        fmri_emb, fmri_feature = self.fMRI_embed(fmri_data)
        eeg_emb, eeg_feature = self.EEG_embed(eeg_data)
        brain_feature = torch.cat([fmri_feature, eeg_feature], dim=-1)  # [B, lens, 512*2]
        brain_feature = self.brain_linear(brain_feature)  # [B, lens, 512]

        ###############################################################################################

        # if want rigourously mask out padding, record in collate_fn in dataset.py, and pass in here
        # adding mask will use more memory, thus also need to adjust batchsampler with scaled down threshold for long sequences
        pred = self.transformer(
            x=φ,
            cond=cond,
            brain_embed=brain_feature,
            time=time,
            drop_audio_cond=drop_audio_cond,
            drop_text=drop_text,
        )

        # Add contrastive loss
        with torch.no_grad():
            text_features = self.clip_model.encode_text(self.tokenizer(txt).to(self.device))
            text_features /= text_features.norm(dim=-1, keepdim=True)

        fmri_clip_loss = self.cal_clip_loss(text_features, fmri_emb, self.fmri_logit_scale.exp())
        eeg_clip_loss = self.cal_clip_loss(text_features, eeg_emb, self.eeg_logit_scale.exp())
        clip_loss = fmri_clip_loss + eeg_clip_loss

        # flow matching loss
        loss = F.mse_loss(pred, flow, reduction="none")
        loss = loss[rand_span_mask]

        return loss.mean(), clip_loss / 2, cond, pred

    def cal_clip_loss(self, image_features, fmri_features, logit_scale):
        device = image_features.device
        logits_per_image, logits_per_fmri = self.get_logits(
            image_features, fmri_features.squeeze(1), logit_scale
        )
        labels = torch.arange(logits_per_image.shape[0], device=device, dtype=torch.long)
        total_loss = (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_fmri, labels)) / 2
        return total_loss

    def get_logits(self, image_features, fmri_features, logit_scale):
        logits_per_image = logit_scale * image_features @ fmri_features.T
        logits_per_fmri = logit_scale * fmri_features @ image_features.T
        return logits_per_image, logits_per_fmri
