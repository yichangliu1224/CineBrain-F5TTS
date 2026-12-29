"""
ein notation:
b - batch
n - sequence
nt - text sequence
nw - raw wave length
d - dimension
"""

from __future__ import annotations

import torch
from torch import nn

# eeg_embedding
from torch.nn import TransformerEncoderLayer
from x_transformers.x_transformers import RotaryEmbedding

from f5_tts.model.modules import (
    AdaLayerNormZero_Final,
    ConvPositionEmbedding,
    DiTBlock,
    TimestepEmbedding,
)


class EEGEmbedding(nn.Module):
    def __init__(self, d_model=2048, out_dim=512, clip_dim=1152, nhead=32, num_layers=24, dropout=0.01):
        super().__init__()

        # 输入处理模块
        self.input_proj = nn.Conv1d(
            in_channels=5 * 64,  # 合并5个信号和64个通道
            out_channels=d_model,
            kernel_size=1,
        )
        self.pool = nn.AdaptiveAvgPool1d(376)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True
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

            # 在第12层提取CLS Token特征
            if layer_idx == 11:  # 注意索引从0开始计数
                eeg_cls = x[:, 0, :]  # (B, 2048)
        x = self.out_proj(x)[:, 1:]
        eeg_cls = self.cls_proj(eeg_cls)
        return eeg_cls, x  # 返回最终输出和中间特征


# noised input audio and context mixing embedding


class InputEmbedding(nn.Module):
    def __init__(self, mel_dim, text_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(mel_dim * 2 + text_dim, out_dim)
        self.conv_pos_embed = ConvPositionEmbedding(dim=out_dim)

    def forward(
        self, x: float["b n d"], cond: float["b n d"], transformed_tensor: float["b n d"], drop_audio_cond=False
    ):  # noqa: F722
        if drop_audio_cond:  # cfg for cond audio
            cond = torch.zeros_like(cond)

        x = self.proj(torch.cat((x, cond, transformed_tensor), dim=-1))
        x = self.conv_pos_embed(x) + x
        return x


# Transformer backbone using DiT blocks


class DiT_EEG(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth=8,
        heads=8,
        dim_head=64,
        dropout=0.1,
        ff_mult=4,
        mel_dim=100,
        text_num_embeds=256,
        text_dim=None,
        conv_layers=0,
        long_skip_connection=False,
        checkpoint_activations=False,
    ):
        super().__init__()
        self.time_embed = TimestepEmbedding(dim)

        if text_dim is None:
            text_dim = mel_dim
        # self.text_embed = TextEmbedding(text_num_embeds, text_dim, conv_layers=conv_layers)
        self.input_embed = InputEmbedding(mel_dim, text_dim, dim)  # 这里text_dim = 512

        self.rotary_embed = RotaryEmbedding(dim_head)

        self.dim = dim
        self.depth = depth

        self.transformer_blocks = nn.ModuleList(
            [
                DiTBlock(dim=dim, heads=heads, dim_head=dim_head, ff_mult=ff_mult, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.long_skip_connection = nn.Linear(dim * 2, dim, bias=False) if long_skip_connection else None

        self.norm_out = AdaLayerNormZero_Final(dim)  # final modulation
        self.proj_out = nn.Linear(dim, mel_dim)

        self.checkpoint_activations = checkpoint_activations

    def ckpt_wrapper(self, module):
        # https://github.com/chuanyangjin/fast-DiT/blob/main/models.py
        def ckpt_forward(*inputs):
            outputs = module(*inputs)
            return outputs

        return ckpt_forward

    def forward(
        self,
        x: float["b n d"],  # nosied input audio  # noqa: F722
        cond: float["b n d"],  # masked cond audio  # noqa: F722
        fmri_data: torch.Tensor,  # 修改为张量格式
        time: float["b"] | float[""],  # time step  # noqa: F821 F722
        drop_audio_cond,  # cfg for cond audio
        drop_text,  # cfg for text
        mask: bool["b n"] | None = None,  # noqa: F722
    ):
        batch, seq_len = x.shape[0], x.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)

        # t: conditioning time, c: context (text + masked cond audio), x: noised input audio
        t = self.time_embed(time)

        x = self.input_embed(x, cond, fmri_data, drop_audio_cond=drop_audio_cond)

        rope = self.rotary_embed.forward_from_seq_len(seq_len)

        if self.long_skip_connection is not None:
            residual = x

        for block in self.transformer_blocks:
            if self.checkpoint_activations:
                x = torch.utils.checkpoint.checkpoint(self.ckpt_wrapper(block), x, t, mask, rope)
            else:
                x = block(x, t, mask=mask, rope=rope)

        if self.long_skip_connection is not None:
            x = self.long_skip_connection(torch.cat((x, residual), dim=-1))

        x = self.norm_out(x, t)
        output = self.proj_out(x)
        return output
