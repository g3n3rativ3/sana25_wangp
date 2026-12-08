# Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original SANA-Video 2.0 / 2.5 architecture, Apache-2.0)
# Ported to WanGP as a self-contained module: the vision and audio layers of the same depth are grouped
# in one `layers` entry so that MMGP streams them together (they run interleaved inside one layer).
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
# compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""SANA-Video 2.5: a 14B SANA-Video 2.0 vision tower and a 2.6B audio transformer run layer by layer.

Checkpoint keys are the official ones, except ``video.blocks.N.*`` -> ``layers.N.video.*`` and
``audio.blocks.N.*`` -> ``layers.N.audio.*`` (see ``remap_state_dict``).
"""

import math
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- helpers


class GenerationAborted(Exception):
    pass


class SanaRMSNorm(nn.Module):
    """``diffusion.model.norms.RMSNorm``: float32 normalization, learnable scale, any normalized dimension."""

    def __init__(self, dim: int, eps: float = 1e-6, norm_dim: int = -1):
        super().__init__()
        self.eps = eps
        self.norm_dim = norm_dim
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        shape = [1] * x.ndim
        shape[self.norm_dim] = -1
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(self.norm_dim, keepdim=True) + self.eps)
        return (self.weight.view(*shape) * xf).type_as(x)


class Mlp(nn.Module):
    """timm ``Mlp`` with the same parameter names (fc1 / fc2)."""

    def __init__(self, in_features, hidden_features, out_features=None, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.fc2 = nn.Linear(hidden_features, out_features or in_features, bias=bias)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t, dtype=torch.bfloat16):
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding.to(dtype))


def time_features(sigma):
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(64, device=sigma.device) / 64)
    angles = sigma.float()[:, None] * 1000.0 * frequencies[None]
    return torch.cat((angles.cos(), angles.sin()), -1)


def t2i_modulate(x, shift, scale):
    return x * (1 + scale) + shift


def wan_rope_frequencies(thw, head_dim, device, theta=10000.0, max_seq_len=1024):
    """``WanRotaryPosEmbed`` of SANA-Video 2.0: complex frequencies (1, 1, F*H*W, head_dim / 2)."""
    f, h, w = thw
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim
    parts = []
    for dim in (t_dim, h_dim, w_dim):
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2] / dim))
        parts.append(torch.polar(torch.ones(max_seq_len, dim // 2, dtype=torch.float64), torch.outer(torch.arange(max_seq_len, dtype=torch.float64), freqs)))
    table = torch.cat(parts, dim=1)
    sizes = [head_dim // 2 - 2 * (head_dim // 6), head_dim // 6, head_dim // 6]
    ft, fh, fw = table.split_with_sizes(sizes, dim=1)
    freqs = torch.cat([
        ft[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        fh[:h].view(1, h, 1, -1).expand(f, h, w, -1),
        fw[:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(1, 1, f * h * w, -1)
    return freqs.to(device=device, dtype=torch.complex64)


def _rope_channel_first(x, freqs):
    """x (B, heads, dim, tokens)."""
    rotated = torch.view_as_complex(x.permute(0, 1, 3, 2).float().unflatten(3, (-1, 2)).contiguous())
    return torch.view_as_real(rotated * freqs).flatten(3).permute(0, 1, 3, 2).type_as(x)


def _rope_token_first(x, freqs):
    """x (B, tokens, heads, dim)."""
    rotated = torch.view_as_complex(x.transpose(1, 2).float().unflatten(3, (-1, 2)).contiguous())
    return torch.view_as_real(rotated * freqs).flatten(3).transpose(1, 2).type_as(x)


def softmax_layer_indices(depth, softmax_ratio=0.25):
    count = max(1, int(depth * softmax_ratio))
    step = depth / count
    return [int((index + 1) * step) - 1 for index in range(count)]


# ----------------------------------------------------------------------------- vision (SANA-Video 2.0) blocks


class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.gate_proj = nn.Linear(in_features, hidden_features)
        self.up_proj = nn.Linear(in_features, hidden_features)
        self.down_proj = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GatedLinearAttention(nn.Module):
    def __init__(self, dim, head_dim, norm_eps=1e-5):
        super().__init__()
        self.heads, self.dim = dim // head_dim, head_dim
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.k_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.beta_proj = nn.Linear(dim, self.heads)
        self.output_gate = nn.Linear(dim, dim)
        self.o_norm = SanaRMSNorm(head_dim, eps=norm_eps, norm_dim=-2)

    def forward(self, x, rotary_emb):
        batch, tokens, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)
        dtype = q.dtype
        q = self.q_norm(q).transpose(-1, -2).reshape(batch, self.heads, self.dim, tokens)
        k = self.k_norm(k).transpose(-1, -2).reshape(batch, self.heads, self.dim, tokens)
        v = v.transpose(-1, -2).reshape(batch, self.heads, self.dim, tokens)
        q = _rope_channel_first(q, rotary_emb)
        k = _rope_channel_first(k, rotary_emb)
        beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2).unsqueeze(2)
        key_value = torch.matmul(v, (k * beta).transpose(-1, -2))
        del k, v, beta
        out = torch.matmul(key_value, q).to(dtype)
        del q
        out = self.o_norm(out).reshape(batch, channels, tokens).transpose(1, 2).contiguous()
        out = out * torch.sigmoid(self.output_gate(x))
        return self.proj(out)


class GatedSoftmaxAttention(nn.Module):
    def __init__(self, dim, head_dim, norm_eps=1e-5):
        super().__init__()
        self.heads, self.dim = dim // head_dim, head_dim
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.k_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.output_gate = nn.Linear(dim, dim)

    def forward(self, x, rotary_emb):
        batch, tokens, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)
        dtype = q.dtype
        q = _rope_token_first(self.q_norm(q).reshape(batch, tokens, self.heads, self.dim), rotary_emb)
        k = _rope_token_first(self.k_norm(k).reshape(batch, tokens, self.heads, self.dim), rotary_emb)
        v = v.reshape(batch, tokens, self.heads, self.dim)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        del q, k, v
        out = out.transpose(1, 2).reshape(batch, tokens, channels).to(dtype)
        out = out * torch.sigmoid(self.output_gate(x))
        return self.proj(out)


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, d_model // num_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.kv_linear = nn.Linear(d_model, d_model * 2)
        self.proj = nn.Linear(d_model, d_model)
        self.q_norm = SanaRMSNorm(d_model, eps=1e-6)
        self.k_norm = SanaRMSNorm(d_model, eps=1e-6)

    def forward(self, x, cond, mask=None):
        batch, _, channels = x.shape
        q = self.q_norm(self.q_linear(x)).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_linear(cond).view(batch, -1, 2, channels).unbind(2)
        k = self.k_norm(k).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        bias = None
        if mask is not None:
            bias = ((1 - mask.to(q.dtype)) * -10000.0)[:, None, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(out.transpose(1, 2).reshape(batch, -1, channels))


class SanaVideo2Block(nn.Module):
    def __init__(self, hidden_size, num_heads, attention, linear_head_dim, softmax_head_dim, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = GatedLinearAttention(hidden_size, linear_head_dim) if attention == "linear" else GatedSoftmaxAttention(hidden_size, softmax_head_dim)
        self.cross_attn = MultiHeadCrossAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(hidden_size, int(hidden_size * mlp_ratio))
        self.scale_shift_table = nn.Parameter(torch.zeros(6, hidden_size))

    def _modulation(self, t, batch):
        if t.ndim <= 2:
            return (self.scale_shift_table.unsqueeze(0) + t.reshape(batch, 6, -1)).chunk(6, dim=1)
        groups = t.shape[2]  # per latent frame: t (B, 1, F, 6 * D)
        return (self.scale_shift_table[None, None] + t.reshape(batch, groups, 6, -1)).chunk(6, dim=-2)

    def _modulated(self, norm, x, shift, scale, t):
        if t.ndim <= 2:
            return t2i_modulate(norm(x), shift, scale)
        batch, tokens, channels = x.shape
        return t2i_modulate(norm(x).reshape(batch, t.shape[2], -1, channels), shift, scale).reshape(batch, tokens, channels)

    @staticmethod
    def _gated(gate, delta, t):
        if t.ndim <= 2:
            return gate * delta
        batch, tokens, channels = delta.shape
        return (gate * delta.reshape(batch, t.shape[2], -1, channels)).reshape(batch, tokens, channels)

    def forward_attn_sublayer(self, hidden, y, t, mask=None, rotary_emb=None):
        shift, scale, gate, _, _, _ = self._modulation(t, hidden.shape[0])
        attn_delta = self._gated(gate, self.attn(self._modulated(self.norm1, hidden, shift, scale, t), rotary_emb), t)
        return attn_delta + self.cross_attn(hidden + attn_delta, y, mask=mask)

    def forward_mlp_sublayer(self, hidden, t):
        _, _, _, shift, scale, gate = self._modulation(t, hidden.shape[0])
        return self._gated(gate, self.mlp(self._modulated(self.norm2, hidden, shift, scale, t)), t)


class T2IFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.scale_shift_table = nn.Parameter(torch.zeros(2, hidden_size))

    def forward(self, x, t):
        if t.ndim > 2:  # t (B, 1, F, D)
            batch, tokens, channels = x.shape
            shift, scale = (self.scale_shift_table[None, None] + t.transpose(1, 2)).chunk(2, dim=-2)
            x = t2i_modulate(self.norm_final(x).reshape(batch, t.shape[2], -1, channels), shift, scale).reshape(batch, tokens, channels)
            return self.linear(x)
        shift, scale = (self.scale_shift_table[None] + t[:, None]).chunk(2, dim=1)
        return self.linear(t2i_modulate(self.norm_final(x), shift, scale))


class BlockAttentionResidual(nn.Module):
    """Attention Residuals of SANA-Video 2.0; the keys of the completed blocks are normalized once."""

    def __init__(self, hidden_size):
        super().__init__()
        self.attn_proj = nn.Linear(hidden_size, 1, bias=False)
        self.mlp_proj = nn.Linear(hidden_size, 1, bias=False)
        self.final_proj = nn.Linear(hidden_size, 1, bias=False)

    @staticmethod
    def key_norm(x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    def attend(self, projection, values, keys, partial=None):
        if partial is not None:
            values, keys = values + [partial], keys + [self.key_norm(partial)]
        if len(values) == 1:
            return values[0]
        weights = torch.softmax(torch.stack([projection(key).squeeze(-1) for key in keys]), dim=0)
        out = None
        for weight, value in zip(weights, values):
            term = weight.unsqueeze(-1) * value
            out = term if out is None else out.add_(term)
        return out.to(values[0].dtype)


class TextProjection(nn.Module):
    def __init__(self, in_channels, out_channels, group_channels, eps=1e-6):
        super().__init__()
        self.group_channels, self.eps = group_channels, eps
        self.scale = math.sqrt(out_channels / in_channels)
        self.projection = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x, mask):
        grouped = x.unflatten(-1, (-1, self.group_channels))
        grouped = grouped * torch.rsqrt(grouped.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        x = self.projection(grouped.flatten(-2) * self.scale)
        return x * mask[..., None].to(x.dtype)


class CaptionEmbedder(nn.Module):
    def __init__(self, in_channels, hidden_size):
        super().__init__()
        self.y_proj = Mlp(in_channels, hidden_size, hidden_size)


class PatchEmbed3D(nn.Module):
    def __init__(self, in_channels, hidden_size):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, hidden_size, kernel_size=1, stride=1)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2).contiguous()


class VisionStem(nn.Module):
    """Everything of the vision tower but its blocks (prefix ``video.`` in the checkpoint)."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.x_embedder = PatchEmbed3D(cfg.in_channels, d)
        self.t_embedder = TimestepEmbedder(d)
        self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.y_embedder = CaptionEmbedder(cfg.caption_channels, d)
        self.attention_y_norm = SanaRMSNorm(d, eps=1e-5)
        self.text_conditioning_projection = TextProjection(cfg.text_channels, d, cfg.text_group_channels)
        self.final_layer = T2IFinalLayer(d, cfg.in_channels)
        self.attn_res = BlockAttentionResidual(d)
        self.delta_embedder = TimestepEmbedder(d) if cfg.fewstep else None


# ----------------------------------------------------------------------------- audio stream


def time_rope(x, seconds, theta, time_scale):
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, device=x.device, dtype=torch.float32) / x.shape[-1])
    phase = seconds.float()[:, None, :, None] * time_scale * inv
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def video_token_seconds(thw, fps, temporal_stride):
    frames = torch.arange(thw[0], device=fps.device, dtype=torch.float32)
    centers = torch.where(frames == 0, frames, frames * temporal_stride - (temporal_stride - 1) / 2)
    return (centers[None] / fps[:, None]).repeat_interleave(thw[1] * thw[2], dim=1)


class GatedAttention(nn.Module):
    def __init__(self, query_width, context_width, inner, heads, theta=10000.0, time_scale=40.0):
        super().__init__()
        self.heads, self.head_dim = heads, inner // heads
        self.theta, self.time_scale = theta, time_scale
        self.q = nn.Linear(query_width, inner, bias=False)
        self.k = nn.Linear(context_width, inner, bias=False)
        self.v = nn.Linear(context_width, inner, bias=False)
        self.out = nn.Linear(inner, query_width, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        self.head_gate = nn.Linear(query_width, heads)

    def forward(self, x, context, key_mask=None, query_seconds=None, key_seconds=None):
        def split(value):
            return value.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

        q, k, v = self.q_norm(split(self.q(x))), self.k_norm(split(self.k(context))), split(self.v(context))
        if query_seconds is not None:
            q = time_rope(q, query_seconds, self.theta, self.time_scale)
            k = time_rope(k, key_seconds, self.theta, self.time_scale)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        gate = 2 * self.head_gate(x).sigmoid().transpose(1, 2)[..., None]
        return self.out((z * gate).transpose(1, 2).flatten(-2))


class AVCrossAttention(nn.Module):
    def __init__(self, audio_width, video_width, heads, theta=10000.0, time_scale=40.0):
        super().__init__()
        self.audio_table = nn.Parameter(torch.zeros(5, audio_width))
        self.video_table = nn.Parameter(torch.zeros(5, video_width))
        self.audio_norm = nn.LayerNorm(audio_width, elementwise_affine=False)
        self.video_norm = nn.LayerNorm(video_width, elementwise_affine=False)
        self.to_audio = GatedAttention(audio_width, video_width, audio_width, heads, theta, time_scale)
        self.to_video = GatedAttention(video_width, audio_width, audio_width, heads, theta, time_scale)

    def forward(self, audio, video, audio_mod, video_mod, audio_seconds, video_seconds):
        am, vm = audio_mod + self.audio_table[None], video_mod + self.video_table[None]
        an, vn = self.audio_norm(audio), self.video_norm(video)
        audio_query = an * (1 + am[:, 2, None]) + am[:, 3, None]
        video_key = vn * (1 + vm[:, 2, None]) + vm[:, 3, None]
        video_query = vn * (1 + vm[:, 0, None]) + vm[:, 1, None]
        audio_key = an * (1 + am[:, 0, None]) + am[:, 1, None]
        del an, vn
        audio_update = self.to_audio(audio_query, video_key, None, audio_seconds, video_seconds)
        video_update = self.to_video(video_query, audio_key, None, video_seconds, audio_seconds)
        return am[:, 4, None] * audio_update, vm[:, 4, None] * video_update


@dataclass
class SanaVideo25Config:
    # vision tower (SANA-Video 2.0 14B)
    depth: int = 40
    hidden_size: int = 4096
    num_heads: int = 32
    in_channels: int = 128
    caption_channels: int = 4096
    linear_head_dim: int = 128
    softmax_head_dim: int = 256
    softmax_ratio: float = 0.25
    attn_res_block_size: int = 8
    text_channels: int = 15360
    text_group_channels: int = 2560
    temporal_stride: int = 8
    # audio transformer
    audio_latent_channels: int = 64
    audio_hidden_size: int = 1408
    audio_num_heads: int = 22
    audio_mlp_ratio: float = 4.0
    rope_theta: float = 10000.0
    rope_time_scale: float = 40.0
    tokens_per_second: float = 40.0
    fewstep: bool = False


class AudioBlock(nn.Module):
    def __init__(self, cfg: SanaVideo25Config):
        super().__init__()
        d = cfg.audio_hidden_size
        self.scale_shift_table = nn.Parameter(torch.zeros(9, d))
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = GatedAttention(d, d, d, cfg.audio_num_heads, cfg.rope_theta, cfg.rope_time_scale)
        self.cross_attn = GatedAttention(d, d, d, cfg.audio_num_heads)
        self.av_cross_attn = AVCrossAttention(d, cfg.hidden_size, cfg.audio_num_heads, cfg.rope_theta, cfg.rope_time_scale)
        self.mlp = Mlp(d, int(d * cfg.audio_mlp_ratio), bias=False)


class AudioStem(nn.Module):
    """Everything of the audio transformer but its blocks (prefix ``audio.`` in the checkpoint)."""

    def __init__(self, cfg: SanaVideo25Config):
        super().__init__()
        d, v = cfg.audio_hidden_size, cfg.hidden_size
        self.x_embedder = nn.Linear(cfg.audio_latent_channels, d)
        self.y_norm = nn.RMSNorm(cfg.text_channels)
        self.y_proj = nn.Linear(cfg.text_channels, d, bias=False)
        self.t_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.video_t_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.t_block = nn.Linear(d, 9 * d)
        self.av_audio_affine, self.av_video_affine = nn.Linear(d, 4 * d), nn.Linear(d, 4 * v)
        self.av_audio_gate, self.av_video_gate = nn.Linear(d, d), nn.Linear(d, v)
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.proj_out = nn.Linear(d, cfg.audio_latent_channels)
        if cfg.fewstep:
            self.t_delta_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
            self.video_t_delta_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        else:
            self.t_delta_embedder = self.video_t_delta_embedder = None

    def modulation(self, audio_sigma, video_sigma, dtype, audio_gap=None, video_gap=None):
        d, v = self.av_audio_gate.out_features, self.av_video_gate.out_features
        ta = self.t_embedder(time_features(audio_sigma).to(dtype))
        tv = self.video_t_embedder(time_features(video_sigma).to(dtype))
        if self.t_delta_embedder is not None:
            ta = ta + self.t_delta_embedder(time_features(audio_gap).to(dtype))
            tv = tv + self.video_t_delta_embedder(time_features(video_gap).to(dtype))
        ta, tv = F.silu(ta), F.silu(tv)
        audio_mod = self.t_block(ta).unflatten(-1, (9, d))
        av_audio = torch.cat((self.av_audio_affine(ta).unflatten(-1, (4, d)), self.av_audio_gate(tv)[:, None]), 1)
        av_video = torch.cat((self.av_video_affine(tv).unflatten(-1, (4, v)), self.av_video_gate(ta)[:, None]), 1)
        return audio_mod, av_audio, av_video


# ----------------------------------------------------------------------------- one joint layer


class JointLayer(nn.Module):
    """The vision layer and the audio layer of the same depth. They exchange information in AV cross-attention,
    so they run as one unit (MMGP loads and offloads them together)."""

    def __init__(self, cfg: SanaVideo25Config, attention: str):
        super().__init__()
        self.video = SanaVideo2Block(cfg.hidden_size, cfg.num_heads, attention, cfg.linear_head_dim, cfg.softmax_head_dim)
        self.audio = AudioBlock(cfg)

    def forward(self, values, keys, partial_sum, a, ctx):
        attn_res, video, audio = ctx["attn_res"], self.video, self.audio
        h = attn_res.attend(attn_res.attn_proj, values, keys, partial_sum)

        # audio: self attention and text attention
        audio_mod, av_audio_mod, av_video_mod = ctx["modulation"]
        ssg = (audio_mod + audio.scale_shift_table[None]).unflatten(1, (3, 3))

        def modulate(norm, value, index):
            shift, scale, _ = ssg[:, index].unbind(1)
            return norm(value) * (1 + scale[:, None]) + shift[:, None]

        def residual(value, delta, index):
            return value + ssg[:, index, 2, None] * delta

        x = modulate(audio.norm1, a, 0)
        a = residual(a, audio.attn(x, x, None, ctx["audio_seconds"], ctx["audio_seconds"]), 0)
        a = residual(a, audio.cross_attn(modulate(audio.norm2, a, 1), ctx["audio_text"], ctx["audio_text_mask"]), 1)

        # video: self and text attention
        delta = video.forward_attn_sublayer(h, ctx["y"], ctx["t0"], mask=ctx["y_mask"], rotary_emb=ctx["rope"])

        # AV cross-attention reads both updated streams
        hd = h + delta
        del h
        audio_update, video_update = audio.av_cross_attn(a, hd, av_audio_mod, av_video_mod, ctx["audio_seconds"], ctx["video_seconds"])
        del hd
        delta = delta + video_update
        del video_update
        a = a + audio_update
        a = residual(a, audio.mlp(modulate(audio.norm3, a, 2)), 2)

        h = attn_res.attend(attn_res.mlp_proj, values, keys, delta if partial_sum is None else partial_sum + delta)
        mlp = video.forward_mlp_sublayer(h, ctx["t0"])
        del h
        partial_sum = delta + mlp if partial_sum is None else partial_sum + delta + mlp
        return partial_sum, a


class SanaVideo25Transformer(nn.Module):
    """Joint video-audio flow model. Both streams predict ``noise - clean``."""

    def __init__(self, cfg: Optional[SanaVideo25Config] = None):
        super().__init__()
        cfg = cfg or SanaVideo25Config()
        self.config = cfg
        softmax_layers = set(softmax_layer_indices(cfg.depth, cfg.softmax_ratio))
        self.block_attention_types = ["softmax" if index in softmax_layers else "linear" for index in range(cfg.depth)]
        self.video = VisionStem(cfg)
        self.audio = AudioStem(cfg)
        self.layers = nn.ModuleList([JointLayer(cfg, kind) for kind in self.block_attention_types])
        self.compute_dtype = torch.bfloat16  # the checkpoints are BF16; float32 only for tests
        self._rope_cache = {}
        self._interrupt = False

    @property
    def fewstep(self):
        return self.video.delta_embedder is not None

    # ---- checkpoint layout

    @staticmethod
    def convert_torchao_nvfp4(state_dict):
        """TorchAO NVFP4 exports (e.g. BuildmindAI/SANA-Video-2.5-FewStep-NVFP4): ``x.weight_values`` (FP4 packed, first value
        in the low nibble), ``x.weight_scale`` (E4M3 block scales, cuBLAS-swizzled, viewed as TorchAO's (32*ceil(N/128),
        16*ceil(K/64)) shape) and ``x.weight_global_scale`` (TorchAO's per-tensor scale, amax / (448 * 6)) become WanGP's
        NVFP4 "tensorcore" layout: ``x.weight`` (first value in the high nibble), ``x.weight_scale`` (same swizzled bytes as a
        (128*ceil(N/128), 4*ceil(K/64)) matrix) and ``x.weight_scale_2``. MMGP then detects and loads them as NVFP4."""
        bases = [key[: -len(".weight_values")] for key in state_dict if key.endswith(".weight_values")]
        for base in bases:
            packed = state_dict.pop(base + ".weight_values")
            scale = state_dict.pop(base + ".weight_scale")
            global_scale = state_dict.pop(base + ".weight_global_scale").float().reshape(())
            rows, k_bytes = packed.shape
            k_groups = k_bytes * 2 // 16
            state_dict[base + ".weight"] = ((packed & 0x0F) << 4) | (packed >> 4)
            state_dict[base + ".weight_scale"] = scale.reshape(-(-rows // 128) * 128, -(-k_groups // 4) * 4)
            # amax / 2688 is far below 1 for real weights; a value above 1 is the inverse convention (2688 / amax)
            state_dict[base + ".weight_scale_2"] = torch.where(global_scale > 1, 1.0 / global_scale, global_scale)
        return state_dict

    @staticmethod
    def remap_state_dict(state_dict, quantization_map=None, tied_weights_map=None):
        if any(key.endswith(".weight_values") for key in state_dict):
            state_dict = SanaVideo25Transformer.convert_torchao_nvfp4(state_dict)
        pattern = re.compile(r"^(?:model\.|module\.)?(video|audio)\.blocks\.(\d+)\.")

        def remap(mapping):
            if mapping is None:
                return None
            out = {}
            for key, value in mapping.items():
                key = pattern.sub(lambda m: f"layers.{m.group(2)}.{m.group(1)}.", key)
                if key.startswith(("model.", "module.")):
                    key = key.split(".", 1)[1]
                if key in ("video.pos_embed", "video.y_embedder.y_embedding"):
                    continue
                out[key] = value
            return out

        return remap(state_dict), remap(quantization_map), remap(tied_weights_map)

    def preprocess_loras(self, model_type, state_dict):
        """Official SANA LoRAs (``train_sana_video25.py``): ``video.blocks.N.x.lora_a.weight`` -> mmgp's ``lora_A`` layout."""
        pattern = re.compile(r"^(?:diffusion_model\.|transformer\.|model\.)?(video|audio)\.blocks\.(\d+)\.")
        out = {}
        for key, value in state_dict.items():
            new_key = pattern.sub(lambda m: f"layers.{m.group(2)}.{m.group(1)}.", key)
            new_key = new_key.replace(".lora_a.weight", ".lora_A.weight").replace(".lora_b.weight", ".lora_B.weight")
            out[new_key] = value
        return out

    # ---- inference

    def _rope(self, thw, device):
        key = (thw, str(device))
        cached = self._rope_cache.get(key)
        if cached is None:
            self._rope_cache.clear()
            cached = self._rope_cache[key] = (wan_rope_frequencies(thw, self.config.linear_head_dim, device),
                                              wan_rope_frequencies(thw, self.config.softmax_head_dim, device))
        return cached

    def _check_abort(self):
        if self._interrupt:
            raise GenerationAborted()

    def forward(self, video, audio, video_sigma, audio_sigma, text, text_mask, fps, target_video_sigma=None, target_audio_sigma=None,
                frame_video_sigma=None):
        """video (B, 128, T, H, W); audio (B, N, 64); sigmas (B,); text (B, L, 15360) with mask (B, L); fps (B,).
        frame_video_sigma: optional (B, T) per-latent-frame noise level of the vision tower (first-frame conditioning);
        the audio stream keeps ``video_sigma``."""
        cfg, v, s = self.config, self.video, self.audio
        fewstep = self.fewstep
        if fewstep and (target_video_sigma is None or target_audio_sigma is None):
            raise ValueError("The few-step model needs the target sigmas of both streams.")
        batch = video.shape[0]
        text_mask = text_mask.bool()
        dtype = self.compute_dtype
        thw = tuple(video.shape[-3:])
        x = v.x_embedder(video.to(dtype))
        rope_linear, rope_softmax = self._rope(thw, x.device)

        if frame_video_sigma is None:
            timestep = (video_sigma.float() * 1000).long().float()
            t = v.t_embedder(timestep, dtype)
            if fewstep:
                t = t + v.delta_embedder((video_sigma.float() - target_video_sigma.float()) * 1000, dtype).to(t.dtype)
            t0 = v.t_block(t)
        else:
            frames = frame_video_sigma.shape[1]
            flat = frame_video_sigma.float().reshape(-1)
            t = v.t_embedder((flat * 1000).long().float(), dtype)
            if fewstep:
                target = target_video_sigma.float()[:, None].expand(batch, frames).reshape(-1)
                t = t + v.delta_embedder((flat - target) * 1000, dtype).to(t.dtype)
            t0 = v.t_block(t).reshape(batch, 1, frames, -1)
            t = t.reshape(batch, 1, frames, -1)

        y = v.text_conditioning_projection(text.to(dtype), text_mask)
        y = v.attention_y_norm(v.y_embedder.y_proj(y[:, None]))
        y_mask = None if bool(text_mask.all()) else text_mask.to(torch.int16)

        a = s.x_embedder(audio.to(dtype))
        audio_text = s.y_proj(s.y_norm(text.masked_fill(~text_mask[..., None], 0).to(a.dtype)))
        gaps = (audio_sigma - target_audio_sigma, video_sigma - target_video_sigma) if fewstep else (None, None)
        modulation = s.modulation(audio_sigma, video_sigma, a.dtype, *gaps)
        rate = cfg.tokens_per_second
        audio_seconds = ((torch.arange(audio.shape[1], device=audio.device, dtype=torch.float32) + 0.5) / rate)[None].expand(batch, -1)
        video_seconds = video_token_seconds(thw, fps.float().to(x.device), cfg.temporal_stride)

        ctx = {"attn_res": v.attn_res, "y": y, "t0": t0, "y_mask": y_mask, "modulation": modulation, "audio_text": audio_text,
               "audio_text_mask": None if bool(text_mask.all()) else text_mask, "audio_seconds": audio_seconds, "video_seconds": video_seconds}
        values, keys, partial_sum = [x], [v.attn_res.key_norm(x)], None
        del x
        for index, layer in enumerate(self.layers):
            self._check_abort()
            ctx["rope"] = rope_softmax if self.block_attention_types[index] == "softmax" else rope_linear
            partial_sum, a = layer(values, keys, partial_sum, a, ctx)
            if (index + 1) % cfg.attn_res_block_size == 0 or index == len(self.layers) - 1:
                values.append(partial_sum)
                keys.append(v.attn_res.key_norm(partial_sum))
                partial_sum = None
        ctx = None
        x = v.attn_res.attend(v.attn_res.final_proj, values, keys)
        values = keys = None
        out = v.final_layer(x, t)
        video_out = out.reshape(batch, *thw, -1).permute(0, 4, 1, 2, 3)
        audio_out = s.proj_out(s.norm_out(a))
        return video_out.float(), audio_out.float()


__all__ = ["GenerationAborted", "SanaVideo25Config", "SanaVideo25Transformer"]
