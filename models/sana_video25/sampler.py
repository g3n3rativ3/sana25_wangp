# Copyright 2026 NVIDIA CORPORATION & AFFILIATES (SANA-Video 2.5 samplers, Apache-2.0)
# WanGP port: progress callback, interruption and optional first-frame conditioning added.
"""Joint video-audio samplers of SANA-Video 2.5.

Flow convention: ``x_sigma = (1 - sigma) * x0 + sigma * noise``; the model predicts ``noise - x0``.
Both streams share one denoising clock, each with its own flow shift.
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class BaseSamplerConfig:
    steps: int = 30
    video_shift: float = 12.0
    audio_shift: float = 3.0
    video_cfg_high_noise: float = 3.0  # video CFG while video sigma > cfg_threshold
    video_cfg: float = 6.0
    cfg_threshold: float = 0.85
    audio_cfg: float = 7.0
    video_cfg_interval: tuple = (0.5, 1.0)  # CFG = 1 outside these sigma ranges
    audio_cfg_interval: tuple = (0.3, 1.0)
    video_cfg_rescale: float = 0.7
    eta: float = 0.6


# Video noise levels of the few-step model (distilled on exactly these points); 4 steps = every other point.
FEWSTEP_VIDEO_SIGMAS = {
    8: (0.9998332262, 0.9765623182, 0.9471688271, 0.9088703563, 0.8568977118, 0.7823363063, 0.6663702130, 0.4612543286),
    4: (0.9998332262, 0.9471688271, 0.8568977118, 0.6663702130),
}


@dataclass
class FewStepSamplerConfig:
    steps: int = 8
    audio_shift: float = 2.0
    shift_tokens: tuple = (4290, 41400)
    shift_range: tuple = (3.0, 22.141101)
    shift_max: float = 18.0


def shift_sigma(sigma, shift):
    return torch.where(sigma == 1, torch.ones_like(sigma), shift * sigma / (1 + (shift - 1) * sigma))


def fewstep_video_shift(tokens, cfg):
    (lo, hi), (a, b) = cfg.shift_tokens, cfg.shift_range
    ratio = min(1.0, max(0.0, (tokens - lo) / (hi - lo)))
    return min(math.exp(math.log(a) + (math.log(b) - math.log(a)) * ratio), cfg.shift_max)


def initial_noise(video_shape, audio_shape, seed, device):
    video_seed = int(seed) % 2**64
    audio_seed = (video_seed + 0x9E3779B97F4A7C15) % 2**64
    video = torch.randn(video_shape, device=device, generator=torch.Generator(device).manual_seed(video_seed))
    audio = torch.randn(audio_shape, device=device, generator=torch.Generator(device).manual_seed(audio_seed))
    return video, audio


def rescale_cfg(cond, guided, phi):
    dims = tuple(range(1, cond.ndim))
    ratio = cond.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
    return phi * (guided * ratio) + (1 - phi) * guided


class FirstFrame:
    """Optional start image: its latent (B, C, 1, H, W) and how it conditions the vision tower.

    * ``clean`` (default): the first latent frame is given clean, with its own noise level 0 (the TI2V scheme of
      SANA-Video 2.0); the released 2.5 checkpoints were not trained for it, but it is the mode that follows the image.
    * ``replace``: after each step the predicted first latent frame is replaced by the image latent, so the
      state carries the image noised at the current level; in practice the rest of the clip ignores the image.
    """

    def __init__(self, latent=None, mode="clean", strength=1.0):
        self.latent = latent
        self.mode = mode
        self.strength = float(strength)

    @property
    def active(self):
        return self.latent is not None and self.strength > 0

    def model_input(self, video):
        if not self.active or self.mode != "clean":
            return video, None
        video = video.clone()
        video[:, :, :1] = self.latent
        return video, True

    def frame_sigmas(self, video, sigma):
        frames = torch.full((video.shape[0], video.shape[2]), float(sigma), device=video.device)
        frames[:, 0] = 0.0
        return frames

    def fix_x0(self, x0):
        if self.active:
            x0[:, :, :1] = torch.lerp(x0[:, :, :1], self.latent.to(x0), self.strength)
        return x0


def _check(abort):
    if abort is not None and abort():
        raise InterruptedError()


@torch.no_grad()
def sample_base(model, video, audio, text, null_text, fps, cfg, seed, first_frame=None, callback=None, abort=None):
    """``model(video, audio, sigma_v, sigma_a, (features, mask), fps, frame_sigma=None)``; text / null_text: (features, mask)."""
    device, batch = audio.device, audio.shape[0]
    first_frame = first_frame or FirstFrame()
    clock = torch.linspace(1, 0, cfg.steps + 1, device=device)
    video_sigmas, audio_sigmas = shift_sigma(clock, cfg.video_shift), shift_sigma(clock, cfg.audio_shift)
    generator = torch.Generator(device).manual_seed(int(seed) + 7919)
    fps = torch.full((batch,), float(fps), device=device)

    def in_range(sigma, interval):
        return interval[0] <= sigma <= interval[1]

    def step(x, velocity, s0, s1, fix=None):
        x0, eps = x - s0 * velocity, x + (1 - s0) * velocity
        if fix is not None:
            x0 = fix(x0)
        if s1 > 0:
            noise = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
            eps = math.sqrt(1 - cfg.eta**2) * eps + cfg.eta * noise
        return (1 - s1) * x0 + s1 * eps, x0

    video, audio = video.float(), audio.float()
    for i in range(cfg.steps):
        _check(abort)
        sv, sa = float(video_sigmas[i]), float(audio_sigmas[i])
        wv = cfg.video_cfg_high_noise if sv > cfg.cfg_threshold else cfg.video_cfg
        wv = wv if in_range(sv, cfg.video_cfg_interval) else 1.0
        wa = cfg.audio_cfg if in_range(sa, cfg.audio_cfg_interval) else 1.0
        sigma_v, sigma_a = video_sigmas[i].expand(batch), audio_sigmas[i].expand(batch)
        model_video, clean = first_frame.model_input(video)
        frame_sigma = first_frame.frame_sigmas(video, sv) if clean else None

        v, a = model(model_video, audio, sigma_v, sigma_a, text, fps, frame_sigma=frame_sigma)
        if wv != 1 or wa != 1:
            _check(abort)
            v_uncond, a_uncond = model(model_video, audio, sigma_v, sigma_a, null_text, fps, frame_sigma=frame_sigma)
            if wv != 1:
                v = rescale_cfg(v, v_uncond + wv * (v - v_uncond), cfg.video_cfg_rescale)
            if wa != 1:
                a = a_uncond + wa * (a - a_uncond)
            del v_uncond, a_uncond
        video, video_x0 = step(video, v, sv, float(video_sigmas[i + 1]), first_frame.fix_x0)
        audio, _ = step(audio, a, sa, float(audio_sigmas[i + 1]))
        if callback is not None:
            callback(i, video_x0[0], False)
    return video, audio


@torch.no_grad()
def sample_fewstep(model, video, audio, text, fps, cfg, seed, first_frame=None, callback=None, abort=None):
    """Few-step sampling without guidance: each step predicts the clean latents and re-noises them to the next sigma."""
    if cfg.steps not in FEWSTEP_VIDEO_SIGMAS:
        raise ValueError(f"The SANA-Video 2.5 few-step model samples in {sorted(FEWSTEP_VIDEO_SIGMAS)} steps, not {cfg.steps}.")
    device, batch = audio.device, audio.shape[0]
    first_frame = first_frame or FirstFrame()
    video_shift = fewstep_video_shift(math.prod(video.shape[2:]), cfg)
    video_sigmas = torch.tensor(FEWSTEP_VIDEO_SIGMAS[cfg.steps] + (0.0,), dtype=torch.float64)
    audio_sigmas = shift_sigma(shift_sigma(video_sigmas, 1.0 / video_shift), cfg.audio_shift)
    video_sigmas, audio_sigmas = video_sigmas.float().to(device), audio_sigmas.float().to(device)
    generator = torch.Generator(device).manual_seed(int(seed) + 7919)
    fps = torch.full((batch,), float(fps), device=device)
    zero = torch.zeros(batch, device=device)
    video, audio = video.float(), audio.float()
    for i in range(cfg.steps):
        _check(abort)
        sv, sa = video_sigmas[i].expand(batch), audio_sigmas[i].expand(batch)
        model_video, clean = first_frame.model_input(video)
        frame_sigma = first_frame.frame_sigmas(video, float(video_sigmas[i])) if clean else None
        v, a = model(model_video, audio, sv, sa, text, fps, target_video_sigma=zero, target_audio_sigma=zero, frame_sigma=frame_sigma)
        video, audio = video - video_sigmas[i] * v, audio - audio_sigmas[i] * a
        del v, a
        video = first_frame.fix_x0(video)
        if callback is not None:
            callback(i, video[0].clone(), False)
        if i < cfg.steps - 1:
            for x, sigma in ((video, video_sigmas[i + 1]), (audio, audio_sigmas[i + 1])):
                noise = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
                x.mul_(1 - sigma).add_(sigma * noise)
    return video, audio
