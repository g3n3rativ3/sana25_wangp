"""SANA-Video 2.5 model loading and generation for WanGP."""

import copy
import math
import os

import torch
from accelerate import init_empty_weights

from .constants import AUDIO_SAMPLE_RATE, AUDIO_VAE_FILE, FEWSTEP_ARCHITECTURE, LTX_CONFIG_FILE, VIDEO_VAE_FILE
from .prompts import format_av_prompt
from .sampler import BaseSamplerConfig, FewStepSamplerConfig, FirstFrame, initial_noise, sample_base, sample_fewstep
from .transformer import GenerationAborted, SanaVideo25Config, SanaVideo25Transformer

AUDIO_TOKENS_PER_SECOND = 40
VIDEO_TEMPORAL_STRIDE, VIDEO_SPATIAL_STRIDE = 8, 32


def _module_dtype(module, default=torch.bfloat16):
    for tensor in module.parameters():
        if tensor.dtype in (torch.float32, torch.float16, torch.bfloat16):
            return tensor.dtype
    return default


def _first(filename):
    return filename[0] if isinstance(filename, (list, tuple)) else filename


def is_prequantized(filename):
    """A checkpoint that is already quantized (NVFP4, INT8...) must not be quantized again on the fly."""
    name = os.path.basename(filename).lower()
    if any(token in name for token in ("nvfp4", "fp4", "quanto", "int8", "convrot", "fp8")):
        return True
    try:
        from safetensors import safe_open

        with safe_open(filename, "pt") as reader:
            metadata = reader.metadata() or {}
            return bool(metadata.get("quantization_manifest") or metadata.get("quantization_map")) or any(k.endswith(".weight_values") for k in reader.keys())
    except Exception:
        return False


def load_transformer(filename, fewstep, dtype=torch.bfloat16, quantize=False):
    from mmgp import offload

    if quantize and is_prequantized(filename):
        quantize = False
    with init_empty_weights(include_buffers=True):
        transformer = SanaVideo25Transformer(SanaVideo25Config(fewstep=fewstep))
    offload.load_model_data(transformer, filename, do_quantize=quantize, writable_tensors=False, default_dtype=dtype,
                            preprocess_sd=SanaVideo25Transformer.remap_state_dict)
    transformer.eval().requires_grad_(False)
    return transformer


def load_video_vae():
    """LTX 2.3 video VAE (its weights are those of SANA-Video 2.5's LTX-2.5 VAE), with WanGP's LTX-2 implementation."""
    from mmgp import offload
    from shared.utils import files_locator as fl
    from models.ltx2.ltx_core.model.video_vae import VideoDecoderConfigurator, VideoEncoderConfigurator
    from models.ltx2 import ltx2 as ltx2_module

    path = fl.locate_file(VIDEO_VAE_FILE)
    fallback = os.path.join(os.path.dirname(ltx2_module.__file__), "configs", LTX_CONFIG_FILE)
    config = copy.deepcopy(ltx2_module._load_config_from_checkpoint(path, fallback_config_path=fallback))
    with init_empty_weights():
        encoder = VideoEncoderConfigurator.from_config(config)
        decoder = VideoDecoderConfigurator.from_config(config)
        container = ltx2_module._VAEContainer(encoder, decoder)
    offload.load_model_data(container, path, postprocess_sd=ltx2_module._make_vae_postprocess("vae."), default_dtype=torch.bfloat16,
                            writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=True)
    container.eval().requires_grad_(False)
    return container.encoder, container.decoder


def load_audio_vae():
    from mmgp import offload
    from shared.utils import files_locator as fl
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    path = fl.locate_file(AUDIO_VAE_FILE)
    with init_empty_weights(include_buffers=False):
        vae = MiniMaxH3AudioVAE()

    def preprocess(state_dict):
        state_dict.pop("latents_mean", None)
        state_dict.pop("latents_std", None)
        for key in list(state_dict):
            if key.endswith(".weight_g"):
                state_dict[key.removesuffix("weight_g") + "parametrizations.weight.original0"] = state_dict.pop(key)
            elif key.endswith(".weight_v"):
                state_dict[key.removesuffix("weight_v") + "parametrizations.weight.original1"] = state_dict.pop(key)
        return state_dict

    offload.load_model_data(vae, path, writable_tensors=False, default_dtype=torch.float32, preprocess_sd=preprocess)
    vae.eval().requires_grad_(False)
    return vae


class _SimpleVAEHelper:
    """Fallback when WanGP's LTX-2 tiling helper is unavailable: no tiling."""

    tile_latents = None

    def get_VAE_tile_size(self, vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        return 0


class model_factory:
    def __init__(self, model_filename, model_type, base_model_type, model_def, text_encoder_filename, text_encoder_folder,
                 quantizeTransformer=False, dtype=torch.bfloat16, save_quantized=False):
        from .text_encoder import load_text_encoder

        self.model_type, self.base_model_type, self.model_def = model_type, base_model_type, model_def
        self.fewstep = base_model_type == FEWSTEP_ARCHITECTURE
        filename = _first(model_filename)
        self.transformer = load_transformer(filename, self.fewstep, torch.bfloat16, quantize=quantizeTransformer and not save_quantized)
        if save_quantized and not is_prequantized(filename):
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, filename, torch.bfloat16, None)
        self.text_encoder = load_text_encoder(text_encoder_filename, text_encoder_folder, torch.bfloat16)
        self.video_encoder, self.video_decoder = load_video_vae()
        self.audio_vae = load_audio_vae()
        try:
            from models.ltx2.ltx2 import _LTX2VAEHelper
            from shared.image_vae import tiling

            self.vae = _LTX2VAEHelper()
            self.vae.weights = tuple(sum(p.numel() * p.element_size() for p in module.parameters()) / tiling.GIB
                                     for module in (self.video_decoder, self.video_encoder))
        except Exception:
            self.vae = _SimpleVAEHelper()
        self._interrupt_flag = False

    # WanGP stops a generation by setting `_interrupt` on the model object
    @property
    def _interrupt(self):
        return self._interrupt_flag

    @_interrupt.setter
    def _interrupt(self, value):
        self._interrupt_flag = bool(value)
        for module in (getattr(self, "transformer", None), getattr(self, "text_encoder", None)):
            if module is not None:
                module._interrupt = self._interrupt_flag
        if getattr(self, "audio_vae", None) is not None:
            self.audio_vae._interrupt = self._interrupt_flag

    def get_trans_lora(self):
        return self.transformer, None

    # ---------------------------------------------------------------- helpers

    def _encode_text(self, prompt):
        features, mask = self.text_encoder.encode(prompt, torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        if features is None:
            raise GenerationAborted()
        return features, mask

    def _model_fn(self):
        transformer = self.transformer

        def run(video, audio, sigma_v, sigma_a, text, fps, target_video_sigma=None, target_audio_sigma=None, frame_sigma=None):
            features, mask = text
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                return transformer(video, audio, sigma_v, sigma_a, features, mask, fps, target_video_sigma=target_video_sigma,
                                   target_audio_sigma=target_audio_sigma, frame_video_sigma=frame_sigma)

        return run

    def _encode_start_image(self, image_start, height, width, device):
        image = image_start
        if image.ndim == 3:
            image = image.unsqueeze(1)  # (C, 1, H, W)
        if image.shape[-2:] != (height, width):
            image = torch.nn.functional.interpolate(image.transpose(0, 1).float(), size=(height, width), mode="bicubic", align_corners=False).transpose(0, 1)
        image = image.clamp(-1, 1).unsqueeze(0).to(device=device, dtype=_module_dtype(self.video_encoder))  # (1, 3, 1, H, W) in [-1, 1]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            latent = self.video_encoder(image)
        return latent.float()

    def _decode_video(self, latents, frames, height, width, VAE_tile_size, fps):
        from models.ltx2.ltx_core.model.video_vae import decode_video_to_tensor

        tiling_config = None
        try:
            from models.ltx2.ltx2 import _build_tiling_config
            tiling_config = _build_tiling_config(VAE_tile_size, fps, getattr(self.vae, "tile_latents", None))
        except Exception:
            tiling_config = None
        video = decode_video_to_tensor(latents.to(_module_dtype(self.video_decoder)), self.video_decoder, tiling_config, expected_frames=frames,
                                       expected_height=height, expected_width=width, interrupt_check=lambda: self._interrupt)
        if video is None:
            return None
        return video.permute(3, 0, 1, 2)  # (3, F, H, W) uint8

    def _decode_audio(self, latents, samples):
        batch, tokens, _ = latents.shape
        packed = latents.float().reshape(batch, tokens, 2, 32).permute(0, 3, 2, 1)  # (B, 32, stereo, T): WanGP's H3 layout
        waveform = self.audio_vae.decode(packed)[0].float()  # (2, T * 800)
        if waveform.shape[-1] < samples:
            waveform = torch.nn.functional.pad(waveform, (0, samples - waveform.shape[-1]))
        return waveform[:, :samples].clamp(-1, 1).transpose(0, 1).cpu().numpy()

    # ---------------------------------------------------------------- generation

    def generate(self, input_prompt="", n_prompt="", image_start=None, frame_num=121, height=768, width=1344, fps=24, seed=None,
                 sampling_steps=30, guide_scale=6.0, audio_cfg_scale=7.0, shift=12.0, callback=None, VAE_tile_size=None,
                 custom_settings=None, set_progress_status=None, batch_size=1, **kwargs):
        self._interrupt = False
        custom_settings = custom_settings or {}
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        fps = float(fps or 24)
        frame_num = int(frame_num)
        if (frame_num - 1) % VIDEO_TEMPORAL_STRIDE:
            frame_num = (frame_num - 1) // VIDEO_TEMPORAL_STRIDE * VIDEO_TEMPORAL_STRIDE + 1
        height, width = int(height) // VIDEO_SPATIAL_STRIDE * VIDEO_SPATIAL_STRIDE, int(width) // VIDEO_SPATIAL_STRIDE * VIDEO_SPATIAL_STRIDE
        if seed is None or int(seed) < 0:
            seed = int(torch.seed() % (2**31 - 1))
        seed = int(seed)

        def status(text):
            if callable(set_progress_status):
                set_progress_status(text)

        try:
            # 1. prompts
            status("Encoding Prompt")
            prompt = format_av_prompt(input_prompt or "")
            if self.text_encoder.num_tokens(prompt) > 1024:
                print("[SANA-Video 2.5] Warning: the prompt is longer than 1024 tokens and is truncated.")
            text = self._encode_text(prompt)
            null_text = None
            if not self.fewstep:
                null_text = self._encode_text((n_prompt or "").strip())

            # 2. optional start image
            first_frame = FirstFrame()
            if image_start is not None:
                status("Encoding Start Image")
                mode = str(custom_settings.get("sana25_start_image_mode", "clean"))
                strength = float(custom_settings.get("sana25_start_image_strength", 1.0))
                first_frame = FirstFrame(self._encode_start_image(image_start, height, width, device), mode=mode, strength=strength)

            # 3. joint denoising
            latent_frames = (frame_num - 1) // VIDEO_TEMPORAL_STRIDE + 1
            audio_tokens = math.ceil(frame_num / fps * AUDIO_TOKENS_PER_SECOND)
            video, audio = initial_noise((1, 128, latent_frames, height // VIDEO_SPATIAL_STRIDE, width // VIDEO_SPATIAL_STRIDE),
                                         (1, audio_tokens, 64), seed, device)
            if self.fewstep:
                steps = int(sampling_steps)
                steps = 4 if steps <= 4 else 8
                if steps != int(sampling_steps):
                    print(f"[SANA-Video 2.5] The few-step model samples in 4 or 8 steps: using {steps}.")
                cfg = FewStepSamplerConfig(steps=steps)
            else:
                steps = max(1, int(sampling_steps))
                cfg = BaseSamplerConfig(
                    steps=steps,
                    video_shift=float(shift) if shift else 12.0,
                    audio_shift=float(custom_settings.get("sana25_audio_shift", 3.0)),
                    video_cfg=float(guide_scale),
                    video_cfg_high_noise=float(custom_settings.get("sana25_cfg_high_noise", 3.0)),
                    audio_cfg=float(audio_cfg_scale if audio_cfg_scale is not None else 7.0),
                    video_cfg_rescale=float(custom_settings.get("sana25_cfg_rescale", 0.7)),
                    eta=float(custom_settings.get("sana25_eta", 0.6)),
                )
            if callback is not None:
                callback(-1, None, True, override_num_inference_steps=steps)
            status("Denoising")
            abort = lambda: self._interrupt
            if self.fewstep:
                video, audio = sample_fewstep(self._model_fn(), video, audio, text, fps, cfg, seed, first_frame, callback, abort)
            else:
                video, audio = sample_base(self._model_fn(), video, audio, text, null_text, fps, cfg, seed, first_frame, callback, abort)
            text = null_text = None
            if self._interrupt:
                return None

            # 4. decoding
            status("Decoding Audio")
            waveform = self._decode_audio(audio, round(frame_num / fps * AUDIO_SAMPLE_RATE))
            audio = None
            status("VAE Decoding")
            frames = self._decode_video(video, frame_num, height, width, VAE_tile_size, fps)
            if frames is None or self._interrupt:
                return None
            return {"x": frames, "audio": waveform, "audio_sampling_rate": AUDIO_SAMPLE_RATE}
        except (GenerationAborted, InterruptedError):
            return None
