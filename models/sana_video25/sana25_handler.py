"""WanGP family handler for SANA-Video 2.5 (NVIDIA): text-to-video with synchronized stereo audio."""

import os

import torch

from shared.utils.hf import build_hf_url

from .constants import (AUDIO_VAE_FILE, AUDIO_VAE_REPO_ID, BASE_ARCHITECTURE, FAMILY, FEWSTEP_ARCHITECTURE, FPS, TEXT_ENCODER_ASSETS,
                        TEXT_ENCODER_ASSETS_REPO_ID, TEXT_ENCODER_FILES, TEXT_ENCODER_FOLDER, TEXT_ENCODER_REPO_ID, VIDEO_VAE_FILE,
                        VIDEO_VAE_REPO_ID)
from .prompts import IMAGE_ENHANCER_INSTRUCTIONS, INFOS, PROMPT_INFOS, TEXT_ENHANCER_INSTRUCTIONS

RESOLUTIONS = [
    ("1344x768 (16:9, native)", "1344x768"),
    ("768x1344 (9:16)", "768x1344"),
    ("1024x1024 (1:1)", "1024x1024"),
    ("1152x896 (4:3)", "1152x896"),
    ("896x1152 (3:4)", "896x1152"),
    ("1536x640 (21:9)", "1536x640"),
    ("960x544 (16:9, faster)", "960x544"),
    ("544x960 (9:16, faster)", "544x960"),
]

START_IMAGE_SETTINGS = [
    {
        "id": "sana25_start_image_mode",
        "name": "Start Image Mode",
        "label": "Start Image Mode (experimental: the released weights are text-to-video)",
        "type": "dropdown",
        "default": "clean",
        "choices": [
            ("Clean [the first latent frame is given clean, noise level 0 (TI2V scheme of SANA-Video 2.0)]", "clean"),
            ("Replace [the first latent frame is re-imposed at every step]", "replace"),
        ],
    },
    {
        "id": "sana25_start_image_strength",
        "name": "Start Image Strength",
        "label": "Start Image Strength (1 = exact first frame)",
        "type": "float",
        "default": 1.0,
        "min": 0.0,
        "max": 1.0,
        "inc": 0.05,
    },
]

BASE_SETTINGS = [
    {
        "id": "sana25_cfg_high_noise",
        "name": "High-Noise Video CFG",
        "label": "Video Guidance while the video noise level > 0.85 (official: 3)",
        "type": "float",
        "default": 3.0,
        "min": 1.0,
        "max": 15.0,
        "inc": 0.5,
    },
    {
        "id": "sana25_cfg_rescale",
        "name": "Video CFG Rescale",
        "label": "Video CFG Rescale (official: 0.7)",
        "type": "float",
        "default": 0.7,
        "min": 0.0,
        "max": 1.0,
        "inc": 0.05,
    },
    {
        "id": "sana25_eta",
        "name": "Sampler Eta",
        "label": "Sampler Stochasticity Eta (official: 0.6, 0 = deterministic)",
        "type": "float",
        "default": 0.6,
        "min": 0.0,
        "max": 1.0,
        "inc": 0.05,
    },
]


def _text_encoder_urls():
    return [build_hf_url(TEXT_ENCODER_REPO_ID, TEXT_ENCODER_FOLDER, filename) for filename in TEXT_ENCODER_FILES]


class family_handler:
    @staticmethod
    def query_supported_types():
        return [BASE_ARCHITECTURE, FEWSTEP_ARCHITECTURE]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return FAMILY

    @staticmethod
    def query_family_infos():
        return {FAMILY: (73, "SANA-Video")}

    @staticmethod
    def get_lora_dir(base_model_type):
        return BASE_ARCHITECTURE

    @staticmethod
    def get_rgb_factors(base_model_type):
        from shared.RGB_factors import get_rgb_factors

        return get_rgb_factors("ltx2", "ltx2_22B")  # LTX 2.3 latent space

    @staticmethod
    def query_model_def(base_model_type, model_def):
        fewstep = base_model_type == FEWSTEP_ARCHITECTURE
        return {
            "dtype": "bf16",
            "auto_quantize": True,
            "tiny_vae_architecture": "ltx2_22B",
            "size": "large",
            **({"accelerated": "native"} if fewstep else {}),
            "returns_audio": True,
            "multimedia_generation": True,
            "fps": FPS,
            "frames_minimum": 25,
            "frames_steps": 8,
            "frames_offset": 1,
            "frames_selection_maximum": 361,
            "sliding_window": False,
            "image_prompt_types_allowed": "TS",
            "vae_block_size": 32,
            "block_size": 32,
            "resolutions": RESOLUTIONS,
            "guidance_max_phases": 0 if fewstep else 1,
            "audio_guidance": not fewstep,
            "flow_shift": not fewstep,
            "no_negative_prompt": fewstep,
            "inference_steps": True,
            "custom_settings": START_IMAGE_SETTINGS + ([] if fewstep else BASE_SETTINGS),
            "preset_profiles_dir": [base_model_type],
            "profiles_dir": [],
            "text_encoder_folder": TEXT_ENCODER_FOLDER,
            "text_encoder_URLs": _text_encoder_urls(),
            "infos": INFOS,
            "prompt_infos": PROMPT_INFOS,
            "prompt_enhancer_button_label": "Write",
            "prompt_enhancer_video_duration": True,
            "prompt_enhancer_def": {
                "selection": ["T", "TI"],
                "labels": {"T": "A SANA-Video 2.5 Prompt from Text", "TI": "A SANA-Video 2.5 Prompt from Text + {image_inputs}"},
                "default": "",
            },
            "text_prompt_enhancer_instructions": TEXT_ENHANCER_INSTRUCTIONS,
            "video_prompt_enhancer_instructions": IMAGE_ENHANCER_INSTRUCTIONS,
            "image_prompt_enhancer_instructions": IMAGE_ENHANCER_INSTRUCTIONS,
            "text_prompt_enhancer_max_tokens": 1024,
            "video_prompt_enhancer_max_tokens": 1024,
            "image_prompt_enhancer_max_tokens": 1024,
            "no_background_removal": True,
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        # The transformer comes from model.URLs (Efficient-Large-Model/SANA-Video_2.5) and the text encoder weights from
        # text_encoder_URLs; everything else needed before load_model() is listed here. WanGP downloads all of them into its
        # checkpoints folder (Configuration > Checkpoints Paths, first folder) on the first generation.
        return [
            {"repoId": TEXT_ENCODER_ASSETS_REPO_ID, "sourceFolderList": [TEXT_ENCODER_FOLDER], "fileList": [list(TEXT_ENCODER_ASSETS)]},
            {"repoId": VIDEO_VAE_REPO_ID, "sourceFolderList": [""], "fileList": [[VIDEO_VAE_FILE]]},
            {"repoId": AUDIO_VAE_REPO_ID, "sourceFolderList": [""], "fileList": [[AUDIO_VAE_FILE]]},
        ]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, quantizeTransformer=False, text_encoder_quantization=None,
                   dtype=torch.bfloat16, VAE_dtype=torch.float32, mixed_precision_transformer=False, save_quantized=False,
                   submodel_no_list=None, text_encoder_filename=None, **kwargs):
        from .sana25_main import model_factory

        model = model_factory(model_filename, model_type, base_model_type, model_def, text_encoder_filename,
                              model_def.get("text_encoder_folder", TEXT_ENCODER_FOLDER), quantizeTransformer=quantizeTransformer,
                              dtype=dtype, save_quantized=save_quantized)
        pipe = {
            "transformer": model.transformer,
            "text_encoder": model.text_encoder,
            "vae": model.video_decoder,
            "video_encoder": model.video_encoder,
            "audio_vae": model.audio_vae,
        }
        return model, pipe

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        pass

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        fewstep = base_model_type == FEWSTEP_ARCHITECTURE
        ui_defaults.update({
            "resolution": "1344x768",
            "video_length": 121,
            "num_inference_steps": 8 if fewstep else 30,
            "guidance_scale": 1.0 if fewstep else 6.0,
            "audio_guidance_scale": 7.0,
            "flow_shift": 12.0,
            "negative_prompt": "",
            "image_prompt_type": "",
            "prompt_enhancer": "",
        })

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        width, height = map(int, str(inputs.get("resolution", "1344x768")).split("x"))
        if width % 32 or height % 32:
            return "SANA-Video 2.5 needs a width and a height that are multiples of 32."
        if base_model_type == FEWSTEP_ARCHITECTURE and int(inputs.get("num_inference_steps", 8)) not in (4, 8):
            return "The SANA-Video 2.5 few-step model samples in 4 or 8 steps only."
        if int(inputs.get("batch_size", 1) or 1) > 1:
            return "SANA-Video 2.5 generates one video at a time: use Number of Generated Videos instead of a batch."
        return None
