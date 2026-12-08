"""Qwen3-VL-4B-Instruct text features of SANA-Video 2.5.

The checkpoint shipped in ``Efficient-Large-Model/SANA-Video_2.5/text_encoder`` is the stock Qwen3-VL-4B-Instruct
(identical SHA-256 to ``Qwen/Qwen3-VL-4B-Instruct``), so WanGP's shared copy (also used by Fibo 2, Krea 2 and Flux 3)
is reused. Features: hidden states 6, 12, 18, 24, 30 and 36 (the last one after the final norm, as transformers'
``output_hidden_states`` returns it) concatenated, for the prompt tokens only (the chat-template prefix is removed),
up to 1024 tokens. A prompt is encoded alone, without padding: padded positions are masked out by SANA, so the
features of the real tokens are the same.
"""

import os

import torch
from accelerate import init_empty_weights

TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
HIDDEN_LAYERS = (6, 12, 18, 24, 30, 36)
MAX_LENGTH = 1024


def _strip_language_model(state_dict, quantization_map=None, tied_weights_map=None):
    def strip(mapping):
        if mapping is None:
            return None
        out = mapping.__class__()
        for key, value in mapping.items():
            pos = key.find("language_model.")
            if pos < 0:  # vision tower, LM head: unused
                continue
            new_key = key[pos + len("language_model."):]
            if isinstance(value, list):
                value = [item[item.find("language_model.") + len("language_model."):] if "language_model." in item else item for item in value]
            out[new_key] = value
        return out

    if "embed_tokens.weight" in state_dict:
        return state_dict, quantization_map, tied_weights_map
    return strip(state_dict), strip(quantization_map), strip(tied_weights_map)


class SanaQwen3VLTextEncoder(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        from models.ideogram4.qwen3_vl_transformers import Qwen3VLTextModel

        self.config = config
        self.language_model = Qwen3VLTextModel(config.text_config)
        self.tokenizer = None
        self.prefix_length = None
        self._interrupt = False

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer
        self.prefix_length = len(tokenizer(TEMPLATE.split("{}")[0], add_special_tokens=False).input_ids)

    def num_tokens(self, prompt):
        return len(self.tokenizer(TEMPLATE.format(prompt), add_special_tokens=False).input_ids) - self.prefix_length

    @torch.no_grad()
    def encode(self, prompt, device):
        """Return features (1, L, 6 * 2560) in BF16 and a boolean mask (1, L), L <= 1024."""
        from mmgp import runtime

        model = self.language_model
        model._interrupt = self._interrupt
        ids = self.tokenizer(TEMPLATE.format(prompt), add_special_tokens=False, return_tensors="pt").input_ids
        ids = ids[:, : self.prefix_length + MAX_LENGTH]
        device = runtime.execution_device(model) if device is None else device
        mid_layers = [layer - 1 for layer in HIDDEN_LAYERS[:-1]]
        try:
            from shared.utils.phase_progress import text_encoding_progress
            progress = text_encoding_progress(model.layers)
        except Exception:  # older WanGP
            import contextlib
            progress = contextlib.nullcontext()
        with progress:
            states = model(input_ids=ids.to(device), attention_mask=None, use_cache=False, return_mid_results_layers=mid_layers)
        if states.last_hidden_state is None:
            return None, None
        hidden = torch.cat(list(states.mid_results) + [states.last_hidden_state], dim=-1)[:, self.prefix_length:]
        states.mid_results = None
        mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        return hidden.to(torch.bfloat16), mask


def load_text_encoder(filename, folder, dtype=torch.bfloat16):
    from mmgp import offload, runtime
    from shared.utils import files_locator as fl
    from transformers import AutoTokenizer
    from models.ideogram4.qwen3_vl_configuration import Qwen3VLConfig, register_qwen3_vl_config

    register_qwen3_vl_config()
    config_path = fl.locate_file(os.path.join(folder, "config.json"))
    config = Qwen3VLConfig.from_json_file(config_path)
    with init_empty_weights(include_buffers=True):
        encoder = SanaQwen3VLTextEncoder(config)
    encoder.language_model.rotary_emb.reset_inv_freq()
    offload.load_model_data(encoder.language_model, filename, writable_tensors=False, default_dtype=dtype,
                            preprocess_sd=_strip_language_model, ignore_unused_weights=True)
    runtime.lookup_on_cpu(encoder.language_model.embed_tokens)  # the token table stays in RAM
    tokenizer_dir = os.path.dirname(fl.locate_file(os.path.join(folder, "tokenizer_config.json")))
    fl.locate_file(os.path.join(folder, "tokenizer.json"))
    encoder.set_tokenizer(AutoTokenizer.from_pretrained(tokenizer_dir, extra_special_tokens={}))
    encoder.eval().requires_grad_(False)
    return encoder
