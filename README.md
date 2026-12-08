# SANA-Video 2.5 for WanGP

A WanGP **model plugin** that adds NVIDIA's [SANA-Video 2.5](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5) ([code](https://github.com/NVlabs/Sana)): text-to-video **with synchronized 32 kHz stereo audio** (speech in English or Chinese, sound effects, music), 1344×768, 5 to 15 seconds at 24 FPS.

Two models appear in the model list, family **SANA-Video**:

| Model | Checkpoint | Sampling |
| --- | --- | --- |
| SANA-Video 2.5 16.9B | `SANA_Video_2.5.safetensors` | 30 stochastic steps, video CFG 3 → 6 (rescale 0.7), audio CFG 7, video flow shift 12 |
| SANA-Video 2.5 16.9B Few-Step | `SANA_Video_2.5_fewstep.safetensors` | 8 or 4 steps, no guidance |
| SANA-Video 2.5 16.9B Few-Step NVFP4 | `SANA-Video-2.5-FewStep-NVFP4.safetensors` (community export by BuildmindAI) | same as the few-step model |

## Installation

1. Copy the `wan2gp-sana-video-2-5` folder into WanGP's `plugins` folder.
2. Restart WanGP, open **Apps & PlugIn Manager**, enable **SANA-Video 2.5**, and restart again when asked.
3. Pick **SANA-Video 2.5** in the model list and generate.

## Automatic download

Nothing has to be downloaded by hand. On the first generation WanGP downloads every missing file into its checkpoints folder, the first folder of **Configuration → Checkpoints Paths** (`ckpts` by default):

| File | Source | Size | Location |
| --- | --- | --- | --- |
| Base or few-step transformer (only the model you use) | `Efficient-Large-Model/SANA-Video_2.5` | 33.8 GB | `<ckpts>/sana_video_25/` |
| or the NVFP4 few-step transformer | `BuildmindAI/SANA-Video-2.5-FewStep-NVFP4` | 10.0 GB | `<ckpts>/sana_video_25/` |
| Qwen3-VL-4B-Instruct text encoder (BF16 or INT8 depending on the text encoder quantization) | `DeepBeepMeep/Fibo2` (+ tokenizer from `DeepBeepMeep/Flux3`) | 8.9 / 4.8 GB | `<ckpts>/Qwen3-VL-4B-Instruct/` |
| LTX 2.3 video VAE (`ltx-2.3-22b_vae.safetensors`) | `DeepBeepMeep/LTX-2` | 1.5 GB | `<ckpts>/` |
| MiniMax-H3 audio VAE (`MiniMax-H3-audio_vae_fp32.safetensors`) | `DeepBeepMeep/MiniMax-H3` | 0.6 GB | `<ckpts>/` |

The text encoder of the SANA repository is the stock Qwen3-VL-4B-Instruct (same SHA-256), the LTX 2.3 VAE has the weights of SANA's LTX-2.5 VAE, and the audio VAE is MiniMax-H3's: these files are shared with Fibo 2 / Krea 2 / Flux 3, LTX-2 and MiniMax H3, so they are not downloaded again if you already use those models. A file already present in any checkpoints folder is reused.

## Memory

16.9B parameters: about 34 GB in BF16 and 17 GB in INT8. With **Transformer Quantization = INT8** WanGP quantizes the model while loading it (`auto_quantize`). WanGP streams the layers to the GPU (MMGP), so much less VRAM is needed than the 46 GB of the official script, but the RAM must hold the weights: 64 GB of RAM is comfortable, 32 GB should work with INT8. Video length raises activation memory: start with 5 s (121 frames).

## NVFP4 few-step model

The official checkpoints are BF16 only. **SANA-Video 2.5 16.9B Few-Step NVFP4** loads BuildmindAI's TorchAO export (1,110 linear layers in NVFP4 W4A4, the others in BF16). The plugin converts its TorchAO layout (`weight_values` / `weight_scale` / `weight_global_scale`) at load time into WanGP's NVFP4 layout, so WanGP's own NVFP4 kernels run it: FP4 tensor cores on RTX 50xx (Blackwell), fallback kernels on other GPUs (smaller in memory, not faster). It is never re-quantized to INT8. The conversion was checked against TorchAO's own dequantization. Its license is the few-step model's (Apache-2.0 plus the MiniMax H3 Community License, which has territorial restrictions).

## Settings

- **Resolution**: multiples of 32; 1344×768 is native. Smaller sizes are faster.
- **Number of frames**: 8k + 1 frames at 24 FPS (121 = 5 s, 241 = 10 s, 361 = 15 s).
- **Base model**: Guidance (video CFG, official 6), Audio Guidance (official 7), Shift (video flow shift, official 12), plus custom settings for the high-noise video CFG (3), CFG rescale (0.7) and the sampler eta (0.6; 0 makes the sampler deterministic). Presets: *30 Steps Official*, *20 Steps Faster*.
- **Few-step model**: 8 steps (official) or 4 steps (presets *8 Steps Official* and *4 Steps Fastest*).
- **Negative prompt** (base model only): empty by default, as in the official sampler (the unconditional pass uses the empty prompt).

## Prompts

SANA-Video 2.5 was trained on structured prompts (a plain prompt is placed in the first section automatically):

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot ... The old fisherman with a low, gravelly voice (S1) says: <d>[English] The tide is turning.</d>

overall_soundscape: Waves break against the pier while gulls call in the distance.

non_diegetic_music: A slow solo cello melody that swells near the end.
```

The **Write** button (prompt enhancer) turns a short idea into this format with the official rewriting instructions, optionally from an image.

## Start image and references: what the model accepts

- **Text only** is what the released checkpoints were trained for (`SanaVideo25` takes noise latents and text features, nothing else; the training script has no image conditioning).
- **Start image: experimental.** SANA-Video 2.0 had a text+image-to-video mode, but SANA-Video 2.5 was trained on text only. The plugin still accepts a start image with two training-free methods (custom setting *Start Image Mode*):
  - **Clean** (default): the first latent frame is given clean with its own noise level 0, through the per-frame modulation the SANA-Video 2.0 tower used for TI2V. The 2.5 weights were not trained for it, but in practice this is the mode in which the video starts from the image.
  - **Replace**: after each step, the predicted first latent frame is replaced by the encoded image. The first frame is exact, but the rest of the clip does not follow it.
  - *Start Image Strength* blends the replacement (1 = exact first frame).
  Describe the image in the prompt too (the prompt enhancer can do it from the image).
- **Reference images / videos / sounds: not supported.** The SANA-Video 2.5 paper describes a variant fine-tuned with read-only reference banks; it is not part of the release (only the base and few-step checkpoints are). If NVIDIA releases it, it will need its own integration.

## Verification

The port was checked against the official NVlabs/Sana code (commit f348d41): identical parameter names and shapes (16,917,427,648 parameters for the base model, 16,939,592,640 for the few-step model), identical outputs for both models on random weights (max difference < 1e-6 in float32), identical base and few-step samplers, and the text-encoder layer selection matches transformers' `hidden_states[6, 12, 18, 24, 30, 36]`.

## Differences from the official inference script

- The vision and audio layers of the same depth are grouped (`layers.N.video` / `layers.N.audio`) so that WanGP streams them together; checkpoint keys are remapped when loading. Official SANA-Video 2.5 LoRAs (`video.blocks.N...lora_a`) are remapped too.
- RoPE is applied in float32 (official: float64) to save VRAM; prompts are encoded without padding (padded tokens are masked out in the official code, so the features are the same).
- The audio track covers the whole video (frames / 24 s) and all decoded frames are kept.

## Licenses

SANA code and model card: Apache-2.0 (NVIDIA). The few-step model (distilled from MiniMax-H3) and the MiniMax-H3 audio VAE are also subject to the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE). See `NOTICE`.
