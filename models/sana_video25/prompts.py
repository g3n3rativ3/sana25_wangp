# Structured-prompt helpers and rewrite instructions adapted from NVlabs/Sana diffusion/utils/av_prompt.py
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
"""SANA-Video 2.5 prompts have three sections, in this order::

    integrated_multimodal_description: <shots, subjects, actions, camera, speech, on-screen sounds>

    overall_soundscape: <ambient and physical sounds>

    non_diegetic_music: <background score>
"""

import re

FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
_FIELD = re.compile(r"(?:^|(?<=\s))(" + "|".join(FIELDS) + r")\s*:\s*")


def parse_av_prompt(text):
    matches = list(_FIELD.finditer(text))
    if not matches or matches[0].group(1) != FIELDS[0]:
        return None
    fields = {}
    for match, following in zip(matches, matches[1:] + [None]):
        fields.setdefault(match.group(1), text[match.end(): following.start() if following else None].strip())
    return fields


def format_av_prompt(prompt):
    """Plain text becomes the description section (the official ``--prompt_mode fast``)."""
    fields = parse_av_prompt(prompt) or {FIELDS[0]: prompt.strip()}
    return "\n\n".join(f"{key}: {fields[key].strip()}" for key in FIELDS if fields.get(key))


_RULES = """Reply with exactly three labeled sections and nothing else:

integrated_multimodal_description: ...
overall_soundscape: ...
non_diegetic_music: ...

integrated_multimodal_description
- Write one paragraph in English that follows the timeline of the clip. Begin with "[Shot 1]", then the visual style (for example "Live-action, cinematic," or "3D CG animation,") and the shot size and framing.
- Describe the subjects concretely (age, build, hair, clothing, colors), the setting, the lighting, every action in the order it happens, and how the camera moves (static, slow push in, pan left, tracking shot, handheld, and so on).
- Use a single shot unless the idea needs several. Each later shot starts with "[Shot N] At MM:SS.mmm, the camera cuts to", using increasing times inside the clip duration.
- Give every character who speaks or sings a stable ID such as (S1) or (S2) at first mention, with a short description of the voice. Put the spoken words inside <d>[Language] ...</d>, for example: The old fisherman with a low, gravelly voice (S1) says: <d>[English] The tide is turning.</d> Spoken languages: English or Chinese.
- Add speech or singing only when the user asks for it. Keep the user's spoken words, lyrics and on-screen text verbatim and in their original language; put on-screen text in double quotes.
- Mention sounds made by visible events, such as a door slamming or a guitar being played on screen.

overall_soundscape
- One to four English sentences about ambient sound, physical action sounds and non-verbal human sounds (wind, traffic, footsteps, breathing, laughter). Do not repeat dialogue. Write N/A only if the user asks for complete silence.

non_diegetic_music
- One to three English sentences describing background score that the characters cannot hear: instruments, tempo, rhythm and changes in loudness. Write N/A if there should be no score.

Keep the user's intent, add vivid but plausible details, and make the action fit the requested duration (about 5 seconds if none is given).

Example answer for "a street musician plays violin in the rain":
integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot at night frames a young street musician with short curly black hair and a soaked grey wool coat, standing under a flickering neon sign on a narrow cobblestone street. Rain streaks through the warm pink light as she rests a dark wooden violin under her chin and draws the bow in long, slow strokes, the instrument producing a clear, mournful melody. The camera slowly pushes in toward her face while droplets bounce off the violin's varnished body and a passer-by with a black umbrella pauses behind her.
overall_soundscape: Steady rain patters on the cobblestones and drips from a metal awning, with the soft hiss of a car passing through puddles in the distance.
non_diegetic_music: N/A"""

TEXT_ENHANCER_INSTRUCTIONS = "You turn a user's idea into a prompt for a text-to-audio-video generator (SANA-Video 2.5). " + _RULES

IMAGE_ENHANCER_INSTRUCTIONS = (
    "You turn a user's idea and the given image into a prompt for an audio-video generator (SANA-Video 2.5). "
    "The image is the first frame of the clip or a visual reference for its subjects: describe what it shows "
    "faithfully (subjects, clothing, colors, setting, lighting, framing and style) at the start of the description, "
    "then what happens next. " + _RULES
)

INFOS = """
# SANA-Video 2.5 (NVIDIA)

A 16.9B hybrid linear-attention model (14.3B vision tower from SANA-Video 2.0 plus a 2.6B audio transformer) that generates **video with synchronized 32 kHz stereo sound** from a text prompt: 5 to 15 seconds, 24 FPS, native size 1344×768.

- **Base model**: 30 steps, stochastic sampler, video CFG 3 then 6 (with CFG rescale 0.7), audio CFG 7, video flow shift 12.
- **Few-step model**: distilled for **8 or 4 steps**, no guidance.
- Text encoder: Qwen3-VL-4B-Instruct (shared with Fibo 2, Krea 2 and Flux 3). Video VAE: LTX 2.3/2.5 (shared with LTX-2). Audio VAE: MiniMax-H3 (shared with MiniMax H3).

## What the released checkpoints accept
- **Text only** officially. Speech in English or Chinese.
- **Start image (experimental)**: the released weights were not trained for image-to-video. This plugin offers two training-free methods (Start Image Mode): *Clean* (default) gives the first frame clean with its own noise level 0 (the TI2V scheme of SANA-Video 2.0) and is the mode that works; *Replace* re-imposes the image on the first latent frame at every step but the rest of the clip does not follow it. Expect a weaker adherence than a true I2V model.
- **Reference images / videos / sounds**: the paper describes a variant fine-tuned with reference banks; it is **not released**, so references are not supported. Use the prompt enhancer with an image to describe a subject in the prompt instead.

## Memory
16.9B parameters: about 34 GB in BF16, 17 GB once quantized to INT8 (choose INT8 in the transformer quantization; WanGP quantizes on the fly). The official code needs 46 GB of VRAM for 5 s; WanGP streams the layers, so much less VRAM is needed, but enough RAM for the weights is required. Video length scales the activations: prefer 5 s first.

Licenses: SANA code and model card Apache-2.0; the few-step weights (distilled from MiniMax-H3) and the MiniMax-H3 audio VAE are also subject to the MiniMax H3 Community License.
"""

PROMPT_INFOS = """
# SANA-Video 2.5 prompts

The model was trained on prompts with three sections, in this order (a plain prompt is placed in the first one automatically):

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot ... The old fisherman with a low, gravelly voice (S1) says: <d>[English] The tide is turning.</d>

overall_soundscape: Waves break against the pier while gulls call in the distance.

non_diegetic_music: A slow solo cello melody that swells near the end.
```

- `integrated_multimodal_description`: shots, subjects, actions, camera motion and sounds tied to what is on screen. Speakers get stable IDs such as `(S1)`; spoken words go inside `<d>[Language] ...</d>` (English or Chinese). Later shots start with `[Shot N] At MM:SS.mmm, the camera cuts to ...` (times must fit the duration).
- `overall_soundscape`: ambient and physical sounds. `N/A` requests silence.
- `non_diegetic_music`: background score. `N/A` requests no score.

Up to 1024 prompt tokens are read. The **Prompt Enhancer** ("Write" button) rewrites a short idea into this format, as the official `--prompt_mode rewrite` does.
"""
