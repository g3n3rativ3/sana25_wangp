"""Names shared by the handler and the model (the handler must import without torch-heavy modules)."""

BASE_ARCHITECTURE = "sana_video_25"
FEWSTEP_ARCHITECTURE = "sana_video_25_fewstep"
FAMILY = "sana_video"

SANA_REPO_ID = "Efficient-Large-Model/SANA-Video_2.5"
SANA_CHECKPOINT_FOLDER = "checkpoints"
CHECKPOINTS_SUBFOLDER = "sana_video_25"  # where WanGP stores the transformers inside its checkpoints folder

# Text encoder: stock Qwen3-VL-4B-Instruct, shared with Fibo 2 / Krea 2 / Flux 3
TEXT_ENCODER_REPO_ID = "DeepBeepMeep/Fibo2"
TEXT_ENCODER_ASSETS_REPO_ID = "DeepBeepMeep/Flux3"
TEXT_ENCODER_FOLDER = "Qwen3-VL-4B-Instruct"
TEXT_ENCODER_FILES = ("Qwen3-VL-4B-Instruct_bf16.safetensors", "Qwen3-VL-4B-Instruct_int8_convrot.safetensors")
TEXT_ENCODER_ASSETS = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]

# Video VAE: LTX 2.3 (same weights as the LTX-2.5 VAE used by SANA-Video 2.5), shared with LTX-2
VIDEO_VAE_REPO_ID = "DeepBeepMeep/LTX-2"
VIDEO_VAE_FILE = "ltx-2.3-22b_vae.safetensors"
LTX_CONFIG_FILE = "ltx2_22b_config.json"

# Audio VAE: MiniMax-H3 32 kHz waveform VAE, shared with MiniMax H3
AUDIO_VAE_REPO_ID = "DeepBeepMeep/MiniMax-H3"
AUDIO_VAE_FILE = "MiniMax-H3-audio_vae_fp32.safetensors"
AUDIO_SAMPLE_RATE = 32000

FPS = 24
