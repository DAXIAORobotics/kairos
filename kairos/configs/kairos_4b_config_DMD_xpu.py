_base_ = './kairos_4b_config_DMD.py'

KAIROS_MODEL_DIR = 'models'

pretrained_dit = f'{KAIROS_MODEL_DIR}/Kairos-model/kairos-agi/kairos-sensenova-robot-4B-480P-distilled/kairos-robot-4B-480P-distilled.safetensors'
text_encoder_path = f'{KAIROS_MODEL_DIR}/Qwen/Qwen2.5-VL-7B-Instruct/'

pipeline = dict(
    pretrained_dit=pretrained_dit,
    pipeline_args=dict(
        text_encoder_path=text_encoder_path,
        # Unquantized Qwen2.5-VL (~16 GB) cannot co-reside with the DiT on a 24 GB device.
        vram_management_enabled=True,
    ),
)
