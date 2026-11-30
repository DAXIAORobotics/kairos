_base_ = './kairos_4b_config.py'

KAIROS_MODEL_DIR = 'models'

pipeline = dict(
    pretrained_dit=f'{KAIROS_MODEL_DIR}/Kairos/models/robot/kairos-common-4B-720P.safetensors',
    parallel_mode=None,
    pipeline_args=dict(
        vae_path=f'{KAIROS_MODEL_DIR}/Wan2.1-T2V-14B/Wan2.1_VAE.pth',
        text_encoder_path=f'{KAIROS_MODEL_DIR}/Qwen/Qwen2.5-VL-7B-Instruct/',
        vram_management_enabled=True,
    ),
)
