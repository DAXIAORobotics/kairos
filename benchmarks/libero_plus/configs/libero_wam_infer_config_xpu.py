import os

_base_ = './libero_wam_infer_config.py'

pipeline = dict(
    pipeline_args=dict(
        vae_path=os.path.join(os.environ.get('KAIROS_MODEL_DIR', 'models'), 'Wan2.1-T2V-14B/Wan2.1_VAE.pth'),
        vram_management_enabled=True,
        dit_config=dict(
            video_dit=dict(attn_method='sdpa'),
            action_dit=dict(attn_method='sdpa'),
        ),
    ),
)