_base_ = './robotwin_wam_infer_config.py'

pipeline = dict(
    pipeline_args=dict(
        dit_config=dict(
            video_dit=dict(attn_method='sdpa'),
            action_dit=dict(attn_method='sdpa'),
        ),
    ),
)
