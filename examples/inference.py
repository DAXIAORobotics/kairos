import sys
import os
import argparse

import time
from mmengine import Config
import mmengine
from mmengine.dist import init_dist, get_dist_info

try:
    import gptqmodel  # noqa: F401  # needed only for the AWQ text encoder
except ImportError:
    gptqmodel = None
import torch.distributed as dist
from kairos.apis.builder import build_model_pipeline
from kairos.modules.utils.prompt_rewriter import PromptRewriter
import torch
from PIL import Image
from kairos.modules.utils import save_video, save_image, parallel_state, FLAGS_KAIROS_PLAT_DEVICE, FLAGS_KAIROS_DEVICE_TYPE

DEVICE_TYPE = FLAGS_KAIROS_DEVICE_TYPE
device_module = torch.get_device_module(DEVICE_TYPE)

def parse_args():
    parser = argparse.ArgumentParser(description='TRAIN_MODEL_LOOP')
    parser.add_argument('--input_file', default='', help='input_file')
    parser.add_argument(
        '--config_file',
        default='kairos/configs/kairos_4b_config_DMD.py',
        help='path to config file'
    )

    args = parser.parse_args()

    return args

def print_gpu_memory(device_id=0):
    """
     打印指定 GPU 的显存使用情况（只统计 PyTorch 占用）

    """
        # 1. 获取当前进程的rank值（适配常见的分布式训练环境变量）
    def get_current_rank():
        # 优先读取LOCAL_RANK（单机多卡），其次是RANK（多机多卡）
        rank = os.environ.get("LOCAL_RANK") or os.environ.get("RANK")
        if rank is None:
            # 未找到rank环境变量，默认使用0号卡
            print("警告：未检测到RANK/LOCAL_RANK环境变量，默认使用GPU 0")
            return 0
        try:
            return int(rank)
        except ValueError:
            print(f"警告：环境变量中的rank值 '{rank}' 不是有效数字，默认使用GPU 0")
            return 0

    # 获取当前rank对应的显卡ID
    device_id = get_current_rank()

    # 安全检查：确保显卡ID有效
    if device_id >= device_module.device_count():
        print(f"警告：rank {device_id} 对应的GPU ID超出可用范围（可用GPU数：{device_module.device_count()}），默认使用GPU 0")
        device_id = 0
    # 切换到目标 GPU
    device_module.set_device(device_id)
    
    # 1. PyTorch 实际使用的显存（核心）
    used = device_module.memory_allocated(device_id) / 1024**3  # 转 GB
    # 2. PyTorch 缓存的显存（闲置未释放）
    cached = device_module.memory_reserved(device_id) / 1024**3
    peak = device_module.max_memory_allocated(device_id) / 1024**3
    # 3. GPU 总显存
    total = device_module.get_device_properties(device_id).total_memory / 1024**3
    
    print(f"GPU {device_id} 显存统计：")
    print(f"  实际使用：{used:.2f} GB")
    print(f"  缓存显存：{cached:.2f} GB")
    print(f"  峰值使用：{peak:.2f} GB")
    print(f"  总显存：{total:.2f} GB")
    print(f"  实际使用率：{used/total*100:.2f}%")

if __name__ == '__main__':
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_module.set_device(local_rank)

    if DEVICE_TYPE == "cuda":
        init_dist(launcher='pytorch')
    else:
        # MMEngine's init_dist is CUDA/NCCL-only. Single-process runs issue no
        # device collectives; multi-XPU will need a working xccl (oneCCL) setup.
        assert int(os.environ.get("WORLD_SIZE", "1")) == 1, "multi-device is only supported on CUDA"
        dist.init_process_group(backend="gloo")
    rank, world_size = get_dist_info()
 
    print('RANK: {} || WORLD_SIZE: {}'.format(rank, world_size))

    args = parse_args()

    cfg_path = args.config_file

    if cfg_path == '':
        ValueError('config path is empty')
        exit()

    input_file = args.input_file
    input_args_d = mmengine.load(input_file)
    
    output_dir = input_args_d['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    save_path = f'{output_dir}/output.mp4'

    cfg = Config.fromfile(cfg_path)

    use_prompt_rewriter = input_args_d['use_prompt_rewriter']
    if rank == 0 and use_prompt_rewriter:
        prompt_rewriter_path = cfg.prompt_rewriter_path
        prompt_rewriter = PromptRewriter(prompt_rewriter_path)

    # ***********************************************************
    # Initialize parallel state
    # ---- defaults: force no parallel unless multi-GPU + dist initialized ----
    use_cfg_parallel = cfg.pipeline.get("use_cfg_parallel")
    parallel_state.reset_cfg()
    is_multi_gpu_dist = (world_size > 1) and dist.is_initialized()

    # Enforce: no parallelism in non-multi-GPU environments
    if not is_multi_gpu_dist:
        use_cfg_parallel = False  # treat cfg-parallel as OFF
        if rank == 0:
            print(f"[init] dist=OFF or WORLD_SIZE=1 -> force parallel OFF ", flush=True)
    else:
        parallel_state.set_vae_group(dist.group.WORLD)

        if use_cfg_parallel:
            cfg_size = 2  # fixed 2-way CFG (pos/neg)
            assert world_size in (4, 8), (
                f"CFG-parallel only supports WORLD_SIZE in {{4, 8}}, got {world_size}. "
                f"Please re-launch with 4 or 8 GPUs, or disable CFG-parallel."
            )
            tp_size = world_size // cfg_size  # -> 2 or 4
            assert tp_size in (2, 4), (
                f"CFG-parallel derived tp_size={tp_size} is not supported. "
                f"Supported tp_size: {{2, 4}}"
            )
        else:
            cfg_size = 1
            tp_size = world_size

        # ---- TP group ----
        if tp_size == world_size:
            tp_group = dist.group.WORLD
            tp_rank = rank
            tp_gid = 0
        else:
            tp_group, tp_rank, tp_gid = parallel_state.init_tp_groups(tp_size=tp_size)

        parallel_state.set_tp_group(tp_group)

        # ---- CFG group (only when cfg-parallel enabled) ----
        if use_cfg_parallel:
            # build all cfg groups in same order on all ranks
            cfg_groups = []
            for tp_r in range(tp_size):
                ranks_g = [tp_r + i * tp_size for i in range(cfg_size)]
                cfg_groups.append(dist.new_group(ranks=ranks_g))

            cfg_group = cfg_groups[tp_rank]
            cfg_rank = rank // tp_size
            parallel_state.set_cfg_group(cfg_group, cfg_rank=cfg_rank, cfg_size=cfg_size)
            print(
                f"[init] rank={rank} tp_rank={tp_rank} cfg_rank={cfg_rank} "
                f"tp_group={dist.get_world_size(tp_group)} "
                f"cfg_group={dist.get_world_size(cfg_group)}",
                flush=True
            )
        else:
            if rank == 0:
                print(f"[init] cfg_parallel=OFF tp_size={tp_size}", flush=True)

    print('build pipeline ...')
    pipeline = build_model_pipeline(cfg.pipeline, device=DEVICE_TYPE)
    pipeline.eval()
    print('build pipeline done')

    print('start infer ...')
    raw_prompt = input_args_d.get('prompt','')
    if raw_prompt.strip() != '':
        if use_prompt_rewriter:
            rewritten_prompt = prompt_rewriter.rewrite_prompt(raw_prompt, image_path=input_args_d.get('input_image',''))
        else:
            rewritten_prompt = raw_prompt
        
        input_args_d['raw_prompt'] = raw_prompt
        input_args_d['prompt'] = rewritten_prompt

        print('rewritten prompt from [{}] to [{}]'.format(raw_prompt, rewritten_prompt))

    input_args_d.pop('output_dir')
    input_args_d.pop('use_prompt_rewriter')

    # open image
    if 'input_image' in input_args_d and isinstance(input_args_d['input_image'], str):
        if not input_args_d['input_image']:
            input_args_d.pop('input_image')
        else:
            raw_imgage = input_args_d['input_image']
            image = Image.open(input_args_d['input_image'])
            input_args_d['input_image'] = [image]

    input_args_d.pop('raw_prompt', '') 

    # add prompt prefix in ti2v mode
    if raw_prompt.strip() != '' and 'input_image' in input_args_d:
        prompt_prefix = 'high-quality video, realistic motion, single continuous shot, no jump cuts, smooth motion. '
        input_args_d['prompt'] = prompt_prefix + input_args_d['prompt']

    print(f'=====================warmup====================')
    pipeline(**input_args_d)


    print_gpu_memory()

    print(f'=====================infer====================')

    device_module.synchronize()
    start_time = time.perf_counter()
    pipe_out = pipeline(**input_args_d)
    device_module.synchronize()

    elapsed = time.perf_counter() - start_time

    print(f"infer time: {elapsed:.4f}s")
    print('infer done')
    print_gpu_memory()

    # save video
    if rank == 0:
        if isinstance(pipe_out, dict):
            video_pred = pipe_out.get('video', None)
            action_pred = pipe_out.get('action', None)
        else:
            video_pred = pipe_out
            action_pred = None

        save_fps = 16
        if len(video_pred) == 1:
            save_path = save_path.replace('.mp4', '.jpg')
            save_image(video_pred[0], save_path)
        else:
            save_video(video_pred, save_path, fps=save_fps, quality=5)

    if dist.is_initialized():
        dist.destroy_process_group()

