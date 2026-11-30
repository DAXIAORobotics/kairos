"""Step 3 operator checks: XPU implementations vs CPU float64 references.

Covers the components replaced or newly exercised on XPU for Option A:
RMSNorm fallback, sliding-window SDPA (incl. dilated rearrangement), and the
installed fla GatedDeltaNet (chunk/recurrent kernels, ShortConvolution, gated
RMSNorm, full layer with the vendored Cache), plus the exact RoPE pattern.
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from kairos.modules.utils.sdpa_attention import sliding_window_sdpa

DEV = torch.device("xpu", 0)
results = []


def check(name, got, ref, atol, rtol):
    got, ref = got.detach().cpu().double(), ref.detach().cpu().double()
    err = (got - ref).abs().max().item()
    ok = got.shape == ref.shape and torch.allclose(got, ref, atol=atol, rtol=rtol)
    print(f"[{'OK' if ok else 'FAIL'}] {name}: max_abs_err={err:.3e} (atol={atol:g}, rtol={rtol:g})")
    results.append(ok)


# ---------------------------------------------------------------- RMSNorm
def rmsnorm_ref(x, w, eps):
    x, w = x.double(), w.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def test_rmsnorm():
    dim, eps = 2560, 1e-6
    x = torch.randn(4, 333, dim) * 3
    w = torch.rand(dim) + 0.5
    norm = nn.RMSNorm(dim, eps=eps).to(DEV)
    with torch.no_grad():
        norm.weight.copy_(w)
    check("RMSNorm fp32", norm(x.to(DEV)), rmsnorm_ref(x, w, eps), 1e-5, 1e-5)
    norm = norm.bfloat16()
    xb = x.bfloat16()
    got = norm(xb.to(DEV))
    assert got.dtype == torch.bfloat16
    check("RMSNorm bf16", got, rmsnorm_ref(xb, norm.weight.cpu(), eps), 3e-2, 1.6e-2)


# ---------------------------------------------------------------- sliding-window SDPA
def window_mask(s, left, right):
    i = torch.arange(s)[:, None]
    j = torch.arange(s)[None, :]
    left = s if left < 0 else left
    right = s if right < 0 else right
    return (j >= i - left) & (j <= i + right)


def dense_ref(q, k, v, mask):
    q, k, v = (t.double().transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)


def test_sliding_window():
    torch.manual_seed(0)
    b, n, d = 2, 3, 32
    for s, win, blk in [(252, (36, 36), 16), (252, (36, 36), 1024), (250, (37, 5), 24),
                        (250, (0, 40), 7), (100, (-1, -1), 16), (100, (99, 120), 16), (90, (10, -1), 32)]:
        q, k, v = (torch.randn(b, s, n, d) for _ in range(3))
        got = sliding_window_sdpa(q.to(DEV), k.to(DEV), v.to(DEV), window_size=win, block_size=blk)
        check(f"window SDPA fp32 s={s} win={win} blk={blk}", got, dense_ref(q, k, v, window_mask(s, *win)), 2e-5, 2e-5)

    # Cross-attention: full window with different q/k lengths.
    q, k, v = torch.randn(b, 50, n, d), torch.randn(b, 77, n, d), torch.randn(b, 77, n, d)
    got = sliding_window_sdpa(q.to(DEV), k.to(DEV), v.to(DEV))
    check("full SDPA fp32 q_len=50 k_len=77", got, dense_ref(q, k, v, None), 2e-5, 2e-5)

    # Dilated path exactly as SelfAttention.forward, vs a mask in original token order.
    L, frames, w, c = 12, 21, 3, n * d
    for dl in (1, 4):
        x_len = frames * L
        q, k, v = (torch.randn(1, x_len, c) for _ in range(3))
        use_dilated = dl > 1 and x_len // (dl * L) > 1
        tq, tk, tv = (t.to(DEV) for t in (q, k, v))
        if use_dilated:
            pad_len = dl * L - x_len % (dl * L)
            if pad_len != 0:
                tq, tk, tv = (F.pad(t, (0, 0, 0, pad_len)) for t in (tq, tk, tv))
            tq, tk, tv = (rearrange(t, "b (n d l) c -> (b d) (n l) c", l=L, d=dl) for t in (tq, tk, tv))
        heads = lambda t: rearrange(t, "b s (n d) -> b s n d", n=n)
        out = sliding_window_sdpa(heads(tq), heads(tk), heads(tv), window_size=(L * w, L * w), block_size=40)
        out = rearrange(out, "b s n d -> b s (n d)")
        if use_dilated:
            out = rearrange(out, "(b d) (n l) c -> b (n d l) c", l=L, d=dl)
            if pad_len != 0:
                out = out[:, :-pad_len]

        # Reference: token t = (m*dl + stream)*L + a; stream position p = m*L + a.
        total = x_len + (pad_len if use_dilated else 0)
        rq, rk, rv = (F.pad(t, (0, 0, 0, total - x_len)) for t in (q, k, v))
        t_idx = torch.arange(total)
        frame, a = t_idx // L, t_idx % L
        stream = frame % dl
        p = (frame // dl) * L + a
        mask = (stream[:, None] == stream[None, :]) & ((p[None, :] - p[:, None]).abs() <= L * w)
        ref = dense_ref(heads(rq), heads(rk), heads(rv), mask)[:, :x_len]
        check(f"dilated window SDPA fp32 dilation={dl} L={L} frames={frames}", out, rearrange(ref, "b s n d -> b s (n d)"), 2e-5, 2e-5)


def test_sliding_window_production():
    # 480x640x81 frames: 21 latent frames x 1200 tokens, 20 heads x 128, window 3 frames.
    torch.manual_seed(0)
    s, L, n, d = 21 * 1200, 1200, 20, 128
    q, k, v = (torch.randn(1, s, n, d, device=DEV, dtype=torch.bfloat16) for _ in range(3))
    win = (3 * L, 3 * L)
    ref = sliding_window_sdpa(q.float(), k.float(), v.float(), window_size=win)
    torch.xpu.reset_peak_memory_stats()
    base = torch.xpu.memory_allocated()
    out = sliding_window_sdpa(q, k, v, window_size=win)
    torch.xpu.synchronize()
    peak = (torch.xpu.max_memory_allocated() - base) / 2**30
    check("window SDPA bf16 vs fp32 at 25200 tokens", out, ref, 2e-2, 2e-2)
    for blk in (1024, 2400):
        times = []
        for _ in range(3):
            torch.xpu.synchronize()
            t = time.perf_counter()
            sliding_window_sdpa(q, k, v, window_size=win, block_size=blk)
            torch.xpu.synchronize()
            times.append(time.perf_counter() - t)
        print(f"    bf16 window SDPA block={blk}: {min(times)*1e3:.1f} ms")
    torch.xpu.synchronize()
    t = time.perf_counter()
    F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    torch.xpu.synchronize()
    print(f"    bf16 full SDPA (no window, reference timing): {(time.perf_counter()-t)*1e3:.1f} ms; "
          f"window SDPA extra peak memory {peak:.2f} GiB")


# ---------------------------------------------------------------- RoPE pattern
def test_rope_pattern():
    # rope_apply: complex32 (from fp16) * complex128 freqs, then back to bf16.
    x = torch.randn(1, 600, 20 * 128).bfloat16()
    ang = torch.rand(600, 1, 64, dtype=torch.float64) * 50
    freqs = torch.polar(torch.ones_like(ang), ang)

    def rope(x, freqs):
        xr = rearrange(x, "b s (n d) -> b s n d", n=20)
        xc = torch.view_as_complex(xr.to(torch.float16).reshape(*xr.shape[:3], -1, 2))
        return torch.view_as_real(xc * freqs).flatten(2).to(x.dtype)

    got = rope(x.to(DEV), freqs.to(DEV))
    ref = torch.view_as_real(torch.view_as_complex(
        rearrange(x.to(torch.float16).double(), "b s (n d) -> b s n d", n=20).reshape(1, 600, 20, -1, 2)) * freqs).flatten(2)
    check("rope_apply pattern (complex32 * complex128) on XPU", got, ref, 3e-2, 1.6e-2)


# ---------------------------------------------------------------- fla
def l2n(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def gated_delta_ref(q, k, v, g, beta, h0=None):
    """Pure-PyTorch recurrence. q,k: (B,T,H,K); v: (B,T,H,V); g, beta: (B,T,H)."""
    q, k, v, g, beta = (t.double() for t in (q, k, v, g, beta))
    q, k = l2n(q) * q.shape[-1] ** -0.5, l2n(k)
    B, T, H, K = k.shape
    S = torch.zeros(B, H, K, v.shape[-1], dtype=torch.float64) if h0 is None else h0.double().clone()
    o = torch.empty_like(v)
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kv = (S * k[:, t, :, :, None]).sum(-2)
        delta = (v[:, t] - kv) * beta[:, t, :, None]
        S = S + k[:, t, :, :, None] * delta[:, :, None, :]
        o[:, t] = (q[:, t, :, :, None] * S).sum(-2)
    return o, S


def test_gated_delta_kernels():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    torch.manual_seed(0)
    B, T, H, K, V = 1, 300, 2, 256, 512
    q, k = torch.randn(B, T, H, K), torch.randn(B, T, H, K)
    v = torch.randn(B, T, H, V)
    beta = torch.rand(B, T, H)
    g = -F.softplus(torch.randn(B, T, H)) * 0.5
    h0 = torch.randn(B, H, K, V) * 0.1
    ref_o, ref_S = gated_delta_ref(q, k, v, g, beta, h0)
    for name, fn in [("chunk", chunk_gated_delta_rule), ("fused_recurrent", fused_recurrent_gated_delta_rule)]:
        o, S = fn(q=q.to(DEV), k=k.to(DEV), v=v.to(DEV), g=g.to(DEV), beta=beta.to(DEV),
                  initial_state=h0.to(DEV), output_final_state=True, use_qk_l2norm_in_kernel=True)
        check(f"fla {name}_gated_delta_rule fp32 output", o, ref_o, 2e-3, 2e-3)
        check(f"fla {name}_gated_delta_rule fp32 final state", S, ref_S, 2e-3, 2e-3)
        o, S = fn(q=q.to(DEV).bfloat16(), k=k.to(DEV).bfloat16(), v=v.to(DEV).bfloat16(), g=g.to(DEV),
                  beta=beta.to(DEV).bfloat16(), initial_state=h0.to(DEV), output_final_state=True,
                  use_qk_l2norm_in_kernel=True)
        check(f"fla {name}_gated_delta_rule bf16 output", o, ref_o, 6e-2, 3e-2)


def short_conv_ref(conv, x):
    """Causal depthwise conv1d + SiLU over the full sequence. x: (B,T,C)."""
    w = conv.weight.detach().cpu().double()
    b = conv.bias.detach().cpu().double() if conv.bias is not None else None
    y = F.conv1d(F.pad(x.double().transpose(1, 2), (w.shape[-1] - 1, 0)), w, b, groups=w.shape[0])
    return F.silu(y).transpose(1, 2)


def test_short_conv_and_gated_norm():
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from kairos.third_party.fla.modules.layernorm_gated import rms_norm_ref
    torch.manual_seed(0)
    C, T = 512, 300
    conv = ShortConvolution(hidden_size=C, kernel_size=4, bias=False, activation="silu").to(DEV)
    x = torch.randn(1, T, C)
    full, _ = conv(x.to(DEV))
    check("fla ShortConvolution full sequence", full, short_conv_ref(conv, x), 1e-5, 1e-5)
    outs, cache = [], None
    for s in range(0, T, 100):
        y, cache = conv(x[:, s:s + 100].to(DEV), cache=cache, output_final_state=True)
        outs.append(y)
    check("fla ShortConvolution chunked with cache", torch.cat(outs, 1), short_conv_ref(conv, x), 1e-5, 1e-5)

    norm = FusedRMSNormGated(512, eps=1e-6).to(DEV)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(512) + 0.5)
    o, z = torch.randn(1, T, 4, 512), torch.randn(1, T, 4, 512)
    ref = rms_norm_ref(o.double(), norm.weight.cpu().double(), None, z=z.double(), eps=1e-6, norm_before_gate=True)
    check("fla FusedRMSNormGated fp32 vs rms_norm_ref", norm(o.to(DEV), z.to(DEV)), ref, 1e-5, 1e-5)
    nb = norm.bfloat16()
    ref = rms_norm_ref(o.bfloat16().double(), nb.weight.cpu().double(), None, z=z.bfloat16().double(),
                       eps=1e-6, norm_before_gate=True)
    check("fla FusedRMSNormGated bf16 vs rms_norm_ref", nb(o.bfloat16().to(DEV), z.bfloat16().to(DEV)), ref, 3e-2, 1.6e-2)


def gdn_layer_ref(layer, x):
    from kairos.third_party.fla.modules.layernorm_gated import rms_norm_ref
    W = lambda m: m.weight.detach().cpu().double()
    x = x.double()
    q = short_conv_ref(layer.q_conv1d, x @ W(layer.q_proj).T)
    k = short_conv_ref(layer.k_conv1d, x @ W(layer.k_proj).T)
    v = short_conv_ref(layer.v_conv1d, x @ W(layer.v_proj).T)
    q, k = (rearrange(t, "b t (h d) -> b t h d", d=layer.head_k_dim) for t in (q, k))
    v = rearrange(v, "b t (h d) -> b t h d", d=layer.head_v_dim)
    beta = (x @ W(layer.b_proj).T).sigmoid()
    g = -layer.A_log.detach().cpu().double().exp() * F.softplus(x @ W(layer.a_proj).T + layer.dt_bias.detach().cpu().double())
    o, _ = gated_delta_ref(q, k, v, g, beta)
    z = rearrange(x @ W(layer.g_proj).T, "b t (h d) -> b t h d", d=layer.head_v_dim)
    o = rms_norm_ref(o, layer.o_norm.weight.detach().cpu().double(), None, z=z, eps=layer.o_norm.eps, norm_before_gate=True)
    return rearrange(o, "b t h d -> b t (h d)") @ W(layer.o_proj).T


def test_gdn_layer():
    """Installed GatedDeltaNet called chunk-by-chunk with the vendored Cache, as in DiTBlock."""
    from fla.layers import GatedDeltaNet
    from kairos.third_party.fla.models.utils import Cache
    torch.manual_seed(0)
    hidden, heads, layer_idx = 256, 2, 3
    layer = GatedDeltaNet(hidden_size=hidden, num_heads=heads, mode="chunk", use_gate=True,
                          norm_eps=1e-6, layer_idx=layer_idx).to(DEV).eval()
    with torch.no_grad():
        layer.o_norm.weight.copy_(torch.rand(layer.head_v_dim) + 0.5)
    for T, n_chunks in [(768, 8), (256, 8)]:  # chunk 96 -> chunk mode; chunk 32 -> fused_recurrent
        x = torch.randn(1, T, hidden)
        ref = gdn_layer_ref(layer, x)
        for dtype, tol in [(torch.float32, 2e-3), (torch.bfloat16, 5e-2)]:
            lay = layer.to(dtype)
            xs = x.to(DEV, dtype)
            cs = T // n_chunks
            cache = Cache.from_legacy_cache()
            out = torch.empty_like(xs)
            with torch.no_grad():
                for c in range(n_chunks):
                    o, _, cache = lay(xs[:, c * cs:(c + 1) * cs].contiguous(), past_key_values=cache, use_cache=True)
                    out[:, c * cs:(c + 1) * cs] = o
            check(f"fla GatedDeltaNet layer {str(dtype)[6:]} T={T} chunk={cs} layer_idx={layer_idx}", out, ref, tol, tol)
        layer = layer.float()


def test_ddp_or_bool_device():
    from unittest.mock import patch
    from kairos.pipelines.kairos_embodied_pipeline import ddp_or_bool

    with (
        patch('torch.distributed.is_initialized', return_value=True),
        patch('torch.distributed.get_world_size', return_value=2),
        patch('torch.distributed.get_backend', return_value='xccl'),
        patch('torch.distributed.all_reduce') as all_reduce,
    ):
        assert ddp_or_bool(True, DEV) is True
        assert all_reduce.call_args.args[0].device.type == 'xpu'
    with (
        patch('torch.distributed.is_initialized', return_value=True),
        patch('torch.distributed.get_world_size', return_value=2),
        patch('torch.distributed.get_backend', return_value='gloo'),
        patch('torch.distributed.all_reduce') as all_reduce,
    ):
        assert ddp_or_bool(True, DEV) is True
        assert all_reduce.call_args.args[0].device.type == 'cpu'
    print('[OK] DDP boolean collective selects an XPU/xccl or CPU/gloo tensor')
    results.append(True)


if __name__ == "__main__":
    print(torch.__version__, torch.xpu.get_device_name(0))
    test_rmsnorm()
    test_sliding_window()
    test_rope_pattern()
    test_gated_delta_kernels()
    test_short_conv_and_gated_norm()
    test_gdn_layer()
    test_ddp_or_bool_device()
    test_sliding_window_production()
    print("ALL PASSED" if all(results) else f"FAILED: {results.count(False)} of {len(results)}")
