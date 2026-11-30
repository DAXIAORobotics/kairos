import torch
import torch.nn.functional as F


def sliding_window_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        window_size=(-1, -1), block_size: int = 1024) -> torch.Tensor:
    """SDPA with FlashAttention's non-causal window rule.

    q, k, v: (b, s, n, d). Key j is visible to query i iff
    ``i - left <= j <= i + right``; a negative bound is unlimited. Queries are
    processed in blocks so only the band around each block is materialized.
    Windowed attention requires equal q/k lengths; full attention does not.
    """
    left, right = window_size
    if left < 0 and right < 0:
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    assert q.shape[1] == k.shape[1], "windowed sliding_window_sdpa requires equal q/k lengths"
    s = q.shape[1]
    left = s if left < 0 else left
    right = s if right < 0 else right

    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if left >= s - 1 and right >= s - 1:
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    out = torch.empty_like(q)
    pos = torch.arange(s, device=q.device)
    for qs in range(0, s, block_size):
        qe = min(qs + block_size, s)
        ks, ke = max(0, qs - left), min(s, qe + right)
        if ks - (qe - 1) >= -left and (ke - 1) - qs <= right:
            mask = None
        else:
            rel = pos[None, ks:ke] - pos[qs:qe, None]
            mask = (rel >= -left) & (rel <= right)
        out[:, :, qs:qe] = F.scaled_dot_product_attention(
            q[:, :, qs:qe], k[:, :, ks:ke], v[:, :, ks:ke], attn_mask=mask)
    return out.transpose(1, 2)
