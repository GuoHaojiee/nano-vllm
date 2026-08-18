"""
伪造的flash_attn占位模块——仅用于CPU环境下debugger走通完整流程。
返回全零/随机张量，数值没有意义，只保证形状正确，让后续代码能继续执行。
"""
import torch

def flash_attn_varlen_func(q, k, v, max_seqlen_q=None, cu_seqlens_q=None,
                            max_seqlen_k=None, cu_seqlens_k=None,
                            softmax_scale=None, causal=True, block_table=None,
                            **kwargs):
    # q的形状通常是 [total_tokens, num_heads, head_dim]
    # 直接返回一个跟q同形状的假张量，保证下游代码不会因为shape错误崩溃
    return torch.zeros_like(q)


def flash_attn_with_kvcache(q, k_cache, v_cache, cache_seqlens=None,
                             block_table=None, softmax_scale=None,
                             causal=True, **kwargs):
    # q在decode分支被unsqueeze(1)过，形状是 [batch, 1, num_heads, head_dim]
    return torch.zeros_like(q)
