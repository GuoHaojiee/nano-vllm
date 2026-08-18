import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


# 一个 Triton kernel：把这一步新算出来的 K/V，按 slot_mapping 指定的槽位，逐 token 地
# 写入到分页存储的 kv_cache 里（每个 program 处理一个 token，D 个 float 拷贝，纯粹是显存搬运）
@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,   # D = num_heads * head_dim，展平后一个token的K(或V)总元素数
):
    idx = tl.program_id(0)                 # 当前处理第几个 token（grid 维度就是 token 数 N）
    slot = tl.load(slot_mapping_ptr + idx)  # 这个 token 该写到 kv_cache 里的第几个槽位
    if slot == -1: return                   # -1 表示无效槽位（比如CUDA Graph里多余的padding位置），跳过不写
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)   # kv_cache 是按槽位连续存储的一维展开
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # 把 [N, num_heads, head_dim] 形状的这一步新K/V，逐token写进分页的kv_cache（每个token一个kernel program）
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


# 每个 Transformer 层一个 Attention 模块实例，各自持有自己那一层的 k_cache/v_cache 显存切片
# （由 ModelRunner.allocate_kv_cache 在启动时挂载上去）
class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale             # 通常是 1/sqrt(head_dim)，softmax前对QK^T的缩放
        self.num_kv_heads = num_kv_heads   # GQA场景下 KV头数可能少于Q头数
        self.k_cache = self.v_cache = torch.tensor([])   # 占位，真正的KV cache显存在allocate_kv_cache时挂载

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # q/k/v 是 RoPE 之后、还没写入cache的"这一步新算出来的"张量：[本次token总数, 头数, head_dim]
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            # 先把新算出的K/V写进分页缓存（不管是prefill还是decode都要写，为后续步骤积累KV历史）
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # 命中了前缀缓存 / 或chunked prefill续算：历史KV不在本次的k/v里
                # 历史KV已经在之前的步骤写进k_cache了，这里改用完整的分页缓存做attention（而不是只用本次新算的k/v）
                k, v = k_cache, v_cache
            # varlen接口：用cu_seqlens描述一个batch里多条不等长序列被打平拼接的边界，causal=True保证只看到左侧
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode：每条序列只有1个新token作query，要和它自己完整的历史KV（存在分页cache里）做attention
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables,
                                        softmax_scale=self.scale, causal=True)
        return o
