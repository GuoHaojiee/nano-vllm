from dataclasses import dataclass
import torch


# Context 是一个进程内的全局单例，充当 ModelRunner.prepare_prefill/prepare_decode 与
# Attention 层之间传递"这一步 batch 的元数据"的隐式通道，避免把一大堆 varlen/分页参数
# 一层层显式透传进每个 Transformer block 的 forward 签名里。
@dataclass(slots=True)
class Context:
    is_prefill: bool = False                       # 当前是 prefill 还是 decode，Attention.forward 据此走不同分支
    cu_seqlens_q: torch.Tensor | None = None         # prefill用：query侧变长序列的累积长度
    cu_seqlens_k: torch.Tensor | None = None         # prefill用：key/value侧变长序列的累积长度
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None          # 本次新算出的K/V要写入kv_cache的槽位下标
    context_lens: torch.Tensor | None = None           # decode用：每条序列当前的历史总长度
    block_tables: torch.Tensor | None = None            # 每条序列的KV cache分页表（decode必需，prefill有前缀缓存时才需要）

_CONTEXT = Context()   # 模块级全局变量，天然是"进程内单例"

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    # 每次 forward 前调用一次，把这一步 batch 的元数据写进全局变量
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    # forward 结束后清空，避免残留状态影响下一次调用（尤其是不同 batch 之间张量 shape 不一致）
    global _CONTEXT
    _CONTEXT = Context()
