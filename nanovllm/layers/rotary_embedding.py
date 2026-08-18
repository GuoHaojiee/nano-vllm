from functools import lru_cache
import torch
from torch import nn


# RoPE(旋转位置编码)：把"绝对位置"信息编码进Q/K向量的旋转角度里，
# 而不是像传统方式那样加一个位置向量，这样attention的QK点积天然只依赖"相对位置差"。
def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # 把向量切成两半，看成复数的实部/虚部做"旋转"：(x1+i*x2) * (cos+i*sin)
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,          # 通常叫 rope_theta，控制旋转频率的基数
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        # 每一对维度用不同的旋转频率：频率随维度指数衰减，低维转得快(捕捉局部相对位置)，高维转得慢(捕捉长距离位置)
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)   # 所有可能出现的位置 0..max_position-1
        freqs = torch.einsum("i,j -> ij", t, inv_freq)   # [位置, 频率] 外积，得到每个位置在每个频率上的旋转角度
        cos = freqs.cos()
        sin = freqs.sin()
        # 预先把所有位置的 cos/sin 都算好缓存起来，forward时直接按position索引查表，避免重复三角函数计算
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,   # 每个token的绝对位置，来自 ModelRunner.prepare_prefill/decode
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]   # 按位置查表取出对应的 cos/sin
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)   # Q、K 都要旋转（V不需要）
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    # 用lru_cache做单例：同样的参数只构建一次RotaryEmbedding（cos/sin表很大，模型里多个层共享同一份）
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
