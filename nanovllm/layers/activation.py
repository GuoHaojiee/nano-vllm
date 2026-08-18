import torch
from torch import nn
import torch.nn.functional as F


# SwiGLU激活：MLP层里 gate_proj和up_proj的输出被MergedColumnParallelLinear合并算出后，
# 在这里切开、一半过SiLU激活当"门控"，另一半直接相乘，是LLaMA系模型MLP的标准激活方式
class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)   # x是gate_proj的输出，y是up_proj的输出（QKVParallelLinear同样思路的合并）
        return F.silu(x) * y
