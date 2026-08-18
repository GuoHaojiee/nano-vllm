import torch
from torch import nn


# RMSNorm：比LayerNorm更简单的归一化，不减均值、只按均方根缩放，Qwen3等主流LLM的标准归一化层
class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))   # 可学习的逐通道缩放系数

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # 纯归一化，不带残差相加（一般用在第一层输入前）
        orig_dtype = x.dtype
        x = x.float()   # 归一化统计量用fp32算，避免低精度下方差计算不稳定
        var = x.pow(2).mean(dim=-1, keepdim=True)   # 均方（不减均值，这就是RMSNorm与LayerNorm的区别）
        x.mul_(torch.rsqrt(var + self.eps))           # 除以均方根
        x = x.to(orig_dtype).mul_(self.weight)          # 转回原精度，乘可学习权重
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 融合了"残差相加 + 归一化"：Transformer里每个子层前都要做 x = norm(x + residual)，
        # 把加法和归一化写在一个@torch.compile函数里可以减少一次显存读写往返
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)   # 加完之后、归一化之前的值，作为新的残差流传给下一个子层
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual   # 返回：归一化后的结果(送入下一个子层计算)，未归一化的和(继续沿残差流传递)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
