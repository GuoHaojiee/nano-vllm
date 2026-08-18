import torch
from torch import nn


# Sampler 是模型forward拿到logits之后，把logits变成具体token id的最后一步（只在rank 0上执行）
class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))   # 温度越高分布越平滑（更随机），每条序列可以有不同温度
        probs = torch.softmax(logits, dim=-1)
        # Gumbel-max技巧的等价实现：从概率分布中按概率采样，等价于 probs / Exponential(1) 再取 argmax，
        # 好处是可以完全向量化(batch内每条序列一次性采样)，不需要逐条调用 torch.multinomial
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
