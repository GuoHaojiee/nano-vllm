import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


# 词表按张量并行切分：整个vocab被均分给各个rank持有，每个rank只存自己那一段词的embedding向量
class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,   # 词表大小
        embedding_dim: int,     # hidden_size
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size   # 本rank负责的词表片段大小
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank    # 本rank负责的token id区间[start,end)
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 从完整词表embedding矩阵里，切出本rank负责的那一段token对应的行
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        # x是token id，可能落在别的rank负责的区间里，本rank查表前要把"不属于自己"的id置0（查出无意义的embedding[0]），
        # 靠mask把这些位置的结果清零，最后all_reduce让各rank互补出完整结果
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)   # 落在自己区间内的转成局部下标，不在区间内的变成0（占位，会被mask清零）
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y   # 不属于本rank负责的token，embedding结果清零
            dist.all_reduce(y)           # 各rank互补，求和后每个token都能拿到正确来源rank算出的embedding
        return y


# LM Head：把最后一层hidden state投影到词表维度，得到每个候选token的logits，与输入embedding共享结构但用途相反
class ParallelLMHead(VocabParallelEmbedding):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            # prefill时的x是"变长打平后的所有token"的hidden state，但采样只需要每条序列最后一个token的输出
            # （前面的token只是用来算attention上下文，不需要对它们算logits），cu_seqlens_q[1:]-1正好是每条序列末尾的下标
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        logits = F.linear(x, self.weight)   # 这里weight是VocabParallelEmbedding切分好的"本rank负责的那部分词表"
        if self.tp_size > 1:
            # 每个rank只算出了"词表的一部分"对应的logits，要gather到rank 0拼成完整的logits
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None   # 只有rank 0需要完整logits用于采样
        return logits
