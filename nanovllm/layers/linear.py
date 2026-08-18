import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


# 本文件定义了几种支持张量并行(Tensor Parallel, TP)切分方式的 Linear 层。
# 核心思想：一个大矩阵乘法 y = xW^T 可以按"列切"或"行切"分给多个GPU各算一部分，
# 列切(ColumnParallel)输出是切开的，各GPU互不依赖，直接拼接/后续处理；
# 行切(RowParallel)输入是切开的，各GPU算出的是"部分和"，最后要 all_reduce 求和才是完整结果。
# 每种 Linear 还自带一个 weight_loader，负责把 HuggingFace 保存的"完整权重"正确切出属于本rank的那一片。
def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,   # 权重沿哪一维做张量并行切分：0=按输出维度切(列切)，1=按输入维度切(行切)，None=不切
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader   # 挂到weight上，load_model里统一调用 param.weight_loader(...)
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    # 不做任何切分，每个rank都持有完整权重（用于参数量小、没必要切分的层）

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)   # 直接整份拷贝，不切片

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    # 按输出维度切分：每个rank只算出完整输出的一部分（比如 gate_proj/up_proj 常用这种切法）

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)   # 本rank只持有 output_size/tp_size 行

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 从完整权重里，按本rank的偏移量切出属于自己的那一段
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入x是完整的（未切分），输出只是完整输出的一个切片，不需要通信
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    # 把多个逻辑上独立、但常常一起算的列切Linear合并成一个大权重矩阵（如gate_proj+up_proj合并成一次矩阵乘），
    # 减少kernel launch次数；weight_loader需要知道每个分片在合并后的大矩阵里的偏移量。

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],   # 各个子层各自的输出维度，比如 [gate_size, up_size]
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        # loaded_shard_id 指明这次加载的是第几个子权重（比如0=gate_proj，1=up_proj）
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size   # 在合并大矩阵里的起始行
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)      # 定位到大矩阵里这个子权重的位置
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]  # 再从这个子权重里切出本rank的一份
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    # 把 Q/K/V 三个投影合并成一个大列切Linear（一次矩阵乘同时算出q,k,v），
    # 注意 K/V 头数可能少于 Q 头数（GQA），所以三段大小不一定相等。

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)      # 本rank分到的Q头数
        self.num_kv_heads = divide(total_num_kv_heads, tp_size) # 本rank分到的KV头数
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size   # 全局：Q+K+V三段拼起来的总输出维度
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        # 根据是q/k/v，定位到合并权重矩阵里对应的那一段，再按tp_rank切片
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size          # 紧跟在Q段后面
        else:  # v
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size  # 紧跟在Q、K段后面
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    # 按输入维度切分：每个rank只用自己那一部分输入算出"部分和"，forward最后要all_reduce求完整结果
    # （典型用法：o_proj、down_proj，紧跟在ColumnParallelLinear之后，天然输入就是切分好的）

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)   # 本rank只持有 input_size/tp_size 列

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        if param_data.ndim == 1:   # bias 是1维的，不参与按输入维度的切分，直接整份拷贝
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 已经是被切分过的输入（来自上一层ColumnParallelLinear的输出），
        # 只有rank 0加bias（否则all_reduce后bias会被重复加tp_size次）
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)   # 把各rank算出的"部分和"求和，得到完整结果，同步给所有rank
        return y
