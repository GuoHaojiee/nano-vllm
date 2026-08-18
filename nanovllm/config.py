import os
from dataclasses import dataclass
from transformers import AutoConfig


# 引擎级别的全局配置，创建 LLMEngine 时构造一次，贯穿整个进程生命周期
@dataclass(slots=True)
class Config:
    model: str                                # HuggingFace 格式模型权重所在的本地目录
    max_num_batched_tokens: int = 16384       # 一个 batch（一次 forward）里最多容纳的 token 总数，prefill 阶段用于控制显存/算力
    max_num_seqs: int = 512                   # Scheduler 一次调度最多同时处理多少条序列
    max_model_len: int = 4096                 # 单条序列（prompt+生成）允许的最大长度，会被模型自身的position embedding长度截断
    gpu_memory_utilization: float = 0.9       # 用于估算可分配给 KV cache 的显存比例
    tensor_parallel_size: int = 1             # 张量并行的进程/GPU数量
    enforce_eager: bool = False               # True 则禁用 CUDA Graph，强制用 eager 模式逐层执行（调试更方便）
    hf_config: AutoConfig | None = None       # 从模型目录读取到的 HuggingFace 原始配置（层数、隐藏维度等），构造时自动填充
    eos: int = -1                             # 结束符 token id，由 LLMEngine 从 tokenizer 中读取后写回这里
    kvcache_block_size: int = 256             # 每个 KV cache block 存多少个 token 的 K/V（分页式管理的“页大小”）
    num_kvcache_blocks: int = -1              # KV cache 总共有多少个 block，-1 表示还未探测显存前的占位值，会在 ModelRunner 里被推算填充

    def __post_init__(self):
        # 校验并派生出真正会被使用的字段
        assert os.path.isdir(self.model)                      # 模型路径必须是一个存在的目录
        assert self.kvcache_block_size % 256 == 0              # block 大小需要是 256 的倍数（对齐/性能约束）
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)  # 读取模型自带的 config.json
        # 用户配置的最大长度不能超过模型本身支持的位置编码长度，取两者较小值
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
