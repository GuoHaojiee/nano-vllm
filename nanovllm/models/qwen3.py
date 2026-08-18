import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


# === Qwen3Attention：一个 Transformer 层里的自注意力子模块 ===
# 数据流：hidden_states -> qkv_proj(合并投影) -> 拆成q/k/v -> (可选)QK归一化 -> RoPE旋转 -> Attention计算(含KV cache读写) -> o_proj
class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size       # 本rank分到的Q头数
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size  # 本rank分到的KV头数（GQA下通常远小于Q头数）
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5   # attention缩放因子 1/sqrt(head_dim)
        self.qkv_bias = qkv_bias

        # Q/K/V 三个投影合并成一次列切的矩阵乘（见 layers/linear.py 的 QKVParallelLinear 注释）
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        # attention输出重新投影回hidden_size，行切+all_reduce（因为输入o是按head切分的）
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(          # 真正做 attention 计算+KV cache读写的模块
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            # Qwen3特有：对每个head的Q/K向量单独做RMSNorm（QK-Norm），提升训练稳定性
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,   # [本次token总数, hidden_size]
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)                                    # 一次矩阵乘同时得到q,k,v
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1) # 按预先算好的大小切开
        q = q.view(-1, self.num_heads, self.head_dim)      # 拆出多头维度：[token数, 头数, head_dim]
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            q = self.q_norm(q)   # 逐head做RMSNorm（在head_dim这一维上归一化）
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)   # 按每个token的绝对位置施加RoPE旋转
        o = self.attn(q, k, v)                       # 内部会把k,v写入KV cache，并做causal attention
        output = self.o_proj(o.flatten(1, -1))         # 多头结果拼回一个向量，再投影回hidden_size
        return output


# === Qwen3MLP：SwiGLU前馈网络子模块 ===
class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        # gate_proj和up_proj合并成一次列切矩阵乘（各占 intermediate_size 列）
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(   # 把intermediate_size投影回hidden_size，行切+all_reduce
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()   # gate部分过SiLU再乘up部分，即SwiGLU

    def forward(self, x):
        gate_up = self.gate_up_proj(x)   # [token数, 2*intermediate_size]，前一半是gate，后一半是up
        x = self.act_fn(gate_up)          # SwiGLU激活，输出 [token数, intermediate_size]
        x = self.down_proj(x)
        return x


# === Qwen3DecoderLayer：一个完整的Transformer block ===
# 结构：x -> RMSNorm -> Attention -> (+残差) -> RMSNorm -> MLP -> (+残差，留给下一层处理)
# 注意这里用了"延迟残差相加"的写法：每层不立即把attention/mlp输出加回残差，
# 而是把 (hidden_states, residual) 一起传给下一层，在下一层的RMSNorm里才真正做加法——
# 这是为了把"残差相加"和"归一化"融合进同一个 @torch.compile 函数，减少一次显存读写（见 layernorm.py 的 add_rms_forward）。
class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)          # attention前的norm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # mlp前的norm

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,   # 上一层传下来的、尚未加进hidden_states的残差；第一层为None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            # 第一层：还没有累积的残差，直接norm，同时把原始输入本身作为残差起点
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            # 后续层：先把上一层的残差加回来，再归一化（融合操作，见RMSNorm.add_rms_forward）
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)   # attention输出+残差，再归一化
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual   # mlp的输出还没加残差，留给下一层（或最终的norm）处理


# === Qwen3Model：embedding + N层DecoderLayer + 最终norm ===
class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,   # 本次要计算的token id（prefill是变长打平的多条序列拼接，decode是每条序列1个token）
        positions: torch.Tensor,    # 对应每个token的绝对位置
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)   # token id -> embedding向量
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)   # 逐层过Transformer block
        hidden_states, _ = self.norm(hidden_states, residual)   # 最后把残差加回来并做一次归一化
        return hidden_states


# === Qwen3ForCausalLM：一个seq进来后真正被调用的模型顶层入口（对应ModelRunner.run_model里的self.model(...)）===
class Qwen3ForCausalLM(nn.Module):
    # HuggingFace原始checkpoint里q_proj/k_proj/v_proj等是独立权重，这张表告诉load_model：
    # 加载到"q_proj"这个名字的权重时，实际应该调用合并后的"qkv_proj"模块、并标记shard_id="q"
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            # 权重共享：输入embedding矩阵和输出lm_head复用同一份权重（小模型常见做法，省参数量）
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # 只算到最后一层的hidden_states，不算logits——因为prefill时只有每条序列最后一个token需要算logits，
        # 提前拆开forward/compute_logits两步，方便ModelRunner在CUDA Graph场景下只缓存hidden_states
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # hidden_states -> 词表维度的logits，采样前的最后一步（ParallelLMHead内部会先过滤出每条序列末尾token）
        return self.lm_head(hidden_states)
