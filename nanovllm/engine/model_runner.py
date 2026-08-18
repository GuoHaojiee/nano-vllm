import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


# ModelRunner 是真正持有模型权重、执行 forward 和采样的地方。
# 张量并行时每个 rank 一个 ModelRunner 实例（rank 0 在主进程，其余在子进程里），
# rank 0 通过共享内存(SharedMemory) + Event 把"调用哪个方法、什么参数"广播给其它 rank，
# 大家各自对自己那一部分模型权重做 forward，再靠 NCCL all-reduce 之类的操作合并结果。
class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        # rank 0 拿到的是"所有子进程的 Event 列表"（用于广播通知大家干活）；
        # rank>0 拿到的是"自己的那一个 Event"（用于等待 rank 0 的通知）
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)   # 之后新建的张量默认用模型的 dtype（如 bfloat16）
        torch.set_default_device("cuda")           # 之后新建的张量默认直接建在 GPU 上
        self.model = Qwen3ForCausalLM(hf_config)    # 构建模型骨架（此时权重是随机初始化的）
        load_model(self.model, config.model)         # 从 safetensors 加载真实权重覆盖进去
        self.sampler = Sampler()
        self.warmup_model()          # 用一个假 batch 跑一次，摸底峰值显存占用，同时预热 cudnn/内核选择
        self.allocate_kv_cache()      # 摸底完峰值显存后，把剩余显存尽量都切成 KV cache block
        if not self.enforce_eager:
            self.capture_cudagraph()   # 为常见的 decode batch size 预先录制 CUDA Graph，减少 kernel launch 开销
        torch.set_default_device("cpu")   # 恢复默认设备/精度，避免影响后续无关的 CPU 端张量创建
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                # rank 0 创建共享内存区域并等其它 rank 都 attach 上（barrier 同步）
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                # rank>0：等 rank 0 建好共享内存后 attach 上，然后进入常驻循环，等待被指挥干活
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()   # 只有创建者负责真正删除共享内存段
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        # rank>0 的常驻消息循环：不断从共享内存读取 rank 0 发来的"方法名+参数"并执行，
        # 直到收到 "exit" 指令才退出（这也是为什么 __init__ 里子进程会卡在这里，永远不返回，
        # 直到主进程调用 exit() 广播退出指令）
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        # 从共享内存里读出 rank 0 广播的一次调用：先等 Event 被 set（说明有新数据），
        # 再按"前4字节长度 + pickle 序列化数据"的格式解析出方法名和参数
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()   # 清掉标志位，等待下一次广播
        return method_name, args

    def write_shm(self, method_name, *args):
        # rank 0 把要执行的方法和参数序列化写进共享内存，然后 set 所有子进程的 Event 唤醒它们
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        # 统一入口：rank 0 调用 call() 时会先广播给其它 rank，然后自己也执行同一个方法，
        # 这样保证多进程执行的是完全相同的操作序列（模型是张量并行切分的，必须步调一致）
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        # 用能想到的“最坏情况”batch（尽量塞满 max_num_batched_tokens）跑一次 prefill，
        # 目的：1) 触发 cudnn/算子自动调优、CUDA context 初始化；2) 让 torch 记录下峰值显存占用，
        # 供 allocate_kv_cache() 估算真正能留给 KV cache 的显存还剩多少。
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]   # 全 0 token 的假序列，只为了撑满显存
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)   # 这些假序列没有 block_table，prepare_prefill 里会特殊处理（跳过 slot_mapping）
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        # warmup 后：用（显存总量 * 目标利用率）减去“模型权重+推理峰值中间激活”占用的部分，
        # 剩下的显存全部按 block_bytes 切分成尽可能多的 KV cache block。
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]       # warmup 触发的峰值分配量
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # 当前实际还占用着的量（peak 中有些是临时激活，已经释放）
        num_kv_heads = hf_config.num_key_value_heads // self.world_size    # GQA/MQA下，KV头数按张量并行切分
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        # 每个 block 需要的字节数：K 和 V 各一份(×2)，每层都要有独立的 KV cache(×num_hidden_layers)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        # (总显存*利用率 - 已用 - warmup峰值 + warmup后仍占用的) 就是留给 KV cache 的预算，除以单block字节数得到block数
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        # KV cache 实体：[K/V, 层数, block数, block内token数, KV头数, head_dim] 的一整块连续显存
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        # 把大 kv_cache 张量按层切片，分别挂到每个 Attention 层模块上，之后写 KV / 读 KV 都是原地操作这块显存
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        # 把每条序列长度不一的 block_table 补齐(-1 填充)成矩形张量，方便 attention kernel 按 batch 处理
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        # 把这一批 prefill 序列的 token 拼接成一个“变长打平(varlen)”的大张量，
        # 用 cu_seqlens（累积长度前缀和）而不是 padding，是 flash-attention varlen 接口的标准用法。
        input_ids = []
        positions = []           # 每个 token 在自己序列里的绝对位置（用于 RoPE）
        cu_seqlens_q = [0]        # query 侧累积长度：[0, len1, len1+len2, ...]
        cu_seqlens_k = [0]        # key/value 侧累积长度（含前缀缓存/chunked prefill 之前已算过的部分）
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []         # 每个 token 的 KV 应该写入 kv_cache 里的哪个“槽位”(展平后的下标)
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens          # 前缀缓存命中/上一次chunk已经算过的token数，本次从这里开始算
            seqlen_q = seq.num_scheduled_tokens      # 本次真正要计算的 query 长度
            end = start + seqlen_q
            seqlen_k = end                            # key 侧长度=从0到当前位置的全部（causal attention 要看到所有历史）
            input_ids.extend(seq[start:end])           # 只取本次要计算的这一段 token（跳过已经算过KV的部分）
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup 阶段的假序列没有分配 KV cache，跳过写入映射
                continue
            # 计算这批新 token 分别要写入 kv_cache 的哪些“槽位”（slot = block_id * block_size + block内偏移）
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size   # 第一个block可能不是从块头开始写（chunk续算的情况）
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size   # 中间的block整块写满
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size  # 最后一个block写到实际末尾
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # k比q长，说明有前缀缓存/历史KV需要一起参与attention（不只是本次算的这段）
            block_tables = self.prepare_block_tables(seqs)   # 此时需要 block_tables 让 kernel 知道历史KV存在哪些block里
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 把这次前向所需的“全局上下文”存到线程/进程内的一个上下文对象里，Attention 层通过 get_context() 取用
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        # decode 阶段：每条序列每步只贡献 1 个 token（就是上一步采样出来的那个），
        # 不需要 cu_seqlens 这种变长机制，直接按 batch 维度堆叠即可。
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []     # 每条序列当前总长度（含这个新token），attention 要看到从0到这里的全部历史KV
        for seq in seqs:
            input_ids.append(seq.last_token)          # 唯一的输入就是上一步生成的 token
            positions.append(len(seq) - 1)              # 这个新 token 的绝对位置
            context_lens.append(len(seq))
            # 新 token 的 KV 该写到它所在最后一个 block 的对应偏移处
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)   # decode 一定要看历史KV，所以一定需要 block_tables
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        # 只有 rank 0 需要采样（其它 rank 只参与 forward 的张量并行计算，不负责出 token）
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # prefill / eager模式 / batch过大 时，走普通的逐层 eager forward；
        # 否则（decode 且开启了 CUDA Graph）直接 replay 提前录制好的计算图，跳过 Python/kernel-launch 开销。
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            # CUDA Graph 是按固定 shape 录制的，所以要挑一个 >= 当前 batch size 的、最小的已录制图来复用
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            # 把真实输入拷贝进图录制时用的固定显存缓冲区（graph replay 只认这些固定地址）
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)                 # 多余的槽位填 -1（表示"不写入"），避免脏数据影响
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()   # 一次性重放录制好的一整套 kernel 调用序列
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # 一次完整的“调度结果 -> 具体张量 -> 前向 -> 采样”流程，是 LLMEngine.step() 里真正执行计算的部分
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()   # 清空这次前向用到的全局上下文，避免污染下一次调用
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        # 为一组常见的 decode batch size（1,2,4,8,16,32,...）分别录制一份 CUDA Graph，
        # 之后 run_model 会挑“刚好够用、且已录制过”的那个图直接 replay，用空间换时间。
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        # 提前分配好固定地址的输入/输出缓冲区——graph replay 要求每次用的都是同一块显存地址
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))   # 要预录制的 batch size 档位
        self.graphs = {}
        self.graph_pool = None   # 多个 graph 共享同一块显存池，避免每个 batch size 各自占一份显存

        for bs in reversed(self.graph_bs):   # 从大到小录制，方便显存池按最大需求先分配好
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # 先跑一次普通 forward 热身（不计入图）
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # 这次forward的所有kernel调用被"录制"进graph
            if self.graph_pool is None:
                self.graph_pool = graph.pool()   # 第一次录制后拿到显存池，后续 batch size 复用同一个池子
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        # 保存这些固定缓冲区的引用，run_model 里通过它们把真实数据"喂"进已录制的图
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
