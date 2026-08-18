from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


# 一条序列（也就是一个请求）在其生命周期里会经历的三种状态
class SequenceStatus(Enum):
    WAITING = auto()    # 已提交给 Scheduler，还在等待队列里，尚未被调度执行过
    RUNNING = auto()     # 正在被调度执行（可能是 prefill，也可能是逐 token 的 decode）
    FINISHED = auto()    # 已生成 eos 或达到 max_tokens，生命周期结束


# Sequence 是"一个 seq 进来"之后，引擎内部用来描述这个请求全部状态的核心对象。
# 它本身不做计算，只是记录：已有哪些 token、KV cache 占用了哪些 block、还要采样成什么样。
class Sequence:
    block_size = 256   # 与 KV cache 分页大小保持一致，每个 block 存 256 个 token 的 K/V
    counter = count()  # 全局自增计数器，用来给每条新序列分配唯一 seq_id

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)         # 唯一标识这条序列
        self.status = SequenceStatus.WAITING          # 刚创建时还没被调度，处于等待态
        self.token_ids = copy(token_ids)               # 完整 token 序列：prompt部分 + 后续逐步 append 的生成部分
        self.last_token = token_ids[-1]                 # 最新的一个 token（decode 阶段的模型输入就是它）
        self.num_tokens = len(self.token_ids)            # 当前已经拥有的 token 总数（含 prompt）
        self.num_prompt_tokens = len(token_ids)           # 原始 prompt 的长度，用来区分 prompt / 生成部分
        self.num_cached_tokens = 0                        # 命中前缀缓存(prefix cache)、无需重新计算的 token 数
        self.num_scheduled_tokens = 0                      # 本次调度这一步实际要送入模型计算的 token 数（prefill 可能分块）
        self.is_prefill = True                              # True=还在做首次的prompt前向(prefill)；变False后转入逐token decode
        self.block_table = []                                # 这条序列的 KV cache 占用了哪些物理 block（按顺序记录 block id）
        self.temperature = sampling_params.temperature        # 采样温度，从请求参数里拷贝出来，方便调度/采样时直接访问
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        # 已经生成了多少个新 token（不含 prompt）
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        # 向上取整：当前 token 数需要占用多少个 KV cache block
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        # 最后一个 block 里实际填充了多少个 token（其余 block 都是满的 block_size 个）
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        # 取出第 i 个 block 对应的那一段 token_ids，BlockManager 用它来算前缀缓存的哈希
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        # decode 阶段每采样出一个新 token 就调用一次，把它接到序列末尾
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # 以下两个方法用于多进程（张量并行）场景下通过 pickle 在进程间传递 Sequence 时精简数据量：
    # prefill 阶段要把完整 token_ids 传给其它 rank；decode 阶段其它 rank 已经有历史 token了，
    # 只需要传最新的一个 token 即可，省去重复传输整条序列。
    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            # prefill：收到的是完整 token 列表
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            # decode：收到的只是最新一个 token id，本地不维护完整 token_ids（其它 rank 不需要用它做采样/detokenize）
            self.token_ids = []
            self.last_token = last_state
