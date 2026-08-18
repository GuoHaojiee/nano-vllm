from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


# Scheduler 是引擎每一步 step() 时最先被调用的部分，决定"这一轮 forward 到底喂哪些 token 给模型"。
# 它维护两个队列：waiting（还没跑完 prefill 的新请求）、running（已在 decode 阶段逐 token 生成的请求），
# 每次 schedule() 要么打包一批 prefill 请求，要么打包一批 decode 请求（二选一，不会混在同一个 batch 里）。
class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens   # 一个 batch 总 token 数上限（prefill 用）
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()   # 新加入 / 被抢占后退回来的序列，等待 prefill
        self.running: deque[Sequence] = deque()   # 已完成（或部分完成）prefill，正在逐 token decode 的序列

    def is_finished(self):
        # 两个队列都空了，说明所有请求都跑完了，LLMEngine 的主循环据此判断是否退出
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        # 一个新的 seq 进来了：先放进 waiting 队列，此时它还没有分配任何 KV cache block
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # ------- 优先尝试组一个 prefill batch（只要 waiting 队列非空就优先跑 prefill） -------
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]   # 只看队首，不弹出（还没确定能不能调度成功）
            remaining = self.max_num_batched_tokens - num_batched_tokens   # 这个 batch 还能再塞多少 token
            if remaining == 0:
                break
            if not seq.block_table:
                # 这条序列第一次被调度：先探测能命中多少前缀缓存 block，决定还需要新分配多少 block
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break   # 空闲显存 block 不够，这一轮先不调度它（也就没法调度后面的了，因为按队列顺序来）
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size   # 还需要真正计算的 token 数
            else:
                # 这条序列是"分块 prefill(chunked prefill)"的后续分片：上次已经算过 num_cached_tokens 个了
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:
                # batch 剩余容量不够这条序列一次性跑完，且 batch 里已经有别的序列了——
                # 只允许对 batch 中第一条序列做分块（chunked prefill），避免多条序列都被切碎导致调度复杂化
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)   # 真正分配 KV cache block（含复用前缀缓存）
            seq.num_scheduled_tokens = min(num_tokens, remaining)   # 本轮实际喂给模型的 token 数（可能被 batch 容量截断）
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # 这一轮跑完后整条 prompt 就算全部处理完了，转入 decode 阶段
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            # 否则：还没跑完（chunked prefill 未完成），下一轮 schedule() 还会在 waiting 队首见到它，继续跑剩下的部分
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True   # True 表示这是一个 prefill batch

        # ------- waiting 队列空了（或调度不进任何新请求），改为组一个 decode batch -------
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            # decode 每步只加 1 个 token，但可能刚好需要跨 block 边界、多占用一个新 block；
            # 如果显存 block 不够了，就要"抢占(preempt)"别的低优先级序列，把它的 KV cache 释放出来腾地方
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())   # 优先抢占 running 队列末尾（最近加入、优先级最低）的序列
                else:
                    self.preempt(seq)   # 已经没有别的序列可抢占了，只能牺牲自己，退回 waiting 重新排队
                    break
            else:
                # while 正常结束（没有触发 break），说明这条序列有空间可以继续 decode
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)   # 如果这个新 token 恰好需要跨 block，就分配一个新 block
                scheduled_seqs.append(seq)
        assert scheduled_seqs   # decode batch 不允许为空（否则说明状态机出错了）
        self.running.extendleft(reversed(scheduled_seqs))   # 把本轮调度的序列放回 running 队首，维持顺序
        return scheduled_seqs, False   # False 表示这是一个 decode batch

    def preempt(self, seq: Sequence):
        # 抢占：把序列状态打回 WAITING，释放它占用的所有 KV cache block（下次重新 prefill 时可能命中前缀缓存，
        # 也可能因为哈希表里的 block 被复用而失效，需要重新计算）
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)   # 放回队首，下一轮优先重新调度它

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        # 每次 forward+采样结束后调用：token_ids 是模型这一步为每条序列采样出的新 token（decode下有意义；
        # chunked prefill 未完成的分片这个值其实是占位，会被下面的 continue 跳过、不会真的 append）
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)   # 把这一步新填满的 block 登记进前缀缓存哈希表
            seq.num_cached_tokens += seq.num_scheduled_tokens   # 累计"已经计算过 KV 的 token 数"
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                # chunked prefill 还没跑完这条序列的全部 prompt，这一步采样出的 token 不是真正的生成结果，跳过
                continue
            seq.append_token(token_id)   # prefill 刚跑完 / decode 每一步：把新 token 接到序列末尾
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                # 命中结束符，或者达到最大生成长度：序列结束，回收它的 KV cache
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
